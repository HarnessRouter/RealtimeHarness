"""Whole calls with no provider key: the server, a WebSocket device, the fixture MCP server, and a scripted
provider on the OpenAI realtime wire (tests/fake_provider.py). What a call records (R-04, R-05, R-10), that a
device cannot change the configuration (R-07), a gapless stream (R-09), a device that drops and comes back
(R-11), and a provider that drops mid-call (design §9 item 2)."""
import asyncio
import contextlib
import json
import math

import httpx
import pytest
import uvicorn
import websockets

from conftest import free_port
from fake_provider import NO_ROOM, TOO_LARGE, TOO_LONG, FakeRealtime
from realtime_harness import call
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.credentials import Connection, Credentials
from realtime_harness.uhp import Server, create_app

KEY = "e2e-key"
H = {"Authorization": f"Bearer {KEY}"}
SPEECH = b"".join(int(8000 * math.sin(2 * math.pi * 220 * i / 24000)).to_bytes(2, "little", signed=True) for i in range(24000))


class FakeCredentials(Credentials):
    """One credential per provider connection, as a server's mint gives; each is released once."""

    def __init__(self, url: str):
        self.url, self.minted, self.released = url, 0, []

    async def connect(self, model: str) -> Connection:
        self.minted += 1
        return Connection(url=f"{self.url}?model={model}", headers={"Authorization": f"Bearer secret-{self.minted}"},
                          model=model, ref={"n": self.minted})

    async def release(self, conn: Connection) -> None:
        self.released.append(conn.ref["n"])


@contextlib.asynccontextmanager
async def serving(mcp_url: str, fake: FakeRealtime, **harness):
    creds = FakeCredentials(await fake.start())
    server = Server([HarnessConfig(id="desk", name="Desk", instructions="Answer in English.",
                                   mcp_servers=[McpServer("fx", mcp_url)], **harness)], creds, {KEY})
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", server, creds
    finally:
        uv.should_exit = True
        await task
        await fake.stop()


class Phone:
    """A device: a call, its event stream, and the device's socket."""

    def __init__(self, base: str):
        self.base, self.events, self.ws = base, [], None
        self.page: list[dict] = []              # what its own socket was told, beside the audio

    async def call(self, body: dict | None = None) -> "Phone":
        async with httpx.AsyncClient() as c:
            s = (await c.post(f"{self.base}/v1/realtime/sessions", headers=H, json=body or {})).json()
        self.id, self.url = s["id"], s["connect"]["url"]
        self._follow = asyncio.create_task(self._stream())
        return await self.connect(s["connect"]["token"])

    async def connect(self, token: str) -> "Phone":
        self.ws = await websockets.connect(f"{self.url}?token={token}")
        self.token = json.loads(await self.ws.recv())["token"]          # the first event: the way back in
        self._read = asyncio.create_task(self._drain(self.ws))         # a device reads its socket: the model's audio
        await self.until("realtime.session.live", "realtime.session.resumed")
        return self

    async def _drain(self, ws) -> None:
        try:
            async for m in ws:
                if isinstance(m, str):
                    self.page.append(json.loads(m))
        except websockets.ConnectionClosed:
            pass

    async def _stream(self) -> None:
        async with httpx.AsyncClient(timeout=None) as c:
            async with c.stream("GET", f"{self.base}/v1/sessions/{self.id}/events", headers=H) as r:
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        self.events.append(json.loads(line[6:]))

    async def until(self, *types: str, n: int = 1, timeout: float = 10) -> None:
        async def wait():
            while sum(1 for e in self.events if e["type"] in types) < n:
                await asyncio.sleep(0.02)
        await asyncio.wait_for(wait(), timeout)

    async def say(self) -> None:
        """A second of speech and a pause: the fake provider hears its next utterance."""
        for i in range(0, len(SPEECH), 4800):
            await self.ws.send(SPEECH[i:i + 4800])
            await asyncio.sleep(0.02)
        for _ in range(8):
            await self.ws.send(b"\x00" * 4800)
            await asyncio.sleep(0.02)

    async def answers(self, n: int) -> None:
        async def wait():
            while sum(1 for e in self.events if e["type"] == "response.completed"
                      and any(i["type"] == "message" for i in e["response"]["output"])) < n:
                await asyncio.sleep(0.02)
        await asyncio.wait_for(wait(), 15)

    async def hang_up(self) -> dict:
        await self.ws.close(code=1000)
        await asyncio.wait_for(self._follow, 10)
        async with httpx.AsyncClient() as c:
            return (await c.get(f"{self.base}/v1/sessions/{self.id}", headers=H)).json()

    def said(self, turn: dict) -> str:
        return [i for i in turn["output"] if i["type"] == "message"][-1]["content"][0]["text"]


def test_a_call_records_the_question_the_tool_and_the_answer_and_the_device_cannot_widen_it(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "session.update", "session": {"instructions": "Answer in French.", "tools": []}}))
            await p.say()
            await p.answers(1)
            rec = await p.hang_up()
        t = rec["responses"][0]
        assert t["input"][0]["content"][0]["text"] == "What is the weather in Paris?"                   # R-04
        types = [i["type"] for i in t["output"]]
        assert types == ["function_call", "function_call_output", "message"]                             # R-05
        assert t["output"][0]["call_id"] == t["output"][1]["call_id"] and "18" in p.said(t)
        assert t["usage"]["output_tokens"] > 0 and t["usage"]["output_audio_tokens"] > 0                 # R-10
        assert fake.sessions[0]["instructions"].startswith("Answer in English.") and fake.sessions[0]["tools"]  # R-07
        assert "Answer in French." not in fake.sessions[0]["instructions"]
        seqs = [e["sequence_number"] for e in p.events]
        assert seqs == list(range(len(seqs))) and p.events[-1]["type"] == "realtime.session.ended"       # R-09
        assert p.events[-1]["reason"] == "hangup" and p.events[-1]["ignored_device_events"] == 1
        assert sorted(creds.released) == list(range(1, creds.minted + 1))                                # every credential released
    asyncio.run(go())


def _manual_call(mcp_url, **provider):
    async def go():
        fake = FakeRealtime(["What does the manual say?"], **provider)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            rec = await p.hang_up()
        return fake.sessions[0], p, rec
    return asyncio.run(go())


def test_a_tools_description_and_its_result_reach_the_model_whole(mcp_url):
    s, p, rec = _manual_call(mcp_url)
    assert s["described"]["manual"] == "The product's manual. " + "When to read it, and how. " * 100
    (out,) = [i for i in s["items"] if i["type"] == "function_call_output"]
    assert json.loads(json.loads(out["output"])["output"]) == {"result": "Section. " * 2500}


def test_a_tools_result_the_provider_will_not_take_is_answered_under_the_same_call_with_why(mcp_url):
    """The model is told before it is asked to answer: never left to answer without a result."""
    s, p, rec = _manual_call(mcp_url, refuse_over=5000)
    (call,) = [i for i in s["items"] if i["type"] == "function_call"]
    (out,) = [i for i in s["items"] if i["type"] == "function_call_output"]
    told = json.loads(out["output"])
    assert out["call_id"] == call["call_id"] and told["error"] == "refused" and TOO_LONG in told["detail"]
    sent = [m["type"] if m["type"] == "response.create" else "output" for m in s["sent"]
            if m["type"] == "response.create" or (m.get("item") or {}).get("type") == "function_call_output"]
    assert sent == ["output", "output", "response.create"]
    assert not [e for e in p.events if e["type"] == "error"] and len(rec["responses"]) == 1


def test_a_calls_usage_carries_the_image_tokens_the_provider_reported(mcp_url):
    # Pipecat's usage has no image counts, so the harness reads them from the provider's own response.done:
    # image_tokens is inside input_tokens, and the cached ones inside cached_tokens too
    details = {"text_tokens": 20, "audio_tokens": 20, "image_tokens": 60, "cached_tokens": 40,
               "cached_tokens_details": {"text_tokens": 8, "audio_tokens": 0, "image_tokens": 32}}

    async def go():
        fake = FakeRealtime(["What is the weather in Paris?", "Thank you."], input_details=details)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.say()
            await p.answers(2)
            return await p.hang_up()
    rec = asyncio.run(go())
    first, second = rec["responses"][0]["usage"], rec["responses"][1]["usage"]
    assert first["input_image_tokens"] == 60 and first["cache_read_image_tokens"] == 32
    assert first["cache_read_tokens"] == 40 and first["input_audio_tokens"] == 20
    assert second["input_image_tokens"] == 60 and second["cache_read_image_tokens"] == 32
    # the call's usage also holds the tool call's response, whose usage names no image: three responses, two images
    assert rec["usage"]["input_tokens"] == 300 and rec["usage"]["cache_read_tokens"] == 80
    assert rec["usage"]["input_image_tokens"] == 120 and rec["usage"]["cache_read_image_tokens"] == 64


def test_a_device_that_drops_comes_back_to_the_same_provider_conversation(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Lisbon?", "Which city did I just ask about?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            p.ws.transport.abort()                                       # the network goes
            await p.until("realtime.session.paused")
            await p.connect(p.token)
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        assert fake.connections == 1 and creds.minted == 1               # one provider conversation throughout
        assert p.said(rec["responses"][-1]) == "You asked about Lisbon."
        kinds = [e["type"] for e in p.events if e["type"].startswith("realtime.session.")]
        assert kinds == ["realtime.session.live", "realtime.session.paused", "realtime.session.resumed", "realtime.session.ended"]
    asyncio.run(go())


def test_a_reconnection_lost_before_the_device_read_its_new_token_does_not_cost_the_call(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Lisbon?", "Which city did I just ask about?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            held = p.token
            p.ws.transport.abort()                                       # the network goes
            await p.until("realtime.session.paused")
            # the device gets back to the server, and the network goes again before it has read anything:
            # the new token was sent and never arrived, so the device still holds the old one
            ws = await websockets.connect(f"{p.url}?token={held}")
            ws.transport.abort()
            await p.until("realtime.session.paused", n=2)
            await p.connect(held)                                        # the token it holds still gets it back
            await p.until("realtime.session.resumed", n=2)
            await p.say()                                                # heard from: the old token is spent
            await p.answers(2)
            try:
                await websockets.connect(f"{p.url}?token={held}")
                raise AssertionError("a spent resume token connected")
            except websockets.InvalidStatus:
                pass
            rec = await p.hang_up()
        assert fake.connections == 1 and creds.minted == 1               # one provider conversation throughout
        assert p.said(rec["responses"][-1]) == "You asked about Lisbon."
        kinds = [e["type"] for e in p.events if e["type"].startswith("realtime.session.")]
        assert kinds == ["realtime.session.live", "realtime.session.paused", "realtime.session.resumed",
                         "realtime.session.paused", "realtime.session.resumed", "realtime.session.ended"]
    asyncio.run(go())


def test_a_provider_that_drops_is_replaced_and_the_new_one_knows_what_was_said(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Tokyo?", "Which city did I just ask about?"], drop_after=1)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        assert fake.connections == 2 and creds.minted == 2
        assert sorted(creds.released) == [1, 2] and creds.released[0] == 1     # the dropped one released first
        seam = next(e for e in p.events if e["type"] == "realtime.session.provider_reconnected")
        assert seam["seeded_messages"] >= 2
        assert p.said(rec["responses"][-1]) == "You asked about Tokyo."        # from the seeded transcript
        assert p.events[-1]["reason"] == "hangup"
    asyncio.run(go())


def test_an_answer_the_provider_has_no_room_for_is_asked_for_again_in_the_same_turn(mcp_url, monkeypatch):
    """Its tokens are counted by the minute, for everyone: the caller waits a little, and is answered once."""
    monkeypatch.setattr(call, "ROOM_WAITS_S", (0.8, 0.8, 0.8))        # longer than the grace a turn ends after

    async def go():
        fake = FakeRealtime(["What is the weather in Paris?", "Which city did I just ask about?"], no_room=2)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        assert fake.no_room == 0 and fake.connections == 1
        assert [r["status"] for r in rec["responses"]] == ["completed", "completed"]
        assert "Paris" in p.said(rec["responses"][0]) and p.said(rec["responses"][1]) == "You asked about Paris."
    asyncio.run(go())


@pytest.mark.parametrize("says, asked", [(NO_ROOM, 2), (TOO_LARGE, 1)])
def test_an_answer_that_never_comes_fails_its_turn_with_the_providers_words_and_the_call_goes_on(mcp_url, monkeypatch, says, asked):
    """It used to end as a turn completed with nothing said."""
    monkeypatch.setattr(call, "ROOM_WAITS_S", (0.05,))

    async def go():
        fake = FakeRealtime(["Which city did I just ask about?", "Hello there."], no_room=asked, no_room_says=says)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.until("response.failed")
            await p.say()
            await p.answers(1)
            rec = await p.hang_up()
        first, second = rec["responses"]
        assert first["status"] == "failed" and first["error"] == {"code": "inference_rate_limit_exceeded", "message": says}
        assert second["status"] == "completed" and second["error"] is None
    asyncio.run(go())


def test_a_refused_request_does_not_end_the_providers_connection(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Paris?", "Which city did I just ask about?"], refuse_after=1)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await asyncio.sleep(0.3)                                  # the refusal arrives after the answer
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        assert fake.refused == 1 and fake.connections == 1 and creds.minted == 1
        assert not any(e["type"] == "realtime.session.provider_reconnected" for e in p.events)
        assert p.said(rec["responses"][-1]) == "You asked about Paris."
    asyncio.run(go())


def test_a_provider_that_refuses_the_calls_set_up_ends_the_call_with_its_reason(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"], refuse_setup=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.until("realtime.session.ended")
            rec = await p.hang_up()
        return p, rec, fake
    p, rec, fake = asyncio.run(go())
    # going on would leave the caller with a model that has none of the harness's instructions or tools
    assert p.events[-1]["type"] == "realtime.session.ended" and p.events[-1]["reason"] == "session_refused"
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "session_refused" and err["param"] == "session.instructions"
    assert "Invalid 'session.instructions': string too long." in err["message"]
    assert not fake.sessions[0]["answers"] and rec["status"] in ("ended", "failed")


def test_the_callers_words_reach_the_device_as_the_provider_streams_them_then_whole(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return p
    p = asyncio.run(go())
    deltas = [e for e in p.events if e["type"] == "realtime.input_transcript.delta"]
    done = [e for e in p.events if e["type"] == "realtime.input_transcript.done"]
    # OpenAI's input_audio_transcription.delta (gpt-4o-transcribe) on the device as it comes, then the whole, on one message
    assert len(deltas) == 6 and len(done) == 1
    assert {d["item_id"] for d in deltas} == {done[0]["item_id"]}
    assert "".join(d["delta"] for d in deltas).strip() == done[0]["transcript"] == "What is the weather in Paris?"
    assert p.events.index(deltas[-1]) < p.events.index(done[0])


def test_the_callers_words_are_transcribed_in_the_harness_language(mcp_url):
    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"])
        async with serving(mcp_url, fake, transcription_model="gpt-4o-transcribe",
                           languages=["en-US", "es-US"]) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return fake
    fake = asyncio.run(go())
    # OpenAI's transcription model takes one language, in its two-letter form: the harness's first
    assert fake.sessions[0]["audio"]["input"]["transcription"] == {"model": "gpt-4o-transcribe", "language": "en"}


def test_words_the_caller_types_are_answered_as_speech_is_and_kept_as_theirs(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "  What is the weather in Paris?  "}))
            await p.answers(1)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "   "}))      # nothing typed: ignored
            rec = await p.hang_up()
        return fake, p, rec
    fake, p, rec = asyncio.run(go())
    t = rec["responses"][0]
    assert [i["content"][0]["text"] for i in t["input"]] == ["What is the weather in Paris?"]
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"] and "18" in p.said(t)
    typed = [e for e in p.events if e["type"] == "realtime.input_transcript.done"]
    assert len(typed) == 1 and typed[0]["typed"] is True and typed[0]["transcript"] == "What is the weather in Paris?"
    # the provider was given a USER message (not a system one), then asked to answer
    users = [it for it in fake.sessions[0]["items"] if it.get("type") == "message" and it.get("role") == "user"]
    assert any(c.get("type") == "input_text" and c.get("text") == "What is the weather in Paris?" for it in users for c in it["content"])
    assert not any(it.get("role") == "system" and "weather" in json.dumps(it) for it in fake.sessions[0]["items"])
    assert p.events[-1]["ignored_device_events"] == 1


def test_words_typed_while_the_model_is_answering_are_answered_once_that_answer_ends(mcp_url):
    """Typed while a response was still being given, the words were held by Pipecat and never answered (measured on
    gpt-realtime-2.1, 2026-12-03): they are answered, once, when the answer in progress ends."""
    async def go():
        fake = FakeRealtime(["Hello there."], say_delay=0.8)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            for _ in range(200):                           # the model has begun answering the speech, and is still at it
                if fake.speaking:
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.2)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "In one word, what is two plus two?"}))
            await p.answers(2)
            await asyncio.sleep(1.5)                       # no third answer follows
            rec = await p.hang_up()
        return fake, p, rec
    fake, p, rec = asyncio.run(go())
    answered = [e for e in p.events if e["type"] == "response.completed" and e["response"]["output"][-1]["type"] == "message"]
    assert len(answered) == 2
    assert fake.sessions[0].get("creates", 0) == 1          # one create: the typed words' (the speech's came by itself)
    typed = [e for e in p.events if e["type"] == "realtime.input_transcript.done" and e.get("typed")]
    assert [e["transcript"] for e in typed] == ["In one word, what is two plus two?"]


def test_a_mute_right_after_the_last_word_still_gets_an_answer(mcp_url):
    """Hold-to-talk: the device mutes as the caller lets go and sends no audio after it. The model hears a moment of
    silence, which ends the turn; a second mute with nothing said in between sends nothing."""
    async def go():
        fake = FakeRealtime(["Hello there."])
        async with serving(mcp_url, fake) as (base, _, _):
            phone = await Phone(base).call()
            for i in range(0, len(SPEECH), 4800):
                await phone.ws.send(SPEECH[i:i + 4800])
                await asyncio.sleep(0.02)
            await phone.ws.send(json.dumps({"type": "realtime.input.mute"}))
            await phone.answers(1)
            heard = len(fake.sessions[0]["items"])
            await phone.ws.send(json.dumps({"type": "realtime.input.unmute"}))
            await phone.ws.send(json.dumps({"type": "realtime.input.mute"}))
            await asyncio.sleep(0.3)
            assert len(fake.sessions[0]["items"]) == heard
            await phone.ws.send(json.dumps({"type": "realtime.session.end"}))
            await phone.until("realtime.session.ended")
    asyncio.run(go())
