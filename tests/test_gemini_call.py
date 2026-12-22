"""Whole calls on Gemini Live with no provider key: the server, a WebSocket device, the fixture MCP server, and the
scripted Gemini Live provider (tests/fake_gemini.py), through Pipecat's Gemini Live service as the harness runs it
(realtime_harness/gemini_call.py). The same record and events as a call on the OpenAI wire (tests/test_call_e2e.py):
R-04, R-05, R-07, R-09, R-10, R-11, and a provider connection that ends: resumed on the same credential when the
session can be, replaced from what was said when it cannot."""
import asyncio
import contextlib
import json

import pytest
import uvicorn
import websockets

from conftest import free_port
from fake_gemini import TOO_LONG, FakeGemini
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.credentials import Connection, Credentials
from realtime_harness import gemini
from realtime_harness.uhp import Server, create_app
from test_call_e2e import KEY, SPEECH, Phone

pytest.importorskip("google.genai")
MODEL = "gemini-3.8-live"


@pytest.fixture(autouse=True)
def loopback(monkeypatch):
    """Google's client library dials wss:// whatever its base URL says; the scripted provider is plain ws:// on
    loopback. Only a loopback address is rewritten."""
    from google.genai import live
    real = live.ws_connect

    def plain(uri, *a, **kw):
        if uri.startswith("wss://127.0.0.1:"):
            uri = "ws://" + uri[len("wss://"):]
            kw.pop("ssl", None)
        return real(uri, *a, **kw)
    monkeypatch.setattr(live, "ws_connect", plain)


class MintedGemini(Credentials):
    """A server's mint for Gemini, pointed at the scripted provider: one ephemeral token per connection."""

    def __init__(self, base: str):
        self.host, self.minted, self.released = base.split("://", 1)[1], 0, []

    async def connect(self, model: str) -> Connection:
        self.minted += 1
        return Connection(url=gemini.live_url(True, self.host), headers={"Authorization": f"Token auth_tokens/t{self.minted}"},
                          model=model, ref={"n": self.minted}, provider="gemini")

    async def release(self, conn: Connection) -> None:
        self.released.append(conn.ref["n"])


@contextlib.asynccontextmanager
async def serving(mcp_url: str, fake: FakeGemini, voice: str = "marin", languages: list[str] | None = None, **harness):
    async with _served(mcp_url, fake, MintedGemini(await fake.start()), voice, languages, **harness) as up:
        yield up


@contextlib.asynccontextmanager
async def serving_with(mcp_url: str, fake: FakeGemini, creds: Credentials):
    """The server on credentials of the test's own; its address."""
    async with _served(mcp_url, fake, creds, "marin", None) as (base, _server, _creds):
        yield base


@contextlib.asynccontextmanager
async def _served(mcp_url: str, fake: FakeGemini, creds: Credentials, voice: str, languages: list[str] | None, **harness):
    server = Server([HarnessConfig(id="desk", name="Desk", instructions="Answer in English.", voice=voice,
                                   default_model=MODEL, mcp_servers=[McpServer("fx", mcp_url)],
                                   languages=list(languages or []), **harness)], creds, {KEY},
                    models=[MODEL])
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


def test_a_gemini_call_records_the_question_the_tool_and_the_answer_and_the_device_cannot_widen_it(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Paris?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "session.update", "session": {"instructions": "Answer in French.", "tools": []}}))
            await p.say()
            await p.answers(1)
            rec = await p.hang_up()
        return fake, p, rec, creds
    fake, p, rec, creds = asyncio.run(go())
    t = rec["responses"][0]
    # R-04: what the caller said is one input, however many pieces the provider transcribed it in
    assert [i["content"][0]["text"] for i in t["input"]] == ["Hello there. What is the weather in Paris?"]
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"]      # R-05
    assert t["output"][0]["call_id"] == t["output"][1]["call_id"] and "18" in p.said(t)
    assert t["usage"]["output_tokens"] > 0 and t["usage"]["output_audio_tokens"] == 30                  # R-10
    assert t["usage"]["input_tokens"] == 546 and t["usage"]["input_audio_tokens"] == 222
    s = fake.connections[0]["setup"]                                                                     # R-07
    assert s["systemInstruction"]["parts"][0]["text"].startswith("Answer in English.") and "French" not in json.dumps(s)
    assert [d["name"] for tl in s["tools"] for d in tl["functionDeclarations"]] == ["weather", "order_status"] or \
        "weather" in [d["name"] for tl in s["tools"] for d in tl["functionDeclarations"]]
    assert all(d.get("behavior") == "BLOCKING" for tl in s["tools"] for d in tl["functionDeclarations"])
    assert s["model"] == "models/gemini-3.8-live" and s["inputAudioTranscription"] == {} and s["outputAudioTranscription"] == {}
    # when_context_is_full is end_call by default: no compression, so the provider drops nothing of the conversation
    assert "contextWindowCompression" not in s and "sessionResumption" in s
    assert "voiceName" not in json.dumps(s)                    # an OpenAI voice is not sent: the model's own is used
    assert fake.connections[0]["headers"]["authorization"] == "Token auth_tokens/t1"
    assert fake.connections[0]["path"].endswith("BidiGenerateContentConstrained")
    seqs = [e["sequence_number"] for e in p.events]
    assert seqs == list(range(len(seqs))) and p.events[-1]["type"] == "realtime.session.ended"          # R-09
    assert p.events[-1]["reason"] == "hangup" and p.events[-1]["ignored_device_events"] == 1
    assert creds.minted == 1 and creds.released == [1]
    added = [e["item"]["type"] for e in p.events if e["type"] == "response.output_item.added"]
    assert added == ["function_call", "function_call_output", "message"]


def test_a_gemini_calls_usage_carries_its_image_and_video_tokens(mcp_url):
    # Pipecat's Gemini usage keeps only the AUDIO entries of the modality lists; the harness reads IMAGE and VIDEO
    # (one rate at Google) from the same usageMetadata. The prompt's 546 tokens: text, audio, an image, frames.
    extra = {"promptTokensDetails": [{"modality": "TEXT", "tokenCount": 200}, {"modality": "AUDIO", "tokenCount": 222},
                                     {"modality": "IMAGE", "tokenCount": 66}, {"modality": "VIDEO", "tokenCount": 58}],
             "cachedContentTokenCount": 100,
             "cacheTokensDetails": [{"modality": "TEXT", "tokenCount": 40}, {"modality": "IMAGE", "tokenCount": 40},
                                    {"modality": "VIDEO", "tokenCount": 20}]}

    async def go():
        fake = FakeGemini(["What is the weather in Paris?"], usage_extra=extra)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            return await p.hang_up()
    rec = asyncio.run(go())
    u = rec["responses"][0]["usage"]
    assert u["input_tokens"] == 546 and u["input_audio_tokens"] == 222 and u["cache_read_tokens"] == 100
    assert u["input_image_tokens"] == 66 + 58 and u["cache_read_image_tokens"] == 40 + 20
    assert rec["usage"]["input_image_tokens"] == 124 and rec["usage"]["cache_read_image_tokens"] == 60


def test_a_gemini_call_with_no_image_reports_no_image_tokens(mcp_url):
    async def go():
        async with serving(mcp_url, FakeGemini(["Hi there."])) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            return await p.hang_up()
    rec = asyncio.run(go())
    for u in (rec["responses"][0]["usage"], rec["usage"]):
        assert u["input_tokens"] == 546 and not set(u) & {"input_image_tokens", "cache_read_image_tokens"}


def test_a_gemini_voice_named_by_the_harness_is_the_calls_voice(mcp_url):
    async def go():
        fake = FakeGemini(["Hello?"])
        async with serving(mcp_url, fake, voice="Kore") as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return fake
    fake = asyncio.run(go())
    vc = fake.connections[0]["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]
    assert vc == {"prebuiltVoiceConfig": {"voiceName": "Kore"}}


def test_the_callers_words_are_transcribed_in_the_harness_languages_on_every_connection(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Tokyo?", "Which city did I just ask about?"], drop_after=1)
        async with serving(mcp_url, fake, languages=["en-US", "es-US"]) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await p.say()
            await p.answers(2)
            await p.hang_up()
        return fake
    fake = asyncio.run(go())
    # the first connection and the one that resumed it: the Live API is told the languages, not left to detect them
    assert len(fake.connections) == 2
    for c in fake.connections:
        assert c["setup"]["inputAudioTranscription"] == {"languageCodes": ["en-US", "es-US"]}
        assert c["setup"]["outputAudioTranscription"] == {}


def test_a_device_that_drops_comes_back_to_the_same_gemini_session(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Lisbon?", "Which city did I just ask about?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            p.ws.transport.abort()
            await p.until("realtime.session.paused")
            await p.connect(p.token)
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        return fake, p, rec, creds
    fake, p, rec, creds = asyncio.run(go())
    assert len(fake.connections) == 1 and creds.minted == 1                            # R-11: one provider session
    assert p.said(rec["responses"][-1]) == "You asked about Lisbon."


def test_a_reconnection_lost_before_the_device_has_its_new_token_does_not_cost_a_gemini_call(mcp_url):
    """The device's way back is the harness's, whichever provider: while the device is away and one of its
    reconnections is lost before its new token arrives, Gemini ends its connection (goAway) and the session is
    resumed upstream. The token the device holds gets it back to the same call and the same Gemini session."""
    async def go():
        fake = FakeGemini(["What is the weather in Lisbon?", "Which city did I just ask about?"], go_away_after=1)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            held = p.token
            p.ws.transport.abort()                                        # the network goes
            await p.until("realtime.session.paused")
            ws = await websockets.connect(f"{p.url}?token={held}")        # back, and gone before it read anything
            ws.transport.abort()
            await p.until("realtime.session.paused", n=2)
            await p.until("realtime.session.provider_reconnected")        # Gemini's connection ended meanwhile
            await p.connect(held)                                         # the token it holds still gets it back
            await p.say()                                                 # heard from: the old token is spent
            await p.answers(2)
            try:
                await websockets.connect(f"{p.url}?token={held}")
                raise AssertionError("a spent resume token connected")
            except websockets.InvalidStatus:
                pass
            rec = await p.hang_up()
        return fake, p, rec, creds
    fake, p, rec, creds = asyncio.run(go())
    assert fake.went_away == 1 and creds.minted == 1 and len(fake.connections) == 2     # resumed, not replaced
    assert [e.get("resumed") for e in p.events if e["type"] == "realtime.session.provider_reconnected"] == [True]
    assert p.said(rec["responses"][-1]) == "You asked about Lisbon."
    kinds = [e["type"] for e in p.events if e["type"] in ("realtime.session.paused", "realtime.session.resumed")]
    assert kinds == ["realtime.session.paused", "realtime.session.resumed"] * 2
    assert p.events[-1]["reason"] == "hangup"


def test_a_gemini_connection_that_drops_is_resumed_on_the_same_credential(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Tokyo?", "Which city did I just ask about?"], drop_after=1)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        return fake, p, rec, creds
    fake, p, rec, creds = asyncio.run(go())
    assert len(fake.connections) == 2 and creds.minted == 1                            # the same token, resumed
    assert fake.connections[1].get("resumed") and fake.connections[1]["headers"]["authorization"] == "Token auth_tokens/t1"
    seam = next(e for e in p.events if e["type"] == "realtime.session.provider_reconnected")
    assert seam["resumed"] is True and seam["seeded_messages"] == 0
    assert p.said(rec["responses"][-1]) == "You asked about Tokyo."                    # the provider kept the session
    assert creds.released == [1] and p.events[-1]["reason"] == "hangup"


def test_a_gemini_connection_that_cannot_be_resumed_is_replaced_from_what_was_said(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Tokyo?", "Which city did I just ask about?"], drop_after=1, resumable=False)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        return fake, p, rec, creds
    fake, p, rec, creds = asyncio.run(go())
    assert len(fake.connections) == 2 and creds.minted == 2 and creds.released == [1, 2]
    assert not fake.connections[1].get("resumed")
    seam = next(e for e in p.events if e["type"] == "realtime.session.provider_reconnected")
    assert seam.get("resumed") is not True and seam["seeded_messages"] >= 2
    seeded = " ".join(pt.get("text", "") for t in fake.connections[1]["turns"][:-2] for pt in t["parts"])
    assert "Tokyo" in seeded                                                           # what was said, handed over
    assert p.said(rec["responses"][-1]) == "You asked about Tokyo."


def test_a_planned_end_of_a_gemini_connection_resumes_the_session_before_it_closes(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Paris?", "Which city did I just ask about?"], go_away_after=1)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await asyncio.sleep(1.3)                                  # past the old connection's close
            await p.say()
            await p.answers(2)
            rec = await p.hang_up()
        return fake, p, rec, creds
    fake, p, rec, creds = asyncio.run(go())
    assert fake.went_away == 1 and creds.minted == 1 and len(fake.connections) == 2
    assert [e.get("resumed") for e in p.events if e["type"] == "realtime.session.provider_reconnected"] == [True]
    assert [t["status"] for t in rec["responses"]] == ["completed", "completed"], [(t["status"], t["output"]) for t in rec["responses"]]
    assert p.said(rec["responses"][-1]) == "You asked about Paris."


def test_the_devices_cancel_interrupts_the_gemini_generation(mcp_url):
    async def go():
        fake = FakeGemini(["Hello?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            for _ in range(500):
                if fake.connections[0].get("generating"):
                    break
                await asyncio.sleep(0.005)
            await p.ws.send(json.dumps({"type": "realtime.response.cancel"}))
            await asyncio.sleep(0.5)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert fake.cancels == 1
    assert rec["responses"][0]["status"] == "cancelled"


def test_a_caller_who_speaks_before_the_session_is_ready_is_heard(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Lisbon?"], setup_delay=1.5)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()                                   # all of it before the provider's session is ready
            await p.answers(1)
            rec = await p.hang_up()
        return p, rec
    p, rec = asyncio.run(go())
    t = rec["responses"][0]
    assert [i["content"][0]["text"] for i in t["input"]] == ["Hello there. What is the weather in Lisbon?"]
    assert "Lisbon" in p.said(t)


def test_a_late_transcript_is_the_input_of_the_turn_a_barge_in_cut_off(mcp_url):
    async def go():
        fake = FakeGemini(["Where is order 4417?", "Hello?"], late_transcript=True, barge_in=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.until("response.output_item.added")             # the order lookup has started
            await asyncio.sleep(0.4)                                 # its transcript has come, late
            await p.say()                                            # spoken over the pending lookup
            await p.until("response.completed", n=1, timeout=15)
            await asyncio.sleep(1.5)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert fake.interruptions == 1
    first = rec["responses"][0]
    assert first["status"] == "cancelled"
    assert [i["content"][0]["text"] for i in first["input"]] == ["Hello there. Where is order 4417?"]
    assert first["output"][0]["type"] == "function_call" and first["output"][0]["name"] == "order_status"


def test_the_callers_words_reach_the_device_as_they_are_transcribed_then_whole(mcp_url):
    async def go():
        fake = FakeGemini(["What is the weather in Paris?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return p
    p = asyncio.run(go())
    deltas = [e for e in p.events if e["type"] == "realtime.input_transcript.delta"]
    done = [e for e in p.events if e["type"] == "realtime.input_transcript.done"]
    # Gemini Live transcribes the caller in pieces: each piece is on the device as it comes, and the whole once quiet,
    # on the same message, so the device can show the caller's words while they speak
    assert len(deltas) >= 2 and len(done) == 1
    assert {d["item_id"] for d in deltas} == {done[0]["item_id"]}
    assert "".join(d["delta"] for d in deltas).strip() == done[0]["transcript"] == "Hello there. What is the weather in Paris?"
    assert p.events.index(deltas[0]) < p.events.index(done[0])


def test_words_the_caller_types_on_a_gemini_call_are_answered_and_kept_as_theirs(mcp_url):
    async def go():
        fake = FakeGemini([])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Paris?"}))
            await p.answers(1)
            rec = await p.hang_up()
        return fake, p, rec
    fake, p, rec = asyncio.run(go())
    t = rec["responses"][0]
    assert [i["content"][0]["text"] for i in t["input"]] == ["What is the weather in Paris?"]
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"] and "18" in p.said(t)
    assert fake.connections[0].get("typed") == ["What is the weather in Paris?"]          # as realtime text input
    done = [e for e in p.events if e["type"] == "realtime.input_transcript.done"]
    assert len(done) == 1 and done[0]["typed"] is True


THREE = ["First question here, please.", "Second question here, please.", "Third question here, please."]


def test_by_default_a_gemini_call_asks_for_no_compression_and_ends_when_the_context_is_full(mcp_url):
    """Without context window compression the provider drops nothing: once the session holds more than the model reads,
    it closes the connection and says why, and the call ends with that reason rather than resuming into the same wall."""
    async def go():
        fake = FakeGemini(THREE, window=60)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            try:
                await p.say()
            except websockets.ConnectionClosed:              # the call may end before the pause after the words is sent
                pass
            await p.until("realtime.session.ended", timeout=15)
            rec = await p.hang_up()
        return fake, p, rec
    fake, p, rec = asyncio.run(go())
    assert fake.connections[0]["setup"].get("contextWindowCompression") is None and fake.compressed == 0
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "context_full" and err["message"].endswith(TOO_LONG)
    assert rec["ended_reason"] == "context_full" and rec["when_context_is_full"] == "end_call"
    assert rec["context_full"] == {"code": "1007", "message": TOO_LONG}
    assert len(fake.connections) == 1                         # not resumed, not replaced


def test_drop_oldest_asks_gemini_for_a_sliding_window_and_the_call_goes_on(mcp_url):
    async def go():
        fake = FakeGemini(THREE, window=60)
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest") as (base, server, creds):
            p = await Phone(base).call()
            for n in (1, 2, 3):
                await p.say()
                await p.answers(n)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert "slidingWindow" in fake.connections[0]["setup"]["contextWindowCompression"] and fake.compressed >= 1
    assert rec["when_context_is_full"] == "drop_oldest" and rec["context_full"] is None and rec["ended_reason"] == "hangup"


def test_typed_words_wait_for_a_gemini_session_slow_to_be_ready(mcp_url):
    """They waited 10 s for the session, then were dropped without a word."""
    async def go():
        fake = FakeGemini([], setup_delay=11.0)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Paris?"}))
            async with asyncio.timeout(30):
                while not [e for e in p.events if e["type"] == "response.completed"]:
                    await asyncio.sleep(0.05)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert fake.connections[0].get("typed") == ["What is the weather in Paris?"]
    assert rec["undelivered"] == {"typed": 0, "results": 0, "audio_ms": 0}


def test_all_the_audio_said_before_a_gemini_session_is_ready_reaches_it(mcp_url):
    """Seven seconds of it, said before the session is ready: all of it is sent once it is (only the last 5 s were)."""
    seven = SPEECH * 6 + b"\x00" * 48000

    async def go():
        fake = FakeGemini(["What is the weather in Lisbon?"], setup_delay=3.0)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            for i in range(0, len(seven), 4800):
                await p.ws.send(seven[i:i + 4800])
                await asyncio.sleep(0.005)
            await p.answers(1)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    # the six seconds of speech and the pause that ends it (the rest of the pause comes as it answers): the 5 s kept before
    # could not hold the speech alone
    assert fake.connections[0]["heard_ms"] >= 6500
    assert rec["undelivered"]["audio_ms"] == 0


def test_what_a_gemini_call_ends_on_before_its_session_is_ready_is_counted(mcp_url):
    async def go():
        fake = FakeGemini([], setup_delay=5.0)    # far past the hang-up; the stand-in's own close waits it out
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello?"}))
            await p.say()
            await asyncio.sleep(0.5)
            rec = await p.hang_up()
        return p, rec
    p, rec = asyncio.run(go())
    u = rec["undelivered"]
    assert u["typed"] == 1 and u["results"] == 0 and u["audio_ms"] >= 1000
    assert p.events[-1]["undelivered"] == u
