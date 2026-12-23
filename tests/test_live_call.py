"""GPT-Live calls (realtime_harness/live.py): the voice hands what the caller asks to the harness's brain model, the
brain runs the harness's tools, and the voice says the answer. Whole calls with no provider key: the server, a
WebSocket device, the fixture MCP server, and the scripted voice and brain of tests/fake_live.py."""
import asyncio
import contextlib
import json

import httpx
import pytest
import uvicorn

from conftest import free_port
from fake_live import PIECE_TOO_LONG, TOO_LONG, FakeBrain, FakeLive
from realtime_harness import live
from realtime_harness.config import ConfigError, HarnessConfig, McpServer
from realtime_harness.credentials import (AzureKey, Brain, ByModel, Connection, CredentialError, Credentials,
                                          GeminiKey, HarnessRouterMint, OpenAIKey, ServerCall)
from realtime_harness.uhp import Server, create_app
from test_call_e2e import H, KEY, SPEECH, Phone

MODEL = "gpt-live-1.2"
OPKEY = "live-operator"
OPH = {"Authorization": f"Bearer {OPKEY}"}


class LiveCredentials(Credentials):
    """One credential per voice connection, as a server's mint gives; each is released once. The brain is the fake's."""

    def __init__(self, url: str, brain_url: str):
        self.url, self.brain_url, self.minted, self.released = url, brain_url, 0, []

    async def connect(self, model: str) -> Connection:
        self.minted += 1
        return Connection(url=self.url, headers={"Authorization": f"Bearer secret-{self.minted}"}, model=model,
                          ref={"n": self.minted}, provider="openai-live")

    def brain(self, model: str) -> Brain:
        return Brain(base_url=self.brain_url, api_key="brain-key", model=model, headers={})

    async def release(self, conn: Connection) -> None:
        self.released.append(conn.ref["n"])


@contextlib.asynccontextmanager
async def serving(mcp_url: str, fake: FakeLive, brain: FakeBrain, **harness):
    async with brain.serving() as brain_url:
        creds = LiveCredentials(await fake.start(), brain_url)
        fields = {"brain_model": "gpt-5.5", **harness}
        server = Server([HarnessConfig(id="desk", name="Desk", instructions="Answer in English.",
                                       mcp_servers=[McpServer("fx", mcp_url)], **fields)],
                        creds, {KEY}, models=[MODEL, "gpt-realtime-2.1"], operator_keys={OPKEY})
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


def _messages(turn: dict) -> list[str]:
    return [i["content"][0]["text"].strip() for i in turn["output"] if i["type"] == "message"]


def test_the_voice_hands_the_question_to_the_brain_which_runs_the_tool_and_the_voice_says_the_answer(mcp_url):
    fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()
            await p.answers(1)
            return await p.hang_up(), creds, p.events
    rec, creds, events = asyncio.run(go())
    # the caller's words as they are said: each once, though the provider's service sends all of them again with every word
    said = [e["delta"] for e in events if e["type"] == "realtime.input_transcript.delta"]
    assert len(said) > 1 and "".join(said).strip() == "What is the weather in Paris?"
    t = rec["responses"][0]
    assert t["input"][0]["content"][0]["text"].strip() == "What is the weather in Paris?"
    # one turn: the question, the voice's own line, the brain's tool call and its result, and the answer
    assert [i["type"] for i in t["output"]] == ["message", "function_call", "function_call_output", "message"]
    assert _messages(t) == ["Let me check.", "The weather in Paris: clear, 18 degrees."]
    assert t["output"][1]["name"] == "weather" and t["output"][1]["call_id"] == t["output"][2]["call_id"]
    assert json.loads(json.loads(t["output"][2]["output"])["output"])["celsius"] == 18     # the executor's answer
    # the voice: the owner's instructions and the hand-over note, the harness's voice, client delegation, no tools
    start = fake.sessions[0]["start"]
    assert start["model"] == MODEL and start["delegation"] == {"type": "client"}
    assert start["instructions"].startswith("Answer in English.") and live.VOICE_NOTE in start["instructions"]
    assert start["audio"]["output"]["voice"] == "marin" and "tools" not in start
    assert fake.sessions[0]["auth"] == "Bearer secret-1"
    # the answer went back on the hand-over it answers, to be said
    said = [e for e in fake.sessions[0]["sent"] if e["type"] == "session.commentary.append"]
    assert said and all(e["delegation_id"] for e in said)
    # the brain: the model the harness names, its key, the owner's instructions and the harness's tools
    first = brain.requests[0]
    assert first["model"] == "gpt-5.5" and set(brain.auth) == {"Bearer brain-key"}
    # on the Responses API: the tools, the owner's instructions, the reasoning effort, and nothing stored at the provider
    assert {t["name"] for t in first["tools"]} >= {"weather", "order_status"}
    assert "Answer in English." in str(first.get("instructions") or "") + json.dumps(first["input"][:1])
    assert "What is the weather in Paris?" in json.dumps(first["input"][-1])
    assert first["reasoning"] == {"effort": "low"} and first["store"] is False
    assert rec["status"] == "completed" or rec["responses"][0]["status"] == "completed"
    assert sorted(creds.released) == list(range(1, creds.minted + 1))


def test_a_gpt_live_call_whose_set_up_the_provider_refuses_ends_with_its_reason(mcp_url):
    fake, brain = FakeLive(["What is the weather in Paris?"], refuse_setup=True), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.until("realtime.session.ended")
            await p.hang_up()
            return p, creds
    p, creds = asyncio.run(go())
    # the same on every wire: the call ends, and the record says why
    assert p.events[-1]["type"] == "realtime.session.ended" and p.events[-1]["reason"] == "session_refused"
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "session_refused" and err["param"] == "session.instructions"
    assert "Invalid 'session.instructions': string too long." in err["message"]
    assert creds.minted == 1 and not brain.requests           # not tried again, and the brain never asked
    assert sorted(creds.released) == [1]


def test_a_gpt_live_call_or_typed_turn_needs_the_harness_to_name_a_brain(mcp_url):
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain, brain_model="") as (base, server, creds):
            async with httpx.AsyncClient() as c:
                call = await c.post(f"{base}/v1/realtime/sessions", headers=H, json={"model": MODEL})
                turn = await c.post(f"{base}/v1/responses", headers=H, json={"model": MODEL, "input": "Hello"})
            return call, turn, creds
    call, turn, creds = asyncio.run(go())
    assert call.status_code == 422 and call.json()["error"]["code"] == "brain_model_required"
    assert turn.status_code == 422 and turn.json()["error"]["code"] == "brain_model_required"
    assert creds.minted == 0 and fake.sessions == []                 # refused before any connection


def test_typed_words_go_to_the_brain_and_the_voice_says_its_answer(mcp_url):
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(1)
            return await p.hang_up()
    rec = asyncio.run(go())
    t = rec["responses"][0]
    assert t["input"][0]["content"][0]["text"] == "What is the weather in Tokyo?"
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"]
    assert _messages(t) == ["The weather in Tokyo: clear, 18 degrees."]
    assert any("The caller typed: What is the weather in Tokyo?" in json.dumps(r["input"]) for r in brain.requests)
    # the answer answers no hand-over, so the voice was told to say it (live.SAY_NOW)
    said = [e for e in fake.sessions[0]["sent"] if e["type"] == "session.instructions.append"]
    assert said and said[0]["delegation_id"] is None and said[0]["content"].startswith(live.SAY_NOW)
    assert not [e for e in fake.sessions[0]["sent"] if e["type"] == "session.commentary.append"]


class OperatorPhone(Phone):
    """A device on a call the operator placed: a session answers only the key that made it."""

    async def _stream(self) -> None:
        async with httpx.AsyncClient(timeout=None) as c:
            async with c.stream("GET", f"{self.base}/v1/sessions/{self.id}/events", headers=OPH) as r:
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        self.events.append(json.loads(line[6:]))

    async def hang_up(self) -> dict:
        await self.ws.close(code=1000)
        await asyncio.wait_for(self._follow, 10)
        async with httpx.AsyncClient() as c:
            return (await c.get(f"{self.base}/v1/sessions/{self.id}", headers=OPH)).json()


def test_a_greeting_call_on_gpt_live_opens_with_the_voice_and_adds_no_caller_line(mcp_url):
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = OperatorPhone(base)
            async with httpx.AsyncClient() as c:
                s = (await c.post(f"{base}/v1/realtime/sessions", headers=OPH, json={"model": MODEL, "greet": True})).json()
            p.id, p.url = s["id"], s["connect"]["url"]
            p._follow = asyncio.create_task(p._stream())
            await p.connect(s["connect"]["token"])
            await p.until("response.completed")
            await p.ws.close(code=1000)
            await asyncio.wait_for(p._follow, 10)
            async with httpx.AsyncClient() as c:
                return (await c.get(f"{base}/v1/sessions/{p.id}", headers=OPH)).json()
    rec = asyncio.run(go())
    start = fake.sessions[0]["start"]
    assert not start.get("input")                                     # nothing added to the conversation
    opening = [e for e in fake.sessions[0]["sent"] if e["type"] == "session.commentary.append"][0]
    assert opening["delegation_id"] is None and opening["content"] == live.GREETING
    assert rec["greeted"] is True and rec["responses"][0]["input"] == []


def test_a_voice_connection_that_drops_is_replaced_and_starts_from_what_was_said(mcp_url):
    fake = FakeLive(["What is the weather in Paris?", "What is the weather in Lisbon?", "What is the weather in Tokyo?"],
                    drop_after=1)
    brain = FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()
            await p.answers(1)
            await p.say()                                             # heard, then the connection goes
            await p.until("realtime.session.provider_reconnected")
            await p.say()
            await p.answers(2)
            return await p.hang_up(), creds
    rec, creds = asyncio.run(go())
    assert len(fake.sessions) == 2 and fake.sessions[1]["auth"] == "Bearer secret-2"
    seeded = json.dumps(fake.sessions[1]["start"].get("input") or [])
    assert "What is the weather in Paris?" in seeded and "18 degrees" in seeded
    answered = [t for t in rec["responses"] if t["status"] == "completed"]
    assert _messages(answered[-1])[-1] == "The weather in Tokyo: clear, 18 degrees."
    assert sorted(creds.released) == [1, 2]


def test_where_a_gpt_live_call_connects_and_where_its_brain_runs(monkeypatch):
    monkeypatch.delenv("RTH_BRAIN_BASE_URL", raising=False)
    monkeypatch.setenv("RTH_AZURE_DEPLOYMENT", "realtime-deployment")       # the realtime model's, never GPT-Live's
    az = AzureKey("https://res.openai.azure.com", "az-key")
    c = asyncio.run(az.connect("gpt-live-1.1"))
    assert (c.url, c.provider, c.model, c.headers) == ("wss://res.openai.azure.com/openai/v1/live/sessions",
                                                       "openai-live", "gpt-live-1.1", {"api-key": "az-key"})
    assert asyncio.run(az.connect("gpt-realtime-2.1")).provider == "openai"
    b = az.brain("gpt-5.5")
    assert (b.base_url, b.model, b.headers) == ("https://res.openai.azure.com/openai/v1", "gpt-5.5", {"api-key": "az-key"})
    oa = OpenAIKey("oa-key")
    c = asyncio.run(oa.connect(MODEL))
    assert c.url == "wss://api.openai.com/v1/live/sessions" and c.provider == "openai-live"
    assert oa.brain("gpt-5.5").base_url == "https://api.openai.com/v1"
    # a brain endpoint of the process's own: any OpenAI-compatible API, over the provider's
    monkeypatch.setenv("RTH_BRAIN_BASE_URL", "https://brains.example/v1/")
    monkeypatch.setenv("RTH_BRAIN_API_KEY", "own-key")
    b = ByModel(az, None).brain("claude-sonnet-5.5")
    assert (b.base_url, b.api_key, b.headers) == ("https://brains.example/v1", "own-key", {})
    monkeypatch.delenv("RTH_BRAIN_API_KEY")
    with pytest.raises(CredentialError):
        az.brain("gpt-5.5")
    monkeypatch.delenv("RTH_BRAIN_BASE_URL")
    with pytest.raises(CredentialError):
        ByModel(None, GeminiKey("g-key")).brain("gpt-5.5")
    # a server's mint and a call's upstream do not hand GPT-Live over yet: refused before any request
    with pytest.raises(CredentialError):
        asyncio.run(HarnessRouterMint("https://server.example", "h", "tok").connect(MODEL))
    with pytest.raises(CredentialError):
        asyncio.run(ServerCall("https://server.example/up", "tok").connect(MODEL))
    with pytest.raises(CredentialError):
        ServerCall("https://server.example/up", "tok").brain("gpt-5.5")


def test_a_harness_names_its_brain_model_in_one_string():
    assert HarnessConfig.from_dict({"id": "h", "brain_model": " gpt-5.5 "}).brain_model == "gpt-5.5"
    assert HarnessConfig.from_dict({"id": "h"}).brain_model == ""
    with pytest.raises(ConfigError):
        HarnessConfig.from_dict({"id": "h", "brain_model": "m" * 201})
    assert live.is_live("gpt-live-1.2") and live.is_live("GPT-Live-1.1") and not live.is_live("gpt-realtime-2.1")


def test_what_the_voice_is_told_to_say_goes_in_pieces_under_the_wires_limit():
    from pipecat.services.openai.live.llm import _estimated_tokens
    pieces = live.chunks("word " * 700)
    assert len(pieces) == 2 and all(_estimated_tokens(live.SAY_NOW + p) <= 450 for p in pieces)
    assert " ".join(pieces).split() == ["word"] * 700
    # a language with a token for each character: 4,000 of them are ten pieces, and none is lost
    text = "订单已经发货了。" * 500
    pieces = live.chunks(text)
    assert all(_estimated_tokens(live.SAY_NOW + p) <= 450 for p in pieces) and "".join(pieces) == text
    assert live.chunks("Order 1042 has shipped.") == ["Order 1042 has shipped."] and live.chunks("  ") == []


def test_a_brain_on_chat_completions_still_runs_the_tool_with_no_reasoning_effort(mcp_url):
    """`brain_api: chat`, for an endpoint that serves only chat completions: the same hand-over, tool and answer, and no
    reasoning effort sent (chat completions refuses one beside tools on a reasoning model)."""
    async def go():
        fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()
        async with brain.serving() as brain_url:
            async with serving(mcp_url, fake, brain, brain_api="chat", brain_reasoning_effort="") as (base, server, creds):
                p = await Phone(base).call({"model": MODEL})
                await p.say()
                await p.until("realtime.output_transcript.done", n=2, timeout=20)
                return await p.hang_up(), brain
    rec, brain = asyncio.run(go())
    first = brain.requests[0]
    assert "messages" in first and "input" not in first and "reasoning_effort" not in first
    assert rec["usage"]["input_tokens"] == 80 and rec["usage"]["brain_model"] == "gpt-5.5"     # its tokens count there too
    assert {t["function"]["name"] for t in first["tools"]} >= {"weather"}


@pytest.mark.parametrize("given,effort", [({}, "low"), ({"brain_reasoning_effort": "MEDIUM"}, "medium"),
                                          ({"brain_reasoning_effort": ""}, ""), ({"brain_reasoning_effort": None}, "")])
def test_the_brain_reasons_at_low_unless_the_harness_says(given, effort):
    h = HarnessConfig.from_dict({"id": "h", "brain_model": "gpt-5.5", **given})
    assert h.brain_reasoning_effort == effort and h.brain_api == "responses"


@pytest.mark.parametrize("bad", [{"brain_reasoning_effort": "extreme"}, {"brain_api": "completions"}])
def test_a_brain_setting_the_harness_cannot_have_is_refused(bad):
    with pytest.raises(ConfigError):
        HarnessConfig.from_dict({"id": "h", "brain_model": "gpt-5.5", **bad})


def test_stop_silences_the_voice_and_what_the_caller_types_next_is_heard(mcp_url):
    """The GPT-Live wire has no cancel: the device's Stop drops the voice's words from then on, and closes its turn where
    it was stopped. The caller types at once, while the voice is still saying the stopped answer (as on Azure, where its
    last word came 4 s after Stop): none of the rest of it is heard, and the answer to the typed words is, once the brain
    has it."""
    fake, brain = FakeLive(["Tell me a story."], word_s=0.05), FakeBrain(think_s=1.2)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()

            def said() -> str:
                return "".join(e.get("delta", "") for e in p.events if e["type"] == "realtime.output_transcript.delta")

            async def until_said(word):
                while word not in said():
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(until_said("word3"), 20)
            await p.ws.send(json.dumps({"type": "realtime.response.cancel"}))
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Lisbon?"}))
            await asyncio.wait_for(until_said("Lisbon"), 20)
            return said()
    heard = asyncio.run(go())
    assert "word3" in heard and "word39" not in heard                 # the rest of the story is never heard
    assert "Lisbon" in heard


def test_an_answer_the_caller_stopped_is_not_said_when_it_comes_late(mcp_url):
    """Stop while the brain is still working on a request: its answer, when it comes, is not said. The caller's next words
    are answered aloud as usual."""
    fake, brain = FakeLive(["What is the weather in Paris?", "What is the weather in Tokyo?"]), FakeBrain(think_s=1.0)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()

            def said() -> str:
                return "".join(e.get("delta", "") for e in p.events if e["type"] == "realtime.output_transcript.delta")

            async def until(cond):
                while not cond():
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(until(lambda: "check." in said()), 20)
            await p.ws.send(json.dumps({"type": "realtime.response.cancel"}))
            await asyncio.wait_for(until(lambda: len(brain.requests) >= 2), 20)    # the brain answered Paris
            await asyncio.sleep(1.5)
            before = said()
            await p.say()
            await asyncio.wait_for(until(lambda: "Tokyo" in said()), 20)
            return before, said()
    before, after = asyncio.run(go())
    assert "Paris" not in before and "Paris" not in after
    assert "Tokyo" in after


def test_a_typed_turn_on_a_gpt_live_harness_runs_on_its_brain_with_the_tools_and_no_voice(mcp_url):
    """One harness for calls and typed messages: a typed turn on a GPT-Live harness is the brain's alone, on the Responses
    API at the harness's effort, with the harness's tools, and no voice connection is opened."""
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            async with httpx.AsyncClient(timeout=30) as c:
                r = await c.post(f"{base}/v1/responses", headers=H,
                                 json={"model": MODEL, "input": "What is the weather in Tokyo?"})
                first = r.json()
                again = await c.post(f"{base}/v1/responses", headers=H,
                                     json={"model": MODEL, "input": "Thanks.", "previous_response_id": first["id"]})
            return first, again.json(), creds
    first, again, creds = asyncio.run(go())
    assert first["status"] == "completed", first
    assert [i["type"] for i in first["output"]] == ["function_call", "function_call_output", "message"]
    assert first["output"][0]["name"] == "weather" and "Tokyo" in first["output"][2]["content"][0]["text"]
    assert first["usage"] == {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100, "cache_read_tokens": 0,
                              "brain_model": "gpt-5.5"}                                          # two brain requests
    assert creds.minted == 0 and fake.sessions == []                  # no voice
    req = brain.requests[0]
    assert req["model"] == "gpt-5.5" and req["reasoning"] == {"effort": "low"} and req["store"] is False
    assert {t["name"] for t in req["tools"]} >= {"weather"} and "Answer in English." in req["instructions"]
    # the next turn carries the conversation, the tool's call and result included
    assert again["status"] == "completed"
    carried = json.dumps(brain.requests[-1]["input"])
    assert "What is the weather in Tokyo?" in carried and '"function_call_output"' in carried


def test_data_the_call_is_only_to_know_is_not_said_and_the_brain_reads_it_with_the_next_request(mcp_url):
    """respond false on GPT-Live: the voice keeps the data to itself and says nothing; the brain reads it with the
    caller's next request."""
    fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = OperatorPhone(base)
            async with httpx.AsyncClient() as c:
                s = (await c.post(f"{base}/v1/realtime/sessions", headers=OPH, json={"model": MODEL})).json()
            p.id, p.url = s["id"], s["connect"]["url"]
            p._follow = asyncio.create_task(p._stream())
            await p.connect(s["connect"]["token"])
            await p.until("realtime.session.live")
            async with httpx.AsyncClient() as c:
                r = await c.post(f"{base}/v1/sessions/{p.id}/items", headers=OPH,
                                 json={"tool": "screen", "text": "The caller opened the forecast page.", "respond": False})
            await asyncio.sleep(1.0)
            quiet = [e for e in p.events if e["type"] == "realtime.output_transcript.delta"]
            await p.say()
            await p.answers(1)
            await p.ws.close(code=1000)
            await asyncio.wait_for(p._follow, 10)
            return r, quiet
    r, quiet = asyncio.run(go())
    assert r.status_code == 200 and r.json()["delivered"] is True
    assert quiet == []                                                 # nothing was said for it
    sent = fake.sessions[0]["sent"]
    thought = [e for e in sent if e["type"] == "session.thinking.append"]
    assert thought and "The caller opened the forecast page." in thought[0]["content"]
    assert not [e for e in sent if e["type"] in ("session.instructions.append", "session.commentary.append")
                and "forecast page" in e["content"]]
    assert "The caller opened the forecast page." in json.dumps(brain.requests[0]["input"])


def test_a_mute_right_after_the_last_word_ends_the_turn_on_gpt_live_too(mcp_url):
    """Hold-to-talk: the device mutes as the caller lets go and sends no audio after it."""
    fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            for i in range(0, len(SPEECH), 4800):
                await p.ws.send(SPEECH[i:i + 4800])
                await asyncio.sleep(0.02)
            await p.ws.send(json.dumps({"type": "realtime.input.mute"}))
            await p.answers(1)
            return await p.hang_up()
    rec = asyncio.run(go())
    assert _messages(rec["responses"][0])[-1] == "The weather in Paris: clear, 18 degrees."


@pytest.mark.parametrize("languages,line", [
    (["nl-NL"], "The caller speaks nl-NL: take what they say as that language."),
    (["nl-NL", "en-US"], "The caller speaks one of these languages, the most likely first: nl-NL, en-US. Take what they say as one of them."),
    ([], "")])
def test_the_languages_callers_speak_are_told_to_the_voice_and_the_brain(mcp_url, languages, line):
    """The GPT-Live session has no field for a language, and refuses one it does not know: it is said in words."""
    fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain, languages=languages) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()
            await p.answers(1)
    asyncio.run(go())
    start = fake.sessions[0]["start"]
    heard, thought = start["instructions"], str(brain.requests[0].get("instructions") or "")
    assert not [k for k in start if "language" in k]
    if line:
        assert heard.startswith(f"Answer in English.\n\n{line}\n\n") and f"Answer in English.\n\n{line}" in thought
    else:
        assert "The caller speaks" not in heard + thought


def test_a_calls_usage_is_the_voices_seconds_and_the_brains_tokens(mcp_url):
    """A server charges both against one limit: the seconds the voice's provider counts, up to the one it gives as the session
    closes, and every token of the brain, under the brain model's name. On the turn that took them, and on the call."""
    fake, brain = FakeLive(["What is the weather in Paris?"], seconds=[2.25]), FakeBrain()     # closes at 3 seconds
    brain.cached = 32

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()
            await p.answers(1)
            return await p.hang_up(), p.events
    rec, events = asyncio.run(go())
    tokens = {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100, "cache_read_tokens": 64, "brain_model": "gpt-5.5"}
    done = next(e for e in events if e["type"] == "response.completed")["response"]
    assert done["usage"] == {**tokens, "voice_seconds": 2.25} and done["model"] == MODEL      # as the turn ended
    assert rec["usage"] == {**tokens, "voice_seconds": 3.0}                                   # with the last count


def test_the_brains_tokens_for_typed_words_are_the_next_turns_and_a_new_connections_seconds_add_up(mcp_url):
    fake = FakeLive(["What is the weather in Paris?", "What is the weather in Lisbon?"], drop_after=1, seconds=[4.5])
    brain = FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()
            await p.answers(1)
            await p.say()                                             # heard, then the connection goes
            await p.until("realtime.session.provider_reconnected")
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(2)
            return await p.hang_up()
    rec = asyncio.run(go())
    answered = [t for t in rec["responses"] if t["status"] == "completed"]
    assert [t["usage"]["input_tokens"] for t in answered] == [80, 80]          # two requests each: none on the turn before
    assert rec["usage"]["input_tokens"] == 160 and rec["usage"]["voice_seconds"] == 7.5        # 4.5, then 3 on the new one


async def _placed(base: str) -> "OperatorPhone":
    """A call the operator placed, with its device on it: one a task's result can be put into."""
    p = OperatorPhone(base)
    async with httpx.AsyncClient() as c:
        s = (await c.post(f"{base}/v1/realtime/sessions", headers=OPH, json={"model": MODEL})).json()
    p.id, p.url = s["id"], s["connect"]["url"]
    p._follow = asyncio.create_task(p._stream())
    return await p.connect(s["connect"]["token"])


async def _put(base: str, p: Phone, **item) -> dict:
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/sessions/{p.id}/items", headers=OPH, json=item)
    assert r.status_code == 200, r.text
    return r.json()


def _sent(fake: FakeLive, kind: str) -> list[str]:
    return [e["content"] for e in fake.sessions[-1]["sent"] if e["type"] == f"session.{kind}.append"]


def test_a_long_typed_message_and_a_long_result_arrive_whole(mcp_url):
    """Neither has a length limit of the harness's: the brain has each whole, and the voice the result, in pieces."""
    fake, brain = FakeLive([]), FakeBrain()
    result = " ".join(f"line{i}" for i in range(2000)) + " lastline"
    typed = "What is the weather in Tokyo? " + " ".join(f"note{i}" for i in range(2000)) + " lastnote"
    assert len(result) > 15000 and len(typed) > 15000

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            put = await _put(base, p, tool="research", text=result)
            await p.answers(1)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": typed}))
            await p.answers(2)
            await p.hang_up()
            return put
    put = asyncio.run(go())
    told = [c[len(live.SAY_NOW):] for c in _sent(fake, "instructions") if "line" in c]
    assert put["truncated"] is False and " ".join(told) == f"A result for the caller, from research: {result}"
    items = brain.requests[0]["input"]
    assert next(i for i in items if i.get("type") == "function_call_output")["output"] == live.TOLD + result     # and not to be said again
    assert f"The caller typed: {typed}" in json.dumps(items)


def test_data_the_call_is_only_to_know_reaches_the_brain_with_a_typed_question_too(mcp_url):
    """Typed words go to the brain by themselves, with no transcript of the call: the fact is in its conversation already,
    as a tool's output and not as the caller's words."""
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            put = await _put(base, p, tool="screen", text="The caller opened the forecast page.", respond=False)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(1)
            await p.hang_up()
            return put
    put = asyncio.run(go())
    items = brain.requests[0]["input"]
    out = next(i for i in items if i.get("type") == "function_call_output")
    assert (out["call_id"], out["output"]) == (put["call_id"], live.NOT_TOLD + "The caller opened the forecast page.")
    assert "forecast page" not in json.dumps([i for i in items if i.get("role") == "user"])


@pytest.mark.parametrize("in_stream", [False, True], ids=["at-once", "in-the-answer"])
def test_a_text_the_brains_provider_will_not_take_is_told_in_its_words_and_the_brain_goes_on(mcp_url, in_stream):
    """One such text would be refused again with every question after it: it is left out of the brain's conversation, whoever
    gave it is told, and the next question is answered."""
    fake, brain = FakeLive([]), FakeBrain(refuse_over=30000, refuse_in_stream=in_stream)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            await _put(base, p, tool="screen", text="The caller opened the forecast page.", respond=False)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Paris?"}))
            await p.answers(1)
            put = await _put(base, p, tool="research", text="z" * 40000, respond=False)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "And now?"}))
            await p.until("realtime.input_text.refused")
            await p.until("realtime.tool_result.refused")
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(2)
            await p.hang_up()
            return p, put
    p, put = asyncio.run(go())
    (result,) = [e for e in p.events if e["type"] == "realtime.tool_result.refused"]
    (typed,) = [e for e in p.events if e["type"] == "realtime.input_text.refused"]
    assert (result["call_id"], result["name"], result["code"]) == (put["call_id"], "research", "provider_refused")
    assert TOO_LONG in result["message"] and TOO_LONG in typed["message"]
    assert "went wrong" not in _voiced(p)                                          # it is on the screen, in better words
    last = json.dumps(brain.requests[-1]["input"])
    assert "zzzz" not in last and "And now?" not in last and "forecast page" in last     # what it had taken stays
    answered = [e for e in p.events if e["type"] == "response.completed" and e["response"]["output"][-1]["type"] == "message"]
    assert "Tokyo" in json.dumps(answered[-1]["response"]["output"])


def test_a_request_of_the_brains_that_fails_for_another_reason_takes_nothing_out(mcp_url):
    """The provider was down: the texts stay for the next question. They are new until a request that held them is answered,
    so the next one, refused, tells of all of them."""
    fake, brain = FakeLive([]), FakeBrain(refuse_over=30000, fail=1)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            put = await _put(base, p, tool="screen", text="z" * 40000, respond=False)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello there"}))
            async with asyncio.timeout(10):
                while not brain.failed:
                    await asyncio.sleep(0.02)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "And now?"}))
            await p.until("realtime.input_text.refused", n=2)
            await p.until("realtime.tool_result.refused")
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(1)
            await p.hang_up()
            return p, put
    p, put = asyncio.run(go())
    second = json.dumps(brain.requests[1]["input"])
    assert "zzzz" in second and "Hello there" in second                              # nothing was taken out for the 503
    assert len([e for e in p.events if e["type"] == "realtime.input_text.refused"]) == 2
    assert [e["call_id"] for e in p.events if e["type"] == "realtime.tool_result.refused"] == [put["call_id"]]


@pytest.mark.parametrize("respond", [True, False])
def test_a_piece_of_a_result_the_voice_will_not_take_is_told_by_the_results_call_id(mcp_url, respond):
    fake, brain = FakeLive([], refuse="research"), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            put = await _put(base, p, tool="research", text="Lisbon: sunny.", respond=respond)
            await p.until("realtime.tool_result.refused")
            await p.hang_up()
            return p, put
    p, put = asyncio.run(go())
    (e,) = [e for e in p.events if e["type"] == "realtime.tool_result.refused"]
    assert (e["call_id"], e["name"], e["message"]) == (
        put["call_id"], "research", f"The model's provider did not take this text: {PIECE_TOO_LONG}")


def _voiced(p) -> str:
    return "".join(e.get("delta", "") for e in p.events if e["type"] == "realtime.output_transcript.delta")


@pytest.mark.parametrize("typed", [True, False])
def test_a_brain_that_cannot_be_used_is_said_and_ends_the_call(mcp_url, typed):
    """Its provider's 404 (a model that is not there): asked again it would say so again. The caller hears why, by voice, however
    they asked, and then the call ends and its record says why."""
    fake, brain = FakeLive([] if typed else ["What is the weather in Tokyo?"]), FakeBrain(fail=9, fail_status=404)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            if typed:
                await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello there"}))
            else:
                await p.say()
            await asyncio.wait_for(p.ws.wait_closed(), 20)
            await asyncio.wait_for(p._follow, 10)
            return p, await p.hang_up()
    p, s = asyncio.run(go())
    assert "This call has to end now" in _voiced(p)
    assert brain.failed == 1 and s["ended_reason"] == "brain_refused"
    (error,) = [e["error"] for e in p.events if e["type"] == "error"]
    assert (error["code"], error["message"]) == ("brain_refused", "The brain model cannot be used: its provider answered HTTP 404.")


@pytest.mark.parametrize("typed", [True, False])
def test_a_brain_that_fails_once_is_said_and_the_call_goes_on(mcp_url, typed):
    fake, brain = FakeLive([] if typed else ["What is the weather in Tokyo?"]), FakeBrain(fail=1, fail_status=503)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            if typed:
                await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello there"}))
            else:
                await p.say()
            async with asyncio.timeout(15):
                while "Something went wrong" not in _voiced(p):
                    await asyncio.sleep(0.05)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Lisbon?"}))
            async with asyncio.timeout(15):
                while "Lisbon" not in _voiced(p):
                    await asyncio.sleep(0.05)
            return p, await p.hang_up()
    p, s = asyncio.run(go())
    assert "has to end" not in _voiced(p) and s["ended_reason"] == "hangup"


@pytest.mark.parametrize("typed", [True, False])
def test_a_brain_that_never_answers_is_asked_once_more_and_then_said(mcp_url, typed, monkeypatch):
    from realtime_harness import live
    monkeypatch.setattr(live, "BRAIN_SILENT_S", 4.0)
    monkeypatch.setattr(live, "STILL_AFTER_S", 1.0)
    monkeypatch.setattr(live, "ANSWER_WAIT_S", 60)
    fake, brain = FakeLive([] if typed else ["What is the weather in Tokyo?"]), FakeBrain(think_s=30)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            if typed:
                await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello there"}))
            else:
                await p.say()
            async with asyncio.timeout(25):
                while "Something went wrong" not in _voiced(p):
                    await asyncio.sleep(0.05)
            return p, len(brain.requests), await p.hang_up()
    p, asked, s = asyncio.run(go())
    assert asked == 2 and "has to end" not in _voiced(p) and s["ended_reason"] == "hangup"
    assert _voiced(p).count("Still working on that.") == 2                 # after a while, and as it is asked again


def test_a_brain_that_answers_in_time_is_not_said_to_be_still_at_it(mcp_url, monkeypatch):
    from realtime_harness import live
    monkeypatch.setattr(live, "STILL_AFTER_S", 3.0)
    fake, brain = FakeLive([]), FakeBrain(think_s=0.5)

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(1)
            await asyncio.sleep(3.5)
            await p.hang_up()
            return p
    assert "Still working" not in _voiced(asyncio.run(go()))
