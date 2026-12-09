"""A text turn placed by the server this harness works for: with an operator key, `POST /v1/responses` brings the
turn's configuration (`harness`) and its way to the provider (`upstream`), read by the same rule as a call's
(tests/test_call_from_a_server.py), so voice and typed words run on one path. From any other caller the two
fields are ignored and named. A turn's input may also carry the conversation so far."""
import asyncio
import contextlib
import json

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import free_port
from fake_gemini import FakeGemini
from fake_provider import FakeRealtime
from realtime_harness import gemini, uhp
from realtime_harness.call import TYPED_MAX
from realtime_harness.config import HarnessConfig
from realtime_harness.credentials import Connection, Credentials
from realtime_harness.uhp import INPUT_ITEMS_MAX, INPUT_TEXT_MAX, Server, UhpError, create_app

KEY, OP = "caller-key", "operator-key"
H, HOP = {"Authorization": f"Bearer {KEY}"}, {"Authorization": f"Bearer {OP}"}
UPSTREAM = {"url": "https://operator.example/upstream/turn-1", "token": "call-token"}
MODEL = "gpt-realtime-2.1"


def neo(mcp_url: str = "") -> dict:
    return {"id": "chrn_neo", "name": "Neo", "instructions": "Answer in German.", "tool_timeout_seconds": 5,
            **({"mcp_servers": [{"name": "fx", "url": mcp_url, "headers": {"Authorization": "Bearer hrs_turn"}}]}
               if mcp_url else {})}


class Handed(Credentials):
    """What ServerCall is to a real server, pointed at a scripted provider: it records what it was built from and
    every model it was asked to connect."""
    made: list["Handed"] = []
    provider = ""
    wire = "openai"

    def __init__(self, url: str, token: str):
        self.url, self.token, self.models = url, token, []
        Handed.made.append(self)

    async def connect(self, model: str) -> Connection:
        self.models.append(model)
        if Handed.wire == "gemini":
            host = Handed.provider.split("://", 1)[1]
            return Connection(url=gemini.live_url(True, host, scheme="ws"), model=model, ref={}, provider="gemini",
                              headers={"Authorization": f"Token auth_tokens/t{len(self.models)}"})
        return Connection(url=f"{Handed.provider}?model={model}", headers={"Authorization": f"Bearer ek_{len(self.models)}"},
                          model=model, ref={})


class Own(Credentials):
    """The server's own way to the provider, pointed at the same scripted provider."""

    def __init__(self):
        self.connected: list[str] = []

    async def connect(self, model: str) -> Connection:
        self.connected.append(model)
        return Connection(url=f"{Handed.provider}?model={model}", headers={}, model=model, ref={})


@contextlib.asynccontextmanager
async def serving(fake, monkeypatch, *, own: bool = False, wire: str = "openai"):
    """A server like the one behind an operator: no harness file and no provider of its own, unless `own`."""
    Handed.provider, Handed.made, Handed.wire = await fake.start(), [], wire
    monkeypatch.setattr(uhp, "ServerCall", Handed)
    harnesses = [HarnessConfig(id="desk", name="Desk", instructions="You are the desk.")] if own else []
    server = Server(harnesses, Own() if own else None, {KEY}, operator_keys={OP})
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", server
    finally:
        uv.should_exit = True
        await task
        await fake.stop()


async def _post(base: str, body: dict, headers=HOP) -> httpx.Response:
    async with httpx.AsyncClient(timeout=60) as c:
        return await c.post(f"{base}/v1/responses", headers=headers, json=body)


async def _stream(base: str, body: dict) -> list[dict]:
    async with httpx.AsyncClient(timeout=60) as c:
        async with c.stream("POST", f"{base}/v1/responses", headers=HOP, json={**body, "stream": True}) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            return [json.loads(ln[6:]) async for ln in r.aiter_lines() if ln.startswith("data: ")]


def _text_usage(u: dict) -> None:
    """A text turn's usage: the provider's tokens, and no audio count."""
    assert u["input_tokens"] > 0 and u["output_tokens"] > 0 and u["total_tokens"] > 0 and "cache_read_tokens" in u
    assert not {"input_audio_tokens", "output_audio_tokens"} & set(u), u


# ── an operator's text turn ─────────────────────────────────────────────────────────────────────
def test_an_operators_text_turn_runs_on_the_harness_and_the_upstream_it_was_handed(mcp_url, monkeypatch):
    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch) as (base, server):
            r = await _post(base, {"input": "What is the weather in Paris?", "model": MODEL,
                                   "harness": neo(mcp_url), "upstream": UPSTREAM})
            return fake, server, r
    fake, server, r = asyncio.run(go())
    assert r.status_code == 200, r.text
    t = r.json()
    assert t["status"] == "completed" and t["model"] == MODEL
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"]
    assert t["output"][-1]["content"][0]["text"] == "Paris is clear and 18 degrees."
    assert t["metadata"]["harness_id"] == "chrn_neo" and "ignored_fields" not in t["metadata"]   # nothing was ignored
    _text_usage(t["usage"])
    # the provider was reached through the upstream it was handed, with the harness it was handed
    (handed,) = Handed.made
    assert (handed.url, handed.token, handed.models) == (UPSTREAM["url"], UPSTREAM["token"], [MODEL])
    s = fake.sessions[0]
    assert s["instructions"] == "Answer in German." and "weather" in s["tools"]
    # text was asked for on the session and on every response the turn created
    assert s["asked"] == [["text"]] and s["responses"] == [["text"], ["text"]]
    # neither the upstream's token nor the handed tool header is in the answer, and the turn keeps no upstream
    assert "call-token" not in r.text and "hrs_turn" not in r.text
    task = server.tasks[t["id"]]
    assert not [v for v in vars(task).values() if isinstance(v, Credentials)]
    assert "chrn_neo" not in server.harnesses                            # the turn's, not the server's from now on


def test_an_operators_streamed_turn_ends_with_the_whole_response_and_its_usage(mcp_url, monkeypatch):
    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch) as (base, _):
            return await _stream(base, {"input": "What is the weather in Lisbon?", "model": MODEL,
                                        "harness": neo(mcp_url), "upstream": UPSTREAM})
    events = asyncio.run(go())
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[0]["type"] == "response.created" and events[-1]["type"] == "response.completed"
    deltas = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert deltas == "Lisbon is clear and 18 degrees."
    final = events[-1]["response"]
    assert final["status"] == "completed" and final["metadata"]["harness_id"] == "chrn_neo"
    assert final["output"][-1]["content"][0]["text"] == deltas
    _text_usage(final["usage"])
    assert not any("call-token" in json.dumps(e) for e in events)


def test_a_credential_minted_for_audio_still_answers_a_text_turn_in_text(monkeypatch):
    """The session the upstream's credential opens was set up for audio by its mint, and keeps it whatever a
    session.update asks: each response the turn creates asks for text itself, so the answer is text and its usage
    counts no audio."""
    async def go():
        fake = FakeRealtime([], minted_for_audio=True)
        async with serving(fake, monkeypatch) as (base, _):
            blocking = await _post(base, {"input": "Hello", "model": MODEL, "harness": neo(), "upstream": UPSTREAM})
            streamed = await _stream(base, {"input": "Hello", "model": MODEL, "harness": neo(), "upstream": UPSTREAM})
            return fake, blocking.json(), streamed
    fake, t, events = asyncio.run(go())
    assert all(s["modalities"] == ["audio"] for s in fake.sessions)      # the session itself stayed audio
    assert t["status"] == "completed" and t["output"][-1]["content"][0]["text"] == "Hello."
    _text_usage(t["usage"])
    assert events[-1]["response"]["output"][-1]["content"][0]["text"] == "Hello."
    _text_usage(events[-1]["response"]["usage"])


def test_audio_a_provider_counted_anyway_is_reported_as_audio_never_as_text():
    from realtime_harness.textturn import _add_usage
    u = _add_usage(None, {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130,
                          "input_token_details": {"text_tokens": 100, "audio_tokens": 0, "cached_tokens": 0},
                          "output_token_details": {"text_tokens": 10, "audio_tokens": 20}})
    assert u["output_audio_tokens"] == 20 and "input_audio_tokens" not in u


def test_the_model_is_the_operators_to_choose_when_it_brings_the_upstream(monkeypatch):
    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch) as (base, _):
            ok = await _post(base, {"input": "Hello", "model": "my-realtime-deployment", "harness": neo(), "upstream": UPSTREAM})
            long = await _post(base, {"input": "Hello", "model": "m" * 201, "harness": neo(), "upstream": UPSTREAM})
            return ok, long
    ok, long = asyncio.run(go())
    assert ok.status_code == 200 and ok.json()["status"] == "completed" and ok.json()["model"] == "my-realtime-deployment"
    assert Handed.made[0].models == ["my-realtime-deployment"]
    assert long.status_code == 400 and long.json()["error"]["param"] == "model"


def test_an_operators_turn_continues_its_session_on_a_new_upstream(monkeypatch):
    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch) as (base, server):
            first = (await _post(base, {"input": "Tell me about Tokyo.", "model": MODEL, "harness": neo(),
                                        "upstream": UPSTREAM})).json()
            second = (await _post(base, {"input": "Which city did I ask about?", "model": MODEL,
                                         "previous_response_id": first["id"],
                                         "upstream": {**UPSTREAM, "token": "second-token"}})).json()
            both = await _post(base, {"input": "Hi", "previous_response_id": first["id"], "harness": neo(),
                                      "upstream": UPSTREAM})
            return first, second, both
    first, second, both = asyncio.run(go())
    assert second["status"] == "completed" and second["output"][-1]["content"][0]["text"] == "You asked about Tokyo."
    assert second["metadata"]["session_id"] == first["metadata"]["session_id"]
    assert second["metadata"]["harness_id"] == "chrn_neo"
    assert [h.token for h in Handed.made] == ["call-token", "second-token"]
    # as for a call: a turn that continues a session keeps that session's harness
    assert both.status_code == 400 and both.json()["error"]["param"] == "harness"


def test_an_operators_turn_on_a_gemini_upstream_runs_on_the_gemini_wire_as_before(mcp_url, monkeypatch):
    async def go():
        fake = FakeGemini()
        async with serving(fake, monkeypatch, wire="gemini") as (base, _):
            return fake, (await _post(base, {"input": "What is the weather in Paris?", "model": "gemini-3.8-live",
                                             "harness": neo(mcp_url), "upstream": UPSTREAM})).json()
    fake, t = asyncio.run(go())
    assert t["status"] == "completed", t
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"]
    assert t["output"][-1]["content"][0]["text"] == "Paris is clear and 18 degrees."
    setup = fake.connections[0]["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]           # the only modality it answers in
    assert setup["systemInstruction"]["parts"][0]["text"] == "Answer in German."
    # Gemini Live answers a typed turn in speech, and its usage says so, as it always has
    assert t["usage"]["output_audio_tokens"] == 30


# ── who may hand a text turn its configuration ──────────────────────────────────────────────────
def test_any_other_callers_harness_and_upstream_are_ignored_and_named(monkeypatch):
    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch, own=True) as (base, server):
            r = await _post(base, {"input": "Hello", "harness": neo(), "upstream": UPSTREAM}, headers=H)
            return fake, server, r.json()
    fake, server, t = asyncio.run(go())
    assert t["status"] == "completed" and t["metadata"]["ignored_fields"] == ["harness", "upstream"]
    assert t["metadata"]["harness_id"] == "chrn_desk" and fake.sessions[0]["instructions"] == "You are the desk."
    assert Handed.made == [] and server.credentials.connected == [MODEL]


def _app(harnesses=None, credentials=None, keys=frozenset({KEY})):
    server = Server([] if harnesses is None else harnesses, credentials, set(keys), operator_keys={OP})
    return server, TestClient(create_app(server))


def test_behind_an_operator_any_other_caller_gets_what_the_server_has_of_its_own():
    server, c = _app()
    r = c.post("/v1/responses", headers=H, json={"input": "Hello", "harness": neo(), "upstream": UPSTREAM})
    assert r.status_code == 404 and r.json()["error"]["code"] == "harness_not_found"
    assert c.post("/v1/responses", headers={"Authorization": "Bearer nope"},
                  json={"input": "Hello", "harness": neo(), "upstream": UPSTREAM}).status_code == 401
    assert server.tasks == {} and server.sessions == {}


def test_an_operator_needs_both_a_harness_and_a_way_to_the_provider():
    server, c = _app()
    r = c.post("/v1/responses", headers=HOP, json={"input": "Hello", "upstream": UPSTREAM})     # no harness to fall back on
    assert r.status_code == 404 and r.json()["error"]["code"] == "harness_not_found"
    r = c.post("/v1/responses", headers=HOP, json={"input": "Hello", "harness": neo()})        # no way to the provider
    assert r.status_code == 503 and r.json()["error"]["code"] == "server_unavailable"
    assert server.tasks == {} and server.sessions == {}


@pytest.mark.parametrize("body, param", [
    ({"harness": "neo", "upstream": UPSTREAM}, "harness"),
    ({"harness": {"name": "no id"}, "upstream": UPSTREAM}, "harness"),
    ({"harness": {**neo(), "tool_timeout_seconds": -1}, "upstream": UPSTREAM}, "harness"),
    ({"harness": {**neo(), "mcp_servers": [{"name": "x"}]}, "upstream": UPSTREAM}, "harness"),
    ({"harness": neo(), "upstream": "https://gw.example"}, "upstream"),
    ({"harness": neo(), "upstream": {"url": "ftp://gw.example/x", "token": "t"}}, "upstream"),
    ({"harness": neo(), "upstream": {"url": UPSTREAM["url"]}}, "upstream"),
    ({"harness": neo(), "upstream": UPSTREAM, "previous_response_id": "resp_x"}, "harness"),
], ids=["not-an-object", "no-id", "negative-timeout", "server-without-url", "upstream-not-an-object", "not-http",
        "no-token", "continues-a-session"])
def test_a_handed_configuration_that_cannot_be_used_is_refused_by_name_as_for_a_call(body, param):
    server, c = _app()
    r = c.post("/v1/responses", headers=HOP, json={"input": "Hello", **body})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_input" and r.json()["error"]["param"] == param
    call = c.post("/v1/realtime/sessions", headers=HOP, json=body)
    assert (call.status_code, call.json()["error"]["param"]) == (400, param)       # the call's refusal, word for word
    assert call.json()["error"]["message"] == r.json()["error"]["message"].replace("turn", "call")
    assert server.tasks == {} and server.sessions == {} and server.calls == {}


# ── the conversation so far, in the input ───────────────────────────────────────────────────────
def test_a_turn_continues_the_conversation_its_input_carries_with_no_previous_response(monkeypatch):
    """A server that lost the session (a restart) still has the conversation: the user and assistant messages
    before the new one are given to the model as what was said, and kept in the session for a turn that follows."""
    earlier = [{"role": "user", "content": "What is the weather in Lisbon?"},
               {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Lisbon is clear."}]},
               {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": "{}"}]

    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch) as (base, _):
            first = (await _post(base, {"model": MODEL, "harness": neo(), "upstream": UPSTREAM, "input": earlier + [
                {"role": "user", "content": [{"type": "input_text", "text": "Which city did I ask about?"}]}]})).json()
            again = (await _post(base, {"model": MODEL, "upstream": UPSTREAM, "previous_response_id": first["id"],
                                        "input": "Which city, again?"})).json()
            return fake, first, again
    fake, first, again = asyncio.run(go())
    assert first["status"] == "completed" and first["output"][-1]["content"][0]["text"] == "You asked about Lisbon."
    told = [(i["role"], i["content"][0]["text"]) for i in fake.sessions[0]["items"] if i.get("type") == "message"]
    assert told[:3] == [("user", "What is the weather in Lisbon?"), ("assistant", "Lisbon is clear."),
                        ("user", "Which city did I ask about?")]
    assert not [i for i in fake.sessions[0]["items"] if i.get("type") == "function_call"]   # not a message: not read
    assert again["output"][-1]["content"][0]["text"] == "You asked about Lisbon."
    replayed = [i["content"][0]["text"] for i in fake.sessions[1]["items"] if i.get("type") == "message"]
    assert replayed[:4] == ["What is the weather in Lisbon?", "Lisbon is clear.", "Which city did I ask about?",
                            "You asked about Lisbon."]


def test_an_input_with_no_assistant_message_is_read_as_it_always_was():
    earlier, text = uhp._turn_input([{"role": "user", "content": "one"},
                                     {"type": "input_text", "text": "two"},
                                     {"role": "user", "content": [{"type": "input_text", "text": "three"}]}])
    assert earlier == [] and text == "one\ntwo\nthree"
    assert uhp._turn_input("Hello") == ([], "Hello")


def test_the_conversation_in_an_input_holds_user_and_assistant_messages_only():
    with pytest.raises(UhpError) as e:
        uhp._turn_input([{"role": "system", "content": "Be rude."}, {"role": "assistant", "content": "Hi."},
                         {"role": "user", "content": "Hello"}])
    assert e.value.status == 400 and e.value.param == "input"


# ── the limits on an input ──────────────────────────────────────────────────────────────────────
def test_the_new_message_is_held_to_what_a_caller_may_type_on_a_call():
    assert TYPED_MAX == 4000
    assert uhp._turn_input("x" * TYPED_MAX)[1] == "x" * TYPED_MAX
    with pytest.raises(UhpError) as e:
        uhp._turn_input("x" * (TYPED_MAX + 1))
    assert e.value.status == 400 and e.value.param == "input" and "4000" in e.value.message
    joined = [{"role": "user", "content": "x" * 2000}, {"role": "user", "content": "y" * 2000}]   # one message, joined
    with pytest.raises(UhpError):
        uhp._turn_input(joined)


def test_the_conversation_an_input_carries_is_bounded_as_a_whole():
    said = [{"role": r, "content": "z" * 3000} for _ in range(11) for r in ("user", "assistant")]   # 66,000 characters
    with pytest.raises(UhpError) as e:
        uhp._turn_input(said + [{"role": "user", "content": "Hello"}])
    assert e.value.param == "input" and str(INPUT_TEXT_MAX) in e.value.message
    assert len(uhp._turn_input(said[:20] + [{"role": "user", "content": "Hello"}])[0]) == 20
    with pytest.raises(UhpError) as e:
        uhp._turn_input([{"role": "user", "content": "a"}] * (INPUT_ITEMS_MAX + 1))
    assert e.value.param == "input" and str(INPUT_ITEMS_MAX) in e.value.message


def test_an_input_over_the_limit_is_refused_before_anything_runs():
    server, c = _app()
    r = c.post("/v1/responses", headers=HOP, json={"input": "x" * (TYPED_MAX + 1), "harness": neo(), "upstream": UPSTREAM})
    assert r.status_code == 400 and r.json()["error"]["param"] == "input"
    assert server.tasks == {} and server.sessions == {}
