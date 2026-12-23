"""A GPT-Live call placed by the server this harness works for: the server hands the call its brain (`brain` in the
create body: an endpoint it brokers and meters, and a key good for the call alone) and its voice connection (a mint
answer with `provider: "openai-live"`). Neither key is logged, kept in the record, or kept after the call."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from fake_live import FakeBrain, FakeLive
from test_call_e2e import Phone
from test_live_call import MODEL, OPH, serving

from realtime_harness import credentials as creds_mod
from realtime_harness import live
from realtime_harness.config import HarnessConfig
from realtime_harness.credentials import Brain, Connection, CredentialError, Credentials, HandedBrain, ServerCall
from realtime_harness.uhp import Server, create_app

BRAIN = {"base_url": "https://gw.example/v1/llm/cell", "api_key": "call-brain-key", "model": "gpt-6.1-sol",
         "api": "responses", "reasoning_effort": "medium"}
UPSTREAM = {"url": "https://gw.example/v1/realtime/sessions/hrrt_1/upstream", "token": "call-token"}
OP, KEY = "operator-key", "caller-key"


class Own(Credentials):
    async def connect(self, model: str) -> Connection:
        raise AssertionError("not this call's")


def _app():
    server = Server([HarnessConfig(id="desk", name="Desk")], Own(), {KEY}, models=[MODEL],
                    operator_keys={OP})
    return server, TestClient(create_app(server))


# ── the voice: a GPT-Live mint answer ─────────────────────────────────────────────────────────────
def _upstream(monkeypatch, answer: dict):
    real = httpx.AsyncClient
    monkeypatch.setattr(creds_mod.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=answer)), **kw))


def test_a_server_hands_a_gpt_live_connection_to_its_live_endpoint(monkeypatch):
    _upstream(monkeypatch, {"provider": "openai-live", "url": "wss://res.openai.azure.com/openai/v1/live/sessions",
                            "token": "live-once", "deployment": "gpt-live-1.2-us"})
    conn = asyncio.run(ServerCall(UPSTREAM["url"], "call-token").connect(MODEL))
    assert conn.provider == "openai-live" and conn.model == "gpt-live-1.2-us"
    assert conn.url == "wss://res.openai.azure.com/openai/v1/live/sessions"
    assert conn.headers == {"Authorization": "Bearer live-once"} and "live-once" not in json.dumps(conn.ref)


@pytest.mark.parametrize("url", ["ws://127.0.0.1:8080/v1/realtime/live", "ws://localhost:8080/v1/realtime/live",
                                 "ws://[::1]:8080/v1/realtime/live"], ids=["ipv4", "localhost", "ipv6"])
def test_a_server_beside_the_harness_may_relay_gpt_live_over_plain_ws_on_a_loopback_address(monkeypatch, url):
    _upstream(monkeypatch, {"provider": "openai-live", "url": url, "token": "live-once", "deployment": "gpt-live-1.2-us"})
    conn = asyncio.run(ServerCall(UPSTREAM["url"], "call-token").connect(MODEL))
    assert conn.url == url and conn.headers == {"Authorization": "Bearer live-once"}


@pytest.mark.parametrize("answer", [
    {"provider": "openai-live", "url": "ws://res.example/live", "token": "t", "deployment": "d"},
    {"provider": "openai-live", "url": "ws://10.0.0.5:8080/live", "token": "t", "deployment": "d"},
    {"provider": "openai-live", "url": "ws://127.0.0.1.example/live", "token": "t", "deployment": "d"},
    {"provider": "openai-live", "url": "ws://localhost@other.example/live", "token": "t", "deployment": "d"},
    {"provider": "openai-live", "url": "https://res.example/live", "token": "t", "deployment": "d"},
    {"provider": "openai-live", "url": "wss://res.example/live", "deployment": "d"},
    {"provider": "openai-live", "url": "wss://res.example/live", "token": "t"},
], ids=["ws", "ws-private-address", "ws-lookalike-name", "ws-userinfo", "https", "no-token", "no-deployment"])
def test_a_gpt_live_mint_answer_that_cannot_be_used_is_refused_without_its_token(monkeypatch, answer):
    _upstream(monkeypatch, answer)
    with pytest.raises(CredentialError) as e:
        asyncio.run(ServerCall(UPSTREAM["url"], "call-token").connect(MODEL))
    assert "usable GPT-Live credential" in str(e.value) and "call-token" not in str(e.value)


# ── the brain: handed per call ───────────────────────────────────────────────────────────────────
def test_an_operators_call_takes_the_brain_it_was_handed_and_needs_no_brain_model():
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers={"Authorization": f"Bearer {OP}"},
               json={"model": MODEL, "harness": {"id": "chrn_v", "name": "V"}, "upstream": UPSTREAM, "brain": BRAIN})
    assert r.status_code == 201, r.text
    s = r.json()
    assert "metadata" not in s                                     # nothing was ignored
    call = server.calls[s["id"]]
    assert isinstance(call.credentials, HandedBrain) and isinstance(call.credentials.inner, ServerCall)
    b = call.credentials.brain("whatever the harness names")
    assert (b.base_url, b.model, b.api, b.reasoning_effort) == (BRAIN["base_url"], "gpt-6.1-sol", "responses", "medium")
    assert "call-brain-key" not in r.text and "call-token" not in r.text
    assert b.appends_tools is None                          # not said: its address says (tools.appends_tools)
    call.credentials.forget()
    assert call.credentials.brain("x").api_key == "" and call.credentials.inner._token == ""


def test_a_brain_from_anyone_but_an_operator_is_ignored():
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers={"Authorization": f"Bearer {KEY}"},
               json={"model": MODEL, "brain": BRAIN})
    assert r.status_code == 422 and r.json()["error"]["code"] == "brain_model_required"     # the harness names none


@pytest.mark.parametrize("bad, says", [
    ("a string", "brain is an object"),
    ({**BRAIN, "appends_tools": "yes"}, "appends_tools is true or false"),
    ({**BRAIN, "base_url": "ftp://x"}, "base_url"),
    ({**BRAIN, "api_key": " "}, "api_key"),
    ({**BRAIN, "model": ""}, "model"),
    ({**BRAIN, "api": "completions"}, "api is one of"),
    ({**BRAIN, "reasoning_effort": "extreme"}, "reasoning_effort"),
])
def test_a_brain_that_cannot_be_used_is_refused_naming_the_field(bad, says):
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers={"Authorization": f"Bearer {OP}"},
               json={"model": MODEL, "harness": {"id": "h"}, "upstream": UPSTREAM, "brain": bad})
    assert r.status_code == 400 and r.json()["error"]["param"] == "brain" and says in r.json()["error"]["message"]
    assert "call-brain-key" not in r.text and not server.calls


def test_the_handed_brain_says_how_it_is_asked_over_the_harness():
    h = HarnessConfig.from_dict({"id": "h", "brain_api": "chat", "brain_reasoning_effort": "high"})
    svc = live.brain_service(Brain("https://b.example/v1", "k", "m", {}, api="responses", reasoning_effort=""), h)
    assert type(svc).__name__ == "OpenAIResponsesHttpLLMService"
    assert not getattr(svc._settings.reasoning, "effort", None)              # "" handed: the model's own default
    svc = live.brain_service(Brain("https://b.example/v1", "k", "m", {}), h)          # none handed: the harness's
    assert type(svc).__name__ == "OpenAILLMService"


def test_a_gpt_live_call_runs_its_tools_on_the_brain_it_was_handed(mcp_url):
    """End to end: the operator hands the brain; the harness names none. The brain is asked with the call's key, on the
    Responses API, at the handed effort, and the call's tools run as they always do (the harness's MCP servers, with
    their per-call headers)."""
    fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain, brain_model="") as (base, server, creds):
            handed = {**BRAIN, "base_url": creds.brain_url, "model": "gpt-6.1-sol"}
            async with httpx.AsyncClient() as c:
                s = (await c.post(f"{base}/v1/realtime/sessions", headers=OPH,
                                  json={"model": MODEL, "brain": handed})).json()
            assert "call-brain-key" not in json.dumps(s)
            p = Phone(base)
            p.id, p.url = s["id"], s["connect"]["url"]
            p._follow = asyncio.create_task(_stream(p, base))
            await p.connect(s["connect"]["token"])
            await p.say()
            await p.answers(1)
            await p.ws.close(code=1000)
            await asyncio.wait_for(p._follow, 10)
            async with httpx.AsyncClient() as c:
                rec = (await c.get(f"{base}/v1/sessions/{p.id}", headers=OPH)).json()
            return rec, p
    rec, p = asyncio.run(go())
    assert set(brain.auth) == {"Bearer call-brain-key"}
    first = brain.requests[0]
    assert first["model"] == "gpt-6.1-sol" and first["reasoning"] == {"effort": "medium"} and first["store"] is False
    t = rec["responses"][0]
    assert [i["type"] for i in t["output"]] == ["message", "function_call", "function_call_output", "message"]
    assert "call-brain-key" not in json.dumps(rec) and "call-brain-key" not in json.dumps(p.events)


async def _stream(p: Phone, base: str) -> None:
    async with httpx.AsyncClient(timeout=None) as c:
        async with c.stream("GET", f"{base}/v1/sessions/{p.id}/events", headers=OPH) as r:
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    p.events.append(json.loads(line[6:]))
