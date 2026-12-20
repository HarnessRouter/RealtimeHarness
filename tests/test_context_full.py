"""What a call does when the model's context fills (the harness's `when_context_is_full`). By default (`end_call`) the
provider is asked to drop nothing: OpenAI's truncation is "disabled" and Gemini Live's context window compression is off,
and when the provider says the conversation is longer than the model reads, the call ends with `context_full`, the caller
is told, and the record keeps the provider's words. `drop_oldest` lets the provider drop the oldest to go on, and the
record says so."""
import asyncio
import json

import pytest

import fake_provider
from fake_provider import FakeRealtime
from realtime_harness.config import ConfigError, HarnessConfig, load
from test_call_e2e import H, Phone, serving

LIMITED = "This model's maximum context length is 32,000 tokens. The conversation is longer than the model can read."


def test_the_setting_is_end_call_unless_the_harness_says_drop_oldest(tmp_path):
    assert HarnessConfig(id="h", name="h").when_context_is_full == "end_call"
    assert HarnessConfig.from_dict({"id": "h"}).when_context_is_full == "end_call"
    assert HarnessConfig.from_dict({"id": "h", "when_context_is_full": ""}).when_context_is_full == "end_call"
    assert HarnessConfig.from_dict({"id": "h", "when_context_is_full": None}).when_context_is_full == "end_call"
    assert HarnessConfig.from_dict({"id": "h", "when_context_is_full": "end_call"}).when_context_is_full == "end_call"
    assert HarnessConfig.from_dict({"id": "h", "when_context_is_full": "drop_oldest"}).when_context_is_full == "drop_oldest"
    f = tmp_path / "h.yaml"
    f.write_text("id: desk\nwhen_context_is_full: drop_oldest\n")
    assert load(str(f))[0].when_context_is_full == "drop_oldest"


@pytest.mark.parametrize("bad", ["truncate", "End_call", " drop_oldest", 0, True, ["end_call"], {"x": 1}])
def test_anything_else_is_refused_naming_the_two_values(bad):
    with pytest.raises(ConfigError) as e:
        HarnessConfig.from_dict({"id": "h", "when_context_is_full": bad})
    assert "'end_call' or 'drop_oldest'" in str(e.value)


def test_an_operator_hands_it_in_the_harness_object():
    from test_operator_items import NEO, OP, UPSTREAM, _app
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers=OP, json={"harness": {**NEO, "when_context_is_full": "sometimes"},
                                                          "upstream": UPSTREAM})
    assert r.status_code == 400 and r.json()["error"]["param"] == "harness"
    assert "when_context_is_full is 'end_call' or 'drop_oldest', not 'sometimes'" in r.json()["error"]["message"]
    r = c.post("/v1/realtime/sessions", headers=OP, json={"harness": {**NEO, "when_context_is_full": "drop_oldest"},
                                                          "upstream": UPSTREAM})
    assert r.status_code == 201
    assert server.sessions[r.json()["id"]].harness.when_context_is_full == "drop_oldest"


async def _two_typed(base: str, phone: Phone, ends: bool) -> None:
    await phone.ws.send(json.dumps({"type": "realtime.input.text", "text": "a" * 60}))
    await phone.answers(1)
    await phone.ws.send(json.dumps({"type": "realtime.input.text", "text": "b" * 60}))
    if ends:
        await phone.until("realtime.session.ended")
    else:
        await phone.answers(2)


def test_by_default_the_openai_provider_drops_nothing_and_a_full_context_ends_the_call(mcp_url, monkeypatch):
    monkeypatch.setattr(fake_provider, "OVER_WINDOW", LIMITED)
    fake = FakeRealtime([], window=100)

    async def go():
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await _two_typed(base, p, ends=True)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert fake.sessions[0]["truncation"] == "disabled"
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "context_full" and err["message"].endswith(LIMITED)
    assert p.events[-1] == {**p.events[-1], "type": "realtime.session.ended", "reason": "context_full"}
    assert rec["ended_reason"] == "context_full" and rec["when_context_is_full"] == "end_call"
    assert rec["context_full"] == {"code": "context_length_exceeded", "message": LIMITED, "limit_tokens": 32_000}
    assert rec["responses"][-1]["status"] == "failed"          # the turn the provider could not answer, with its words
    assert rec["responses"][-1]["error"]["message"] == LIMITED


def test_drop_oldest_lets_the_openai_provider_drop_the_oldest_and_the_record_says_so(mcp_url):
    fake = FakeRealtime([], window=100)

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest") as (base, server, creds):
            p = await Phone(base).call()
            await _two_typed(base, p, ends=False)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert fake.sessions[0]["truncation"] == "auto"
    assert rec["ended_reason"] == "hangup" and rec["context_full"] is None
    assert rec["when_context_is_full"] == "drop_oldest"
    assert not [e for e in p.events if e["type"] == "error"]


def test_the_session_set_up_names_truncation_on_every_update(mcp_url):
    """Every session.update the harness sends carries it: a later update (typed words switch the answer's modality)
    must not put the provider back on its own default."""
    fake = FakeRealtime([])

    async def go():
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello"}))
            await p.answers(1)
            await p.hang_up()
    asyncio.run(go())
    updates = [m["session"] for m in fake.sessions[0]["sent"] if m["type"] == "session.update"]
    assert updates and all(u.get("truncation") == "disabled" for u in updates if "instructions" in u or "tools" in u)
