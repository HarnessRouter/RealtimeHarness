"""`greet`: the model speaks first on a call, by the operator's explicit choice. Without it the model never speaks
first (call._seeded). With it, once the provider session is configured and the earlier messages are seeded, one
response is asked for with nothing added for it to answer, before the caller has said anything; once per call, not
again on a provider connection that replaces a dropped one. Gemini Live starts a turn only from the caller's input,
so `greet` is refused there rather than made up as a caller's line."""
import asyncio
import json

import httpx
import pytest

from fake_provider import FakeRealtime
from realtime_harness.uhp import Server
from test_call_e2e import Phone
from test_operator_items import API, NEO, OP, UPSTREAM, _app, serving

HISTORY = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is the weather in Lisbon?"}]},
           {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Lisbon is clear and 24 degrees."}]}]


async def _greeting_call(base: str, server: Server, history: list[dict] | None = None, **body) -> Phone:
    """A call placed by the operator with `body`, its session holding `history`, and its device connected."""
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/realtime/sessions", headers=OP, json=body)
    assert r.status_code == 201, r.text
    s = r.json()
    server.calls[s["id"]].session.items = list(history or [])
    p = Phone(base)
    p.id, p.url = s["id"], s["connect"]["url"]
    p._follow = asyncio.create_task(p._stream())
    return await p.connect(s["connect"]["token"])


def test_a_greeting_call_asks_for_one_answer_once_set_up_and_seeded_with_nothing_added(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, _):
            p = await _greeting_call(base, server, HISTORY, greet=True)
            await p.answers(1)                                   # the caller has said nothing
            await asyncio.sleep(1.0)                             # and no second answer follows
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    sent = fake.sessions[0]["sent"]
    kinds = [m["type"] for m in sent]
    creates = [i for i, k in enumerate(kinds) if k == "response.create"]
    items = [i for i, k in enumerate(kinds) if k == "conversation.item.create"]
    assert len(creates) == 1 and fake.sessions[0]["creates"] == 1
    # the items are the seeded conversation and nothing else: no user or system item was added for the greeting
    assert [(sent[i]["item"]["role"], sent[i]["item"]["content"][0]["text"]) for i in items] == [
        ("user", "What is the weather in Lisbon?"), ("assistant", "Lisbon is clear and 24 degrees.")]
    # in order: the session configured, then seeded, then the one response create
    assert kinds.index("session.update") < items[0] and items[-1] < creates[0]
    assert fake.sessions[0]["answers"] == 1 and not fake.sessions[0]["speaking"]
    assert rec["greeted"] is True
    (answer,) = rec["responses"]
    assert answer["input"] == [] and [i["type"] for i in answer["output"]] == ["message"]


def test_without_greet_the_model_never_speaks_first(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, _):
            p = await _greeting_call(base, server, HISTORY)
            await asyncio.sleep(1.5)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert "response.create" not in [m["type"] for m in fake.sessions[0]["sent"]]
    assert fake.sessions[0]["answers"] == 0 and rec["greeted"] is False and rec["responses"] == []


def test_a_replaced_provider_connection_does_not_greet_again(mcp_url):
    async def go():
        fake = FakeRealtime([], drop_after=1)                    # the connection goes after the greeting
        async with serving(mcp_url, fake) as (base, server, _):
            p = await _greeting_call(base, server, greet=True)
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await asyncio.sleep(1.5)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert fake.connections == 2
    assert fake.sessions[0]["creates"] == 1 and fake.sessions[0]["answers"] == 1
    assert "response.create" not in [m["type"] for m in fake.sessions[1]["sent"]] and fake.sessions[1]["answers"] == 0
    assert rec["greeted"] is True


@pytest.mark.parametrize("value", ["yes", 1, 0, None, [], {}], ids=["string", "one", "zero", "null", "list", "object"])
def test_greet_is_true_or_false(value):
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers=OP, json={"harness": NEO, "upstream": UPSTREAM, "greet": value})
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "invalid_input" and r.json()["error"]["param"] == "greet"
    assert server.calls == {}


def test_greet_is_refused_on_gemini_live():
    server, c = _app()
    body = {"harness": NEO, "upstream": UPSTREAM, "model": "gemini-3.8-live"}
    r = c.post("/v1/realtime/sessions", headers=OP, json={**body, "greet": True})
    assert r.status_code == 422 and r.json()["error"] == {
        "type": "invalid_request_error", "code": "greet_unsupported",
        "message": "On Gemini Live the model speaks only after the caller; a call there cannot greet.",
        "param": "greet", "detail": None}
    assert server.calls == {}
    r = c.post("/v1/realtime/sessions", headers=OP, json={**body, "greet": False})
    assert r.status_code == 201 and server.calls[r.json()["id"]].greet is False


def test_greet_from_any_other_caller_is_ignored_and_named():
    server, c = _app()
    for value in (True, "yes"):
        r = c.post("/v1/realtime/sessions", headers=API, json={"greet": value})
        assert r.status_code == 201, r.text
        assert r.json()["metadata"]["ignored_fields"] == ["greet"]
        assert server.calls[r.json()["id"]].greet is False
    r = c.post("/v1/realtime/sessions", headers=OP, json={"harness": NEO, "upstream": UPSTREAM, "greet": True})
    assert r.status_code == 201 and "metadata" not in r.json()                  # acted on: not named
    assert server.calls[r.json()["id"]].greet is True
    assert json.loads(c.get(f"/v1/sessions/{r.json()['id']}", headers=OP).text)["greeted"] is False   # not yet run
