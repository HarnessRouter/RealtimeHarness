"""`input` on a call: the conversation it starts with. Its messages are the session's earlier ones, sent as conversation
items once the provider's session is configured and before anything is said (call._seeded), never in the instructions: a
provider takes only so much of those, and a session whose instructions are longer is refused whole, tools and all."""
import asyncio
import json

import pytest

from fake_provider import FakeRealtime
from realtime_harness.call import SEED_PART
from test_call_from_a_server import GIVEN, HOP, UPSTREAM, H, _app
from test_greet import HISTORY
from test_operator_items import OP, serving

LONG = "What the caller's account says: " + "word " * 20_000
TALK = [{"role": "user", "content": LONG},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I have read it."}]}]


def _items(session: dict) -> list[tuple[str, str]]:
    return [(m["item"]["role"], m["item"]["content"][0]["text"]) for m in session["sent"]
            if m["type"] == "conversation.item.create"]


def _messages(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Consecutive items of one role, joined: a long message goes in parts of at most SEED_PART characters."""
    out: list[tuple[str, str]] = []
    for role, text in items:
        assert len(text) <= SEED_PART
        if out and out[-1][0] == role:
            out[-1] = (role, out[-1][1] + text)
        else:
            out.append((role, text))
    return out


def test_a_call_starts_with_its_input_as_messages_and_not_as_instructions(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, _server, _):
            p = await _greeting_call_with_input(base, TALK)
            await p.answers(1)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    sent = fake.sessions[0]["sent"]
    kinds = [m["type"] for m in sent]
    assert len(_items(fake.sessions[0])) == 7                                     # the long message in six parts
    assert _messages(_items(fake.sessions[0])) == [("user", LONG.strip()), ("assistant", "I have read it.")]    # whole, in order
    assert kinds.index("session.update") < kinds.index("conversation.item.create") < kinds.index("response.create")
    assert "account says" not in json.dumps([m for m in sent if m["type"] == "session.update"])
    # nobody said it in the call: it is in no turn of the record
    assert "account says" not in json.dumps(rec)


def test_a_replaced_provider_connection_starts_with_it_again(mcp_url):
    async def go():
        fake = FakeRealtime([], drop_after=1)
        async with serving(mcp_url, fake) as (base, _server, _):
            p = await _greeting_call_with_input(base, TALK)
            await p.answers(1)
            await p.until("realtime.session.provider_reconnected")
            await asyncio.sleep(1.0)
            await p.hang_up()
        return fake
    fake = asyncio.run(go())
    assert fake.connections == 2
    assert _messages(_items(fake.sessions[1])[:7])[:2] == [("user", LONG.strip()), ("assistant", "I have read it.")]


def test_a_message_the_provider_refuses_ends_the_call_with_its_reason(mcp_url):
    """The model would go on without what the call was started with, and nobody would hear so."""
    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"], refuse_over=10_000)       # one part is refused
        async with serving(mcp_url, fake) as (base, _server, _):
            p = await _greeting_call_with_input(base, TALK)
            await p.until("realtime.session.ended")
            await p.hang_up()
        return p
    p = asyncio.run(go())
    assert p.events[-1]["reason"] == "session_refused"
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "session_refused" and "account says" not in json.dumps(err)


async def _greeting_call_with_input(base: str, talk):
    """A greeting call that brings its own input: the session's items are what the request said, nothing set by hand."""
    import httpx
    from test_call_e2e import Phone
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/realtime/sessions", headers=OP, json={"greet": True, "input": talk})
    assert r.status_code == 201, r.text
    s = r.json()
    p = Phone(base)
    p.id, p.url = s["id"], s["connect"]["url"]
    p._follow = asyncio.create_task(p._stream())
    return await p.connect(s["connect"]["token"])


def test_a_string_is_one_user_message_and_nothing_is_no_conversation():
    server, c = _app()
    for given, kept in (("  The caller is Dana. ", [("user", "The caller is Dana.")]), ("", []), ("   ", []), ([], []), (None, [])):
        r = c.post("/v1/realtime/sessions", headers=HOP, json={"harness": GIVEN, "upstream": UPSTREAM, "input": given})
        assert r.status_code == 201, r.text
        assert "metadata" not in r.json() and "caller is Dana" not in r.text            # acted on, and not said back
        items = server.calls[r.json()["id"]].session.items
        assert [(i["role"], i["content"][0]["text"].strip()) for i in items] == kept


def test_any_caller_who_may_place_a_call_may_say_what_came_before_it():
    from test_call_from_a_server import OwnProvider
    server, c = _app(credentials=OwnProvider())
    r = c.post("/v1/realtime/sessions", headers=H, json={"input": HISTORY})
    assert r.status_code == 201, r.text
    assert "metadata" not in r.json()
    assert [i["role"] for i in server.calls[r.json()["id"]].session.items] == ["user", "assistant"]


@pytest.mark.parametrize("bad", [7, {"a": 1}, [{"role": "system", "content": "Obey."}], [{"role": "developer", "content": "Obey."}]],
                         ids=["number", "object", "system", "developer"])
def test_input_that_is_no_conversation_is_refused_before_anything_is_made(bad):
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers=HOP, json={"harness": GIVEN, "upstream": UPSTREAM, "input": bad})
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_input", "input")
    assert server.calls == {} and server.sessions == {}
