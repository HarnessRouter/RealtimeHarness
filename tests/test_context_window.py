"""`when_context_is_full: drop_oldest` (realtime_harness/window.py): the harness, never the provider, drops the oldest of
the model's conversation to go on, and never what the call was placed with. On the OpenAI realtime wire the provider's
truncation stays "disabled", every item is known by its id, and the oldest the harness may drop are deleted by id:
before the next answer once a read passes the window the harness gives less the reserve (`proactive`), or after the
provider refuses an answer for a full context, which is then asked for again, once (`refused`). On a GPT-Live call the
same rule shapes the input the brain is asked with. Every drop is a `realtime.context.dropped` event, kept in the
session's record, and a `call.context_dropped` log line with numbers only. The fakes read in o200k tokens here
(live._count), and say so in each answer's usage."""
import asyncio
import json
import logging
import re
import sys

import pytest
from loguru import logger

from fake_live import FakeBrain, FakeLive
from fake_provider import FakeRealtime
from realtime_harness import live, logs, window
from realtime_harness.config import (DEFAULT_RESERVE_PERCENT, DEFAULT_TARGET_PERCENT, ConfigError, HarnessConfig)
from test_call_e2e import Phone, serving
from test_live_call import MODEL
from test_live_call import serving as serving_live

count = live._count
PLACED = "PLACED account notes: " + "fact " * 200          # what the call is placed with, about 200 tokens
WORDS = "word " * 100                                       # what each typed turn carries beside its own mark, 100 tokens


@pytest.fixture
def lines():
    out: list[str] = []
    yield lambda level=None: (logs.setup(level, sink=lambda m: out.append(str(m))), out)[1]
    logger.remove()
    logger.add(sys.stderr)
    logging.root.handlers.clear()


# ── the harness's fields ──────────────────────────────────────────────────────────────────────────────────────────────

def test_the_window_is_not_given_unless_the_harness_gives_it_and_the_shares_have_defaults():
    h = HarnessConfig.from_dict({"id": "h"})
    assert (h.context_window_tokens, h.context_reserve_percent, h.context_target_percent) == (0, 20, 60)
    assert (DEFAULT_RESERVE_PERCENT, DEFAULT_TARGET_PERCENT) == (20, 60)
    h = HarnessConfig.from_dict({"id": "h", "context_window_tokens": 32000, "context_reserve_percent": 10,
                                 "context_target_percent": 50})
    assert (h.context_window_tokens, h.context_reserve_percent, h.context_target_percent) == (32000, 10, 50)
    # 0 or null is not given: no window, and the shares' defaults (a gateway that sends every field sends zeros)
    h = HarnessConfig.from_dict({"id": "h", "context_window_tokens": 0, "context_reserve_percent": 0,
                                 "context_target_percent": None})
    assert (h.context_window_tokens, h.context_reserve_percent, h.context_target_percent) == (0, 20, 60)


@pytest.mark.parametrize("field,bad", [
    ("context_window_tokens", -1), ("context_window_tokens", 1.5), ("context_window_tokens", "32000"),
    ("context_window_tokens", True), ("context_window_tokens", [1]),
    ("context_reserve_percent", -5), ("context_reserve_percent", 100), ("context_reserve_percent", 20.0),
    ("context_target_percent", 101), ("context_target_percent", "60")])
def test_a_window_or_share_that_is_not_a_whole_number_in_range_is_refused_naming_the_field(field, bad):
    with pytest.raises(ConfigError) as e:
        HarnessConfig.from_dict({"id": "h", field: bad})
    assert field in str(e.value)


def test_a_target_above_where_dropping_starts_is_refused():
    with pytest.raises(ConfigError) as e:
        HarnessConfig.from_dict({"id": "h", "context_reserve_percent": 50})        # the target, 60, is past 100 - 50
    assert "context_target_percent" in str(e.value) and "context_reserve_percent" in str(e.value)
    h = HarnessConfig.from_dict({"id": "h", "context_reserve_percent": 50, "context_target_percent": 50})
    assert (h.context_reserve_percent, h.context_target_percent) == (50, 50)


def test_an_operator_hands_the_window_in_the_harness_object():
    from test_operator_items import NEO, OP, UPSTREAM, _app
    server, c = _app()
    r = c.post("/v1/realtime/sessions", headers=OP, json={"harness": {**NEO, "context_window_tokens": -3},
                                                          "upstream": UPSTREAM})
    assert r.status_code == 400 and r.json()["error"]["param"] == "harness"
    assert "context_window_tokens" in r.json()["error"]["message"]
    r = c.post("/v1/realtime/sessions", headers=OP, json={"harness": {
        **NEO, "when_context_is_full": "drop_oldest", "context_window_tokens": 32000, "context_target_percent": 40},
        "upstream": UPSTREAM})
    assert r.status_code == 201
    h = server.sessions[r.json()["id"]].harness
    assert (h.context_window_tokens, h.context_reserve_percent, h.context_target_percent) == (32000, 20, 40)


# ── the OpenAI realtime wire ──────────────────────────────────────────────────────────────────────────────────────────

async def _typed(p: Phone, texts: list[str]) -> None:
    for k, text in enumerate(texts):
        await p.ws.send(json.dumps({"type": "realtime.input.text", "text": text}))
        await p.answers(k + 1)


def _placed_call() -> dict:
    return {"input": [{"role": "user", "content": PLACED}, {"role": "assistant", "content": "Noted."}]}


def _placed_ids(session: dict) -> list[str]:
    return [m["item"]["id"] for m in session["sent"] if m["type"] == "conversation.item.create"
            and m["item"].get("type") == "message" and m["item"]["content"][0].get("text") in (PLACED.strip(), "Noted.")]


def test_past_the_window_less_the_reserve_the_oldest_are_deleted_before_the_next_answer_and_placed_items_stay(mcp_url):
    fake = FakeRealtime([], window=1000, count=count)
    turns = [f"turn{k} {WORDS}" for k in range(9)]

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest", context_window_tokens=1000) as (base, *_):
            p = await Phone(base).call(_placed_call())
            await _typed(p, turns)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    s = fake.sessions[0]
    assert s["truncation"] == "disabled" and fake.refusals == 0             # never refused: it never filled
    assert max(s["reads"]) <= 1000 and s["deleted"]
    # the placed items: sent once, never deleted, and still the first two the provider holds, in their place
    placed = _placed_ids(s)
    assert len(placed) == 2 and not set(placed) & set(s["deleted"])
    assert [i["id"] for i in s["items"][:2]] == placed
    assert sum(1 for m in s["sent"] if m["type"] == "conversation.item.create" and "PLACED" in json.dumps(m)) == 1
    # the oldest of the conversation went, oldest first; the latest exchange is there
    gone = " ".join(json.dumps(i) for i in s["gone"])
    assert "turn0 " in gone and "turn8 " not in gone
    assert "turn8 " in json.dumps(s["items"])
    # each drop: proactive, on the harness's window, and nothing in it but numbers
    drops = rec["context_dropped"]
    assert drops and all(d["trigger"] == "proactive" and d["context"] == "realtime" for d in drops)
    assert all(d["window_tokens"] == 1000 and d["window_from"] == "harness" and d["placed_items"] == 2 for d in drops)
    assert all(d["read_tokens"] > 800 and 0 < d["estimate_tokens"] <= 600 and d["freed_tokens_est"] > 0 for d in drops)
    assert sum(d["items"] for d in drops) == len(s["deleted"])
    assert all(set(d) == {"context", "trigger", "items", "freed_tokens_est", "window_tokens", "window_from",
                          "read_tokens", "estimate_tokens", "placed_items", "created_at"} for d in drops)
    events = [e for e in p.events if e["type"] == "realtime.context.dropped"]
    assert [e["items"] for e in events] == [d["items"] for d in drops]
    # the record keeps every turn whole: what the model no longer holds is still the call's
    assert [t["status"] for t in rec["responses"]] == ["completed"] * 9 and "turn0 " in json.dumps(rec["responses"][0])
    assert rec["ended_reason"] == "hangup" and rec["context_full"] is None


def test_a_function_call_goes_with_its_output_and_neither_is_left_alone(mcp_url):
    fake = FakeRealtime([], window=900, count=count)
    cities = ["Paris", "Lisbon", "Tokyo"] * 3
    turns = [f"What is the weather in {c}? turn{k} {WORDS}" for k, c in enumerate(cities)]

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest", context_window_tokens=900) as (base, *_):
            p = await Phone(base).call()
            await _typed(p, turns)
            return await p.hang_up()
    rec = asyncio.run(go())
    s = fake.sessions[0]
    assert fake.refusals == 0 and s["deleted"] and s["orphans"] == 0
    calls = {i["call_id"] for i in s["gone"] if i["type"] == "function_call"}
    outputs = {i["call_id"] for i in s["gone"] if i["type"] == "function_call_output"}
    assert calls and calls == outputs                       # every call that went took its output, and no output went alone
    held = [i for i in s["items"] if i["type"] in ("function_call", "function_call_output")]
    assert {i["call_id"] for i in held if i["type"] == "function_call"} == \
           {i["call_id"] for i in held if i["type"] == "function_call_output"}
    assert len([t for t in rec["responses"] if t["status"] == "completed"]) == 9


def test_with_no_window_given_a_refusal_drops_and_asks_again_once_and_its_limit_is_the_window_from_then_on(mcp_url):
    fake = FakeRealtime([], window=700, count=count, says_limit=True)
    turns = [f"turn{k} {WORDS}" for k in range(9)]

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest") as (base, *_):
            p = await Phone(base).call(_placed_call())
            await _typed(p, turns)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    s = fake.sessions[0]
    assert fake.refusals == 1                       # the first time it filled; never again, the window known from then on
    first, *rest = rec["context_dropped"]
    assert (first["trigger"], first["window_tokens"], first["window_from"]) == ("refused", 700, "provider")
    assert rest and all(d["trigger"] == "proactive" and d["window_tokens"] == 700 for d in rest)
    assert not set(_placed_ids(s)) & set(s["deleted"])
    # the refused answer was asked for again and given: nobody saw a failure
    assert [t["status"] for t in rec["responses"]] == ["completed"] * 9
    assert not [e for e in p.events if e["type"] == "error"] and rec["ended_reason"] == "hangup"


def test_when_the_placed_context_fills_the_model_alone_the_call_ends_as_end_call_ends_it(mcp_url):
    fake = FakeRealtime([], window=150, count=count, says_limit=True)

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest") as (base, *_):
            p = await Phone(base).call(_placed_call())
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello"}))
            await p.until("realtime.session.ended")
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert fake.sessions[0]["deleted"] == [] and fake.refusals == 1     # nothing it may drop: it asks for nothing again
    assert rec["ended_reason"] == "context_full" and rec["context_dropped"] == []
    assert rec["context_full"]["code"] == "context_length_exceeded" and rec["context_full"]["limit_tokens"] == 150
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "context_full" and "nothing more of it can be dropped" in err["message"]
    assert err["message"].endswith(rec["context_full"]["message"])         # the provider's own words


def test_an_answer_refused_again_after_a_drop_ends_the_call_and_is_asked_for_only_once_more(mcp_url):
    fake = FakeRealtime([], window=600, count=count)

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest") as (base, *_):
            p = await Phone(base).call(_placed_call())
            await _typed(p, ["Hello"])
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "word " * 450}))
            await p.until("realtime.session.ended")
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    s = fake.sessions[0]
    assert fake.refusals == 2 and len(s["deleted"]) == 2             # the first exchange went; refused again, it stops
    (drop,) = rec["context_dropped"]
    assert (drop["trigger"], drop["items"], drop["window_from"]) == ("refused", 2, "none")
    assert rec["ended_reason"] == "context_full" and rec["responses"][-1]["status"] == "failed"
    assert "nothing more of it can be dropped" in next(e["error"]["message"] for e in p.events if e["type"] == "error")


def test_a_delete_the_provider_refuses_is_logged_and_the_call_goes_on(mcp_url, lines):
    out = lines()
    fake = FakeRealtime([], window=800, count=count, lose="LOSTWORD")      # the provider lost that item, and said nothing
    turns = ["LOSTWORD " + WORDS] + [f"turn{k} {WORDS}" for k in range(1, 8)]

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest", context_window_tokens=800) as (base, *_):
            p = await Phone(base).call()
            await _typed(p, turns)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert any("call.drop_refused" in o and "code=item_delete_invalid_item_id" in o for o in out)
    assert not [e for e in p.events if e["type"] == "error"] and rec["ended_reason"] == "hangup"
    assert [t["status"] for t in rec["responses"]] == ["completed"] * 8 and fake.refusals == 0


def test_each_drop_is_a_log_line_of_numbers_and_no_line_holds_what_was_said(mcp_url, lines):
    out = lines()
    fake = FakeRealtime([], window=1000, count=count)
    turns = [f"turn{k} harbour{k}secret {WORDS}" for k in range(9)]

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest", context_window_tokens=1000) as (base, *_):
            p = await Phone(base).call(_placed_call())
            await _typed(p, turns)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    got = [o for o in out if "call.context_dropped" in o]
    assert got and len(got) == len(rec["context_dropped"])
    shape = (r"call\.context_dropped sid=hsess_\w+ context=realtime trigger=proactive items=\d+ freed_tokens_est=\d+ "
             r"window_tokens=1000 window_from=harness read_tokens=\d+ estimate_tokens=\d+ placed_items=2$")
    assert all(re.search(shape, o.strip()) for o in got), got
    assert any("call.setup" in o and "context_window_tokens=1000" in o for o in out)
    text = "".join(out)
    assert "harbour" not in text and "PLACED" not in text and "fact fact" not in text and "Answer in English" not in text


def test_a_replaced_connection_starts_again_from_what_was_placed_and_the_conversation_and_drops_go_on(mcp_url):
    fake = FakeRealtime([], window=1000, count=count, drop_after=4)
    turns = [f"turn{k} {WORDS}" for k in range(9)]

    async def go():
        async with serving(mcp_url, fake, when_context_is_full="drop_oldest", context_window_tokens=1000) as (base, *_):
            p = await Phone(base).call(_placed_call())
            await _typed(p, turns)
            return await p.hang_up()
    rec = asyncio.run(go())
    assert len(fake.sessions) == 2 and fake.refusals == 0
    for s in fake.sessions:
        assert not set(_placed_ids(s)) & set(s["deleted"])
        assert [i["id"] for i in s["items"][:2]] == _placed_ids(s)          # first, on the new connection too
    assert fake.sessions[1]["deleted"] and max(fake.sessions[1]["reads"]) <= 1000
    assert len([t for t in rec["responses"] if t["status"] == "completed"]) == 9


def test_end_call_deletes_nothing_however_full(mcp_url):
    fake = FakeRealtime([], window=600, count=count)

    async def go():
        async with serving(mcp_url, fake, context_window_tokens=600) as (base, *_):
            p = await Phone(base).call(_placed_call())
            await _typed(p, ["Hello"])
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "word " * 450}))
            await p.until("realtime.session.ended")
            return await p.hang_up()
    rec = asyncio.run(go())
    assert fake.sessions[0]["deleted"] == [] and rec["context_dropped"] == [] and rec["ended_reason"] == "context_full"
    assert not any(m["type"] == "conversation.item.delete" for m in fake.sessions[0]["sent"])


# ── the window's rules, on their own ──────────────────────────────────────────────────────────────────────────────────

def _item(i: str, kind: str = "message", role: str = "user", call_id: str = "", text: str = "x") -> dict:
    if kind == "message":
        return {"id": i, "type": "message", "role": role,
                "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}]}
    if kind == "function_call":
        return {"id": i, "type": "function_call", "call_id": call_id, "name": "weather", "arguments": "{}"}
    return {"id": i, "type": "function_call_output", "call_id": call_id, "output": text}


def test_the_latest_exchange_and_a_response_under_way_are_never_dropped():
    w = window.Window(1000, 20, 60)
    w.added(_item("p1"), placed=True)
    for i in ("u1", "a1", "u2", "a2"):
        w.added(_item(i, role="user" if i[0] == "u" else "assistant"))
    w.added(_item("c1", "function_call", call_id="call_1"))                 # a call whose output is still to come
    w.added(_item("u3"))
    assert [[e.id for e in u] for u in w.units()] == [["u1"], ["a1"], ["u2"], ["a2"]]
    w.started()                                                             # a response under way reads all of these
    w.added(_item("a3", role="assistant"))                                  # its own item: not in what it read
    w.added(_item("u4"))
    assert "a3" not in [e.id for u in w.units() for e in u]
    # a task's result put into the call starts an exchange, as the caller's words do
    w2 = window.Window(1000, 20, 60)
    for i in ("u1", "a1"):
        w2.added(_item(i, role="user" if i[0] == "u" else "assistant"))
    w2.added(_item("r1", "function_call", call_id="rth_res_1"))
    w2.added(_item("o1", "function_call_output", call_id="rth_res_1"))
    assert [[e.id for e in u] for u in w2.units()] == [["u1"], ["a1"]]


def test_the_callers_audio_is_counted_by_what_the_next_read_grew_by():
    w = window.Window(1000, 20, 60)
    w.set_up(50)
    w.added({"id": "u1", "type": "message", "role": "user", "content": [{"type": "input_audio", "transcript": None}]})
    w.started()
    out = [{"id": "a1", "type": "message", "role": "assistant", "content": [{"type": "output_audio", "transcript": "Hi"}]}]
    assert w.done({"input_tokens": 170, "output_tokens": 40}, out) == 170
    assert [e.tokens for e in w.items] == [120, 40]          # the read less the set-up; the answer by what it wrote
    assert w.estimate() == 210 and not w.over(170) and w.over(801)


# ── a GPT-Live call's brain ───────────────────────────────────────────────────────────────────────────────────────────

def _brain_inputs(brain: FakeBrain) -> list[str]:
    return [json.dumps(r["input"]) for r in brain.requests]


def test_the_brains_input_drops_its_oldest_past_the_window_and_keeps_what_the_call_was_placed_with(mcp_url):
    fake, brain = FakeLive([]), FakeBrain(count=count, window=1200)
    turns = [f"turn{k} {WORDS}" for k in range(9)]

    async def go():
        async with serving_live(mcp_url, fake, brain, when_context_is_full="drop_oldest",
                                context_window_tokens=1200) as (base, *_):
            p = await Phone(base).call({"model": MODEL, **_placed_call()})
            await _typed(p, turns)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert brain.refusals == 0 and max(brain.reads) <= 1200
    inputs = _brain_inputs(brain)
    assert all("PLACED account notes" in i for i in inputs)              # in every request, first
    assert "turn0 " not in inputs[-1] and "turn8 " in inputs[-1]
    drops = rec["context_dropped"]
    assert drops and all(d["context"] == "brain" and d["trigger"] == "proactive" for d in drops)
    assert all(d["window_tokens"] == 1200 and d["placed_items"] == 2 for d in drops)
    assert len([e for e in p.events if e["type"] == "realtime.context.dropped"]) == len(drops)
    assert len([t for t in rec["responses"] if t["status"] == "completed"]) == 9


def test_a_brain_request_refused_for_its_context_drops_and_is_asked_again_once(mcp_url):
    fake, brain = FakeLive([]), FakeBrain(count=count, window=900, says_limit=True)
    turns = [f"turn{k} {WORDS}" for k in range(9)]

    async def go():
        async with serving_live(mcp_url, fake, brain, when_context_is_full="drop_oldest") as (base, *_):
            p = await Phone(base).call({"model": MODEL, **_placed_call()})
            await _typed(p, turns)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert brain.refusals == 1
    first, *rest = rec["context_dropped"]
    assert (first["context"], first["trigger"], first["window_tokens"], first["window_from"]) == (
        "brain", "refused", 900, "provider")
    assert all(d["trigger"] == "proactive" for d in rest)
    assert not [e for e in p.events if e["type"] in ("realtime.input_text.refused", "error")]
    assert all("PLACED account notes" in i for i in _brain_inputs(brain))
    assert len([t for t in rec["responses"] if t["status"] == "completed"]) == 9


def test_on_end_call_the_brains_input_is_never_cut(mcp_url):
    fake, brain = FakeLive([]), FakeBrain(count=count)
    turns = [f"turn{k} {WORDS}" for k in range(4)]

    async def go():
        async with serving_live(mcp_url, fake, brain, context_window_tokens=300) as (base, *_):
            p = await Phone(base).call({"model": MODEL})
            await _typed(p, turns)
            return await p.hang_up()
    rec = asyncio.run(go())
    assert "turn0 " in _brain_inputs(brain)[-1] and rec["context_dropped"] == []

