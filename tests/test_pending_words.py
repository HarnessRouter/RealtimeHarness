"""While a call of the model's is still running, the caller hears only that the work is under way (NutchContract,
2026-12-21: with two calls under way, the first result was answered as it came, and the model told the caller that the
other "search" was "still running" and what "tool list" it had meanwhile). A result that comes while another call of the
model's is open carries call.STILL_COMING; the last one, and a lone one, carry nothing. Nothing the harness gives the
model to say, or puts beside a result, names how the work is done (CAT, 2026-12-21: no internals in what a caller hears)."""
import asyncio
import json
import re

from fake_provider import FakeRealtime
from realtime_harness import call, gemini_call, live
from test_call_e2e import Phone, serving

# words that name how the work is done: none is in what the model is given to say or to read beside a result
INTERNAL = re.compile(r"tool|list|search|mcp|harness|gateway", re.IGNORECASE)


def _outputs(fake: FakeRealtime) -> list[dict]:
    return [i for s in fake.sessions for i in s["items"] if i.get("type") == "function_call_output"]


async def _until(cond, timeout: float = 12.0) -> bool:
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > end:
            return False
        await asyncio.sleep(0.02)
    return True


def test_what_the_model_is_given_to_say_or_to_read_beside_a_result_names_nothing_of_the_work():
    said = {"WHILE_YOU_WORK": call.WHILE_YOU_WORK, "STILL_COMING": call.STILL_COMING, "ON_IT": live.ON_IT,
            "SAY_NOW": live.SAY_NOW, "CUT_OFF": live.CUT_OFF, "GREETING": live.GREETING}
    assert {k: INTERNAL.findall(v) for k, v in said.items() if INTERNAL.search(v)} == {}
    # what it is told while work runs: that it is on it, and nothing of what is not there yet
    for text in (call.WHILE_YOU_WORK, call.STILL_COMING):
        assert "on it" in text and "what you cannot do yet" in text
    assert "what you cannot do yet" in live.VOICE_NOTE and "what you cannot do yet" in live.BRAIN_PAIRING


def test_a_result_that_comes_while_another_call_runs_carries_the_note_and_the_last_one_does_not(mcp_url):
    """One response calls weather (fast) and order_status (0.8 s): weather's result comes while the order's call runs."""
    async def go():
        fake = FakeRealtime(["What is the weather and my order?"], tool_delay=0.8)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: len(_outputs(fake)) == 2)
            await asyncio.sleep(1.0)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    first, last = _outputs(fake)
    assert "shipped" not in str(first["output"]) and "shipped" in str(last["output"])     # weather first, the order last
    assert str(first["output"]).endswith("\n\n" + call.STILL_COMING)
    assert call.STILL_COMING not in str(last["output"])
    assert call.STILL_COMING not in json.dumps(rec)           # the record holds the results as the tools gave them


def test_a_lone_call_carries_no_note(mcp_url):
    async def go():
        fake = FakeRealtime(["Where is my order?"], tool_delay=0.3)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: len(_outputs(fake)) == 1)
            await asyncio.sleep(0.5)
            await p.hang_up()
        return fake
    (only,) = _outputs(asyncio.run(go()))
    assert "shipped" in str(only["output"]) and call.STILL_COMING not in str(only["output"])


def test_on_the_gemini_wire_a_result_carries_the_note_while_another_call_has_no_result():
    names = {"a": "weather", "b": "order_status"}
    assert gemini_call.still_open(names, set(), "a")                  # b has no result yet
    assert not gemini_call.still_open(names, {"a"}, "b")              # b is the last
    assert not gemini_call.still_open({"a": "weather"}, set(), "a")   # a lone call
    assert not gemini_call.still_open(names, {"a", "b"}, "c")
    msg = {"value": "Sunny"}
    assert gemini_call.with_still_coming(msg) == {"value": "Sunny", "note": call.STILL_COMING} and msg == {"value": "Sunny"}
