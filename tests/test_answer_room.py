"""What a conversation has left for a tool's answer (room.py): a server whose entry has `answer_window_tokens` is told it
with each call, `_meta["ai.harnessrouter/answer_tokens"]`, on a call and in a typed turn, on every wire; no other is."""
import asyncio
import contextlib
import functools

import httpx
import pytest
from websockets.exceptions import ConnectionClosed

import test_call_e2e as e2e
import test_gemini as gem
import test_gemini_call as gcall
import test_live_call as live_call
from fake_gemini import FakeGemini
from fake_live import FakeBrain, FakeLive
from fake_provider import FakeRealtime
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.room import ANSWER_TOKENS_META, MOST_PER_CALL, Room
from realtime_harness.tools import ToolExecutor
from test_gemini_call import loopback  # noqa: F401  # Google's client dials the scripted Gemini over plain ws://
from test_tool_call_id import tool_server

WINDOW = 50_000                 # less than MOST_PER_CALL once the reserve is off, so a share shows what is held


def told(ts) -> list:
    return [(c["params"].get("_meta") or {}).get(ANSWER_TOKENS_META) for c in ts.calls]


def room(held: int = 0, reserve: int = 20) -> Room:
    r = Room(reserve)
    r.restart(held)
    return r


# ── the room itself ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_room_is_the_window_less_the_reserve_and_what_is_held():
    assert room(10_000).left(WINDOW) == 30_000
    assert room(39_999).left(WINDOW) == 1 and room(45_000).left(WINDOW) == 0        # full is 0, never below


def test_calls_of_one_request_share_equally_and_one_started_beside_another_has_what_is_left():
    r = room(10_000)
    r.expect(3)
    assert [r.take(WINDOW)[1] for _ in range(3)] == [10_000, 10_000, 10_000]
    r = room()
    r.expect(1)
    assert r.take(200_000)[1] == MOST_PER_CALL
    r.expect(1)
    assert r.take(200_000)[1] == MOST_PER_CALL and r.left(200_000) == 160_000 - 2 * MOST_PER_CALL


def test_a_call_that_ends_gives_its_share_back():
    r = room(10_000)
    key, share = r.take(WINDOW)
    assert share == 30_000 and r.left(WINDOW) == 0
    r.give_back(key)
    r.give_back(key)
    assert r.left(WINDOW) == 30_000


def test_calls_that_were_announced_and_never_started_take_nothing_from_the_next_request():
    r = room(10_000)
    r.expect(4)
    r.take(WINDOW)
    r = room(10_000)
    r.expect(4)
    r.expect(1)
    assert r.take(WINDOW)[1] == 30_000


def test_an_answer_that_came_after_the_read_began_is_not_in_that_read():
    """The last count is older than a long answer: it is added until an answer that read it is counted."""
    r = room()
    r.answered(5_000)
    r.asked()                                       # reads the 5,000
    r.answered(20_000)                              # comes while that answer is given
    r.read(6_000)
    assert r.left(WINDOW) == 40_000 - 6_000 - 20_000
    r.asked()
    r.read(27_000)
    assert r.left(WINDOW) == 13_000


def test_a_read_without_a_number_changes_nothing_and_a_new_session_starts_over():
    r = room(1_000)
    r.answered(9_000)
    r.asked()
    r.read(None)
    r.read(0)
    assert r.left(WINDOW) == 30_000
    r.freed(500)
    assert r.left(WINDOW) == 30_500
    r.restart(200)
    assert r.left(WINDOW) == 39_800


# ── what the servers are told ─────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("given,want", [(128000, 128000), (0, 0), (-5, 0), (True, 0), ("128000", 0), (1.5, 0), (None, 0)])
def test_only_a_whole_number_above_zero_in_an_entry_counts(given, want):
    assert McpServer.from_dict({"name": "a", "url": "http://x", "answer_window_tokens": given}).answer_window_tokens == want


def test_a_server_that_does_not_ask_is_told_nothing_and_the_harness_own_smaller_window_wins():
    async def go(**harness):
        async with tool_server() as (ts, url):
            ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[
                McpServer("asks", url, answer_window_tokens=WINDOW)], **harness))
            other = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("plain", url)]))
            await ex.open()
            await other.open()
            try:
                await ex.call("weather", {"city": "Paris"}, "call_1")
                await other.call("weather", {"city": "Paris"}, "call_2")
                await ex.call("weather", {"city": "Paris"})             # no id of the provider's: the room alone
            finally:
                await ex.close()
                await other.close()
        return ts
    first, plain, again = told(asyncio.run(go()))
    assert first == 40_000 and plain is None and 39_900 < again < 40_000        # the first answer is counted
    assert told(asyncio.run(go(context_window_tokens=10_000)))[0] == 8_000
    assert told(asyncio.run(go(context_window_tokens=900_000)))[0] == 40_000


def test_a_call_that_breaks_off_or_times_out_gives_its_share_back(monkeypatch):
    async def go():
        async with tool_server() as (ts, url):
            ex = ToolExecutor(HarnessConfig(id="h", name="h", tool_timeout_seconds=0.2, mcp_servers=[
                McpServer("asks", url, answer_window_tokens=WINDOW)]))
            await ex.open()
            session = next(iter(ex.servers.values())).session
            try:
                async def never(*a, **kw):
                    await asyncio.sleep(60)
                monkeypatch.setattr(session, "call_tool", never)
                assert (await ex.call("weather", {"city": "Paris"}, "call_1"))["error"] == "timeout"
                late = asyncio.create_task(ex.call("weather", {"city": "Paris"}, "call_2"))
                await asyncio.sleep(0.05)
                held = ex.room.left(WINDOW)
                late.cancel()
                await asyncio.gather(late, return_exceptions=True)
                return held, ex.room.left(WINDOW)
            finally:
                await ex.close()
    held, after = asyncio.run(go())
    assert held == 0 and after > 39_800


def _asks(monkeypatch, *modules):
    for m in modules:
        monkeypatch.setattr(m, "McpServer", functools.partial(McpServer, answer_window_tokens=WINDOW))


def test_a_call_on_the_realtime_wire_tells_what_is_left_after_what_the_model_read(monkeypatch):
    _asks(monkeypatch, e2e)

    async def go():
        async with tool_server() as (ts, url):
            async with e2e.serving(url, FakeRealtime(["What is the weather in Paris?", "What is the weather in Rome?"])) as (base, _, _):
                p = await e2e.Phone(base).call()
                for n in (1, 2):
                    await p.say()
                    await p.answers(n)
                await p.hang_up()
        return told(ts)
    first, second = asyncio.run(go())
    # by the count of the answer that asked for the tool (100 read, 10 written), or of the one before it when the call
    # started first (30 written); the first call of all may have only the set-up's text to go by
    assert 38_000 < first < 40_000 and second in (40_000 - 110, 40_000 - 130)


def test_a_typed_turn_tells_it_from_the_count_of_the_request_before(monkeypatch):
    _asks(monkeypatch, e2e)

    async def go():
        async with tool_server() as (ts, url):
            async with e2e.serving(url, FakeRealtime([])) as (base, _, _):
                async with httpx.AsyncClient(timeout=60) as c:
                    r = await c.post(f"{base}/v1/responses", headers=e2e.H,
                                     json={"input": "What is the weather in Paris, Lisbon and Tokyo?"})
                assert r.json()["status"] == "completed"
        return told(ts)
    assert asyncio.run(go()) == [40_000 - 110] * 3                 # each round's own count: nothing adds up twice


def test_gemini_tells_it_on_a_call_and_in_a_typed_turn(monkeypatch):
    _asks(monkeypatch, gem, gcall)

    async def go():
        async with tool_server() as (ts, url):
            async with gem.serving(url, FakeGemini()) as (base, _, _):
                assert (await gem._ask(base, {"input": "What is the weather in Paris?"}))["status"] == "completed"
            async with gcall.serving(url, FakeGemini(["What is the weather in Paris?"])) as (base, _, _):
                p = await e2e.Phone(base).call()
                await p.say()
                await p.answers(1)
                await p.hang_up()
        return told(ts)
    typed, call = asyncio.run(go())
    assert 38_000 < typed < 40_000 and 38_000 < call < 40_000


def test_gpt_live_tells_what_its_brain_has_left_on_a_call_and_in_a_typed_turn(monkeypatch):
    _asks(monkeypatch, live_call)

    async def go():
        brain = FakeBrain()
        async with tool_server() as (ts, url):
            async with live_call.serving(url, FakeLive(["What is the weather in Paris?"]), brain) as (base, _, _):
                p = await live_call.Phone(base).call({"model": live_call.MODEL})
                await p.say()
                await p.answers(1)
                await p.hang_up()
                async with httpx.AsyncClient(timeout=60) as c:
                    r = await c.post(f"{base}/v1/responses", headers=e2e.H,
                                     json={"model": live_call.MODEL, "input": "What is the weather in Paris?"})
                assert r.json()["status"] == "completed"
        return told(ts)
    call, typed = asyncio.run(go())
    assert 38_000 < call < 40_000 and 38_000 < typed < 40_000


@pytest.mark.parametrize("window,ends", [(20_000, "hangup"), (0, "context_full")], ids=["told", "not told"])
def test_a_call_goes_on_after_more_output_than_it_has_room_for(monkeypatch, window, ends):
    """The provider refuses a conversation over 20,000 tokens, here a byte each: the densest text there is. The tool has far
    more to say than that each time. Told what is left (and never giving less than 2,000), it leaves the call its room; not
    told, its first answer ends the call."""
    monkeypatch.setattr(e2e, "McpServer", functools.partial(McpServer, answer_window_tokens=window))

    async def go():
        async with tool_server() as (ts, url):
            def weather(city: str) -> dict:
                left = told(ts)[-1]
                return {"city": city, "sky": "clear", "celsius": 18,
                        "log": "x" * (200_000 if left is None else max(left, 2000) - 300)}
            ts.weather = weather
            fake = FakeRealtime([f"What is the weather in {c}?" for c in ("Paris", "Rome", "Oslo")], window=20_000,
                                count=lambda t: len(t.encode()))
            async with e2e.serving(url, fake) as (base, _, _):
                p = await e2e.Phone(base).call()
                if window:
                    for n in (1, 2, 3):
                        await p.say()
                        await p.answers(n)
                else:
                    with contextlib.suppress(ConnectionClosed):         # the call may end while the caller still sends
                        await p.say()
                    await p.until("realtime.session.ended")
                return await p.hang_up(), told(ts), fake.refusals
    rec, given, refusals = asyncio.run(go())
    assert rec["ended_reason"] == ends and (refusals > 0) == (not window)
    if window:
        assert given[0] > 14_000 and given[1] < 2_000 and given[2] < 2_000 and len(rec["responses"]) == 3
