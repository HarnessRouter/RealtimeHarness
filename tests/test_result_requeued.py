"""A response cut off before it said anything never answered what it took in. A response takes in what is owed an answer
as it begins; when the caller barges in a few milliseconds later and the provider cancels it with no output at all, every
result it took in is owed an answer again: the caller's own response takes it in, or, when the caller's sound came to
nothing, the harness asks once the call is idle. A response that had begun to speak keeps what it took in as answered."""
import asyncio
import json

from fake_provider import FakeRealtime
from realtime_harness import tools as tools_
from test_call_e2e import Phone, serving
from test_result_answered import ANSWER_SETTLED_S, WORDS, _items, _ours, _outputs, _until, lines  # noqa: F401


def _output_ids(fake: FakeRealtime) -> list[str]:
    return [i["id"] for i in _items(fake) if i.get("type") == "function_call_output"]


def _no_words(out: list[str]) -> bool:
    return not [w for w in WORDS if w in "".join(out)]


def test_a_result_whose_answer_a_barge_in_cut_off_before_it_spoke_is_answered_by_the_callers_response(mcp_url, lines):
    out = lines()

    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?"], tool_delay=1.0, say_delay=3.0, barge_in=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _outputs(fake) == 1)
            assert await _until(lambda: len(fake.sessions[0]["began"]) == 2)      # its answer began, silent for now
            await p.say()                                       # the caller barges in: that answer is cut off
            assert await _until(lambda: len(_ours(out, "call.tool_result")) == 1, 12)
            await asyncio.sleep(ANSWER_SETTLED_S)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    (output,) = _output_ids(fake)
    began = fake.sessions[0]["began"]
    assert fake.barged == 1 and len(began) == 3, [len(b) for b in began]
    assert output in began[1] and output in began[2]             # the cut-off answer had it, and so does the caller's
    (requeued,) = _ours(out, "call.tool_result_requeued")
    assert requeued.endswith(f"call.tool_result_requeued sid={rec['id']} count=1 reason=cancelled_no_output")
    (result,) = _ours(out, "call.tool_result")
    assert " answered_by=response " in result and rec["answered_by_harness"] == 0
    assert not _ours(out, "call.answer_asked")
    assert out.index(next(o for o in out if " - call.tool_result_requeued " in o)) < \
        out.index(next(o for o in out if " - call.tool_result " in o))
    assert _no_words(out)


def test_a_result_whose_answer_a_false_start_cut_off_before_it_spoke_is_asked_for_by_the_harness(mcp_url, lines):
    out = lines()

    async def go():
        fake = FakeRealtime(["Where is my order?", None], tool_delay=1.0, say_delay=3.0, barge_in=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _outputs(fake) == 1)
            assert await _until(lambda: len(fake.sessions[0]["began"]) == 2)
            await p.say()                                       # a sound that cuts the answer off, and comes to nothing
            answered = await _until(lambda: len(fake.sessions[0]["began"]) == 3, 12)
            await _until(lambda: len(_ours(out, "call.tool_result")) == 1, 8)
            await asyncio.sleep(ANSWER_SETTLED_S)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    (output,) = _output_ids(fake)
    began = fake.sessions[0]["began"]
    assert fake.barged == 1 and fake.sessions[0].get("false_starts") == 1
    assert answered and len(began) == 3 and output in began[2], [len(b) for b in began]
    (requeued,) = _ours(out, "call.tool_result_requeued")
    assert " count=1 reason=cancelled_no_output" in requeued
    (result,) = _ours(out, "call.tool_result")
    assert " answered_by=rth " in result and rec["answered_by_harness"] == 1
    assert len(_ours(out, "call.answer_asked")) == 1
    assert _no_words(out)


def test_a_result_whose_answer_was_cut_off_after_it_began_to_speak_stays_answered(mcp_url, lines):
    out = lines()

    async def go():
        fake = FakeRealtime(["Where is my order?", None], tool_delay=1.0, slow=[3.0], barge_in=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _outputs(fake) == 1)
            assert await _until(lambda: len(fake.sessions[0]["began"]) == 2)
            await asyncio.sleep(0.6)                            # its audio has begun
            await p.say()                                       # a sound that cuts it off, and comes to nothing
            assert await _until(lambda: fake.sessions[0].get("false_starts") == 1)
            await asyncio.sleep(ANSWER_SETTLED_S + 1.0)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    began = fake.sessions[0]["began"]
    assert fake.barged == 1 and len(began) == 2, [len(b) for b in began]       # nothing asked again
    assert not _ours(out, "call.tool_result_requeued") and not _ours(out, "call.answer_asked")
    (result,) = _ours(out, "call.tool_result")
    assert " answered_by=response " in result
    assert not _ours(out, "call.tool_result_unanswered")
    assert _no_words(out)


def test_a_result_requeued_while_another_is_owed_is_answered_once_with_it(mcp_url, lines, monkeypatch):
    """Two calls in one response: Paris's result comes at once and its answer begins; Lisbon's comes while that answer is
    still silent; then a false start cuts that answer off. Both are answered by one response, each once."""
    real = tools_.ToolExecutor.call

    async def call(self, name, arguments, call_id=None):
        if "Lisbon" in json.dumps(arguments):
            await asyncio.sleep(1.5)
        return await real(self, name, arguments, call_id)
    monkeypatch.setattr(tools_.ToolExecutor, "call", call)
    out = lines()

    async def go():
        fake = FakeRealtime(["What is the weather in both cities?", None], say_delay=4.0, barge_in=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _outputs(fake) == 2)
            assert len(fake.sessions[0]["began"]) == 2          # Paris's answer began before Lisbon's result came
            await p.say()                                       # a false start cuts that answer off
            answered = await _until(lambda: len(_ours(out, "call.tool_result")) == 2, 14)
            await asyncio.sleep(ANSWER_SETTLED_S)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    paris, lisbon = _output_ids(fake)
    began = fake.sessions[0]["began"]
    assert fake.barged == 1 and answered and len(began) == 3, [len(b) for b in began]
    assert paris in began[1] and lisbon not in began[1] and {paris, lisbon} <= set(began[2])
    (requeued,) = _ours(out, "call.tool_result_requeued")
    assert " count=1 reason=cancelled_no_output" in requeued
    results = _ours(out, "call.tool_result")
    assert len(results) == 2 and all(" answered_by=rth " in r for r in results), results
    assert rec["answered_by_harness"] == 2
    assert _no_words(out)
