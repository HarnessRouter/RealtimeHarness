"""An answer the brain finished and the GPT-Live voice never says is still the caller's: it goes into the call's events and
its record as the turn's text, once. Whole calls against the scripted voice and brain of tests/fake_live.py, whose voice
takes the words it is told not to say (`unsaid`) as the real one does, and says nothing."""
import asyncio
import json
import sys

import pytest
from loguru import logger

from fake_live import FakeBrain, FakeLive
from realtime_harness import live, logs
from realtime_harness.call import CallRecord
from test_call_e2e import Phone
from test_live_call import MODEL, _messages, _placed, _put, _sent, _voiced, serving

FIRST_WORD_S = live.FIRST_WORD_S            # as it is in a real call: conftest takes it away for the fake voice
SHOWN_S = live.UNSAID_S + 1.0               # by when an unsaid answer is there


@pytest.fixture
def log_lines():
    out: list[str] = []
    logs.setup(None, sink=lambda m: out.append(str(m)))
    yield out
    logger.remove()
    logger.add(sys.stderr)


def test_an_unsaid_answer_is_a_message_of_its_own_in_a_turn_that_goes_on():
    events: list[dict] = []
    rec = CallRecord("s", "h", MODEL, events.append)
    rec.held = lambda: True

    async def go():
        rec.model_said("Let me check.")
        rec.model_unsaid("Hello.")
        assert rec.current is not None
        rec.model_said(" And more.")
        rec.end_turn("completed")
    asyncio.run(go())
    (t,) = rec.turns
    assert [i["content"][0]["text"] for i in t.output] == ["Let me check.", " Hello.", " And more."]
    assert [i["status"] for i in t.output] == ["completed"] * 3 and t.status == "completed"
    assert [e["delta"] for e in events if e["type"] == "realtime.output_transcript.delta"] == ["Let me check.", " Hello.", " And more."]


async def _until(cond, timeout: float = 15.0) -> None:
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "it did not come"
        await asyncio.sleep(0.01)


async def _type(p: Phone, text: str) -> None:
    await p.ws.send(json.dumps({"type": "realtime.input.text", "text": text}))


def _given(fake: FakeLive, words: str = "Hello.") -> bool:
    """Whether the voice was given an answer with these words to say."""
    return bool(fake.sessions) and any(words in c for k in ("instructions", "commentary") for c in _sent(fake, k))


def _call(mcp_url, fake: FakeLive, brain: FakeBrain, steps):
    """One call through `steps(phone)`, hung up after: the device, its session's record, and what `steps` returned."""
    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            got = await steps(p)
            return p, await p.hang_up(), got
    return asyncio.run(go())


def _only_turn(rec: dict) -> dict:
    assert len(rec["responses"]) == 1, [_messages(t) for t in rec["responses"]]
    return rec["responses"][0]


def _lines(log_lines: list[str], what: str) -> list[str]:
    return [o.split(what, 1)[1].split(" ", 2)[2].strip() for o in log_lines if what in o]


def _unsaid_lines(log_lines: list[str]) -> list[str]:
    return _lines(log_lines, "call.answer_unsaid")


def _late_lines(log_lines: list[str]) -> list[str]:
    return _lines(log_lines, "call.answer_said_late")


def test_an_answer_to_typed_words_the_voice_never_says_is_the_turns_text(mcp_url, log_lines):
    fake, brain = FakeLive([], unsaid="Hello."), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(SHOWN_S)
        return list(p.events), list(p.page)
    p, rec, (events, page) = _call(mcp_url, fake, brain, steps)
    done = [e["response"] for e in events if e["type"] == "response.completed"]
    assert len(done) == 1 and _messages(done[0]) == ["Hello."]             # during the call, not as it ended
    assert _voiced(p).strip() == "Hello."
    assert [e["delta"].strip() for e in page if e["type"] == "realtime.output_transcript.delta"] == ["Hello."]
    t = _only_turn(rec)
    assert t["status"] == "completed" and t["input"][0]["content"][0]["text"] == "Reply with one word"
    assert [(i["type"], i["status"]) for i in t["output"]] == [("message", "completed")] and _messages(t) == ["Hello."]
    assert (t["usage"]["input_tokens"], t["usage"]["output_tokens"]) == (40, 10) and rec["unanswered_input"] == []
    assert len(brain.requests) == 1
    assert _unsaid_lines(log_lines) == ["count=1"] and "Hello" not in "".join(log_lines)


@pytest.mark.parametrize("typed", [True, False], ids=["typed", "handed-over"])
@pytest.mark.parametrize("tool", [True, False], ids=["tool", "no-tool"])
def test_an_unsaid_answer_is_in_the_turn_of_its_question(mcp_url, typed, tool):
    question = "What is the weather in Tokyo?" if tool else "Good morning"
    answer = "The weather in Tokyo: clear, 18 degrees." if tool else "Hello."
    fake, brain = FakeLive([] if typed else [question], unsaid=answer), FakeBrain()

    async def steps(p):
        await (_type(p, question) if typed else p.say())
        await _until(lambda: _given(fake, answer))
        await asyncio.sleep(SHOWN_S)
        return [e["response"]["id"] for e in p.events if e["type"] == "response.completed"]
    p, rec, done = _call(mcp_url, fake, brain, steps)
    t = _only_turn(rec)
    assert done == [t["id"]] and t["status"] == "completed"
    assert [i["type"] for i in t["output"]] == ([] if typed else ["message"]) + (
        ["function_call", "function_call_output"] if tool else []) + ["message"]
    assert _messages(t) == ([] if typed else ["Let me check."]) + [answer]
    assert t["usage"]["input_tokens"] == (80 if tool else 40)


def test_an_answer_said_after_all_is_not_there_twice_and_the_next_things_said_are_kept(mcp_url):
    fake, brain = FakeLive(["And in Lisbon?"], unsaid="Hello.", late_s=live.UNSAID_S + 1.0), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(live.UNSAID_S + 2.0)
        late = _voiced(p)
        await _type(p, "What is the weather in Tokyo?")
        await _until(lambda: "18 degrees." in _voiced(p))
        await asyncio.sleep(2.0)                            # past the end of its turn
        await p.say()
        await _until(lambda: "Lisbon: clear, 18 degrees." in _voiced(p))
        await asyncio.sleep(2.0)
        return late
    p, rec, late = _call(mcp_url, fake, brain, steps)
    assert late.strip() == "Hello."
    assert [_messages(t) for t in rec["responses"]] == [
        ["Hello."], ["The weather in Tokyo: clear, 18 degrees."], ["Let me check.", "The weather in Lisbon: clear, 18 degrees."]]


def test_an_answer_said_late_is_one_log_line_for_each_time_the_voice_speaks(mcp_url, log_lines):
    fake = FakeLive([], unsaid="18 degrees", late_s=(live.UNSAID_S + 0.5, live.TALKING_S + 1.5), word_s=0.1)
    brain = FakeBrain()

    async def steps(p):
        await _type(p, "What is the weather in Tokyo?")
        await _until(lambda: _given(fake, "18 degrees"))
        await asyncio.sleep(live.UNSAID_S + 1.5)
        first = _late_lines(log_lines)
        await _until(lambda: len(_late_lines(log_lines)) > 1)
        await asyncio.sleep(1.5)
        return first
    p, rec, first = _call(mcp_url, fake, brain, steps)
    assert first == ["count=1"] and _late_lines(log_lines) == ["count=1"] * 2
    assert _messages(_only_turn(rec)) == ["The weather in Tokyo: clear, 18 degrees."]
    assert "18 degrees" not in "".join(log_lines) and "Tokyo" not in "".join(log_lines)


def test_an_answer_that_was_not_shown_is_never_logged_as_said_late(mcp_url, log_lines):
    fake, brain = FakeLive([], unsaid="Hello.", late_s=0.85), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: "Hello." in _voiced(p))
        await asyncio.sleep(SHOWN_S)
    _call(mcp_url, fake, brain, steps)
    assert not _unsaid_lines(log_lines) and _late_lines(log_lines) == []


@pytest.mark.parametrize("typed", [True, False], ids=["another-answer", "caller-speaks"])
def test_what_the_voice_says_for_a_new_reason_is_never_logged_as_said_late(mcp_url, log_lines, typed):
    fake, brain = FakeLive(["Are you there?"], unsaid="Hello."), FakeBrain(think_s=0.3)

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(SHOWN_S)
        await (_type(p, "What is the weather in Tokyo?") if typed else p.say())
        # what it was given, or its own line as it hands the caller's words over
        await _until(lambda: _given(fake, "18 degrees.") if typed else len(brain.requests) > 1)
        await asyncio.sleep(0.5)
    _call(mcp_url, fake, brain, steps)
    assert _unsaid_lines(log_lines)[0] == "count=1" and _late_lines(log_lines) == []


def test_what_the_voice_says_to_the_caller_after_an_unsaid_answer_is_kept(mcp_url):
    fake, brain = FakeLive(["Are you there?"], unsaid="Hello."), FakeBrain(think_s=0.3)

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(SHOWN_S)
        await p.say()
        await _until(lambda: "check." in _voiced(p), 5)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    assert [_messages(t)[0] for t in rec["responses"]] == ["Hello.", "Let me check."]


@pytest.mark.parametrize("late_s", [0.0, 0.85], ids=["at-once", "slowest-measured"])
def test_an_answer_said_in_time_is_there_once(mcp_url, log_lines, monkeypatch, late_s):
    monkeypatch.setattr(live, "FIRST_WORD_S", FIRST_WORD_S)
    fake, brain = FakeLive([], unsaid="Hello.", late_s=late_s), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(SHOWN_S)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    assert [_messages(t) for t in rec["responses"]] == [["Hello."]] and not _unsaid_lines(log_lines)


def test_an_answer_the_voice_is_about_to_say_is_not_shown_for_the_next_one(mcp_url, log_lines):
    fake, brain = FakeLive([], unsaid=live.SAY_NOW, late_s=0.85), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await _type(p, "What is the weather in Tokyo?")
        await _until(lambda: "18 degrees." in _voiced(p))
        await asyncio.sleep(SHOWN_S)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    assert _voiced(p).count("Hello.") == 1 and _voiced(p).count("18 degrees.") == 1 and not _unsaid_lines(log_lines)


@pytest.mark.parametrize("when", ["brain-at-work", "given", "being-said"])
def test_an_answer_the_caller_stopped_is_not_brought_back(mcp_url, log_lines, when):
    said = when == "being-said"
    fake = FakeLive([], unsaid="" if said else "Hello.", word_s=0.05 if said else 0.0)
    brain = FakeBrain(think_s=0.8 if when == "brain-at-work" else 0.0)

    async def steps(p):
        await _type(p, "Tell me a story" if said else "Reply with one word")
        await _until(lambda: "word3" in _voiced(p) if said else _given(fake) if when == "given" else brain.requests)
        await asyncio.sleep(0.2)
        await p.ws.send(json.dumps({"type": "realtime.response.cancel"}))
        await asyncio.sleep(SHOWN_S + 0.8)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    assert "Hello" not in json.dumps(rec["responses"]) and "word39" not in json.dumps(rec["responses"])
    assert "Hello" not in _voiced(p) and "word39" not in _voiced(p) and not _unsaid_lines(log_lines)


@pytest.mark.parametrize("said", [True, False], ids=["filler-said", "filler-unsaid"])
def test_a_filler_or_data_for_the_call_to_know_is_never_shown_as_the_answer(mcp_url, log_lines, said):
    fake, brain = FakeLive([], unsaid="Hello." if said else live.SAY_NOW), FakeBrain(think_s=live.ANSWER_WAIT_S + 4.0,
                                                                                               thinks="The caller wants one word.")

    async def steps(p):
        await _put(p.base, p, tool="screen", text="The caller opened the forecast page.", respond=False)
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake, live.ON_IT))
        await asyncio.sleep(SHOWN_S - 0.5)
        before = _voiced(p)
        await _until(lambda: _given(fake))
        await asyncio.sleep(SHOWN_S)
        return before
    p, rec, before = _call(mcp_url, fake, brain, steps)
    assert before.strip() == (live.ON_IT if said else "")
    t = _only_turn(rec)
    assert _messages(t) == ([live.ON_IT] if said else []) + ["Hello."] and t["status"] == "completed"
    assert "forecast" not in _voiced(p) and "The caller wants" not in _voiced(p) and _unsaid_lines(log_lines) == ["count=1"]


def test_a_hang_up_before_the_voice_says_it_keeps_the_finished_answer(mcp_url):
    fake, brain = FakeLive([], unsaid="Hello."), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(0.2)
        return _voiced(p)
    p, rec, before = _call(mcp_url, fake, brain, steps)
    assert before == ""
    t = _only_turn(rec)
    assert t["status"] == "completed" and _messages(t) == ["Hello."] and rec["unanswered_input"] == []
    assert t["usage"]["output_tokens"] == 10 and _voiced(p).strip() == "Hello."


def test_a_connection_that_drops_before_the_voice_says_it_keeps_the_answer_and_the_next_voice_has_it(mcp_url):
    fake, brain = FakeLive([], unsaid="18 degrees"), FakeBrain()

    async def steps(p):
        await _type(p, "What is the weather in Tokyo?")
        await _until(lambda: _given(fake, "18 degrees"))
        await asyncio.sleep(0.2)
        fake.sessions[0]["drop"]()
        await p.until("realtime.session.provider_reconnected")
        await _until(lambda: len(fake.sessions) == 2)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    t = _only_turn(rec)
    assert t["status"] == "completed" and _messages(t) == ["The weather in Tokyo: clear, 18 degrees."]
    assert "18 degrees" in json.dumps(fake.sessions[1]["start"].get("input") or [])


def test_the_end_of_the_line_the_voice_was_saying_is_not_taken_for_the_answer(mcp_url, monkeypatch):
    monkeypatch.setattr(live, "FIRST_WORD_S", FIRST_WORD_S)
    fake, brain = FakeLive(["Good morning"], unsaid="Hello.", talks_over=True), FakeBrain()

    async def steps(p):
        await p.say()
        await _until(lambda: _given(fake))
        await asyncio.sleep(SHOWN_S)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    t = _only_turn(rec)
    assert _messages(t) == ["Let me check.", "Hello."] and t["status"] == "completed"


@pytest.mark.parametrize("typed", [True, False], ids=["another-answer", "caller-speaks"])
def test_an_answer_unsaid_when_the_call_goes_on_comes_before_what_follows(mcp_url, typed):
    """Before UNSAID_S: another thing to say, or the caller speaking, and what the voice says then is not that answer."""
    fake, brain = FakeLive(["What is the weather in Tokyo?"], unsaid="Hello."), FakeBrain()

    async def steps(p):
        await _type(p, "Reply with one word")
        await _until(lambda: _given(fake))
        await asyncio.sleep(live.FIRST_WORD_BY_S + 0.2)
        assert _voiced(p) == ""
        await (_type(p, "What is the weather in Tokyo?") if typed else p.say())
        await _until(lambda: "18 degrees." in _voiced(p))
        await asyncio.sleep(2.0)
    p, rec, _ = _call(mcp_url, fake, brain, steps)
    messages = [m for t in rec["responses"] for m in _messages(t)]
    assert messages == ["Hello."] + ([] if typed else ["Let me check."]) + ["The weather in Tokyo: clear, 18 degrees."]
    assert rec["responses"][-1]["status"] == "completed"
    if not typed:
        assert [t["status"] for t in rec["responses"]] == ["completed", "completed"]
