"""Every tool result gets an answer, on the OpenAI realtime wire (tests/fake_provider.py). A result the model's own call
brought, one an operator put with respond, and typed words, are answered by a response that began after the provider had
them; when none does, and the call is idle, the harness asks for one itself. A caller's start of speech or a cut gives the
caller's own turn a bounded chance to be that response first."""
import asyncio
import json
import logging
import sys

import pytest
from loguru import logger

from fake_provider import FakeRealtime
from realtime_harness import logs
from realtime_harness import tools as tools_
from test_call_e2e import Phone, serving
from test_operator_items import _put
from test_operator_items import serving as serving_op

# what the caller and the model said and what the tools returned in these calls: none of it is in a log line
WORDS = ("Where is my order", "has shipped", "Hello", "Checking both", "Paris is clear", "A1", "weather and my order",
         "Lisbon: sunny")


@pytest.fixture
def lines():
    out: list[str] = []
    yield lambda level=None: (logs.setup(level, sink=lambda m: out.append(str(m))), out)[1]
    logger.remove()
    logger.add(sys.stderr)
    logging.root.handlers.clear()


def _ours(out: list[str], name: str) -> list[str]:
    return [o.strip() for o in out if f" - {name} " in o]


def _items(fake: FakeRealtime) -> list[dict]:
    return [i for s in fake.sessions for i in s["items"]]


def _said(fake: FakeRealtime, words: str) -> int:
    return sum(1 for i in _items(fake) if i.get("role") == "assistant" and words in json.dumps(i.get("content") or []))


def _outputs(fake: FakeRealtime) -> int:
    return sum(1 for i in _items(fake) if i.get("type") == "function_call_output")


def _read_after(fake: FakeRealtime) -> bool:
    """Whether a response began with every tool result in the conversation it read."""
    outs = {i["id"] for i in _items(fake) if i.get("type") == "function_call_output"}
    return bool(outs) and all(any(o in b for s in fake.sessions for b in s["began"]) for o in outs)


def _calls(fake: FakeRealtime) -> int:
    return sum(1 for i in _items(fake) if i.get("type") == "function_call")


async def _until(cond, timeout: float = 10.0) -> bool:
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > end:
            return False
        await asyncio.sleep(0.02)
    return True


ANSWER_SETTLED_S = 3.5          # past the harness's grace and the caller's turn chance: an answer it would ask for has begun


# ── the ways a result went unanswered ─────────────────────────────────────────────────────────────────────────────────

def test_a_result_that_came_after_its_answer_began_and_while_the_model_still_spoke_is_answered(mcp_url, lines):
    """The field case. One response calls two tools and then speaks at length. The first result's answer is asked for and
    begins; the second result comes after it began, while the first response's audio still plays. Pipecat's assistant
    aggregator defers its ask for the second (the bot is speaking), and the start of that answer's spoken item, which
    reaches the aggregator right behind the result, clears the deferred ask. That answer never read the second result,
    and nothing asked again."""
    out = lines()

    async def go():
        fake = FakeRealtime(["Hello?", "What is the weather and my order?"], tool_delay=0.8, tone_s=3.0, say_delay=1.5)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await asyncio.sleep(3.5)                            # its audio played; the call has its context
            await p.say()
            assert await _until(lambda: _outputs(fake) == 2)
            answered = await _until(lambda: _read_after(fake), 14)
            await asyncio.sleep(ANSWER_SETTLED_S)               # and no other answer follows
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    order = next(i for i in _items(fake) if i.get("type") == "function_call_output" and "shipped" in str(i.get("output")))
    began = fake.sessions[0]["began"]
    assert len(began) >= 3 and order["id"] not in began[2]        # the first result's answer began before the second was in
    assert answered, [len(b) for b in began]
    assert len(began) == 4                                          # the second result's answer, once
    assert rec["answered_by_harness"] == 1
    results = _ours(out, "call.tool_result")
    assert [r.split("answered_by=")[1].split(" ")[0] for r in results] == ["response", "rth"], results
    assert all(" ms=" in r and " wait_ms=" in r for r in results)
    assert int(results[1].split(" ms=")[1].split(" ")[0]) >= 700           # the order's tool took its 0.8 s
    responses = _ours(out, "call.response")
    assert sum(" event=created " in r for r in responses) == sum(" event=done " in r for r in responses) == 4, responses
    assert not _ours(out, "call.tool_result_unanswered")
    text = "".join(out)
    assert not [w for w in WORDS if w in text]


@pytest.mark.parametrize("speaks", [True, False], ids=["speaking", "silent-at-first"])
def test_a_result_that_came_while_the_model_answered_a_new_question_gets_its_own_answer_after_that_one(mcp_url, lines, speaks):
    """The second field case. While a tool runs, the caller asks a new question; the provider's own turn detection begins
    the answer to it, and the tool's result comes while that answer is under way (its response.created came before the
    result's ack). That answer never read the result, so it is not its answer: the result gets its own response after that
    one ends, once."""
    out = lines()

    async def go():
        fake = FakeRealtime(["Where is my order?", "Which city did I ask about?"], tool_delay=1.0,
                            **({"slow": [3.0]} if speaks else {"say_delay": 2.5}))
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()                                       # the new question, answered by the provider on its own
            assert await _until(lambda: _outputs(fake) == 1)
            answered = await _until(lambda: _read_after(fake), 12)
            await asyncio.sleep(ANSWER_SETTLED_S)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    (output,) = [i for i in _items(fake) if i.get("type") == "function_call_output"]
    began = fake.sessions[0]["began"]
    assert answered and len(began) == 3, [len(b) for b in began]      # the call, the question's answer, the result's
    assert output["id"] not in began[1] and output["id"] in began[2]
    ours = [o.strip() for o in out if " - call.response " in o or " - call.tool_result " in o]
    (result,) = [n for n, o in enumerate(ours) if "call.tool_result " in o]
    done = [n for n, o in enumerate(ours) if " event=done " in o]
    assert len(done) >= 2 and result > done[1], ours                  # taken in only after the question's answer ended
    assert not [w for w in WORDS if w in "".join(out)]


def test_a_result_acked_while_a_new_question_is_answered_is_answered_at_its_end_though_pipecat_takes_the_caller_for_speaking(
        mcp_url, lines, monkeypatch):
    """The second field case, as the records show it. The caller's barge-in brought one interruption more than it ends,
    and Pipecat's assistant aggregator still took the caller for speaking when the tool's result reached it: it holds its
    ask while the caller speaks, so it never asked. The result was acked while the provider's own answer to the caller's
    new question was being made (its response.created came before the ack): that answer never read it. The provider says
    the caller stopped speaking, so the result is asked for at that answer's end, at once."""
    from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
    real = LLMAssistantAggregator._handle_function_call_result

    async def after_an_extra_interruption(self, frame):
        self._user_speaking = True          # what the extra interruption of the barge-in leaves: no release follows
        await real(self, frame)
    monkeypatch.setattr(LLMAssistantAggregator, "_handle_function_call_result", after_an_extra_interruption)
    out = lines()

    async def go():
        fake = FakeRealtime(["Where is my order?", "Which city did I ask about?"], tool_delay=1.0, say_delay=2.5)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()                                       # the new question, answered by the provider on its own
            assert await _until(lambda: _outputs(fake) == 1)
            answered = await _until(lambda: _read_after(fake), 12)
            await asyncio.sleep(ANSWER_SETTLED_S)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    (output,) = [i for i in _items(fake) if i.get("type") == "function_call_output"]
    began = fake.sessions[0]["began"]
    assert answered and len(began) == 3, [len(b) for b in began]
    assert output["id"] not in began[1] and output["id"] in began[2]
    (result,) = _ours(out, "call.tool_result")
    assert " answered_by=rth " in result and rec["answered_by_harness"] == 1
    assert not _ours(out, "call.answer_asked")                       # asked at the answer's end, not by the idle watch
    assert not [w for w in WORDS if w in "".join(out)]


def test_a_result_whose_ask_is_the_first_context_the_service_sees_is_answered(mcp_url):
    """The model calls a fast tool and then speaks, in the call's first turn. The result's answer request reaches the
    realtime service before the caller's own turn has given it a context, and the harness's rule for the first context (it
    comes with the caller's first words, which the provider answers on its own) took it in and asked for nothing."""
    async def go():
        fake = FakeRealtime(["Tell me the weather while you talk."], tone_s=2.0, say_delay=0.1)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            answered = await _until(lambda: _read_after(fake), 10)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    assert _calls(fake) == 1 and answered, [len(b) for b in fake.sessions[0]["began"]]


def test_a_result_that_came_while_the_model_spoke_is_answered_after_a_start_of_speech_that_came_to_nothing(mcp_url):
    """(a) The result comes while an answer is still being given, so its own answer is owed; then a sound is taken for the
    caller's speech, which comes to nothing: no turn, no response. The result is still answered."""
    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?", None], tool_delay=1.0, slow=[2.4])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()                                       # the model calls order_status, which takes a second
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()                                       # "Hello?", answered slowly: under way when the result comes
            assert await _until(lambda: _outputs(fake) == 1)
            await p.say()                                       # a sound that comes to nothing
            answered = await _until(lambda: _read_after(fake), 10)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    assert fake.sessions[0].get("false_starts") == 1
    assert answered, [i.get("type") for i in _items(fake)]


def test_a_result_whose_held_ask_a_start_of_speech_cleared_is_answered(mcp_url):
    """(a) The result comes while an answer has begun and says nothing yet, so Pipecat holds its ask for that answer's end;
    then a sound is taken for the caller's speech, which clears the held ask, and comes to nothing."""
    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?", None], tool_delay=1.0, say_delay=2.5)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()                                       # "Hello?": its answer begins, and is silent for a while
            assert await _until(lambda: _outputs(fake) == 1)
            await asyncio.sleep(0.2)
            await p.say()                                       # a sound that comes to nothing
            answered = await _until(lambda: _read_after(fake), 12)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    assert fake.sessions[0].get("false_starts") == 1
    assert answered, [len(b) for b in fake.sessions[0]["began"]]


def test_a_result_the_provider_had_after_a_response_began_is_answered_by_another(mcp_url):
    """(b) A response begins after the result was sent and before the provider had it: that response did not read it."""
    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?"], tool_delay=0.3, ack_delay=1.5)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: any(m.get("type") == "conversation.item.create"
                                            and m["item"].get("type") == "function_call_output" for m in fake.sessions[0]["sent"]))
            await p.say()                                       # answered before the provider has the result
            answered = await _until(lambda: _said(fake, "has shipped") == 1, 10)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    hello = next(n for n, i in enumerate(_items(fake)) if i.get("role") == "assistant")
    assert hello < next(n for n, i in enumerate(_items(fake)) if i.get("type") == "function_call_output")
    assert answered


def test_a_result_is_answered_while_a_sibling_call_never_settles(mcp_url, monkeypatch):
    """(c) Two calls in one response; one never settles. The other's result is answered without it."""
    real = tools_.ToolExecutor.call
    never = asyncio.Event()

    async def call(self, name, arguments, call_id=None):
        if "Lisbon" in json.dumps(arguments):
            await never.wait()
        return await real(self, name, arguments, call_id)
    monkeypatch.setattr(tools_.ToolExecutor, "call", call)

    async def go():
        fake = FakeRealtime(["What is the weather in both cities?"])
        async with serving(mcp_url, fake, tool_timeout_seconds=30) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            answered = await _until(lambda: _said(fake, "Paris is clear") == 1, 6)
            never.set()
            rec = await p.hang_up()
        return answered, fake
    answered, fake = asyncio.run(go())
    assert _calls(fake) == 2 and answered


def test_a_result_owed_when_the_connection_is_replaced_is_answered_on_the_new_one(mcp_url):
    """The result comes while an answer is under way; the provider's connection goes before that answer ends."""
    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?"], tool_delay=1.0, slow=[3.0], drop_on_output=True)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()
            answered = await _until(lambda: _said(fake, "has shipped") == 1, 12)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    assert fake.connections == 2
    assert answered, [[i.get("type") for i in s["items"]] for s in fake.sessions]


def test_a_result_owed_when_typed_words_cut_in_is_answered(mcp_url):
    """The result comes while an answer is under way, and the caller's typed words cut that answer off."""
    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?"], tool_delay=1.0, slow=[3.0])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()
            assert await _until(lambda: _outputs(fake) == 1)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Never mind."}))
            answered = await _until(lambda: _read_after(fake), 10)
            rec = await p.hang_up()
        return answered, fake, rec
    answered, fake, rec = asyncio.run(go())
    assert answered, [i.get("type") for i in _items(fake)]


def test_an_operator_result_owed_when_the_connection_is_replaced_is_answered_on_the_new_one(mcp_url):
    """An operator's result (respond) comes while an answer is under way, and the provider's connection goes before that
    answer ends: the answer asked for at its end went with it."""
    async def go():
        fake = FakeRealtime(["Hello?"], slow=[3.0], drop_on_output=True)
        async with serving_op(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: len(fake.sessions[0]["began"]) == 1)
            r = await _put(c, p.id, tool="research", text="Lisbon: sunny, 24 degrees.")
            answered = await _until(lambda: fake.connections == 2 and len(fake.sessions[1]["began"]) >= 1, 12)
            rec = await p.hang_up()
        return answered, fake, r, rec
    answered, fake, r, rec = asyncio.run(go())
    assert r.status_code == 200 and fake.connections == 2
    assert answered, [len(s["began"]) for s in fake.sessions]


# ── what the harness says of it ───────────────────────────────────────────────────────────────────────────────────────

def test_a_result_pipecat_asks_for_is_answered_once_by_that_response_and_the_harness_asks_for_nothing(mcp_url, lines):
    out = lines()

    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"])
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await asyncio.sleep(ANSWER_SETTLED_S)
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert len(fake.sessions[0]["began"]) == 2 and rec["answered_by_harness"] == 0
    (result,) = _ours(out, "call.tool_result")
    assert " answered_by=response " in result and not _ours(out, "call.answer_asked")
    assert not [w for w in WORDS if w in "".join(out)]


def test_a_result_still_owed_when_the_call_ends_is_counted(mcp_url, lines):
    out = lines()

    async def go():
        fake = FakeRealtime(["Where is my order?", "Hello?"], tool_delay=0.5, say_delay=4.0)
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            assert await _until(lambda: _calls(fake) == 1)
            await p.say()                                       # its answer begins and says nothing for a while
            assert await _until(lambda: _outputs(fake) == 1)
            rec = await p.hang_up()                             # before that answer ends
        return rec
    rec = asyncio.run(go())
    (left,) = _ours(out, "call.tool_result_unanswered")
    assert left.endswith(f"call.tool_result_unanswered sid={rec['id']} count=1")
    assert not [w for w in WORDS if w in "".join(out)]
