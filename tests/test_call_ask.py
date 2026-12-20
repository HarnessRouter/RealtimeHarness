"""A question on the caller's screen during a call (realtime_harness/ask.py): the tool shows it and returns at once, the
voice goes on, a tapped answer is checked and reaches the model as the caller's words, and a harness whose owner turned
questions off offers no such tool."""
import asyncio
import json

import pytest

from fake_provider import FakeRealtime
from test_call_e2e import Phone, serving

from realtime_harness import ask
from realtime_harness.call import call_instructions
from realtime_harness.config import HarnessConfig


def _of(p: Phone, t: str) -> list[dict]:
    return [e for e in p.events if e["type"] == t]


async def _tap(p: Phone, **answer) -> None:
    await p.ws.send(json.dumps({"type": "realtime.input_response", **answer}))


def test_a_question_goes_on_the_screen_the_call_goes_on_and_a_tap_answers_it(mcp_url):
    async def go():
        fake = FakeRealtime(["Please ask me which city."])
        async with serving(mcp_url, fake, ask_user=True) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.input_request")
            item = _of(p, "realtime.input_request")[0]["item"]
            await _tap(p, input_request_id=item["id"], answer="lisbon")
            await p.until("realtime.input_response.done")
            await p.answers(2)
            return p, item, fake, await p.hang_up()
    p, item, fake, rec = asyncio.run(go())
    assert item["id"].startswith("inreq_") and item["kind"] == "choice" and item["prompt"] == "Which city?"
    assert item["options"] == [{"id": "paris", "label": "Paris", "description": "The capital"},
                               {"id": "lisbon", "label": "Lisbon"}]
    assert item["allow_other"] is True and "multiple" not in item
    first, second = rec["responses"][0], rec["responses"][1]
    # the tool returned at once, and the voice said so: the call never waited on the caller
    assert [i["type"] for i in first["output"]] == ["function_call", "function_call_output", "message"]
    assert json.loads(first["output"][1]["output"])["status"] == "shown"
    assert p.said(first) == "Pick one on your screen, or just tell me."
    done = _of(p, "realtime.input_response.done")[0]
    assert done["input_request_id"] == item["id"] and done["told"].endswith(": Lisbon")
    # the tap is the caller's words: the next turn's input, and the model's answer to it
    assert second["input"][0]["content"][0]["text"] == done["told"]
    assert p.said(second) == "Noted: Lisbon"
    assert "ask_user" in fake.sessions[0]["tools"] and ask.INSTRUCTION in fake.sessions[0]["instructions"]


def test_an_answer_that_does_not_fit_is_refused_and_the_question_stands(mcp_url):
    async def go():
        fake = FakeRealtime(["Please ask me which city."])
        async with serving(mcp_url, fake, ask_user=True) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.input_request")
            item = _of(p, "realtime.input_request")[0]["item"]
            await _tap(p, input_request_id=item["id"], answer=["paris", "lisbon"])     # two on a single choice
            await _tap(p, input_request_id="inreq_other", answer="paris")             # a question that is not there
            await _tap(p, input_request_id=item["id"])                                # no answer at all
            await p.until("realtime.input_response.refused", n=3)
            await _tap(p, input_request_id=item["id"], answer="Porto, if it has a beach")
            await p.until("realtime.input_response.done")
            await _tap(p, input_request_id=item["id"], answer="paris")                # answered once only
            await p.until("realtime.input_response.refused", n=4)
            await p.answers(2)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    refused = _of(p, "realtime.input_response.refused")
    assert [r["param"] for r in refused] == ["answer", "input_request_id", "answer", "input_request_id"]
    assert all(r["code"] == "input_response_invalid" for r in refused)
    assert '(in their own words) "Porto, if it has a beach"' in _of(p, "realtime.input_response.done")[0]["told"]
    assert len(rec["responses"]) == 2


def test_a_set_of_questions_takes_answers_and_skips(mcp_url):
    async def go():
        fake = FakeRealtime(["Please ask me two things."])
        async with serving(mcp_url, fake, ask_user=True) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.until("realtime.input_request")
            item = _of(p, "realtime.input_request")[0]["item"]
            await _tap(p, input_request_id=item["id"], answers={"q1": "paris", "q2": 30})    # 30 nights: out of range
            await _tap(p, input_request_id=item["id"], answers={"q9": "paris"})
            await p.until("realtime.input_response.refused", n=2)
            await _tap(p, input_request_id=item["id"], answers={"q1": "paris"})              # the nights skipped
            await p.until("realtime.input_response.done")
            await p.answers(2)
            return p, item, await p.hang_up()
    p, item, rec = asyncio.run(go())
    assert item["kind"] == "form" and item["title"] == "Trip" and [q["id"] for q in item["questions"]] == ["q1", "q2"]
    assert item["questions"][1] == {"id": "q2", "kind": "number", "prompt": "How many nights?", "min": 1, "max": 14}
    assert [r["param"] for r in _of(p, "realtime.input_response.refused")] == ["answers.q2", "answers"]
    told = _of(p, "realtime.input_response.done")[0]["told"]
    assert told.splitlines()[1:] == ["1. Which city? Paris", "2. How many nights? (skipped)"]


def test_a_harness_with_questions_off_offers_no_tool_and_takes_no_answer(mcp_url):
    async def go():
        fake = FakeRealtime(["Please ask me which city."])
        async with serving(mcp_url, fake, ask_user=False) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await _tap(p, input_request_id="inreq_x", answer="paris")
            return p, fake, await p.hang_up()
    p, fake, rec = asyncio.run(go())
    assert "ask_user" not in fake.sessions[0]["tools"] and ask.INSTRUCTION not in fake.sessions[0]["instructions"]
    # no question on the screen: the model answered in words, and took no tool
    assert not _of(p, "realtime.input_request") and [i["type"] for i in rec["responses"][0]["output"]] == ["message"]
    assert p.events[-1]["ignored_device_events"] == 1


def test_questions_on_the_screen_are_off_unless_the_harness_turns_them_on():
    """The question is an event the caller's app has to show; an app that does not know it would hear "pick one on your
    screen" with nothing there. So a harness that says nothing offers no such tool."""
    assert HarnessConfig.from_dict({"id": "h"}).ask_user is False
    assert HarnessConfig(id="h", name="H").ask_user is False
    for off in (False, "false", "False", "off", "0", "no", None, ""):
        assert HarnessConfig.from_dict({"id": "h", "ask_user": off}).ask_user is False
    for on in (True, "true", "True", "on", "1", "yes"):
        assert HarnessConfig.from_dict({"id": "h", "ask_user": on}).ask_user is True


def test_the_instruction_line_is_there_only_when_the_call_can_ask():
    assert ask.INSTRUCTION in call_instructions("Be brief.", True, True)
    assert ask.INSTRUCTION not in (call_instructions("Be brief.", True, False) or "")


@pytest.mark.parametrize("args,why", [
    ({"question": "Your key?", "kind": "secret"}, "secret"),
    ({"question": "Which?", "options": ["Only one"]}, "two options"),
    ({"question": "  "}, "no question"),
    ({"question": "How many?", "kind": "number", "min": 5, "max": 1}, "min is above max"),
    ({"question": "Which?", "description": "x" * 1_000_000}, "at most 1,000,000"),
    ({"question": "What?", "kind": "essay"}, "kind is one of"),
])
def test_questions_a_call_cannot_put(args, why):
    with pytest.raises(ask.Refused, match=why):
        ask.question_of(args)


def test_the_question_is_made_as_a_task_makes_it():
    one = ask.question_of({"title": "Setup", "questions": [{"question": "Go ahead?", "kind": "confirm"}]})
    assert one == {"kind": "confirm", "prompt": "Go ahead?", "title": "Setup",
                   "options": [{"id": "yes", "label": "Yes"}, {"id": "no", "label": "No"}]}
    many = ask.question_of({"question": "Which?", "options": ["A b", "A-b", "C"], "multiSelect": True, "allow_other": False})
    assert [o["id"] for o in many["options"]] == ["a_b", "a_b_2", "c"] and many["multiple"] is True
    assert "allow_other" not in many
    assert ask.question_of({"question": "Anything else?"})["kind"] == "free_text"


def test_answers_are_checked_by_kind():
    q = ask.CallQuestions()
    item, _ = q.ask({"question": "Which?", "options": ["Red", "Blue", "Green"], "multiple": True})
    with pytest.raises(ask.Refused, match="own words"):
        q.answer({"input_request_id": item["id"], "answer": ["red", "teal", "mauve"]})
    _, told = q.answer({"input_request_id": item["id"], "answer": ["red", "teal"]})
    assert told.endswith(': Red, (in their own words) "teal"')
    item, _ = q.ask({"question": "How many?", "kind": "number", "min": 1, "max": 5})
    with pytest.raises(ask.Refused, match="not a number"):
        q.answer({"input_request_id": item["id"], "answer": "lots"})
    assert q.answer({"input_request_id": item["id"], "answer": "4.0"})[1].endswith(": 4")
    item, _ = q.ask({"question": "Notes?"})
    assert "skipped" in q.answer({"input_request_id": item["id"], "answer": None})[1]
    first, _ = q.ask({"question": "One?"})
    second, replaced = q.ask({"question": "Two?"})
    assert replaced["id"] == first["id"] and q.pending["id"] == second["id"]
    item, _ = q.ask({"title": "Trip", "questions": [{"question": "Where?"}, {"question": "When?"}]})
    assert "in their own words, not one by one" in q.answer({"input_request_id": item["id"], "answer": "Rome in May"})[1]
    long = "word " * 2000 + "end"                                  # the caller's own words, all of them
    for asked, field in [({"question": "Notes?"}, "answer"), ({"title": "Trip", "questions": [{"question": "Where?"}, {"question": "When?"}]}, "answer")]:
        item, _ = q.ask(asked)
        assert long in q.answer({"input_request_id": item["id"], field: long})[1]


def test_every_text_option_and_question_goes_on_the_screen_whole():
    """Nothing the model asks with is cut or dropped: a long title, header, description, placeholder, prompt, option label
    and option description, past every old cut, and more options and questions than the old counts."""
    long = {k: f"{k} " + "word " * n + "END" for k, n in (("title", 1_000), ("header", 100), ("description", 5_000),
                                                           ("placeholder", 1_000), ("question", 2_000))}
    options = [{"label": f"Option {i} " + "label " * 100 + "END", "description": f"About {i} " + "more " * 200 + "END"}
               for i in range(100)]
    one = ask.question_of({**long, "options": options})
    assert one["title"] == long["title"] and one["prompt"] == long["question"]
    assert all(one[k] == long[k] for k in ("header", "description", "placeholder"))
    assert [(o["label"], o["description"]) for o in one["options"]] == [(o["label"], o["description"]) for o in options]
    assert len({o["id"] for o in one["options"]}) == 100                 # each its own id, the label shown whole
    many = ask.question_of({"title": "Setup", "questions": [{"question": f"Question {i}: " + "why " * 300 + "END"}
                                                             for i in range(40)]})
    assert [q["prompt"] for q in many["questions"]] == [f"Question {i}: " + "why " * 300 + "END" for i in range(40)]
    assert [q["id"] for q in many["questions"]] == [f"q{i + 1}" for i in range(40)]


def test_the_tools_schema_names_no_cut_and_no_count():
    assert "maxItems" not in json.dumps(ask.PARAMETERS) and "40" not in json.dumps(ask.PARAMETERS)
    assert "at most" not in json.dumps(ask.function())


def test_one_bound_on_the_whole_ask_refused_with_its_number():
    just = {"question": "Which?", "description": "x" * (1_000_000 - len(json.dumps({"question": "Which?", "description": ""})))}
    assert len(json.dumps(just, ensure_ascii=False)) == 1_000_000
    assert ask.question_of(just)["description"] == just["description"]                  # at the bound: whole
    over = {**just, "description": just["description"] + "x"}
    with pytest.raises(ask.Refused, match="1,000,001 characters, and a question takes at most 1,000,000") as r:
        ask.question_of(over)
    assert r.value.param == "arguments"
