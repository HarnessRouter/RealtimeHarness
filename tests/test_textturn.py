"""A text turn says which model ran it.

On Azure a request names a deployment, and the provider's own `session.created` names the model
behind it. A server that runs this harness one turn per process has no other place to read the
served model from, so the turn's result carries it: what the provider said, never what was asked
for, and empty when the provider named none.
"""
import asyncio
import json

from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.credentials import Connection
from realtime_harness.textturn import Listener, run_text_turn
from realtime_harness.tools import ToolExecutor

from fake_provider import NO_ROOM, OVER_WINDOW, TOO_LARGE, FakeRealtime

from realtime_harness import call

ASKED = "my-deployment"


async def _turn(fake: FakeRealtime, text: str = "Hello", mcp_url: str = "", max_step: int | None = None):
    url = await fake.start()
    executor = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", mcp_url)] if mcp_url else []))
    await executor.open()
    try:
        return await run_text_turn(Connection(url=url, headers={}, model=ASKED, ref={}), instructions="Be brief.",
                                   executor=executor, history=[], text=text, listener=Listener(),
                                   cancelled=asyncio.Event(), max_step=max_step)
    finally:
        await executor.close()
        await fake.stop()


def test_the_result_names_the_model_the_provider_said_it_is_running():
    result = asyncio.run(_turn(FakeRealtime([], model="gpt-realtime-2.1-2026-10-01")))
    assert result.status == "completed"
    assert result.model == "gpt-realtime-2.1-2026-10-01"
    assert result.model != ASKED


def test_a_provider_that_names_no_model_leaves_it_empty_rather_than_the_one_asked_for():
    result = asyncio.run(_turn(FakeRealtime([])))
    assert result.status == "completed"
    assert result.model == ""


def test_a_turn_the_provider_fails_still_names_the_model():
    result = asyncio.run(_turn(FakeRealtime([], refuse_after=0, model="gpt-realtime-2.1-2026-10-01")))
    assert result.status == "failed" and result.error["code"] == "provider_error"
    assert result.model == "gpt-realtime-2.1-2026-10-01"


def test_a_message_longer_than_the_model_can_read_fails_with_the_providers_reason_and_is_never_answered_in_part():
    """Left to itself the provider drops the oldest of what does not fit and answers from the rest, as if it had read it."""
    long = "A line of the document. " * 500
    over = asyncio.run(_turn(FakeRealtime([], window=10_000), long))
    assert over.status == "failed" and over.error["code"] == "provider_error" and OVER_WINDOW in over.error["message"]
    assert over.output == []
    fake = FakeRealtime([], window=len(long))
    assert asyncio.run(_turn(fake, long)).status == "completed"
    assert fake.sessions[0]["items"][0]["content"][0]["text"] == long                    # what fits is read whole


def test_a_typed_turn_waits_for_room_and_says_so_when_there_is_none(monkeypatch):
    """The provider counts tokens by the minute for everyone: a turn it had no room for just now is asked for again. One too
    large for a whole minute never gets any, so it fails at once."""
    monkeypatch.setattr(call, "ROOM_WAITS_S", (0.01, 0.01))
    fake = FakeRealtime([], no_room=2)
    assert asyncio.run(_turn(fake)).status == "completed" and fake.sessions[0]["creates"] == 3
    full = FakeRealtime([], no_room=9)
    none = asyncio.run(_turn(full))
    assert none.status == "failed" and NO_ROOM in none.error["message"] and full.sessions[0]["creates"] == 3
    large = FakeRealtime([], no_room=9, no_room_says=TOO_LARGE)
    never = asyncio.run(_turn(large))
    assert never.status == "failed" and TOO_LARGE in never.error["message"] and large.sessions[0]["creates"] == 1


def test_a_typed_turns_usage_carries_the_image_tokens_the_provider_reported():
    details = {"text_tokens": 40, "image_tokens": 60, "cached_tokens": 40,
               "cached_tokens_details": {"text_tokens": 8, "image_tokens": 32}}
    u = asyncio.run(_turn(FakeRealtime([], input_details=details))).usage
    assert u["input_tokens"] == 100 and u["cache_read_tokens"] == 40
    assert u["input_image_tokens"] == 60 and u["cache_read_image_tokens"] == 32
    plain = asyncio.run(_turn(FakeRealtime([]))).usage                      # no image reported: no key
    assert plain["input_tokens"] == 100 and not set(plain) & {"input_image_tokens", "cache_read_image_tokens"}


# ── the step budget ─────────────────────────────────────────────────────────────────────────────
CHAIN = "What is the weather in Paris, Lisbon and Tokyo?"          # three rounds: the provider asks one city a response


def _rounds(result) -> list[str]:
    """The cities whose call was answered: a round is a call AND its answer, both items this harness made."""
    answered = {i["call_id"] for i in result.output if i["type"] == "function_call_output"}
    return [json.loads(i["arguments"])["city"] for i in result.output if i["type"] == "function_call" and i["call_id"] in answered]


def _asked(result) -> list[str]:
    return [json.loads(i["arguments"])["city"] for i in result.output if i["type"] == "function_call"]


def test_a_budget_of_one_runs_one_round_and_stops_the_turn_when_the_model_asks_for_another(mcp_url):
    """Tasks §1.1: a server stops a task "at or after the budget". The budget was checked before the calls it
    counted had run, so a budget of one ran no tool at all, and a client could not tell a bounded turn from one
    whose tools never worked."""
    result = asyncio.run(_turn(FakeRealtime([]), CHAIN, mcp_url, max_step=1))
    assert result.status == "incomplete"
    assert _rounds(result) == ["Paris"]                              # the one round the budget allows ran
    assert _asked(result) == ["Paris", "Lisbon"]                     # the model asked for a second, which did not
    assert not [i for i in result.output if i["type"] == "message"]  # and nothing was said as if the work were done


def test_a_budget_of_two_runs_two_rounds(mcp_url):
    result = asyncio.run(_turn(FakeRealtime([]), CHAIN, mcp_url, max_step=2))
    assert result.status == "incomplete" and _rounds(result) == ["Paris", "Lisbon"] and _asked(result)[-1] == "Tokyo"


def test_work_that_fits_the_budget_exactly_is_completed_not_cut(mcp_url):
    result = asyncio.run(_turn(FakeRealtime([]), CHAIN, mcp_url, max_step=3))
    assert result.status == "completed" and _rounds(result) == ["Paris", "Lisbon", "Tokyo"]
    assert [i for i in result.output if i["type"] == "message"]      # the model answered from the last result


def test_with_no_budget_the_chain_runs_to_its_end(mcp_url):
    result = asyncio.run(_turn(FakeRealtime([]), CHAIN, mcp_url))
    assert result.status == "completed" and _rounds(result) == ["Paris", "Lisbon", "Tokyo"]


def test_a_turn_that_calls_no_tool_is_completed_whatever_the_budget(mcp_url):
    result = asyncio.run(_turn(FakeRealtime([]), "Hello", mcp_url, max_step=1))
    assert result.status == "completed" and _asked(result) == []
