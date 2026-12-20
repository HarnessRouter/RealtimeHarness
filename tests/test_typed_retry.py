"""A typed turn (`POST /v1/responses`) that fails before anything reached the caller, with nothing billed, for a reason a
new connection may not meet (the provider could not be reached, or failed on its own side), is asked once more on a new
connection, on the second of two upstreams when an operator handed two. Never once anything was streamed, a tool ran, or
the provider counted tokens; never for a timeout, a caller's cancel, a full context or a request the provider refused.
The response says so: `attempts`, and `first_attempt_error` {type, code, param}, never the provider's words. And the
same for a call's answer the provider failed on its own side before it began: asked for once more. Every step of a typed
turn is a `turn.*` log line of codes and numbers."""
import asyncio
import json
import logging
import sys
import types

import httpx
import pytest
from fastapi.testclient import TestClient
from loguru import logger

from fake_gemini import FakeGemini
from fake_live import FakeBrain, FakeLive
from fake_provider import SERVER_FAILED, FakeRealtime
from realtime_harness import logs
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.textturn import TurnResult
from realtime_harness.uhp import Server, create_app
from test_call_e2e import H as DEVICE
from test_call_e2e import Phone
from test_call_e2e import serving as serving_call
from test_finished_turns import H, HOP, MODEL, UPSTREAM, Minted, op
from test_finished_turns import serving as serving_turns

WEATHER = "What is the weather in Paris?"


@pytest.fixture
def lines():
    out: list[str] = []
    yield lambda level=None: (logs.setup(level, sink=lambda m: out.append(str(m))), out)[1]
    logger.remove()
    logger.add(sys.stderr)
    logging.root.handlers.clear()


def _desk(mcp_url: str) -> HarnessConfig:
    return HarnessConfig(id="desk", name="Desk", instructions="Be brief.", mcp_servers=[McpServer("fx", mcp_url)])


async def _own(fake: FakeRealtime, monkeypatch, mcp_url: str, **body) -> dict:
    """A typed turn on the server's own credentials."""
    async with serving_turns(fake, monkeypatch, harnesses=[_desk(mcp_url)]) as (c, server, _):
        return (await c.post("/v1/responses", headers=H, json={"input": "Hello", "model": MODEL, **body})).json()


# ── the realtime wire ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_turn_the_provider_fails_on_its_own_side_before_answering_is_asked_once_more_on_a_new_connection(mcp_url, monkeypatch):
    fake = FakeRealtime([], server_fail=1)
    t = asyncio.run(_own(fake, monkeypatch, mcp_url))
    assert t["status"] == "completed" and t["attempts"] == 2, t
    assert t["first_attempt_error"] == {"type": "server_error", "code": "server_error", "param": None}
    assert SERVER_FAILED not in json.dumps(t)                            # codes only, never the provider's words
    assert fake.connections == 2 and fake.asked == 2                     # a new connection, and the turn asked again
    assert t["output"][-1]["content"][0]["text"] == "Hello."


def test_a_turn_that_needs_no_retry_says_one_attempt(mcp_url, monkeypatch):
    fake = FakeRealtime([])
    t = asyncio.run(_own(fake, monkeypatch, mcp_url))
    assert (t["status"], t["attempts"], t["first_attempt_error"]) == ("completed", 1, None)
    assert fake.connections == 1


def test_a_second_upstream_carries_the_retry_and_both_are_forgotten(mcp_url, monkeypatch):
    async def go():
        async with serving_turns(FakeRealtime([]), monkeypatch) as (c, server, _):
            body = op(upstream=[{**UPSTREAM, "token": "refuse"}, {**UPSTREAM, "token": "second-token"}])
            return (await c.post("/v1/responses", headers=HOP, json=body)).json()
    t = asyncio.run(go())
    assert t["status"] == "completed" and t["attempts"] == 2, t
    assert t["first_attempt_error"] == {"type": "harness_error", "code": "provider_unavailable", "param": None}
    first, second = Minted.made
    assert first._token == second._token == ""                          # forgotten when the turn ended
    assert "second-token" not in json.dumps(t) and "refuse" not in json.dumps(t)


def test_one_upstream_carries_its_retry_on_a_new_connection(mcp_url, monkeypatch):
    async def go():
        fake = FakeRealtime([], server_fail=1)
        async with serving_turns(fake, monkeypatch) as (c, server, _):
            return fake, (await c.post("/v1/responses", headers=HOP, json=op())).json()
    fake, t = asyncio.run(go())
    assert t["status"] == "completed" and t["attempts"] == 2 and fake.connections == 2
    (only,) = Minted.made
    assert only._token == ""


def test_a_turn_that_fails_again_is_failed_after_two_attempts(mcp_url, monkeypatch):
    fake = FakeRealtime([], server_fail=2)
    t = asyncio.run(_own(fake, monkeypatch, mcp_url))
    assert t["status"] == "failed" and t["attempts"] == 2 and fake.connections == 2
    assert t["error"]["code"] == "provider_error" and t["first_attempt_error"]["code"] == "server_error"


@pytest.mark.parametrize("case", ["streamed-and-a-tool-ran", "billed", "refused", "context-full", "timeout"])
def test_never_after_anything_reached_the_caller_was_billed_or_for_the_requests_own_fault(mcp_url, monkeypatch, case):
    fake = {"streamed-and-a-tool-ran": FakeRealtime([], server_fail=1, server_fail_from=1),
            "billed": FakeRealtime([], server_fail=1, server_fail_usage=True),
            "refused": FakeRealtime([], refuse_after=0),
            "context-full": FakeRealtime([], window=100),
            "timeout": FakeRealtime([], say_delay=3.0)}[case]
    body = {"streamed-and-a-tool-ran": {"input": WEATHER}, "context-full": {"input": "word " * 100},
            "timeout": {"timeout_seconds": 0.5}}.get(case, {})
    t = asyncio.run(_own(fake, monkeypatch, mcp_url, **body))
    assert t["status"] == ("incomplete" if case == "timeout" else "failed"), t
    assert (t["attempts"], t["first_attempt_error"]) == (1, None) and fake.connections == 1
    if case == "streamed-and-a-tool-ran":
        assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output"]


def test_the_rule_one_condition_at_a_time():
    """Each condition alone keeps a failed first attempt from being asked again."""
    def again(retry=True, status="failed", usage=None, output=(), streamed=(), attempts=1, cancelled=False):
        task = types.SimpleNamespace(attempts=attempts, cancelled=asyncio.Event(), output=list(streamed))
        if cancelled:
            task.cancelled.set()
        result = TurnResult(status=status, output=list(output), usage=usage,
                            error={"code": "provider_error", "message": "x", "retry": retry})
        return Server._again(task, result)
    assert again()
    assert again(usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})     # a zero count bills nothing
    assert not again(retry=False)                                     # the path said a new connection would meet it too
    assert not again(status="incomplete")
    assert not again(usage={"input_tokens": 12})                      # billed
    assert not again(usage={"total_tokens": 1})
    assert not again(streamed=[{"type": "message"}])                  # it reached the caller
    assert not again(output=[{"type": "function_call"}])              # a tool was asked for
    assert not again(attempts=2)                                      # once
    assert not again(cancelled=True)


def test_a_cancelled_turn_is_not_asked_again(mcp_url, monkeypatch):
    async def go():
        fake = FakeRealtime([], say_delay=1.0)
        async with serving_turns(fake, monkeypatch, harnesses=[_desk(mcp_url)]) as (c, server, _):
            t = (await c.post("/v1/responses", headers=H, json={"input": "Hello", "model": MODEL, "background": True})).json()
            while not fake.speaking:
                await asyncio.sleep(0.01)
            await c.post(f"/v1/responses/{t['id']}/cancel", headers=H)
            for _ in range(200):
                t = (await c.get(f"/v1/responses/{t['id']}", headers=H)).json()
                if t["status"] != "in_progress":
                    break
                await asyncio.sleep(0.05)
            return fake, t
    fake, t = asyncio.run(go())
    assert t["status"] == "cancelled" and t["attempts"] == 1 and fake.connections == 1


# ── the upstream an operator hands a turn ─────────────────────────────────────────────────────────────────────────────

BAD_LISTS = {"empty": [], "three": [UPSTREAM, UPSTREAM, UPSTREAM], "not-an-object": [UPSTREAM, "x"],
             "not-http": [UPSTREAM, {"url": "ftp://gw.example/x", "token": "t"}], "no-token": [{"url": UPSTREAM["url"]}]}


def test_a_turns_upstream_list_is_one_or_two_objects_of_the_same_shape(monkeypatch):
    async def go():
        async with serving_turns(FakeRealtime([]), monkeypatch) as (c, server, _):
            one = await c.post("/v1/responses", headers=HOP, json=op(upstream=[UPSTREAM]))
            two = await c.post("/v1/responses", headers=HOP, json=op(upstream=[UPSTREAM, {**UPSTREAM, "token": "t2"}]))
            bad = {k: await c.post("/v1/responses", headers=HOP, json=op(upstream=v)) for k, v in BAD_LISTS.items()}
            return one, two, bad, len(server.tasks)
    one, two, bad, tasks = asyncio.run(go())
    assert one.status_code == two.status_code == 200, (one.text, two.text)
    assert one.json()["status"] == two.json()["status"] == "completed" and one.json()["attempts"] == 1
    for k, r in bad.items():
        assert r.status_code == 400 and r.json()["error"]["param"] == "upstream", (k, r.text)
    assert tasks == 2                                                   # a refused list runs nothing


def test_a_call_takes_one_upstream_object_and_never_a_list():
    server = Server([], None, set(), operator_keys={"operator-key"})
    r = TestClient(create_app(server)).post("/v1/realtime/sessions", headers=HOP,
                                            json={"harness": {"id": "neo"}, "upstream": [UPSTREAM]})
    assert r.status_code == 400 and r.json()["error"]["param"] == "upstream"
    assert "text turn" in r.json()["error"]["message"] and server.calls == {}


# ── a GPT-Live harness's typed turn: its brain ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("status, again", [(503, True), (429, True), (400, False)])
def test_a_brain_request_that_fails_with_a_server_error_or_no_room_is_asked_again_and_a_refused_one_is_not(
        mcp_url, lines, status, again):
    out = lines()
    from test_live_call import MODEL as LIVE
    from test_live_call import serving as serving_live
    brain = FakeBrain(fail=1, fail_status=status)

    async def go():
        async with serving_live(mcp_url, FakeLive([]), brain) as (base, server, creds):
            async with httpx.AsyncClient(timeout=30) as c:
                return (await c.post(f"{base}/v1/responses", headers=DEVICE, json={"model": LIVE, "input": "Hello"})).json()
    t = asyncio.run(go())
    if again:
        assert t["status"] == "completed" and t["attempts"] == 2 and len(brain.requests) == 2, t
        assert t["first_attempt_error"]["code"] == "provider_error"
        assert t["first_attempt_error"]["type"] == ("server_error" if status == 503 else "rate_limit_error")
    else:
        assert t["status"] == "failed" and t["attempts"] == 1 and len(brain.requests) == 1
    got = [o.strip() for o in out if " - turn." in o]
    assert any("turn.start" in o and "kind=brain" in o for o in got), got
    assert any("turn.connect" in o and f"attempt=1 result=failed code=http_{status}" in o for o in got), got
    assert any("turn.end" in o and f"attempts={2 if again else 1}" in o for o in got), got
    assert "Overloaded" not in "".join(out) and "Hello" not in "".join(out)


# ── Gemini Live ───────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("code, again", [(1011, True), (1007, False)])
def test_a_gemini_connection_closed_on_the_providers_side_is_asked_again_and_one_it_refused_is_not(mcp_url, code, again):
    from test_gemini import _ask
    from test_gemini import serving as serving_gemini
    fake = FakeGemini(close_with=code)

    async def go():
        async with serving_gemini(mcp_url, fake) as (base, server, creds):
            return await _ask(base, {"input": "Hello"})
    t = asyncio.run(go())
    if again:
        assert t["status"] == "completed" and t["attempts"] == 2, t
        assert t["first_attempt_error"] == {"type": "harness_error", "code": "1011", "param": None}
        assert len(fake.connections) == 2
    else:
        assert t["status"] == "failed" and t["attempts"] == 1 and len(fake.connections) == 1


# ── the log ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_each_step_of_a_typed_turn_is_a_log_line_of_codes_and_numbers(mcp_url, monkeypatch, lines):
    out = lines()
    fake = FakeRealtime([], server_fail=1)
    t = asyncio.run(_own(fake, monkeypatch, mcp_url, input=WEATHER))
    assert t["status"] == "completed" and t["attempts"] == 2
    got = [o.strip() for o in out if " - turn." in o]
    where = f"sid={t['metadata']['session_id']} response={t['id']}"
    expected = [f"turn.start {where} kind=text model=gpt-realtime-2.1 upstream=no earlier_items=0",
                f"turn.connect {where} attempt=1 result=ok",
                f"turn.retry {where} attempt=2 first_type=server_error first_code=server_error",
                f"turn.connect {where} attempt=2 result=ok",
                f"turn.step {where} attempt=2 step=1 tool_calls=1"]
    for e in expected:
        assert any(o.endswith(e) for o in got), (e, got)
    end = next(o for o in got if "turn.end" in o)
    assert f"turn.end {where} status=completed code=- attempts=2 input_tokens=" in end and "output_tokens=" in end
    text = "".join(out)
    assert "Paris" not in text and "weather in" not in text and "degrees" not in text and "Be brief" not in text
    assert SERVER_FAILED not in text


def test_a_failed_connection_is_logged_by_its_code_and_no_token_appears(mcp_url, monkeypatch, lines):
    out = lines()

    async def go():
        async with serving_turns(FakeRealtime([]), monkeypatch) as (c, server, _):
            body = op(upstream=[{**UPSTREAM, "token": "refuse"}, {**UPSTREAM, "token": "refuse"}])
            return (await c.post("/v1/responses", headers=HOP, json=body)).json()
    t = asyncio.run(go())
    assert t["status"] == "failed" and t["attempts"] == 2
    got = [o.strip() for o in out if " - turn." in o]
    assert any("turn.start" in o and "upstream=yes" in o for o in got)
    assert [o.split(" result=")[1] for o in got if "turn.connect" in o] == ["failed code=provider_unavailable"] * 2
    assert any("turn.end" in o and "status=failed code=provider_unavailable attempts=2 input_tokens=0 output_tokens=0" in o
               for o in got)
    assert "refuse" not in "".join(out) and "call-token" not in "".join(out)


# ── a call's answer ───────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fails", [1, 2])
def test_a_calls_answer_the_provider_failed_on_its_own_side_before_it_began_is_asked_for_once_more(mcp_url, lines, fails):
    out = lines()
    fake = FakeRealtime([], server_fail=fails)

    async def go():
        async with serving_call(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello"}))
            if fails == 1:
                await p.answers(1)
            else:
                await p.until("response.failed")
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    assert fake.asked == 2 and fake.connections == 1                    # asked once more, on the same connection
    assert len([o for o in out if "call.answer_retry" in o and "code=server_error" in o]) == 1
    if fails == 1:
        assert [t["status"] for t in rec["responses"]] == ["completed"] and rec["ended_reason"] == "hangup"
    else:
        assert rec["responses"][-1]["status"] == "failed"               # once more, and no more
