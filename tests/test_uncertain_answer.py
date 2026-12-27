"""A call that was sent and whose answer never came may have been done: past the harness's limit or over a connection that
broke, the model reads that it isn't certain and to check first. A tool its server lists as one that only reads keeps the
plain words, and so does every call that was answered or never sent."""
import asyncio
import json
import types

import pytest
from mcp import ClientSession
from mcp.shared.exceptions import ConnectionClosedError
from mcp.types import ToolAnnotations

import test_call_e2e as e2e
import test_live_call as live_call
from fake_live import FakeBrain, FakeLive
from fake_provider import FakeRealtime
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.tools import ServerState, ToolExecutor

SAID = "It isn't certain whether this was done. Check before asking again."
CUT = "ConnectionClosedError: the connection closed"


async def _late(self, name, arguments, meta=None):
    await asyncio.sleep(30)


async def _broke(self, name, arguments, meta=None):
    raise ConnectionClosedError(-32000, "the connection closed")

CASES = {"timeout": (_late, "timeout", "the tool did not answer within 1 second"), "broken": (_broke, "tool_error", CUT)}


@pytest.mark.parametrize("hints, reads", [(None, False), (ToolAnnotations(), False), (ToolAnnotations(read_only_hint=False), False),
                                          (ToolAnnotations(read_only_hint=True), True)], ids=["none", "empty", "writes", "reads"])
@pytest.mark.parametrize("case", list(CASES))
def test_only_a_tool_listed_as_one_that_reads_keeps_the_plain_words(case, hints, reads):
    call_tool, error, plain = CASES[case]
    cfg = McpServer("fx", "https://tools.example/mcp")
    ex = ToolExecutor(HarnessConfig(id="h", name="H", mcp_servers=[cfg], tool_timeout_seconds=1))
    ex.servers["fx"] = ServerState(cfg, session=types.SimpleNamespace(call_tool=types.MethodType(call_tool, object())))
    ex._offer(cfg, types.SimpleNamespace(name="act", title=None, description="Acts.", annotations=hints,
                                         input_schema={"type": "object", "properties": {}}))
    assert asyncio.run(ex.call("act", {})) == {"error": error, "detail": plain if reads else SAID}


@pytest.mark.parametrize("case", list(CASES))
def test_the_voice_model_reads_exactly_that_under_its_own_call_and_the_tool_ran_once(mcp_url, monkeypatch, case):
    call_tool, error, _ = CASES[case]
    ran = []

    async def one(self, name, arguments, meta=None):
        ran.append(name)
        return await call_tool(self, name, arguments, meta)
    monkeypatch.setattr(ClientSession, "call_tool", one)

    async def go():
        fake = FakeRealtime(["What does the manual say?"])
        async with e2e.serving(mcp_url, fake, tool_timeout_seconds=1) as (base, server, creds):
            p = await e2e.Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return fake.sessions[0]
    s = asyncio.run(go())
    (asked,) = [i for i in s["items"] if i["type"] == "function_call"]
    (out,) = [i for i in s["items"] if i["type"] == "function_call_output"]
    assert out["call_id"] == asked["call_id"] and json.loads(out["output"]) == {"error": error, "detail": SAID}
    assert ran == ["manual"]


@pytest.mark.parametrize("case", list(CASES))
def test_gpt_lives_brain_reads_exactly_that(mcp_url, monkeypatch, case):
    call_tool, error, _ = CASES[case]
    monkeypatch.setattr(ClientSession, "call_tool", call_tool)
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with live_call.serving(mcp_url, fake, brain, tool_timeout_seconds=1) as (base, server, creds):
            p = await e2e.Phone(base).call({"model": live_call.MODEL})
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.answers(1)
            await p.hang_up()
    asyncio.run(go())
    outs = [i for r in brain.requests for i in r["input"] if i.get("type") == "function_call_output"]
    assert outs and all(json.loads(i["output"]) == {"error": error, "detail": SAID} for i in outs)
