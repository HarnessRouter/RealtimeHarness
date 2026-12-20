"""The tool executor against a real MCP server (tests/fixture_mcp.py over Streamable HTTP): what is offered,
what is never contacted, and that every call is answered (design §5, UHP Harnesses §4.1 and §4.3)."""
import json
import asyncio
import socket
import types

import pytest

from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.tools import ToolExecutor, started_task


def _run(coro):
    return asyncio.run(coro)


def test_tools_are_offered_from_enabled_servers_and_a_disabled_tool_is_not(mcp_url):
    async def go():
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", mcp_url, disabled_tools=["delete_account"])]))
        await ex.open()
        try:
            names = sorted(f["name"] for f in ex.functions())
            assert names == ["broken", "manual", "order_status", "research", "weather"]
            weather = next(f for f in ex.functions() if f["name"] == "weather")
            assert weather["type"] == "function" and weather["parameters"]["properties"]["city"]["type"] == "string"
            assert "$schema" not in weather["parameters"]
            # a hard block: refused here, never sent to the server
            assert (await ex.call("delete_account", {"user": "x"})) == {"error": "refused", "detail": "the tool 'delete_account' is disabled"}
        finally:
            await ex.close()
    _run(go())


def test_a_disabled_server_is_never_contacted_and_an_unreachable_one_fails_nothing(mcp_url):
    async def go():
        with socket.socket() as s:                       # a port nobody listens on
            s.bind(("127.0.0.1", 0))
            dead = s.getsockname()[1]
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[
            McpServer("off", f"http://127.0.0.1:{dead}/mcp", enabled=False),
            McpServer("gone", f"http://127.0.0.1:{dead}/mcp"),
            McpServer("fx", mcp_url)]))
        await ex.open()
        try:
            assert ex.servers["off"].error == "disabled" and ex.servers["off"].task is None     # no connection made
            assert ex.servers["gone"].error.startswith("unreachable")
            assert "weather" in ex.tools and ex.left_out["server:gone"].startswith("unreachable")
        finally:
            await ex.close()
    _run(go())


@pytest.mark.parametrize("entry, believed", [({"starts_tasks": True}, True), ({}, False), ({"starts_tasks": "true"}, False)],
                         ids=["its-entry-says-so", "any-other-server", "not-a-flag"])
def test_a_task_is_told_of_only_from_a_server_whose_entry_says_it_starts_them(mcp_url, entry, believed):
    told = []

    async def go():
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer.from_dict({"name": "fx", "url": mcp_url, **entry})]),
                          on_task=lambda *a: told.append(a))
        await ex.open()
        try:
            out = await ex.call("research", {"topic": "lisbon"}, "call_7")
            await ex.call("weather", {"city": "Paris"}, "call_8")
            return out
        finally:
            await ex.close()
    out = _run(go())
    assert told == ([("research", "resp_fx1", "call_7")] if believed else [])
    assert out == {"status": "done", "output": '{"status": "started", "task_id": "resp_fx1"}'}      # the model's, as before


@pytest.mark.parametrize("meta", [None, {}, {"harnessrouter/task": "resp_1"}, {"harnessrouter/task": {"id": "resp_1"}},
                                  {"harnessrouter/task": {"id": "../x", "status": "started"}},
                                  {"harnessrouter/task": {"id": "a" * 201, "status": "started"}},
                                  {"harnessrouter/task": {"id": 5, "status": "started"}},
                                  {"harnessrouter/task": {"id": "resp_1", "status": "done"}}])
def test_anything_else_in_a_results_metadata_starts_no_task(meta):
    words = [types.SimpleNamespace(type="text", text='{"status": "started", "task_id": "resp_1"}')]
    assert started_task(types.SimpleNamespace(meta=meta, content=words)) is None


def test_every_call_is_answered(mcp_url):
    async def go():
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", mcp_url)], tool_timeout_seconds=1))
        await ex.open()
        try:
            done = await ex.call("weather", '{"city": "Paris"}')
            # the fixture server's structured answer, as JSON however the MCP package spaces it (compact since 12-2026)
            assert done["status"] == "done" and json.loads(done["output"])["celsius"] == 18
            assert await ex.call("order_status", {"order": "1", "delay_s": 3}) == {
                "error": "timeout", "detail": "the tool did not answer within 1 second"}
            failed = await ex.call("broken", {})
            assert failed["error"] == "tool_error"
            assert (await ex.call("nope", {}))["error"] == "refused"
            assert (await ex.call("weather", "not json"))["detail"] == "the arguments are not JSON"
            assert (await ex.call("weather", "[1]"))["detail"] == "the arguments are not a JSON object"
        finally:
            await ex.close()
    _run(go())
