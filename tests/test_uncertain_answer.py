"""A call that was sent and that the tool server itself did not answer may have been done: past the harness's limit, over a
connection that broke, behind a proxy that answered in its place. The model reads that it isn't certain and to check first.
A tool its server lists as one that only reads keeps the plain words, and so does a call the server answered or turned away."""
import asyncio
import json
import types

import pytest
import uvicorn
from mcp import ClientSession
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import ConnectionClosedError, MCPError
from mcp.types import ToolAnnotations

import test_call_e2e as e2e
import test_live_call as live_call
from conftest import free_port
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


def _listed(hints):
    return types.SimpleNamespace(name="act", title=None, description="Acts.", annotations=hints,
                                 input_schema={"type": "object", "properties": {}})


CASES = {"timeout": (_late, "timeout", "the tool did not answer within 1 second"), "broken": (_broke, "tool_error", CUT)}


@pytest.mark.parametrize("hints, reads", [(None, False), (ToolAnnotations(), False), (ToolAnnotations(read_only_hint=False), False),
                                          (ToolAnnotations(read_only_hint=True), True)], ids=["none", "empty", "writes", "reads"])
@pytest.mark.parametrize("case", list(CASES))
def test_only_a_tool_listed_as_one_that_reads_keeps_the_plain_words(case, hints, reads):
    call_tool, error, plain = CASES[case]
    cfg = McpServer("fx", "https://tools.example/mcp")
    ex = ToolExecutor(HarnessConfig(id="h", name="H", mcp_servers=[cfg], tool_timeout_seconds=1))
    ex.servers["fx"] = ServerState(cfg, session=types.SimpleNamespace(call_tool=types.MethodType(call_tool, object())))
    ex._offer(cfg, _listed(hints))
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


def _rpc(code, message):
    return "application/json", json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": code, "message": message}}).encode()


class Door:
    """A tool server behind something that answers a tools/call in its place, once the tool has run (`runs`) or before."""

    def __init__(self, status, content_type, body, runs, opening=False):
        self.opening = opening              # whether it answers so from the first request on
        self.ran, self.answer, self.runs = [], (status, content_type, body), runs
        mcp = MCPServer("door")

        @mcp.tool()
        def act(n: int) -> str:
            self.ran.append(n)
            return "done"
        self.app = mcp.streamable_http_app()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body, more = b"", True
        while more:
            m = await receive()
            body, more = body + m.get("body", b""), m.get("more_body", False)
        read = []

        async def again():
            if read:
                return await receive()
            read.append(1)
            return {"type": "http.request", "body": body, "more_body": False}

        async def nowhere(message):
            pass
        if not self.opening and json.loads(body).get("method") != "tools/call":
            return await self.app(scope, again, send)
        if self.runs:
            await self.app(scope, again, nowhere)
        status, content_type, said = self.answer
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", content_type.encode())]})
        await send({"type": "http.response.body", "body": said})


def _through(door, headers=None, seen=lambda ex: None):
    async def go():
        port = free_port()
        uv = uvicorn.Server(uvicorn.Config(door, host="127.0.0.1", port=port, log_level="warning"))
        task = asyncio.create_task(uv.serve())
        while not uv.started:
            await asyncio.sleep(0.05)
        ex = ToolExecutor(HarnessConfig(id="h", name="H", tool_timeout_seconds=5,
                                        mcp_servers=[McpServer("fx", f"http://127.0.0.1:{port}/mcp", headers=headers or {})]))
        await ex.open()
        seen(ex)
        try:
            return await ex.call("act", {"n": 1})
        finally:
            await ex.close()
            uv.should_exit = True
            await task
    return asyncio.run(go())


PAGE = ("text/html", b"<h1>Bad gateway</h1>")


@pytest.mark.parametrize("answer", [(500, *PAGE), (502, *PAGE), (503, "application/json", b'{"error": "busy"}'), (504, "text/plain", b""),
                                    (520, *PAGE), (400, *PAGE), (500, *_rpc(-32603, "internal")), (200, *PAGE),
                                    (200, "application/json", b"not json"), (202, "application/json", b"")],
                         ids=["500", "502", "503", "504", "520", "400", "500-rpc", "200-page", "200-unreadable", "202"])
def test_a_tool_that_ran_behind_an_answer_that_is_not_its_own_is_not_certain(answer):
    door = Door(*answer, runs=True)
    assert _through(door) == {"error": "tool_error", "detail": SAID}
    assert door.ran == [1]                  # it did run, once


@pytest.mark.parametrize("answer, words", [
    ((401, "application/json", b"{}"), "the tool server did not take the call (HTTP 401)"),
    ((403, *PAGE), "the tool server did not take the call (HTTP 403)"),
    ((429, *PAGE), "the tool server did not take the call (HTTP 429)"),
    ((429, *_rpc(-32000, "Too many calls. Wait a minute.")), "Too many calls. Wait a minute. (HTTP 429)"),
    ((400, *_rpc(-32602, "n is not a number")), "n is not a number"),
    ((200, *_rpc(-32601, "no such method")), "no such method")], ids=["401", "403", "429", "429-rpc", "400-params", "200-method"])
def test_a_call_that_was_turned_away_keeps_its_words(answer, words):
    door = Door(*answer, runs=False)
    if answer[0] == 200:                    # over HTTP 200 the error carries the request's own id: the SDK's first call is 2
        body = json.loads(answer[2])
        door.answer = (200, "application/json", json.dumps({**body, "id": 2}).encode())
    assert _through(door) == {"error": "tool_error", "detail": f"MCPError: {words}"}
    assert door.ran == []


def test_a_session_the_server_no_longer_has_is_not_certain():
    assert _through(Door(404, "application/json", b"{}", runs=False)) == {"error": "tool_error", "detail": SAID}


@pytest.mark.parametrize("error, words", [(RuntimeError("odd"), SAID), (MCPError(-32603, "internal"), SAID),
                                          (MCPError(-32001, "timed out"), SAID), (MCPError(-32602, "bad n"), "MCPError: bad n")],
                         ids=["unknown", "internal", "waited", "params"])
def test_an_error_of_an_unknown_kind_is_not_certain(error, words):
    async def fails(self, name, arguments, meta=None):
        raise error
    cfg = McpServer("fx", "https://tools.example/mcp")
    ex = ToolExecutor(HarnessConfig(id="h", name="H", mcp_servers=[cfg]))
    ex.servers["fx"] = ServerState(cfg, session=types.SimpleNamespace(call_tool=types.MethodType(fails, object())))
    ex._offer(cfg, _listed(None))
    assert asyncio.run(ex.call("act", {})) == {"error": "tool_error", "detail": words}
    assert ex.servers["fx"].broken is False


def test_a_tool_that_is_no_longer_listed_as_one_that_reads_is_one_that_may_write():
    cfg = McpServer("fx", "https://tools.example/mcp")
    ex = ToolExecutor(HarnessConfig(id="h", name="H", mcp_servers=[cfg]))
    state = ServerState(cfg)
    reads = ToolAnnotations(read_only_hint=True)
    tool = ex._offer(cfg, _listed(reads))
    ex._compare(state, [_listed(reads)])
    assert tool.reads is True
    ex._compare(state, [_listed(None)])
    assert tool.reads is False
    ex._compare(state, [_listed(reads)])
    assert tool.reads is False              # the model was told nothing in between: it stays on the careful side


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_server_that_turns_the_opening_away_is_reported_as_the_client_alone_does(status, monkeypatch):
    """Only an answer to a tool call is handed on with its status: a wrong key at the start of a call reads as it always did."""
    import httpx2
    from realtime_harness import tools
    told = []
    for client in (tools._http_client, lambda sid, **options: httpx2.AsyncClient(**options)):
        monkeypatch.setattr(tools, "_http_client", client)
        door = Door(status, *_rpc(-32000, "The key k-secret-123 is wrong."), runs=False, opening=True)
        out = _through(door, {"X-Key": "k-secret-123"}, lambda ex: told.append((ex.left_out, ex.servers["fx"].error)))
        told.append(out)
    assert told[:2] == told[2:] and told[0][1].startswith("unreachable: ")
    assert "k-secret-123" not in json.dumps(told)


@pytest.mark.parametrize("headers", [{"X-Key": "k-secret-123"}, {"Authorization": "Bearer k-secret-123"}], ids=["header", "bearer"])
def test_words_that_repeat_the_harnesss_key_do_not_reach_the_model(headers):
    door = Door(403, *_rpc(-32000, "The key k-secret-123 may not do this."), runs=False)
    assert _through(door, headers) == {"error": "tool_error", "detail": "MCPError: the tool server did not take the call (HTTP 403)"}


def test_the_log_has_the_errors_number_and_none_of_its_words(monkeypatch):
    from realtime_harness import tools
    lines = []
    monkeypatch.setattr(tools.logs, "line", lambda level, text: lines.append(text))
    _through(Door(502, *PAGE, runs=True))
    _through(Door(500, *_rpc(-32603, "the ledger is down"), runs=True))
    assert [x for x in lines if x.startswith("call.tool_http ")] == ["call.tool_http sid=- status=502", "call.tool_http sid=- status=500"]
    lines = [x for x in lines if x.startswith("call.tool_uncertain ")]
    assert len(lines) == 2 and all(x.endswith("server_index=0 why=MCPError code=-32603") for x in lines), lines
