"""A tool call waits as long as the harness's tool_timeout_seconds allows, and no less: no HTTP read of the MCP client and
no silence limit of a typed turn ends it first. Past the harness's limit the call is answered with a timeout, in words.

The waits are scaled down so the tests stay fast: the MCP client's timeouts by a factor (each second of them is a tenth or
a hundredth of a second here), and the tools' times with them; the harness's own limit is not scaled, being far longer."""
import asyncio

import httpx2
import mcp.client.sse as sse_mod
import pytest

from fake_gemini import FakeGemini
from realtime_harness import gemini
from realtime_harness import tools as tools_
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.tools import ToolExecutor
from test_gemini import _ask
from test_gemini import serving as serving_gemini
from test_result_answered import lines  # noqa: F401

SHIPPED = {"status": "done", "output": '{"result": "Order 1 has shipped."}'}     # the tool's structured answer


def _executor(url: str, tool_timeout: float, transport: str = "http") -> ToolExecutor:
    return ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", url, transport=transport)],
                                      tool_timeout_seconds=tool_timeout))


async def _call(ex: ToolExecutor, name: str, arguments: dict, within: float):
    """The call's answer, or "no answer" when it has none within `within` seconds (a transport that went silent)."""
    try:
        return await asyncio.wait_for(ex.call(name, arguments), within)
    except asyncio.TimeoutError:
        return "no answer"


def test_a_streamable_http_tool_that_answers_after_45_seconds_under_a_230_second_limit_is_done(mcp_url, monkeypatch):
    """The field case: the tool answered at 30.2 s and the call failed with a ReadTimeout at 30 s. Every second of the
    MCP client's timeouts is a tenth of a second here: the 45 s tool answers in 4.5 s."""
    scale = 0.1
    built: list[httpx2.Timeout] = []
    real = httpx2.AsyncClient.__init__

    def init(self, *args, **kwargs):
        real(self, *args, **kwargs)
        t = self.timeout
        built.append(t)
        s = lambda v: None if v is None else v * scale          # noqa: E731
        self.timeout = httpx2.Timeout(connect=s(t.connect), read=s(t.read), write=s(t.write), pool=s(t.pool))
    monkeypatch.setattr(httpx2.AsyncClient, "__init__", init)

    async def go():
        ex = _executor(mcp_url, 230)
        await ex.open()
        try:
            return await _call(ex, "order_status", {"order": "1", "delay_s": 45 * scale}, 20)
        finally:
            await ex.close()
    out = asyncio.run(go())
    assert out == SHIPPED, out
    (t,) = built
    assert (t.connect, t.read, t.write, t.pool) == (15, 230 + 30, 30, 30)


def test_an_sse_tool_that_answers_after_the_sse_clients_default_read_is_done(mcp_sse_url, monkeypatch):
    """Over SSE the answer comes on the session's event stream, which the SSE client cut after 300 s with nothing on it
    (its default). Every second of that wait is a hundredth of a second here: under a 600 s limit, the 450 s tool answers
    in 4.5 s, past the default's 3 s."""
    scale = 0.01
    seen: list[dict] = []
    real = sse_mod.sse_client

    def scaled(url, headers=None, timeout=5.0, sse_read_timeout=300.0, **kwargs):
        seen.append({"timeout": timeout, "sse_read_timeout": sse_read_timeout})
        return real(url, headers=headers, timeout=timeout, sse_read_timeout=sse_read_timeout * scale, **kwargs)
    monkeypatch.setattr(sse_mod, "sse_client", scaled)

    async def go():
        ex = _executor(mcp_sse_url, 600, "sse")
        await ex.open()
        try:
            assert "order_status" in ex.tools, ex.left_out
            return await _call(ex, "order_status", {"order": "1", "delay_s": 450 * scale}, 12)
        finally:
            await ex.close()
    out = asyncio.run(go())
    assert out == SHIPPED, out
    assert seen == [{"timeout": 5.0, "sse_read_timeout": 600 + 30}]          # its POSTs stay short


@pytest.mark.parametrize("transport", ["http", "sse"])
def test_a_tool_past_the_harness_limit_is_answered_with_a_timeout_in_words_and_the_session_goes_on(
        request, transport):
    url = request.getfixturevalue("mcp_url" if transport == "http" else "mcp_sse_url")

    async def go():
        ex = _executor(url, 1, transport)
        await ex.open()
        try:
            late = await _call(ex, "order_status", {"order": "1", "delay_s": 3}, 10)
            after = await _call(ex, "order_status", {"order": "1"}, 10)
            return late, after
        finally:
            await ex.close()
    late, after = asyncio.run(go())
    assert late == {"error": "timeout", "detail": "the tool did not answer within 1 second"}
    assert after == SHIPPED


def test_a_gemini_typed_turn_whose_tool_runs_past_the_providers_silence_limit_is_answered(mcp_url, monkeypatch):
    """A typed turn on Gemini Live ends as failed after EVENT_TIMEOUT_S (120 s) with nothing from the provider. That
    silence counted the tool's own time, so a tool past it failed the turn as soon as it answered, before the model could.
    Scaled: a 1 s silence limit, a 1.5 s tool, and the model's answer half a second after the result."""
    monkeypatch.setattr(gemini, "EVENT_TIMEOUT_S", 1.0)
    real = tools_.ToolExecutor.call

    async def slow(self, name, arguments, call_id=None):
        await asyncio.sleep(1.5)
        return await real(self, name, arguments, call_id)
    monkeypatch.setattr(tools_.ToolExecutor, "call", slow)

    async def go():
        fake = FakeGemini(think_after_tool=0.5)
        async with serving_gemini(mcp_url, fake) as (base, server, creds):
            return await _ask(base, {"input": "What is the weather in Paris?"})
    first = asyncio.run(go())
    assert first["status"] == "completed", first
    assert [i["type"] for i in first["output"]] == ["function_call", "function_call_output", "message"]
    assert first["output"][-1]["content"][0]["text"] == "Paris is clear and 18 degrees."


# ── a server whose connection died ──────────────────────────────────────────────────────────────────────────────────

async def _until(cond, timeout: float = 10.0) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if cond():
            return True
        await asyncio.sleep(0.05)
    return cond()


def _died_and_came_back(tmp_path, lines, variant: str = ""):
    """A server is called, then killed while a call is under way, then started again on the same address (as
    `variant`): what each call answered, what the server was asked (across both lives), and the log."""
    import conftest
    called = tmp_path / "calls.txt"
    env = {"FIXTURE_CALLS": str(called)}
    port, proc = conftest._fixture_server(env=env)
    url = f"http://127.0.0.1:{port}/mcp"
    out = lines()
    procs = [proc]

    async def go():
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", url, headers={"X-Key": "k-secret"})],
                                        tool_timeout_seconds=30))
        ex.sid = "hsess_t1"
        await ex.open()
        try:
            first = await ex.call("weather", {"city": "Paris"})
            cut = asyncio.create_task(ex.call("order_status", {"order": "1", "delay_s": 5}))
            assert await _until(lambda: called.exists() and "order_status:1" in called.read_text())
            proc.kill()                                     # the server goes, under the call
            proc.wait()
            cut_out = await asyncio.wait_for(cut, 10)
            procs.append(conftest._fixture_server(port=port, env={**env, "FIXTURE_VARIANT": variant})[1])
            after = [await ex.call(name, args) for name, args in
                     (("weather", {"city": "Lisbon"}), ("order_status", {"order": "2"}), ("weather", {"city": "Rome"}),
                      ("research", {"topic": "tides"}))]
            return first, cut_out, after
        finally:
            await ex.close()
            for p in procs:
                p.kill()
                p.wait()
    first, cut_out, after = asyncio.run(go())
    return first, cut_out, after, called.read_text().split(), out, url


def test_a_server_whose_connection_died_is_connected_again_once_and_the_call_it_cut_is_not_run_again(tmp_path, lines):
    first, cut_out, after, asked, out, url = _died_and_came_back(tmp_path, lines)
    assert first["status"] == "done"
    assert cut_out["error"] == "tool_error" and cut_out["detail"].startswith("ConnectionClosedError"), cut_out
    assert all(a["status"] == "done" for a in after), after
    assert asked == ["weather:Paris", "order_status:1", "weather:Lisbon", "order_status:2", "weather:Rome",
                     "research:tides"]                                  # the cut call ran once, and was not run again
    (reconnect,) = [o.strip() for o in out if " - call.tool_server_reconnect " in o]
    head, ms = reconnect.rsplit(" ms=", 1)
    assert head.endswith("call.tool_server_reconnect sid=hsess_t1 server_index=0 result=ok") and ms.isdigit()
    text = "".join(out)
    assert url not in text and "k-secret" not in text and "127.0.0.1" not in text


def test_a_reconnected_server_that_changed_its_tools_has_those_refused_in_words_and_the_rest_go_on(tmp_path, lines):
    first, cut_out, after, asked, out, url = _died_and_came_back(tmp_path, lines, variant="changed")
    gone, changed, again, unchanged = after
    assert gone == {"error": "refused", "detail": "the tool 'weather' is no longer offered by its server"}
    assert changed == {"error": "refused", "detail": "the tool 'order_status' takes different inputs than this call was set up with"}
    assert again == gone and unchanged["status"] == "done"
    assert asked == ["weather:Paris", "order_status:1", "research:tides"]       # nothing different was called
    assert len([o for o in out if " - call.tool_server_reconnect " in o]) == 1


def test_a_server_that_cannot_be_reached_again_fails_the_call_in_words_and_the_next_call_tries_once_more(tmp_path, lines):
    import conftest
    port, proc = conftest._fixture_server()
    out = lines()

    async def go():
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", f"http://127.0.0.1:{port}/mcp")],
                                        tool_timeout_seconds=30))
        ex.sid = "hsess_t2"
        await ex.open()
        try:
            cut = asyncio.create_task(ex.call("order_status", {"order": "1", "delay_s": 5}))
            await asyncio.sleep(0.5)
            proc.kill()
            proc.wait()
            cut_out = await asyncio.wait_for(cut, 10)
            return cut_out, await ex.call("weather", {"city": "Paris"}), await ex.call("weather", {"city": "Rome"})
        finally:
            await ex.close()
    cut_out, nxt, again = asyncio.run(go())
    assert cut_out["error"] == "tool_error"
    assert nxt == again == {"error": "tool_error",
                            "detail": "the tool server's connection closed, and connecting to it again failed"}
    tried = [o.strip() for o in out if " - call.tool_server_reconnect " in o]
    assert len(tried) == 2 and all(" server_index=0 result=failed ms=" in t for t in tried)
