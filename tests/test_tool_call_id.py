"""A tool server is told which function call it runs: each tools/call carries the provider's id for that function
call as `_meta["ai.harnessrouter/tool_call_id"]`, on a call and in a text turn, on either wire. A call the provider
gave no id carries none, never one made up here; the same function call run again carries the same id."""
import asyncio
import contextlib
import json

import httpx
import uvicorn
from mcp.server.mcpserver import MCPServer

import test_call_e2e as e2e
import test_gemini as gem
import test_gemini_call as gcall
from conftest import free_port
from fake_gemini import FakeGemini
from fake_provider import FakeRealtime
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.tools import ToolExecutor
from test_gemini_call import loopback  # noqa: F401  # Google's client dials the scripted Gemini over plain ws://

META = "ai.harnessrouter/tool_call_id"


class ToolServer:
    """An MCP server with the fixture's weather tool that keeps every tools/call request as it came over the wire."""

    def __init__(self):
        self.calls: list[dict] = []
        self.weather = lambda city: {"city": city, "sky": "clear", "celsius": 18}
        mcp = MCPServer("recording")

        @mcp.tool()
        def weather(city: str) -> dict:
            """The current weather in a city."""
            return self.weather(city)
        self._app = mcp.streamable_http_app()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self._app(scope, receive, send)
        body, more = b"", True
        while more:
            m = await receive()
            body, more = body + m.get("body", b""), m.get("more_body", False)
        try:
            msg = json.loads(body)
        except ValueError:
            msg = None
        self.calls += [one for one in (msg if isinstance(msg, list) else [msg])
                       if isinstance(one, dict) and one.get("method") == "tools/call"]
        given = False

        async def again():
            nonlocal given
            if given:
                return await receive()
            given = True
            return {"type": "http.request", "body": body, "more_body": False}
        await self._app(scope, again, send)

    def ids(self) -> list[str | None]:
        """Each tools/call's function call id, in order; None where it carried none."""
        return [(c["params"].get("_meta") or {}).get(META) for c in self.calls]


@contextlib.asynccontextmanager
async def tool_server():
    ts = ToolServer()
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(ts, host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    try:
        yield ts, f"http://127.0.0.1:{port}/mcp"
    finally:
        uv.should_exit = True
        await task


def _calls(output: list[dict]) -> list[str]:
    return [i["call_id"] for i in output if i["type"] == "function_call"]


def test_a_call_tells_the_tool_server_the_providers_id_for_the_function_call():
    async def go():
        async with tool_server() as (ts, url):
            async with e2e.serving(url, FakeRealtime(["What is the weather in Paris?"])) as (base, _, _):
                p = await e2e.Phone(base).call()
                await p.say()
                await p.answers(1)
                rec = await p.hang_up()
        return ts, rec
    ts, rec = asyncio.run(go())
    (call_id,) = _calls(rec["responses"][0]["output"])
    assert call_id.startswith("call_") and ts.ids() == [call_id]


def test_a_text_turn_tells_the_tool_server_each_function_calls_own_id():
    async def go():
        async with tool_server() as (ts, url):
            async with e2e.serving(url, FakeRealtime([])) as (base, _, _):
                async with httpx.AsyncClient(timeout=60) as c:
                    r = await c.post(f"{base}/v1/responses", headers=e2e.H,
                                     json={"input": "What is the weather in Paris, Lisbon and Tokyo?"})
        return ts, r.json()
    ts, t = asyncio.run(go())
    assert t["status"] == "completed"
    ids = _calls(t["output"])
    assert len(set(ids)) == 3 and ts.ids() == ids                   # three rounds, each call with its own id


def test_a_typed_turn_on_gemini_sends_the_providers_id_and_none_when_it_gave_none():
    async def go():
        out = []
        async with tool_server() as (ts, url):
            for ids in (True, False):
                async with gem.serving(url, FakeGemini(call_ids=ids)) as (base, _, _):
                    out.append(await gem._ask(base, {"input": "What is the weather in Paris?"}))
        return ts, out
    ts, (with_id, without) = asyncio.run(go())
    assert with_id["status"] == without["status"] == "completed"
    (given,) = _calls(with_id["output"])
    assert given.startswith("fc_") and _calls(without["output"]) == [""]
    assert ts.ids() == [given, None]
    assert META not in (ts.calls[1]["params"].get("_meta") or {})


def test_a_gemini_call_sends_the_providers_id_and_never_the_one_made_up_for_a_call_without():
    """A Gemini call that came with no id is given one by the pipeline (a uuid4), to match its result to it. That
    one is the pipeline's own: it is never sent to the tool server as the call's."""
    async def go():
        recs = []
        async with tool_server() as (ts, url):
            for ids in (True, False):
                async with gcall.serving(url, FakeGemini(["What is the weather in Paris?"], call_ids=ids)) as (base, _, _):
                    p = await e2e.Phone(base).call()
                    await p.say()
                    await p.answers(1)
                    recs.append(await p.hang_up())
        return ts, recs
    ts, (with_id, without) = asyncio.run(go())
    (given,) = _calls(with_id["responses"][0]["output"])
    (made_up,) = _calls(without["responses"][0]["output"])
    assert given.startswith("fc_") and made_up and not made_up.startswith("fc_")
    assert ts.ids() == [given, None] and made_up not in json.dumps(ts.calls)


def test_the_same_function_call_run_again_carries_the_same_id_and_another_call_its_own():
    """The id is the function call's, not the request's: each request has its own JSON-RPC id, and a function call
    sent again is still the one call to the tool server."""
    async def go():
        async with tool_server() as (ts, url):
            ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", url)]))
            await ex.open()
            try:
                for cid in ("call_1", "call_1", "call_2"):
                    assert (await ex.call("weather", {"city": "Paris"}, cid))["status"] == "done"
            finally:
                await ex.close()
        return ts
    ts = asyncio.run(go())
    assert ts.ids() == ["call_1", "call_1", "call_2"]
    assert len({c["id"] for c in ts.calls}) == 3
