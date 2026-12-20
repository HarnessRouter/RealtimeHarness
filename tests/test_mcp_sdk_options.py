"""The MCP SDK's streamable HTTP client is handed only the options the installed SDK takes. `keep_open_on_network_error`
came in mcp 2.4; an older client handed it would refuse it, and no streamable HTTP server could be connected."""

from __future__ import annotations

import asyncio

import mcp.client.streamable_http as sh

from realtime_harness import tools as tools_
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.tools import ToolExecutor, streamable_options


async def _client_23(url: str, *, http_client=None, terminate_on_close: bool = True,
                     max_sse_event_size: int | None = None):
    """mcp 2.3's signature for the streamable HTTP client, which has no keep_open_on_network_error."""
    yield None


def test_the_option_is_asked_of_an_sdk_that_takes_it():
    assert streamable_options(sh.streamable_http_client) == {"keep_open_on_network_error": True}


def test_an_sdk_without_the_option_is_not_handed_it():
    assert streamable_options(_client_23) == {}


def test_something_without_a_signature_is_handed_nothing():
    assert streamable_options(object()) == {}


def test_a_server_still_connects_and_answers_through_an_sdk_without_the_option(mcp_url, monkeypatch):
    """The installed client, wrapped to take exactly mcp 2.3's options: a keyword it does not know fails the call
    to it, as an older SDK would, so a connection that opens and answers shows none was handed."""
    real = sh.streamable_http_client
    handed: list[dict] = []

    def older(url: str, *, http_client=None, terminate_on_close: bool = True, max_sse_event_size: int | None = None):
        handed.append({"http_client": http_client is not None})
        return real(url, http_client=http_client, terminate_on_close=terminate_on_close)
    monkeypatch.setattr(sh, "streamable_http_client", older)

    async def go():
        ex = ToolExecutor(HarnessConfig(id="h", name="h", mcp_servers=[McpServer("fx", mcp_url)],
                                        tool_timeout_seconds=30))
        await ex.open()
        try:
            return await asyncio.wait_for(ex.call("order_status", {"order": "1"}), 20)
        finally:
            await ex.close()
    out = asyncio.run(go())
    assert out == {"status": "done", "output": '{"result": "Order 1 has shipped."}'}, out
    assert handed == [{"http_client": True}]
    assert tools_.streamable_options(older) == {}
