"""The test MCP server: a deterministic `weather` tool (the design's conformance fixture, §11), a slow
`order_status` tool, a tool that fails, and a `delete_account` tool a harness disables.

    python tests/fixture_mcp.py <port>      serves Streamable HTTP at http://127.0.0.1:<port>/mcp
"""
import asyncio
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

server = MCPServer("realtime-harness-fixture")
CALLS: list[str] = []


@server.tool()
def weather(city: str) -> dict:
    """The current weather in a city."""
    CALLS.append(f"weather:{city}")
    return {"city": city, "sky": "clear", "celsius": 18}


@server.tool()
async def order_status(order: str, delay_s: float = 0.0) -> str:
    """An order's status. Takes delay_s seconds to answer."""
    CALLS.append(f"order_status:{order}")
    await asyncio.sleep(delay_s)
    return f"Order {order} has shipped."


@server.tool()
def research(topic: str) -> CallToolResult:
    """Starts a task that goes on beside the call, and says which in the result's metadata."""
    CALLS.append(f"research:{topic}")
    return CallToolResult(content=[TextContent(type="text", text='{"status": "started", "task_id": "resp_fx1"}')],
                          _meta={"harnessrouter/task": {"id": "resp_fx1", "status": "started"}})


MANUAL = "Section. " * 2500           # 22,500 characters


@server.tool(description="The product's manual. " + "When to read it, and how. " * 100)
def manual() -> str:
    CALLS.append("manual")
    return MANUAL


@server.tool()
def broken() -> str:
    """Always fails."""
    raise RuntimeError("the backend is down")


@server.tool()
def delete_account(user: str) -> str:
    """Deletes a user's account."""
    CALLS.append(f"delete_account:{user}")
    return "deleted"


if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1])
    uvicorn.run(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning")
