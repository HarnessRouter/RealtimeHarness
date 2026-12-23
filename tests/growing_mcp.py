"""A tool server that offers more tools as a session goes on: `load_tools` adds `adds` to its own session's list and takes
`drops` out of it, and the answer to that call says so, as an event stream with the notice (notifications/tools/list_changed)
first and the result after it. It speaks Streamable HTTP over POST alone: there is no stream of its own to push on.

`declares`: whether it says at the start that it sends the notice. `notices`: how many it sends with the call that changed
its tools (0: none at all). `list_s`: how long a listing after the first takes, and `list_fails` how many of
those fail. `page`: how many tools a page of the
listing holds (0: all), and `endless` whether its last page hands out the first cursor again. `later`: tools the first call of `tide` adds, with a notice of its own. `lists` counts the listings per session and `calls` names every tool run."""
from __future__ import annotations

import asyncio
import contextlib
import json
import secrets

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from conftest import free_port


def tool(name: str, required: tuple = (), words: str = "") -> dict:
    return {"name": name, "description": words or f"The {name}.",
            "inputSchema": {"type": "object", "properties": {k: {"type": "string"} for k in ("place", *required)},
                            "required": list(required)}}


class GrowingMcp:
    def __init__(self, adds=("tide", "moon"), drops=(), changes=(), declares: bool = True, notices: int = 1,
                 list_s: float = 0.0, list_fails: int = 0, later=(), page: int = 0,
                 endless: bool = False):
        self.page, self.endless = page, endless
        self.later = [tool(a) for a in later]
        self.adds = [a if isinstance(a, dict) else tool(a) for a in adds]
        self.drops, self.changes = set(drops), list(changes)
        self.declares, self.notices, self.list_s, self.list_fails = declares, notices, list_s, list_fails
        self.start = [tool("load_tools"), tool("clock")]            # what a new session is offered
        self.offered: dict[str, list[dict]] = {}
        self.lists: dict[str, int] = {}
        self.calls: list[str] = []

    def _answer(self, sid: str, name: str) -> tuple[str, int]:
        self.calls.append(name)
        if name == "tide" and self.later:
            self.offered[sid], self.later = self.offered[sid] + self.later, []
            return "The tide is high at noon.", 1
        if name != "load_tools":
            return f"The {name} is high at noon.", 0
        have = [t for t in self.offered[sid] if t["name"] not in self.drops | {c["name"] for c in self.changes}]
        self.offered[sid] = have + self.changes + [t for t in self.adds if t["name"] not in {h["name"] for h in have}]
        return "Loaded.", self.notices

    def app(self) -> FastAPI:
        app = FastAPI()

        @app.post("/mcp")
        async def rpc(request: Request):
            m = await request.json()
            sid, method, mid = request.headers.get("mcp-session-id") or "", m.get("method"), m.get("id")

            def ok(result: dict, **headers) -> JSONResponse:
                return JSONResponse({"jsonrpc": "2.0", "id": mid, "result": result}, headers=headers)
            if method == "initialize":
                sid = secrets.token_hex(6)
                self.offered[sid], self.lists[sid] = list(self.start), 0
                return ok({"protocolVersion": "2025-06-18", "serverInfo": {"name": "growing", "version": "1"},
                           "capabilities": {"tools": {"listChanged": True} if self.declares else {}}},
                          **{"mcp-session-id": sid})
            if mid is None:
                return Response(status_code=202)
            if method == "tools/list":
                self.lists[sid] += 1
                if self.lists[sid] > 1:
                    await asyncio.sleep(self.list_s)
                    if self.list_fails:
                        self.list_fails -= 1
                        return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": "no"}})
                have, at = self.offered[sid], int((m.get("params") or {}).get("cursor") or 0)
                if not self.page:
                    return ok({"tools": have})
                end = at + self.page
                following = end if end < len(have) else self.page if self.endless and self.lists[sid] > 2 else None
                return ok({"tools": have[at:end], **({"nextCursor": str(following)} if following else {})})
            if method == "tools/call":
                text, notices = self._answer(sid, m["params"]["name"])
                result = {"content": [{"type": "text", "text": text}]}
                if not notices:
                    return ok(result)
                said = [{"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}] * notices
                body = "".join(f"event: message\ndata: {json.dumps(e)}\n\n"
                               for e in [*said, {"jsonrpc": "2.0", "id": mid, "result": result}])
                return Response(body, media_type="text/event-stream")
            return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "no such method"}})
        return app

    @contextlib.asynccontextmanager
    async def serving(self):
        port = free_port()
        uv = uvicorn.Server(uvicorn.Config(self.app(), host="127.0.0.1", port=port, log_level="warning"))
        task = asyncio.create_task(uv.serve())
        while not uv.started:
            await asyncio.sleep(0.02)
        try:
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            uv.should_exit = True
            await task
