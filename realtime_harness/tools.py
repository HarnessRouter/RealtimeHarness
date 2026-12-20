"""The tool executor: a call's MCP servers, their tools offered to the model, and every call run here.

Every realtime model hands a function call back to its caller (design §1.2). The harness is that
caller: it runs the call on the MCP server that owns the tool and returns the result. The person's
device never runs a tool and never sees a tool's credential.

The rules (UHP Harnesses §4.1 and §4.3, design §5):

- A disabled server is never contacted. A server that cannot be reached does not fail the call: its
  tools are left out and the reason is kept.
- A disabled tool is not offered, and a call to it is refused here (a hard block, not a hint).
- Every call is answered: a result, a refusal, a timeout or an error, each as the call's output. A call
  left unanswered stalls some providers outright (design §5.3).
- A call is bounded by the harness's tool_timeout_seconds, and by nothing else: the MCP client's HTTP reads wait
  TOOL_READ_MARGIN_S longer than that, so the harness's own limit always answers first, in words ({"error": "timeout"}).
- A server whose connection closed or broke (a closed transport, a network error under a call) is connected again
  once, before the next call to it runs (initialize and tools/list); a call that was under way when it broke is never
  run again, since the server may have run it: it is answered with its error. A tool the server no longer offers, or
  whose inputs changed, is refused in words after that, and the server's other tools go on
  (call.tool_server_reconnect in the log).
- A call tells the tool server which function call it runs: the provider's id for that call, as the request's
  `_meta` (CALL_ID_META), so a server can tell a call run again from a new one. A call the provider gave no id
  carries none: an id made up here would differ each time and tell the server nothing.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from . import logs
from .config import HarnessConfig, McpServer


def streamable_options(client) -> dict:
    """The options this harness asks of the MCP SDK's streamable HTTP client, kept to those the installed SDK takes:
    `keep_open_on_network_error` (mcp 2.4 and later) leaves the transport open when one request meets a network
    error. An SDK without it is not handed it, so a connection still opens; a broken one is then connected again
    before the next call."""
    try:
        takes = inspect.signature(client).parameters
    except (TypeError, ValueError):
        return {}
    return {"keep_open_on_network_error": True} if "keep_open_on_network_error" in takes else {}


# the realtime APIs' function name rule
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CONNECT_TIMEOUT_S = 10
# The MCP client's HTTP timeouts. A tool's answer comes on a read: over Streamable HTTP as the response to the POST that
# carries the call (JSON, or an SSE stream on that POST), over SSE on the session's event stream. A read waits for the
# next bytes, so a tool that sends nothing until it answers needs a read as long as the call may take: the harness's
# tool_timeout_seconds and TOOL_READ_MARGIN_S more. A fixed 30 s read (Streamable HTTP until 0.4.12) cut every call
# longer than that with a ReadTimeout, whatever the harness allowed; the SSE client's own default (300 s) cut any longer
# than that. Connecting, sending and waiting for a pooled connection stay short.
TOOL_READ_MARGIN_S = 30
HTTP_CONNECT_S = 15
HTTP_SEND_S = 30                # write and pool, Streamable HTTP
SSE_HTTP_S = 5.0                # the SSE client's connect, write and pool: its POSTs are answered at once (202)
SSE_READ_MIN_S = 300.0          # the SSE client's own default: its event stream also idles between calls, never cut sooner
CALL_ID_META = "ai.harnessrouter/tool_call_id"     # the `_meta` key of a tools/call's function call id


@dataclass
class Tool:
    name: str                   # the name the model sees
    server: str                 # the MCP server that owns it
    remote_name: str            # the name on that server
    description: str
    parameters: dict

    def function(self) -> dict:
        """The tool as a realtime session's function definition."""
        return {"type": "function", "name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class ServerState:
    config: McpServer
    session: object | None = None
    error: str = ""             # why it is not in use, when it is not
    task: asyncio.Task | None = None
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    index: int = 0              # its place in the harness's list: how the log names it (never its URL or headers)
    broken: bool = False        # a call on it met a closed or broken connection: the next call connects again first
    retired: list = field(default_factory=list)                 # the tasks of its earlier connections, closing
    reopening: asyncio.Lock | None = None                       # one reconnection at a time


def _parameters(t) -> dict:
    """A listed MCP tool's input schema as the function's parameters the model is given."""
    params = {k: v for k, v in (t.input_schema or {}).items() if k != "$schema"} or {"type": "object", "properties": {}}
    params.setdefault("type", "object")
    return params


def _connection_gone(e: BaseException) -> bool:
    """Whether a call's failure says the server's connection closed or broke, rather than the tool failing: the SDK's
    closed connection or unknown session, a closed stream, a network error."""
    import anyio
    import httpx2
    from mcp.shared.exceptions import ConnectionClosedError, SessionNotFoundError
    return isinstance(e, (ConnectionClosedError, SessionNotFoundError, anyio.ClosedResourceError,
                          anyio.BrokenResourceError, anyio.EndOfStream, httpx2.TransportError, ConnectionError))


# A tool that starts a task says which in its result's own metadata: {"harnessrouter/task": {"id": "...", "status": "started"}}
TASK_META = "harnessrouter/task"
TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,200}")


def started_task(result) -> str | None:
    """The id of the task a tool call started, from its result's metadata (TASK_META); None for any other result. Read from
    there alone: what a tool answers in words is the model's to read and starts nothing."""
    meta = getattr(result, "meta", None)
    task = meta.get(TASK_META) if isinstance(meta, dict) else None
    if not isinstance(task, dict) or task.get("status") != "started":
        return None
    tid = task.get("id")
    return tid if isinstance(tid, str) and TASK_ID.fullmatch(tid) else None


def output_text(result) -> str:
    """An MCP tool result as the text the model reads: structured content when the tool gave it, else
    its text parts. A part the model cannot hear (an image, audio) is named, not dropped in silence."""
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        text = json.dumps(structured, ensure_ascii=False)
    else:
        parts = []
        for c in getattr(result, "content", None) or []:
            kind = getattr(c, "type", "")
            if kind == "text":
                parts.append(getattr(c, "text", ""))
            else:
                parts.append(f"[{kind or 'content'} not shown in a spoken call]")
        text = "\n".join(p for p in parts if p)
    return text


@dataclass
class ToolExecutor:
    harness: HarnessConfig
    servers: dict[str, ServerState] = field(default_factory=dict)
    # told when a tool call starts a task: the tool's name, the task's id and the function call's id (None when it has none)
    on_task: Callable[[str, str, str | None], None] | None = None
    tools: dict[str, Tool] = field(default_factory=dict)
    left_out: dict[str, str] = field(default_factory=dict)      # tool or server -> why it is not offered
    sid: str = ""                                               # the session's id, for the log
    # offered tools a reconnected server no longer offers as the call was set up with: name -> why, refused in words
    changed: dict[str, str] = field(default_factory=dict)

    async def open(self) -> None:
        """Connect to the harness's enabled servers, at once, and list their tools. Each server's
        connection lives in a task of its own, which opens it and closes it (the MCP client's transports
        must be left in the task that entered them), so a server that fails takes nothing else with it.
        Calls may come from any task."""
        blocked = set(self.harness.disabled_tools)
        ready: dict[str, asyncio.Future] = {}
        for index, cfg in enumerate(self.harness.mcp_servers):
            state = ServerState(cfg, index=index)
            self.servers[cfg.name] = state
            if not cfg.enabled:
                state.error = "disabled"                    # never contacted
                continue
            ready[cfg.name] = asyncio.get_running_loop().create_future()
            state.task = asyncio.create_task(self._hold(state, ready[cfg.name]))
        for cfg in self.harness.mcp_servers:
            if cfg.name not in ready:
                continue
            state = self.servers[cfg.name]
            try:
                session, listed = await ready[cfg.name]
            except Exception as e:  # noqa: BLE001  # an unreachable server does not fail the call
                state.error = f"unreachable: {type(e).__name__}"
                self.left_out[f"server:{cfg.name}"] = state.error
                continue
            state.session = session
            for t in listed.tools:
                remote = t.name
                if remote in blocked or remote in cfg.disabled_tools:
                    self.left_out[remote] = "disabled"
                    continue
                name = remote if remote not in self.tools else f"{cfg.name}__{remote}"
                if not _NAME.match(name):
                    self.left_out[remote] = "name the realtime APIs cannot take"
                    continue
                self.tools[name] = Tool(name=name, server=cfg.name, remote_name=remote,
                                        description=str(t.description or t.title or remote),
                                        parameters=_parameters(t))

    async def _hold(self, state: ServerState, ready: asyncio.Future) -> None:
        """One server's connection, from open to close, in this task."""
        try:
            async with contextlib.AsyncExitStack() as stack:
                async with asyncio.timeout(CONNECT_TIMEOUT_S):
                    session = await self._connect(stack, state.config, self.harness.tool_timeout_seconds)
                    listed = await session.list_tools()
                ready.set_result((session, listed))
                await state.stop.wait()
        except BaseException as e:  # noqa: BLE001  # reported through `ready`; a closing call ends here too
            if not ready.done():
                ready.set_exception(e if isinstance(e, Exception) else RuntimeError(type(e).__name__))

    @staticmethod
    async def _connect(stack: contextlib.AsyncExitStack, cfg: McpServer, tool_timeout_s: float):
        """One server's MCP session. Its reads wait the longest a call may take (tool_timeout_s) and TOOL_READ_MARGIN_S
        more. Over Streamable HTTP every request shares the one client: the POST that carries a call reads its answer
        under that read timeout; the GET stream the server may push on reconnects by itself after a read that long with
        nothing on it, as it did after 30 s before."""
        from mcp import ClientSession
        read_s = tool_timeout_s + TOOL_READ_MARGIN_S
        if cfg.transport == "sse":
            from mcp.client.sse import sse_client
            streams = await stack.enter_async_context(sse_client(cfg.url, headers=cfg.headers or None, timeout=SSE_HTTP_S,
                                                                 sse_read_timeout=max(SSE_READ_MIN_S, read_s)))
        else:
            import httpx2
            from mcp.client.streamable_http import streamable_http_client
            timeout = httpx2.Timeout(connect=HTTP_CONNECT_S, read=read_s, write=HTTP_SEND_S, pool=HTTP_SEND_S)
            client = await stack.enter_async_context(httpx2.AsyncClient(headers=cfg.headers or None, timeout=timeout))
            # A network error under one request fails that request (ConnectionClosedError) and leaves the transport
            # open: the SDK's default closed it, so a read timeout under one call (30 s until 0.4.12) failed every call
            # after it at once, and every other call then under way
            streams = await stack.enter_async_context(streamable_http_client(cfg.url, http_client=client,
                                                                             **streamable_options(streamable_http_client)))
        read, write = streams[0], streams[1]
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return session

    def functions(self) -> list[dict]:
        return [t.function() for t in self.tools.values()]

    async def call(self, name: str, arguments: str | dict, call_id: str | None = None) -> dict:
        """Run one call and return its output object, which is also what the record keeps. `call_id` is the
        provider's id for the function call, sent with it as CALL_ID_META; None when the provider gave none."""
        tool = self.tools.get(name)
        if tool is None:
            why = self.left_out.get(name)
            return {"error": "refused", "detail": f"the tool {name!r} is {why}" if why else f"no tool named {name!r} in this call"}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except ValueError:
                return {"error": "refused", "detail": "the arguments are not JSON"}
        if not isinstance(arguments, dict):
            return {"error": "refused", "detail": "the arguments are not a JSON object"}
        state = self.servers[tool.server]
        if state.broken or (state.task is not None and state.task.done()):
            if not await self._reopen(state):
                return {"error": "tool_error", "detail": "the tool server's connection closed, and connecting to it again failed"}
        if name in self.changed:
            return {"error": "refused", "detail": self.changed[name]}
        session = state.session
        timeout = self.harness.tool_timeout_seconds
        meta = {CALL_ID_META: str(call_id)} if call_id else None
        try:
            result = await asyncio.wait_for(session.call_tool(tool.remote_name, arguments, meta=meta), timeout)
        except asyncio.TimeoutError:
            return {"error": "timeout", "detail": f"the tool did not answer within {timeout:g} second{'' if timeout == 1 else 's'}"}
        except Exception as e:  # noqa: BLE001  # the model is told, and the record keeps it
            if _connection_gone(e) and state.session is session:
                state.broken = True             # this call is not run again (the server may have run it): the next one
            return {"error": "tool_error", "detail": f"{type(e).__name__}: {e}"}        # whole: the model reads why
        text = output_text(result)
        if getattr(result, "is_error", False):
            return {"error": "tool_error", "detail": text}
        task = started_task(result) if self.servers[tool.server].config.starts_tasks else None
        if task and self.on_task is not None:
            self.on_task(name, task, str(call_id) if call_id else None)
        return {"status": "done", "output": text}

    async def _reopen(self, state: ServerState) -> bool:
        """Connect to a server again whose connection closed or broke, once, for the call about to run on it: initialize
        and list its tools, in a task of its own as at open. Its tools are checked against the ones offered as the call
        was set up: one it no longer offers, or whose inputs changed, is refused from now on (`changed`); calling
        something other than what the model was offered is never right. Calls that find it broken together wait for the
        one reconnection. False when it cannot be reached (the next call tries once again)."""
        if state.reopening is None:
            state.reopening = asyncio.Lock()
        async with state.reopening:
            if not state.broken and state.task is not None and not state.task.done():
                return True                                 # another call connected again meanwhile
            loop = asyncio.get_running_loop()
            started = loop.time()
            state.stop.set()                                # the old connection closes, in its own task
            if state.task is not None:
                state.retired.append(state.task)
            state.stop = asyncio.Event()
            ready = loop.create_future()
            state.task = asyncio.create_task(self._hold(state, ready))
            try:
                session, listed = await ready
            except Exception:  # noqa: BLE001  # said in the log; the call is told in words
                state.broken = True
                logs.line("WARNING", f"call.tool_server_reconnect sid={logs.code(self.sid)} server_index={state.index} "
                                     f"result=failed ms={round((loop.time() - started) * 1000)}")
                return False
            state.session, state.broken = session, False
            offered = {t.name: _parameters(t) for t in listed.tools}
            for tool in self.tools.values():
                if tool.server != state.config.name:
                    continue
                if tool.remote_name not in offered:
                    self.changed[tool.name] = f"the tool {tool.name!r} is no longer offered by its server"
                elif offered[tool.remote_name] != tool.parameters:
                    self.changed[tool.name] = f"the tool {tool.name!r} takes different inputs than this call was set up with"
                else:
                    self.changed.pop(tool.name, None)
            logs.line("INFO", f"call.tool_server_reconnect sid={logs.code(self.sid)} server_index={state.index} "
                              f"result=ok ms={round((loop.time() - started) * 1000)}")
            return True

    async def close(self) -> None:
        tasks = []
        for state in self.servers.values():
            state.stop.set()
            state.session = None
            tasks += [t for t in state.retired if not t.done()]
            if state.task is not None:
                tasks.append(state.task)
        if tasks:
            await asyncio.wait(tasks, timeout=5)
