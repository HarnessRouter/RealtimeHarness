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
- A server may offer more tools as the session goes on, and says so with MCP's own notice (tools/list_changed). Its
  tools are then listed again before the model is next asked (`refresh`), and the new ones offered after those the model
  has: the list only grows, at its end, so what the provider has cached of the conversation stays cached. Nothing is
  asked of a server that sends no notice.
- What a server offers now decides what runs, not what the model was once shown: a call to a tool its server has
  withdrawn, or with arguments the tool no longer takes, is refused in words and never sent on.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import re
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field

from . import logs
from .config import HarnessConfig, McpServer
from .room import ANSWER_TOKENS_META, Room
from .window import count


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
REFRESH_TIMEOUT_S = 3           # listing a server's tools again, while the model waits to be asked
REFRESH_FAILURES = 2            # after so many that failed, the server is not asked again in this turn or call
NOTICE_WAIT_S = 0.25            # a server that says it sends the notice may send it just after the tool's result
NOTICE_WAITS = 2                # and after so many results in a row that brought none, it is not waited for
UPDATE_TIMEOUT_S = 5            # the provider's answer to tools added to its session: without it, it has the ones it had
NAMES_TOLD = 20                 # how many added tools the model is told by name
# What the model reads of a call that was sent and that the tool server itself did not answer (past the harness's limit, a
# connection that broke, a proxy's 502): the tool may have done it. Not said of a tool its server lists as one that only
# reads, nor of a call that surely did not run (_not_run).
UNCERTAIN = "It isn't certain whether this was done. Check before asking again."
CALL_ID_META = "ai.harnessrouter/tool_call_id"     # the `_meta` key of a tools/call's function call id


@dataclass
class Tool:
    name: str                   # the name the model sees
    server: str                 # the MCP server that owns it
    remote_name: str            # the name on that server
    description: str
    parameters: dict
    reads: bool = False         # its server says it only reads (readOnlyHint); a server that says nothing leaves it False

    def function(self) -> dict:
        """The tool as a realtime session's function definition."""
        return {"type": "function", "name": self.name, "description": self.description, "parameters": self.parameters}


def tools_item(functions: list[dict]) -> dict:
    """Tools added to a Responses API conversation under way, as an item of its input: `tools` stays as it was, and so does
    all the provider has cached of the request (measured: with `tools` replaced it reads the whole start again)."""
    return {"type": "additional_tools", "role": "developer", "tools": functions}


# the brains whose provider did not take that item and took the same tools in `tools`: (endpoint, model). They are asked
# that way from then on, by this server, rather than refused once in every turn
_REPLACES: set[tuple[str, str]] = set()
MOST_REPLACES = 256
CHAT_MOST_TOOLS = 128           # the chat completions API's own limit on the tools of a request


def appends_tools(brain) -> bool:
    """Whether a brain (credentials.Brain) is given added tools as that item: where OpenAI or Azure OpenAI answers, whose
    models take it, or where the operator who handed the brain says so. Any other endpoint might pass over an item it does
    not know without a word, and the model would be told of tools it does not have: it has them all in `tools`."""
    if (brain.base_url, brain.model) in _REPLACES:
        return False
    if brain.appends_tools is not None:
        return brain.appends_tools
    host = (urllib.parse.urlsplit(brain.base_url).hostname or "").lower()
    return host == "api.openai.com" or host.endswith((".openai.azure.com", ".cognitiveservices.azure.com", ".services.ai.azure.com"))


def replaces_tools(base_url: str, model: str) -> None:
    if len(_REPLACES) < MOST_REPLACES:
        _REPLACES.add((base_url, model))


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
    notices: int = 0            # how often it said its tools changed, and how many of those the last listing answers
    listed: int = 0
    noticed: asyncio.Event = field(default_factory=asyncio.Event)
    refresh_failed: int = 0
    quiet: int = 0              # the waits for a notice in a row that brought none
    waits: bool = False         # a tool of it has answered since, and it says it sends the notice: wait for one briefly

    @property
    def stale(self) -> bool:
        return self.notices > self.listed

    def says_when_tools_change(self) -> bool:
        said = getattr(self.session, "initialize_result", None)
        return bool(getattr(getattr(getattr(said, "capabilities", None), "tools", None), "list_changed", False))


@dataclass
class Refreshed:
    """What listing the servers' tools again brought: the tools added, in the order they are offered, and whether some were
    left out because they do not fit (`too_much`) or the provider did not take them (`not_taken`)."""
    added: list[Tool] = field(default_factory=list)
    too_much: bool = False
    not_taken: bool = False

    def functions(self) -> list[dict]:
        return [t.function() for t in self.added]

    def note(self) -> str:
        """The line the model reads of it, as data beside a tool's result. Names only, held to the API's own rule for them
        (_NAME), so none can carry words of its server's."""
        if self.too_much:
            return "These tools don't fit in this conversation any more."
        if self.not_taken:
            return "The new tools could not be added."
        if not self.added:
            return "No tools were added."
        more = len(self.added) - NAMES_TOLD
        return ("Now available: " + ", ".join(json.dumps(t.name) for t in self.added[:NAMES_TOLD])
                + (f" and {more} more" if more > 0 else "") + ".")


def _parameters(t) -> dict:
    """A listed MCP tool's input schema as the function's parameters the model is given."""
    params = {k: v for k, v in (t.input_schema or {}).items() if k != "$schema"} or {"type": "object", "properties": {}}
    params.setdefault("type", "object")
    return params


def _only_reads(t) -> bool:
    """Whether a server lists a tool as one that only reads (readOnlyHint)."""
    return getattr(getattr(t, "annotations", None), "read_only_hint", None) is True


def _connection_gone(e: BaseException) -> bool:
    """Whether a call's failure says the server's connection closed or broke, rather than the tool failing: the SDK's
    closed connection or unknown session, a closed stream, a network error."""
    import anyio
    import httpx2
    from mcp.shared.exceptions import ConnectionClosedError, SessionNotFoundError
    return isinstance(e, (ConnectionClosedError, SessionNotFoundError, anyio.ClosedResourceError,
                          anyio.BrokenResourceError, anyio.EndOfStream, httpx2.TransportError, ConnectionError))


# The JSON-RPC errors that do not say a call was not run: the ones the SDK makes itself of an answer that is none (any HTTP
# status from 400 on, a page, a body it cannot read, an SSE server's POST that failed), and a server's own word for a
# failure of its own or a wait that ran out. Every other code is the server's answer.
UNSURE_CODES = frozenset({-32700, -32600, -32603, -32000, -32001})
# a call answered with one of these was turned away before any tool ran. (A 404 over a session is the SDK's
# SessionNotFoundError, by which the harness connects again: left as it is)
TURNED_AWAY = frozenset({401, 403, 429})


def _not_run(e: BaseException) -> bool:
    """Whether a call's failure says that it was not run: the server's own JSON-RPC error, or a status that turned it away."""
    from mcp.shared.exceptions import MCPError
    return isinstance(e, MCPError) and not _connection_gone(e) and e.error.code not in UNSURE_CODES


def _http_client(sid: str = "", **kwargs):
    """The Streamable HTTP client. The SDK gives every status from 400 on one same error and drops the status; an answer that
    turned a tool call away (TURNED_AWAY) goes to it as a JSON-RPC error with the status as its code, and the server's words,
    unless they repeat a header the harness sent (a key). Every other request, the opening too, is left as it is."""
    import httpx2
    sent = [part for value in (kwargs.get("headers") or {}).values() for part in str(value).split() if len(part) >= 8]

    def calls_a_tool(request) -> bool:
        try:
            asked = json.loads(request.content)
        except (ValueError, httpx2.RequestNotRead):
            return False
        return isinstance(asked, dict) and asked.get("method") == "tools/call"

    class Client(httpx2.AsyncClient):
        async def send(self, request, **options):
            r = await super().send(request, **options)
            if r.status_code < 400 or not calls_a_tool(request):
                return r
            logs.line("WARNING", f"call.tool_http sid={logs.code(sid)} status={r.status_code}")
            if r.status_code not in TURNED_AWAY:
                return r
            try:
                said = json.loads(await r.aread())
            except ValueError:
                said = None
            finally:
                await r.aclose()
            error = said.get("error") if isinstance(said, dict) and said.get("jsonrpc") else None
            why = str((error.get("message") if isinstance(error, dict) else None) or "")
            if not why or any(part in why for part in sent):
                why = "the tool server did not take the call"
            return httpx2.Response(r.status_code, request=request, json={
                "jsonrpc": "2.0", "id": None, "error": {"code": r.status_code, "message": f"{why} (HTTP {r.status_code})"}})
    return Client(**kwargs)


_JSON = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "object": dict, "array": list, "null": type(None)}


def _is(value, kind) -> bool:
    if kind == "integer" and isinstance(value, float):
        return value.is_integer()
    if isinstance(value, bool):
        return kind == "boolean"
    return kind not in _JSON or isinstance(value, _JSON[kind])


def _takes(parameters: dict, arguments: dict) -> bool:
    """Whether a tool with these inputs takes these arguments, as far as one look says: every required one is there, none is
    beside the ones it names when it takes no others, and each is of its simple JSON type. The rest is the server's to
    check. A schema comes from outside and this runs where every call does, so none of it is ever evaluated: one pattern
    in it could hold them all up for minutes."""
    props, required = parameters.get("properties"), parameters.get("required")
    props = props if isinstance(props, dict) else {}
    if any(isinstance(k, str) and k not in arguments for k in (required if isinstance(required, list) else [])):
        return False
    if parameters.get("additionalProperties") is False and any(k not in props for k in arguments):
        return False
    for k, value in arguments.items():
        kinds = props[k].get("type") if isinstance(props.get(k), dict) else None
        kinds = [kinds] if isinstance(kinds, str) else kinds if isinstance(kinds, list) else []
        if kinds and not any(_is(value, kind) for kind in kinds if isinstance(kind, str)):
            return False
    return True


async def list_tools(session) -> list:
    """Every tool a server offers, page by page to the end. One that hands out a page's cursor twice has no end: the listing
    fails, as one that fails on the way does. So what is returned is whole, and a tool that is not in it is not offered;
    the caller bounds the time."""
    from mcp.types import PaginatedRequestParams
    tools, cursor, seen = [], None, set()
    while True:
        page = await (session.list_tools(params=PaginatedRequestParams(cursor=cursor)) if cursor else session.list_tools())
        tools += page.tools
        cursor = page.next_cursor
        if not cursor:
            return tools
        if cursor in seen:
            raise ValueError("the server's list of tools has no end")
        seen.add(cursor)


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
    # and the ones whose inputs changed: name -> the inputs it takes now, which a call to it is checked against
    inputs: dict[str, dict] = field(default_factory=dict)
    reserved: set[str] = field(default_factory=set)             # names the harness's own tools have: never a server's
    grows: bool = True          # the provider takes more tools in a session under way (Gemini Live does not)
    refreshing: asyncio.Lock = field(default_factory=asyncio.Lock)
    room: Room = field(init=False)      # what the conversation has left for answers

    def __post_init__(self):
        self.room = Room(self.harness.context_reserve_percent)

    def round(self, calls: int, held: int | None, text: Callable[[], str]) -> None:
        """A typed turn's request asks for `calls` calls: its conversation holds `held` tokens, else what `text` counts."""
        self.room.restart(held if held is not None else count(text()))
        self.room.expect(calls)

    async def open(self) -> None:
        """Connect to the harness's enabled servers, at once, and list their tools. Each server's
        connection lives in a task of its own, which opens it and closes it (the MCP client's transports
        must be left in the task that entered them), so a server that fails takes nothing else with it.
        Calls may come from any task."""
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
            for t in listed:
                self._offer(cfg, t)

    def _offer(self, cfg: McpServer, t) -> Tool | None:
        """Offers a listed tool to the model, after those it has; None, with the reason kept, for one it may not have."""
        remote = t.name
        if remote in self.harness.disabled_tools or remote in cfg.disabled_tools:
            self.left_out[remote] = "disabled"
            return None
        taken = set(self.tools) | self.reserved
        name = remote if remote not in taken else f"{cfg.name}__{remote}"
        if not _NAME.fullmatch(name):
            self.left_out[remote] = "name the realtime APIs cannot take"
            return None
        if name in taken:
            self.left_out[remote] = "offered under a name another tool has"
            return None
        tool = Tool(name=name, server=cfg.name, remote_name=remote, description=str(t.description or t.title or remote),
                    parameters=_parameters(t),
                    reads=_only_reads(t))
        self.left_out.pop(remote, None)
        self.tools[name] = tool
        return tool

    def _compare(self, state: ServerState, listed) -> None:
        """What a server offers now against what the model was offered of it: a tool it withdrew, or whose inputs changed.
        The model keeps the list it has; `call` goes by this."""
        now = {t.name: _parameters(t) for t in listed}
        reads = {t.name for t in listed if _only_reads(t)}
        for tool in self.tools.values():
            if tool.server != state.config.name:
                continue
            tool.reads = tool.reads and tool.remote_name in reads
            self.changed.pop(tool.name, None)
            self.inputs.pop(tool.name, None)
            if tool.remote_name not in now:
                self.changed[tool.name] = f"the tool {tool.name!r} is no longer offered by its server"
            elif now[tool.remote_name] != tool.parameters:
                self.inputs[tool.name] = now[tool.remote_name]

    async def refresh(self, fits: Callable[[list[dict]], bool] = lambda more: True) -> Refreshed | None:
        """The tools of every server that said they changed, listed again, once each and at the same time; None when there
        is nothing to tell the model. Called between a tool's result and the model's next request. What is new is offered
        whole or, when it does not fit (`fits`, given all of it), not at all. A server that fails or hangs keeps the list it
        has, and is asked again next time, REFRESH_FAILURES times at most."""
        async with self.refreshing:
            asked = [s for s in self.servers.values() if s.session is not None and s.refresh_failed < REFRESH_FAILURES]
            late = [s for s in asked if s.waits and not s.stale and s.quiet < NOTICE_WAITS]
            for s in asked:
                s.waits = False
            if not self.grows:
                return None
            if late and not any(s.stale for s in asked):
                waits = [asyncio.ensure_future(s.noticed.wait()) for s in late]
                await asyncio.wait(waits, timeout=NOTICE_WAIT_S, return_when=asyncio.FIRST_COMPLETED)
                for w in waits:
                    w.cancel()
                for s in late:
                    s.quiet += not s.stale
            stale = [s for s in asked if s.stale]
            if not stale:
                return None
            loop = asyncio.get_running_loop()
            started = loop.time()
            for s in stale:
                s.noticed.clear()
            seen = [s.notices for s in stale]           # a notice that comes while a server is asked counts for the next time
            took: dict[int, int] = {}

            async def ask(s: ServerState):
                try:
                    return await asyncio.wait_for(list_tools(s.session), REFRESH_TIMEOUT_S)
                finally:
                    took[s.index] = round((loop.time() - started) * 1000)
            answers = await asyncio.gather(*(ask(s) for s in stale), return_exceptions=True)
            out, counts, answered = Refreshed(), [], False
            for s, n, listed in zip(stale, seen, answers):
                if isinstance(listed, BaseException):
                    if not isinstance(listed, Exception):
                        raise listed
                    s.refresh_failed += 1
                    counts.append((s, "timeout" if isinstance(listed, TimeoutError) else "failed", 0, 0))
                    continue
                answered, s.listed = True, n
                self._compare(s, listed)
                had = {t.remote_name for t in self.tools.values() if t.server == s.config.name}
                fresh = [t for t in listed if t.name not in had]
                added = [t for t in (self._offer(s.config, t) for t in fresh) if t is not None]
                out.added += added
                counts.append((s, "ok", len(added), len(fresh) - len(added)))
            if out.added and not fits(out.functions()):
                self.withdraw(out, "not offered: it does not fit in this conversation any more")
                out.too_much = True
                counts = [(s, result, 0, refused + added) for s, result, added, refused in counts]
            for s, result, added, refused in counts:
                logs.line("INFO" if result == "ok" else "WARNING",
                          f"call.tools_refreshed sid={logs.code(self.sid)} server_index={s.index} result={result} "
                          f"added={added} refused={refused} total={len(self.tools)} ms={took[s.index]}")
            return out if answered else None

    def withdraw(self, refreshed: Refreshed, why: str) -> None:
        """Takes back what `refreshed` added: the model does not have it, so a call to it is refused."""
        for t in refreshed.added:
            self.tools.pop(t.name, None)
            self.left_out[t.name] = why
        refreshed.added, refreshed.not_taken = [], True

    async def _hold(self, state: ServerState, ready: asyncio.Future) -> None:
        """One server's connection, from open to close, in this task."""
        try:
            async with contextlib.AsyncExitStack() as stack:
                async with asyncio.timeout(CONNECT_TIMEOUT_S):
                    session = await self._connect(stack, state.config, self.harness.tool_timeout_seconds,
                                                  self._listener(state), self.sid)
                    listed = await list_tools(session)
                ready.set_result((session, listed))
                await state.stop.wait()
        except BaseException as e:  # noqa: BLE001  # reported through `ready`; a closing call ends here too
            if not ready.done():
                ready.set_exception(e if isinstance(e, Exception) else RuntimeError(type(e).__name__))

    def _listener(self, state: ServerState):
        """What a server's connection tells beside its answers: here, only that its tools changed."""
        async def heard(message) -> None:
            if getattr(message, "method", None) != "notifications/tools/list_changed":
                return
            if not self.grows and not state.notices:
                logs.line("INFO", f"call.tools_fixed sid={logs.code(self.sid)} server_index={state.index}")
            state.notices, state.quiet = state.notices + 1, 0
            state.noticed.set()
        return heard

    @staticmethod
    async def _connect(stack: contextlib.AsyncExitStack, cfg: McpServer, tool_timeout_s: float, heard=None, sid: str = ""):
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
            client = await stack.enter_async_context(_http_client(sid, headers=cfg.headers or None, timeout=timeout))
            # A network error under one request fails that request (ConnectionClosedError) and leaves the transport
            # open: the SDK's default closed it, so a read timeout under one call (30 s until 0.4.12) failed every call
            # after it at once, and every other call then under way
            streams = await stack.enter_async_context(streamable_http_client(cfg.url, http_client=client,
                                                                             **streamable_options(streamable_http_client)))
        read, write = streams[0], streams[1]
        session = await stack.enter_async_context(ClientSession(read, write, message_handler=heard))
        await session.initialize()
        return session

    def functions(self) -> list[dict]:
        return [t.function() for t in self.tools.values()]

    async def call(self, name: str, arguments: str | dict, call_id: str | None = None) -> dict:
        """Run one call and return its output object, which is also what the record keeps. `call_id` is the
        provider's id for the function call, sent with it as CALL_ID_META; None when the provider gave none."""
        tool = self.tools.get(name)
        share, tokens = self.room.take(self._answer_window(tool))
        try:
            out = await self._call(tool, name, arguments, call_id, tokens)
        finally:
            self.room.give_back(share)          # however it ended: what it answered is counted instead
        self.room.answered(count(json.dumps(out, ensure_ascii=False)))
        return out

    def _answer_window(self, tool: Tool | None) -> int:
        """The window a tool's server is to be told the room of; 0 for a server that is not told."""
        given = self.servers[tool.server].config.answer_window_tokens if tool is not None else 0
        return min(given, self.harness.context_window_tokens or given)

    async def _call(self, tool: Tool | None, name: str, arguments: str | dict, call_id: str | None,
                    answer_tokens: int | None) -> dict:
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
        if name in self.inputs and not _takes(self.inputs[name], arguments):
            return {"error": "refused", "detail": f"the tool {name!r} takes different inputs than this call was set up with"}
        session = state.session
        timeout = self.harness.tool_timeout_seconds
        meta = {CALL_ID_META: str(call_id)} if call_id else {}
        if answer_tokens is not None:
            meta[ANSWER_TOKENS_META] = answer_tokens
        try:
            result = await asyncio.wait_for(session.call_tool(tool.remote_name, arguments, meta=meta or None), timeout)
        except asyncio.TimeoutError:
            state.waits = state.says_when_tools_change()
            if not tool.reads:
                self._uncertain(state, "timeout")
                return {"error": "timeout", "detail": UNCERTAIN}
            return {"error": "timeout", "detail": f"the tool did not answer within {timeout:g} second{'' if timeout == 1 else 's'}"}
        except Exception as e:  # noqa: BLE001  # the model is told, and the record keeps it
            gone = _connection_gone(e)
            if gone and state.session is session:
                state.broken = True             # this call is not run again (the server may have run it): the next one
            if not tool.reads and not _not_run(e):
                self._uncertain(state, type(e).__name__, getattr(getattr(e, "error", None), "code", None))
                return {"error": "tool_error", "detail": UNCERTAIN}
            return {"error": "tool_error", "detail": f"{type(e).__name__}: {e}"}        # whole: the model reads why
        state.waits = state.says_when_tools_change()
        text = output_text(result)
        if getattr(result, "is_error", False):
            return {"error": "tool_error", "detail": text}
        task = started_task(result) if self.servers[tool.server].config.starts_tasks else None
        if task and self.on_task is not None:
            self.on_task(name, task, str(call_id) if call_id else None)
        return {"status": "done", "output": text}

    def _uncertain(self, state: ServerState, why: str, code: int | None = None) -> None:
        """What the model is not told of a call that is uncertain: why, and an error's number, for the log. No words of it."""
        logs.line("WARNING", f"call.tool_uncertain sid={logs.code(self.sid)} server_index={state.index} why={logs.code(why)}"
                             + (f" code={code}" if isinstance(code, int) else ""))

    async def _reopen(self, state: ServerState) -> bool:
        """Connect to a server again whose connection closed or broke, once, for the call about to run on it: initialize
        and list its tools, in a task of its own as at open. Its tools are checked against the ones the model was offered
        (`_compare`), as after a notice that they changed. Calls that find it broken together wait for the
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
            self._compare(state, listed)
            had = ({t.remote_name for t in self.tools.values() if t.server == state.config.name} | set(self.left_out)
                   | set(self.harness.disabled_tools) | set(state.config.disabled_tools))
            if self.grows and any(t.name not in had for t in listed):
                state.notices += 1              # its notice went with the old connection: the next refresh brings them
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
