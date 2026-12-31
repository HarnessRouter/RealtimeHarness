"""The UHP server: Core on text turns (design §6.4), and the Realtime chapter as proposed (design §6).

Version 2026-10-04 of the Unified Harness Protocol (unifiedharnessprotocol.org). Core here means:
discovery, harness and model discovery, tasks in blocking, streaming and background modes, sessions chained
by `previous_response_id`, cancellation and the error model. A realtime call is a session too: its turns
are created by speech instead of by `POST /v1/responses`, and read through the same endpoints.

The objects live in this process. A harness keeps its own record of every call it serves; a server in
front of it (HarnessRouter) keeps the durable one.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import urllib.parse
import hmac
import json
import os
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import __version__
from . import gemini, live, logs
from .call import AnswersAll, CallRecord, NotReady, TextRefused, billed, run_call
from . import webrtc
from .device import DeviceLink
from .config import BRAIN_APIS, BRAIN_EFFORTS, ConfigError, HarnessConfig
from .credentials import Brain, CredentialError, Credentials, HandedBrain, HandedUpstreams, ServerCall
from .brainturn import run_brain_turn, unless_cancelled
from .textturn import Listener, TurnResult, failure, run_text_turn
from .tools import TASK_ID, ToolExecutor

VERSIONS = ["2026-10-04"]
BASE = "realtime"
BASE_LABEL = "Realtime"
DEFAULT_MODEL = "gpt-realtime-2.1"
TERMINAL = {"completed", "failed", "incomplete", "cancelled"}
KEEPALIVE_S = 15
# Request fields this server acts on; anything else a request carries is ignored and named in
# metadata.ignored_fields (Tasks §1.1). `tools` and `include` are reserved and always ignored. An operator's
# request also acts on OPERATOR_FIELDS (Server._place).
ACTED_ON = {"input", "model", "metadata", "stream", "previous_response_id", "instructions", "store",
            "background", "max_step", "timeout_seconds"}
OPERATOR_FIELDS = {"harness", "upstream", "brain"}
# A session an operator's text turn placed is not kept for ever: FINISHED_TTL_S seconds after its last turn ended, or
# sooner once more than FINISHED_MAX such sessions are held (the oldest first), it is dropped with its responses. Both are
# the server's to set (RTH_FINISHED_TTL_S, RTH_FINISHED_MAX). A request that names a dropped session or one of its
# responses, with the key that made it, is told so (410 session_expired), with which bound dropped it; the server remembers
# that for as long again (the same two bounds), and only then does the id read as one it never had. Any other key gets the
# 404 of an id this server never had, as before. A session with a running task or a call is never dropped.
# The longest a text turn runs, its connections to the tools included: a request's `timeout_seconds` may ask for less, and a
# longer one is cut to this. The server's to set (RTH_TYPED_RUN_MAX_S).
TYPED_RUN_MAX_S = 1_800
# A streamed turn an operator placed ends when nobody has read it for this long: its stream is gone and nothing asks for the
# response. An operator's turn is somebody's elsewhere, and that server either reads it or is gone.
UNREAD_S = 120
FINISHED_TTL_S = 86_400
FINISHED_MAX = 100_000
# How long the key of a brain handed for one text turn is remembered as used (Server._claim_brain), in seconds
BRAIN_KEY_KEPT_S = 86_400
# A task's result the operator puts into a live call (POST /v1/sessions/{id}/items): the tool it is the result of is named
# as a function is; its text goes in whole, however long (the provider may refuse it); its arguments are a JSON object of
# at most ITEM_ARGUMENTS_MAX characters, the one bound, so that one request cannot hold the server's memory: past it the
# request is refused, saying so. A call takes as many as come, in the order they come, one every ITEM_INTERVAL_S seconds: one that comes sooner
# waits for its turn, and is never refused for it (Server.put_tool_result). One that comes while the device is away (the
# call is paused), the call is still starting, or the provider's connection is being replaced waits for it for as long as
# the call lasts, never on a timer; one still waiting when the call ends gets 409 call_ended, and the call's record counts
# it (undelivered.results).
TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
ITEM_ARGUMENTS_MAX = 1_000_000
ITEM_INTERVAL_S = 2.0
# Data the model is only to know (`respond` false: what changed on the caller's screen, say) is not a result: it asks for no
# answer, so it has a pace of its own: one straight after a result, or before it, waits for nothing but its place.
NOTE_INTERVAL_S = 0.5
STATUS_HTTP = {"invalid_request_error": 400, "authentication_error": 401, "permission_error": 403,
               "rate_limit_error": 429, "harness_error": 500, "server_error": 500}


class UhpError(Exception):
    def __init__(self, status: int, code: str, message: str, etype: str = "invalid_request_error",
                 param: str | None = None, detail: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.etype, self.param, self.detail = status, code, message, etype, param, detail

    def envelope(self) -> dict:
        return {"error": {"type": self.etype, "code": self.code, "message": self.message, "param": self.param,
                          "detail": self.detail}}


def _rid(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(16)}"


def harness_id(h: HarnessConfig) -> str:
    return h.id if h.id.startswith("chrn_") else f"chrn_{h.id}"


_KEY_IDS: dict[str, str] = {}


def key_id(key: str) -> str:
    """A key's id in this process: `k_` and 12 random hex digits, given to a key the first time it is named and kept for
    it until the process ends. It names which key made a session (sessions live in this process only) and is not made
    from the key, so it says nothing about it: a session keeps this, never the key. Only keys the server was configured
    with are named here, after the token matched one."""
    kid = _KEY_IDS.get(key)
    if kid is None:
        kid = _KEY_IDS.setdefault(key, "k_" + secrets.token_hex(6))
    return kid


def matching_key(token: str, keys) -> str | None:
    """The configured key a bearer token is, or None. The token is compared with every key, as bytes, in constant
    time and with no early exit on a match, so how long the check takes does not tell which key, or how much of
    one, a token matched."""
    if not token:
        return None
    given, found = token.encode("utf-8"), None
    for k in keys:
        if hmac.compare_digest(given, k.encode("utf-8")):
            found = k
    return found


@dataclass
class Dropped:
    """A finished session the server dropped (Server._sweep), as it is remembered: whose it was, why, and its ids."""
    key_id: str
    why: str                    # ttl | max
    ended_at: float             # when its last turn ended (Server.clock)
    dropped_at: float
    ids: list[str]              # the session's id, then its responses'
    ttl_s: float                # the bounds in force when it was dropped
    max: int


@dataclass
class Session:
    id: str
    harness: HarnessConfig
    key_id: str                 # the id of the key that made it (key_id): only that key reads, continues or cancels it
    items: list[dict] = field(default_factory=list)      # the conversation so far, as UHP items
    running: str | None = None                           # the response in flight
    last_response_id: str | None = None
    kind: str = "text"                                   # text | realtime
    created_at: int = field(default_factory=lambda: int(time.time()))
    handed: bool = False        # its harness came from an operator's request: its secrets go when a turn or call ends
    expires: bool = False       # an operator's text turn placed it: dropped a while after its last turn (Server._sweep)
    task_ids: list[str] = field(default_factory=list)
    # the Idempotency-Key of each task result that went into its call -> the call_id it went in under, for the session's
    # life (a call's session is kept while the server runs): a result sent again is answered with the first, and never
    # put in twice. One entry per result that went in, as the call's record keeps one per result too.
    results_in: dict[str, str] = field(default_factory=dict)
    # one still going in (its own task, which goes on when the request that sent it goes away): a repeat waits for it
    results_going: dict[str, asyncio.Task] = field(default_factory=dict)


def _drop_secrets(h: HarnessConfig) -> None:
    """An operator's harness once its turn or call is over: its MCP servers' headers (their tokens) are dropped."""
    for s in h.mcp_servers:
        s.headers = {}


@dataclass
class Call:
    """A realtime session's call: the device's one-time connect token, the record and the event stream."""
    session: Session
    model: str
    token: str
    token_expires: float
    record: CallRecord | None = None
    credentials: Credentials | None = None        # this call's way to the provider: its own, or the server's
    status: str = "connecting"                    # connecting | live | paused | ended
    reason: str | None = None
    token_used: bool = False
    transport: str = "websocket"
    resume_token: str = ""                        # the device's way back after a dropped connection (R-11)
    resume_held: str = ""                         # the token a device came back with, good until it is heard from
    device: DeviceLink | webrtc.WebRTCDevice | None = None
    task: asyncio.Task | None = None
    events: list[dict] = field(default_factory=list)
    subscribers: list[asyncio.Queue] = field(default_factory=list)
    ended: asyncio.Event = field(default_factory=asyncio.Event)       # asks a live call to end
    closed: asyncio.Event = field(default_factory=asyncio.Event)      # the call is over
    end_reason: list[str] = field(default_factory=list)
    # the running call's way in for a task's result (run_call's `attach`): set while it runs, None before and after
    deliver: Callable[[str, str, str], Awaitable[str]] | None = None
    # one item at a time goes in, the first to come first (an asyncio.Lock is handed on in the order it was asked for)
    items: asyncio.Lock = field(default_factory=asyncio.Lock)
    # when the last one went in (Server.clock), by `respond`: a result, and data that asks for no answer
    went_in: dict[bool, float] = field(default_factory=dict)
    greet: bool = False                           # the model speaks first (an operator's `greet`)
    waiting_items: int = 0                        # tasks' results in put_tool_result that have not gone in yet
    started: float = 0.0                          # when the call began to run (time.monotonic), for the log's minutes

    def publish(self, ev: dict) -> None:
        ev = {**ev, "sequence_number": len(self.events)}     # one gapless sequence across the whole call
        self.events.append(ev)
        for q in list(self.subscribers):
            q.put_nowait(ev)


CONNECT_TOKEN_TTL_S = 60
RESUME_GRACE_S = 20                               # design §9: a dropped device has this long to come back


@dataclass
class Task:
    id: str
    session: Session
    model: str
    created_at: int
    previous_response_id: str | None
    store: bool
    metadata: dict
    status: str = "in_progress"
    output: list[dict] = field(default_factory=list)
    usage: dict | None = None
    error: dict | None = None
    incomplete_details: dict | None = None
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    subscribers: list[asyncio.Queue] = field(default_factory=list)
    runner: asyncio.Task | None = None
    # how many times the turn was asked of the provider: 2 when the first failed before anything reached the caller and
    # nothing was billed (Server._run), with that failure's type, code and param (never its words)
    attempts: int = 1
    first_attempt_error: dict | None = None
    # the streams reading the turn now, and when the last one left or the response was last asked for (Server._unread)
    readers: int = 0
    read_at: float = 0.0

    def to_dict(self) -> dict:
        return {"id": self.id, "object": "response", "created_at": self.created_at, "status": self.status,
                "error": self.error if self.status == "failed" else None, "incomplete_details": self.incomplete_details,
                "previous_response_id": self.previous_response_id, "model": self.model,
                "output": [dict(i) for i in self.output], "store": self.store, "usage": self.usage,
                "metadata": dict(self.metadata), "attempts": self.attempts,
                "first_attempt_error": dict(self.first_attempt_error) if self.first_attempt_error else None}

    def publish(self, ev: dict) -> None:
        for q in list(self.subscribers):
            q.put_nowait(ev)


class StreamListener(Listener):
    """A text turn's progress as UHP stream events (Streaming §2): per item, added, then its text, then done. And as
    `turn.*` log lines, codes and numbers only, as a call's steps are logged (logs.py)."""

    def __init__(self, task: Task):
        self.task = task
        self.attempt = 1
        self.requests = 0

    def _where(self) -> str:
        return f"sid={self.task.session.id} response={self.task.id} attempt={self.attempt}"

    async def connected(self, code: str | None) -> None:
        if code is None:
            logs.line("INFO", f"turn.connect {self._where()} result=ok")
        else:
            logs.line("WARNING", f"turn.connect {self._where()} result=failed code={logs.code(code)}")

    async def stepped(self, step: int, calls: int) -> None:
        logs.line("INFO", f"turn.step {self._where()} step={step} tool_calls={calls}")

    async def requested(self, n: int, numbers: dict, usage: dict | None = None) -> None:
        self.requests += 1
        if usage is not None:
            # A snapshot of the whole typed turn, including any previous tool rounds.
            self.task.usage = usage
            self.task.publish({"type": "response.usage", "response_id": self.task.id, "usage": dict(usage)})
            await asyncio.sleep(0)  # let waiting readers see the total before dispatching more work
        logs.line("INFO", f"turn.request {self._where()} n={n} "
                          + " ".join(f"{k}={v}" for k, v in numbers.items() if v is not None))

    def _index(self, item: dict) -> int:
        return next(i for i, it in enumerate(self.task.output) if it is item)

    async def item_added(self, item: dict) -> None:
        self.task.output.append(item)              # a read while the turn runs sees what it has made so far
        shell = dict(item)
        if item["type"] == "message":
            shell["content"] = []
        self.task.publish({"type": "response.output_item.added", "output_index": self._index(item), "item": shell})
        if item["type"] == "message":
            self.task.publish({"type": "response.content_part.added", "output_index": self._index(item), "item_id": item["id"],
                               "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})

    async def text_delta(self, item: dict, delta: str) -> None:
        self.task.publish({"type": "response.output_text.delta", "output_index": self._index(item), "item_id": item["id"],
                           "content_index": 0, "delta": delta})

    async def item_done(self, item: dict) -> None:
        idx = self._index(item)
        if item["type"] == "message":
            text = item["content"][0]["text"]
            self.task.publish({"type": "response.output_text.done", "output_index": idx, "item_id": item["id"],
                               "content_index": 0, "text": text})
            self.task.publish({"type": "response.content_part.done", "output_index": idx, "item_id": item["id"],
                               "content_index": 0, "part": dict(item["content"][0])})
        elif item["type"] == "function_call":
            self.task.publish({"type": "response.function_call_arguments.done", "output_index": idx, "item_id": item["id"],
                               "arguments": item.get("arguments") or "{}"})
        self.task.publish({"type": "response.output_item.done", "output_index": idx, "item": dict(item)})


def _input_text(items: list) -> str:
    """Input items as the user's text: their input_text parts, joined."""
    parts: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        content = it.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts += [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") in ("input_text", "text")]
        elif it.get("type") == "input_text":
            parts.append(str(it.get("text") or ""))
    return "\n".join(p for p in parts if p)


def _message_text(it: dict) -> str:
    content = it.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content
                       if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text"))
    return ""


TASK_ENDS = ("completed", "failed", "incomplete", "cancelled")


IDEMPOTENCY_KEY_MAX = 256       # characters: a client's key names one request (the gateway's: task-result.<task id>)


def _idempotency_key(value: str | None) -> str | None:
    """A request's Idempotency-Key header: None without one; 422 for one that is too long or not printable ASCII."""
    key = (value or "").strip()
    if not key:
        return None
    if len(key) > IDEMPOTENCY_KEY_MAX or not all(" " <= ch <= "~" for ch in key):
        raise UhpError(422, "invalid_input", f"Idempotency-Key is at most {IDEMPOTENCY_KEY_MAX} printable ASCII characters.",
                       param="Idempotency-Key")
    return key


def _duplicate(call_id: str) -> dict:
    return {"delivered": True, "call_id": call_id, "truncated": False, "duplicate": True}


def _tool_result_item(body: dict) -> tuple[str, str, str, dict | None, bool]:
    """A request's task result: the tool, the text, the arguments, the task it ends ({id, status}) when the request names
    one, and whether the model is to answer it. 422 invalid_input, naming the field, for one that cannot be used."""
    tool = body.get("tool")
    if not isinstance(tool, str) or not TOOL_NAME.fullmatch(tool):
        raise UhpError(422, "invalid_input", "tool names the tool this is the result of: a lowercase letter, then at "
                       "most 31 lowercase letters, digits or underscores.", param="tool")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        raise UhpError(422, "invalid_input", "text is the task's result, a string with something in it.", param="text")
    arguments = body.get("arguments")
    if arguments is None:
        arguments = "{}"
    if not isinstance(arguments, str):
        raise UhpError(422, "invalid_input", "arguments is a JSON object, as a string.", param="arguments")
    if len(arguments) > ITEM_ARGUMENTS_MAX:
        raise UhpError(422, "invalid_input", f"arguments is a JSON object, as a string of at most {ITEM_ARGUMENTS_MAX:,} "
                       f"characters; this one is {len(arguments):,}.", param="arguments",
                       detail={"max_chars": ITEM_ARGUMENTS_MAX, "chars": len(arguments)})
    try:
        parsed = json.loads(arguments)
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        raise UhpError(422, "invalid_input", "arguments is a JSON object, as a string.", param="arguments")
    task = body.get("task")
    if task is not None and not (isinstance(task, dict) and isinstance(task.get("id"), str) and TASK_ID.fullmatch(task["id"])
                                 and task.get("status") in TASK_ENDS):
        raise UhpError(422, "invalid_input", "task is the task this result ends: its id, and its status, one of "
                       f"{', '.join(TASK_ENDS)}.", param="task")
    respond = body.get("respond", True)
    if not isinstance(respond, bool) or (task and not respond):
        raise UhpError(422, "invalid_input", "respond is false for data the model is only to know, and true (or left out) for "
                       "a result it answers; a result that ends a task is always answered.", param="respond")
    return tool, text, arguments, {"id": task["id"], "status": task["status"]} if task else None, respond


def _said(items: list) -> list[dict]:
    """The user and assistant messages among input items, as a session keeps them. Items that are not messages (a tool
    call, its output) are not read, and a message without text is none."""
    out = []
    for it in items:
        if not isinstance(it, dict) or it.get("type", "message") != "message":
            continue
        role = it.get("role") or "user"
        if role not in ("user", "assistant"):
            raise UhpError(400, "invalid_input", "The conversation in input holds user and assistant messages; "
                           "a turn's own instructions go in instructions.", param="input")
        said = _message_text(it)
        if said.strip():
            out.append({"id": _rid("msg"), "type": "message", "role": role, "status": "completed",
                        "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": said}]})
    return out


def _call_input(inp) -> list[dict]:
    """The conversation a call starts with: what was said before it, and what else its model should know that is no
    instruction. All of it is earlier than the call, so nothing in it is answered by itself (call._seeded). It is kept out
    of the harness's instructions because a provider takes only so much of those, and refuses a session whose
    instructions are longer. A string is one user message; None is no conversation."""
    if inp is None:
        return []
    if isinstance(inp, str):
        return _said([{"role": "user", "content": inp}])
    if isinstance(inp, list):
        return _said(inp)
    raise UhpError(400, "invalid_input", "input is a string or a list of input items.", param="input")


def _replayable(output: list[dict]) -> list[dict]:
    """A step limit can leave a tool request without a result. Keep it in the response,
    but skip it in future model input. Some providers reuse an empty call id."""
    from collections import Counter

    answers = Counter(i.get("call_id") for i in output if i.get("type") == "function_call_output")
    kept = []
    for item in output:
        if item.get("type") == "function_call":
            cid = item.get("call_id")
            if not answers[cid]:
                continue
            answers[cid] -= 1
        kept.append(item)
    return kept


def _turn_input(inp) -> tuple[list[dict], str]:
    """A request's input: the earlier conversation it carries, as the session's items, and the user's new text.

    A string is the new text. In a list of input items, what follows the last assistant message is the new text,
    read as before (its input_text parts, joined); the user and assistant messages up to that one are the
    conversation so far, so a client that keeps its own transcript can continue a conversation this server no
    longer holds, with no previous_response_id. A list with no assistant message is all new text, as it always
    was. Items that are not messages (a tool call, its output) are not read, as before."""
    if isinstance(inp, str):
        text = inp
        earlier: list[dict] = []
    elif isinstance(inp, list):
        cut = next((i + 1 for i in range(len(inp) - 1, -1, -1)
                    if isinstance(inp[i], dict) and inp[i].get("role") == "assistant"), 0)
        earlier = _said(inp[:cut])
        text = _input_text(inp[cut:])
    else:
        raise UhpError(400, "invalid_input", "input is a string or a list of input items.", param="input")
    return earlier, text


class Server:
    def __init__(self, harnesses: list[HarnessConfig], credentials: Credentials | None, api_keys: set[str],
                 models: list[str] | None = None, operator_keys: set[str] | None = None,
                 finished_ttl_s: float | None = None, finished_max: int | None = None,
                 typed_run_max_s: float | None = None):
        # An operator key is the key of a server this harness works for (HarnessRouter). It is an API key
        # that may also hand a call or a text turn its configuration and its provider connection (_place); a
        # server with one needs no harness of its own.
        self.operator_keys = set(operator_keys or ())
        if not harnesses and not self.operator_keys:
            raise ValueError("a server needs at least one harness")
        self.harnesses = {harness_id(h): h for h in harnesses}
        self.default_harness = harness_id(harnesses[0]) if harnesses else ""
        self.credentials = credentials
        self.api_keys = set(api_keys) | self.operator_keys
        self.models = models or [DEFAULT_MODEL]
        self.tasks: dict[str, Task] = {}
        self.sessions: dict[str, Session] = {}
        self.calls: dict[str, Call] = {}                     # by session id
        self.tokens: dict[str, str] = {}                     # connect token -> session id
        # expiring sessions with nothing running and no call, by when their last turn ended, the oldest first
        self.finished: OrderedDict[str, float] = OrderedDict()
        self.finished_ttl_s = float(FINISHED_TTL_S if finished_ttl_s is None else finished_ttl_s)
        self.finished_max = int(FINISHED_MAX if finished_max is None else finished_max)
        self.typed_run_max_s = float(TYPED_RUN_MAX_S if typed_run_max_s is None else typed_run_max_s)
        self.clock = time.monotonic
        self.brain_keys: dict[str, float] = {}               # sha256 of a handed brain's key -> when a turn took it
        # what was dropped, by session id, oldest first: (the key that made it, why, when, its session and response ids)
        self.dropped: OrderedDict[str, Dropped] = OrderedDict()
        self.dropped_ids: dict[str, str] = {}               # a dropped session's id or response id -> the session's id

    # ── discovery ────────────────────────────────────────────────────────────────────────────
    def discovery(self) -> dict:
        return {"object": "uhp.discovery", "protocol": "uhp", "versions": VERSIONS, "default_version": VERSIONS[0],
                "conformance_class": "core",
                "capabilities": {"streaming": True, "sessions": True, "cancellation": True, "files_input": False,
                                 "files_output": False, "session_listing": False, "harness_management": False,
                                 # the items route dedupes by Idempotency-Key; the flag waits for text turns
                                 "session_sharing": False, "idempotency": False, "plugins": False, "environments": False,
                                 "memories": False,
                                 # the Realtime chapter, proposed for the next version (design §6.2): additive
                                 "realtime": True},
                "realtime_transports": ["websocket"] + (["webrtc"] if webrtc.available() else []),
                "implementation": {"name": "realtime-harness", "version": __version__}}

    def harness(self, hid: str) -> HarnessConfig:
        h = self.harnesses.get(hid)
        if h is None:
            raise UhpError(404, "harness_not_found", "No harness with that id.", param="harness_id")
        return h

    def harness_dict(self, h: HarnessConfig) -> dict:
        return {"id": harness_id(h), "object": "harness", "name": h.name, "base": BASE, "baseLabel": BASE_LABEL,
                "defaultModel": h.default_model or self.models[0], "systemPrompt": h.instructions,
                "mcpServers": [{"name": s.name, "url": s.url, "transport": s.transport, "enabled": s.enabled}
                               for s in h.mcp_servers],
                "skills": [], "plugins": [], "disabledTools": list(h.disabled_tools), "maxStep": None,
                "timeoutSeconds": None}

    def model_list(self) -> list[dict]:
        ok = self.credentials is not None
        return [{"id": m, "available": ok, "backend": BASE} for m in self.models]

    # ── what a call or a text turn runs with ─────────────────────────────────────────────────
    def _place(self, body: dict, operator: bool, what: str, busy: str, kid: str) -> tuple[Session | None, HarnessConfig,
                                                                                         Credentials | None, str, set[str]]:
        """The session a request continues (None for a new one), the harness, the provider connection and the model
        it runs on, and which of OPERATOR_FIELDS it acted on: one rule for a call and a text turn (`what` names
        which, in a refusal).

        `operator`: the request carried an operator key. Only then are `harness` (the configuration) and
        `upstream` (the way to the provider) read; from any other caller they are fields this server does not act
        on, named in metadata.ignored_fields like any other. So the configuration stays its owner's: the server
        the harness works for, never its caller (design §2.1).

        `kid`: the id of the key the request carried. A session it continues is that key's own, or it is not found
        (`continued`), so no other key brings an upstream to it."""
        meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        prev = body.get("previous_response_id")
        given = body.get("harness") if operator and body.get("harness") is not None else None
        upstream = body.get("upstream") if operator and body.get("upstream") is not None else None
        brain = body.get("brain") if operator and body.get("brain") is not None else None
        if given is not None and prev:
            raise UhpError(400, "invalid_input", f"A {what} that continues a session keeps that session's harness.",
                           param="harness")
        session = self.continued(str(prev), meta, kid) if prev else None
        if session is not None and (session.running is not None or self.live_call(session)):
            raise UhpError(409, "session_busy", busy)
        if given is not None:
            h = self._handed_harness(given)
        else:
            h = session.harness if session is not None else self.harness(str(meta.get("harness_id") or self.default_harness))
        credentials = self._handed_upstream(upstream, many=what == "turn") if upstream is not None else self.credentials
        if brain is not None:
            credentials = HandedBrain(credentials, self._handed_brain(brain))
        model = str(body.get("model") or h.default_model or self.models[0])
        if upstream is not None or (what == "turn" and brain is not None and live.is_live(model)):
            # The operator brings the way to the provider, so the model is the operator's to choose: this server's
            # own list says what its own credentials run, and a model the operator's provider does not run is
            # refused there, at the first connection. A text turn on GPT-Live opens no voice, so its brain is that way.
            if not model.strip() or len(model) > 200:
                raise UhpError(400, "invalid_input", f"model names the {what}'s realtime model.", param="model")
        elif model not in self.models:
            raise UhpError(422, "model_unavailable", f"This server does not run {model!r}.", param="model",
                           detail={"available": list(self.models)})
        if live.is_live(model):
            # GPT-Live speaks and listens only: what the caller asks is worked out by the harness's brain model, and a
            # typed turn is answered by that brain alone (brainturn.py)
            if not h.brain_model and brain is None:
                raise UhpError(422, "brain_model_required", f"{model} hands its reasoning to a brain model, and the "
                               "harness names none (brain_model).", param="model")
        handed = (({"harness"} if given is not None else set()) | ({"upstream"} if upstream is not None else set())
                  | ({"brain"} if brain is not None else set()))
        return session, h, credentials, model, handed

    def _handed_harness(self, given) -> HarnessConfig:
        """The configuration an operator hands one call or text turn: a harness file's fields, taken as written."""
        if not isinstance(given, dict):
            raise UhpError(400, "invalid_input", "harness is an object: a harness file's fields.", param="harness")
        try:
            return HarnessConfig.from_dict(given, env=False)
        except (ConfigError, TypeError, ValueError) as e:
            raise UhpError(400, "invalid_input", f"harness: {e}", param="harness") from None

    def _handed_brain(self, given) -> Brain:
        """The brain an operator hands one call or text turn: {base_url, api_key, model, api?, reasoning_effort?,
        appends_tools?}. The
        server that placed the call brokers the model, meters it and keeps its own keys; this one only gets a key good
        for the call. Never logged."""
        if not isinstance(given, dict):
            raise UhpError(400, "invalid_input", "brain is an object: {base_url, api_key, model}.", param="brain")
        base = str(given.get("base_url") or "").strip().rstrip("/")
        u = urllib.parse.urlsplit(base)
        key, model = str(given.get("api_key") or "").strip(), str(given.get("model") or "").strip()
        api = str(given.get("api") or "").strip().lower()
        effort = given.get("reasoning_effort")
        appends = given.get("appends_tools")
        effort = None if effort is None else str(effort).strip().lower()
        why = ("base_url is an http(s) URL" if u.scheme not in ("http", "https") or not u.hostname
               else "api_key is missing" if not key
               else "model names one model" if not model or len(model) > 200
               else f"api is one of {', '.join(BRAIN_APIS)}" if api and api not in BRAIN_APIS
               else f"reasoning_effort is one of {', '.join(BRAIN_EFFORTS)}, or empty"
               if effort and effort not in BRAIN_EFFORTS
               else "appends_tools is true or false" if appends is not None and not isinstance(appends, bool) else "")
        if why:
            raise UhpError(400, "invalid_input", f"brain: {why}.", param="brain")
        return Brain(base_url=base, api_key=key, model=model, headers={}, api=api, reasoning_effort=effort, appends_tools=appends)

    def _handed_upstream(self, given, many: bool = False) -> Credentials:
        """The way to the provider an operator hands one call or text turn: {url, token} (ServerCall). A text turn's may
        be a list of one or two of them (`many`): its first attempt runs on the first, and its one retry on the second
        when there is one (HandedUpstreams). A call takes one."""
        if many and isinstance(given, list):
            if not 1 <= len(given) <= 2:
                raise UhpError(400, "invalid_input", "upstream is an object {url, token}, or a list of one or two of them.",
                               param="upstream")
            return HandedUpstreams([self._handed_upstream(g) for g in given])
        if not isinstance(given, dict):
            raise UhpError(400, "invalid_input", "upstream is an object: {url, token}." + (
                " A list of one or two of them is for a text turn." if isinstance(given, list) else ""), param="upstream")
        try:
            return ServerCall(str(given.get("url") or ""), str(given.get("token") or ""))
        except CredentialError as e:
            raise UhpError(400, "invalid_input", f"upstream: {e}", param="upstream") from None

    # ── tasks ────────────────────────────────────────────────────────────────────────────────
    async def create(self, body: dict, kid: str, subscribe: bool = False,
                     operator: bool = False) -> tuple[Task, asyncio.Queue | None]:
        """A text turn. `operator` as for a call (`_place`): an operator's request may bring the turn's `harness` and
        `upstream`, and the turn then runs on them, on this server's own harness file and credentials otherwise.
        `kid` is the id of the key the request carried, kept on a session the turn makes."""
        if "input" not in body:
            raise UhpError(400, "invalid_input", "input is required.", param="input")
        earlier, text = _turn_input(body.get("input"))
        if not text.strip():
            raise UhpError(400, "invalid_input", "input has no text.", param="input")
        meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        prev = body.get("previous_response_id")
        self._sweep()
        session, h, credentials, model, handed = self._place(body, operator, "turn",
                                                             "This session is already running a task.", kid)
        if credentials is None:
            raise UhpError(503, "server_unavailable", "This server has no model connection configured.", etype="server_error")
        if "brain" in handed:
            self._claim_brain(credentials.handed_brain.api_key)
        if session is None:
            session = Session(id=_rid("hsess"), harness=h, key_id=kid, handed="harness" in handed)
            self.sessions[session.id] = session
        session.expires = session.expires or bool(handed)
        self.finished.pop(session.id, None)                 # running again: not finished
        ignored = sorted(k for k in body if k not in ACTED_ON | (OPERATOR_FIELDS if operator else set()))
        metadata = {**{k: v for k, v in meta.items() if k != "harness_id"}, "session_id": session.id,
                    "harness_id": harness_id(session.harness)}
        if ignored:
            metadata["ignored_fields"] = ignored
        task = Task(id=_rid("resp"), session=session, model=model, created_at=int(time.time()),
                    previous_response_id=str(prev) if prev else None, store=bool(body.get("store", True)), metadata=metadata)
        self.tasks[task.id] = task
        session.task_ids.append(task.id)
        session.running = task.id
        queue: asyncio.Queue | None = None
        if subscribe:                                  # before the turn starts, so no event is missed
            queue = asyncio.Queue()
            task.subscribers.append(queue)
        max_step = body.get("max_step") if isinstance(body.get("max_step"), int) and body["max_step"] > 0 else None
        timeout = body.get("timeout_seconds") if isinstance(body.get("timeout_seconds"), (int, float)) and body["timeout_seconds"] > 0 else None
        instructions = session.harness.instructions
        if isinstance(body.get("instructions"), str) and body["instructions"].strip():
            instructions = f"{instructions}\n\n{body['instructions']}".strip()
        limit = min(timeout or self.typed_run_max_s, self.typed_run_max_s)
        task.read_at = self.clock()
        watched = operator and subscribe and not body.get("background")
        task.runner = asyncio.create_task(self._run(task, credentials, handed & {"upstream", "brain"}, earlier, text,
                                                    instructions, max_step, limit, watched))
        return task, queue

    def _claim_brain(self, key: str) -> None:
        """A handed brain's key is good for one text turn: a second turn that brings it is refused. Kept as its hash
        alone, for BRAIN_KEY_KEPT_S, in this process (the server that made the key is the one that ends it)."""
        now = self.clock()
        for k in [k for k, at in self.brain_keys.items() if now - at > BRAIN_KEY_KEPT_S]:
            del self.brain_keys[k]
        k = hashlib.sha256(key.encode()).hexdigest()
        if k in self.brain_keys:
            raise UhpError(409, "credential_used", "This brain's key was already used for a turn.", param="brain")
        self.brain_keys[k] = now

    async def _run(self, task: Task, credentials: Credentials, handed_ways: set[str], earlier: list[dict], text: str,
                   instructions: str, max_step: int | None, limit: float, watched: bool) -> None:
        """`credentials` are this turn's way to the provider: an operator's upstream (one, or two for the retry)
        or brain, held for this turn only and forgotten when it ends (`handed_ways` names them), or this server's own. `earlier` is the
        conversation the request's input carried, after the session's own.

        A turn that fails before anything reached the caller, with nothing billed, for a reason a new connection may not
        meet (the provider could not be reached, or failed on its own side: `_again`), is asked once more on a new
        connection, on the second upstream when the operator handed two. The response says so (`attempts`,
        `first_attempt_error`).

        `limit` is the turn's time in seconds, from opening its tools on. A `watched` turn also ends when nobody reads
        it any more (`_unread`)."""
        session = task.session
        executor = ToolExecutor(session.harness, sid=session.id)
        brain_turn = live.is_live(task.model)
        history = list(session.items) + earlier
        listener = StreamListener(task)
        user_item = {"id": _rid("msg"), "type": "message", "role": "user", "status": "completed",
                     "content": [{"type": "input_text", "text": text}]}
        result = TurnResult(status="failed", error={"code": "harness_error", "message": "The turn did not run."})
        logs.line("INFO", f"turn.start sid={session.id} response={task.id} kind={'brain' if brain_turn else 'text'} "
                          f"model={logs.code(task.model)} upstream={'yes' if 'upstream' in handed_ways else 'no'} "
                          f"earlier_items={len(history)}")

        async def attempt() -> TurnResult:
            conn = None
            try:
                if brain_turn:
                    # a GPT-Live harness's typed turn: its brain answers, with the tools, and nothing is spoken
                    h = session.harness
                    b = credentials.brain(h.brain_model)
                    return await run_brain_turn(
                        b, api=b.api or h.brain_api,
                        effort=b.reasoning_effort if b.reasoning_effort is not None else h.brain_reasoning_effort,
                        instructions=instructions, executor=executor, history=history, text=text, listener=listener,
                        cancelled=task.cancelled, max_step=max_step)
                conn = await credentials.connect(task.model)
                return await run_text_turn(conn, instructions=instructions, executor=executor, history=history,
                                           text=text, listener=listener, cancelled=task.cancelled, max_step=max_step)
            except CredentialError as e:
                await listener.connected("provider_unavailable")
                return TurnResult(status="failed", error=failure("provider_unavailable", str(e), True))
            finally:
                if conn is not None:
                    await credentials.release(conn)

        async def attempts() -> TurnResult:
            first = await attempt()
            if not self._again(task, first):
                return first
            err = first.error or {}
            said = err.get("provider") or {}
            task.attempts, listener.attempt = 2, 2
            task.first_attempt_error = {"type": said.get("type") or "harness_error",
                                        "code": said.get("code") or err.get("code") or "harness_error",
                                        "param": said.get("param")}
            logs.line("WARNING", f"turn.retry sid={session.id} response={task.id} attempt=2 "
                                 f"first_type={logs.code(task.first_attempt_error['type'])} "
                                 f"first_code={logs.code(task.first_attempt_error['code'])}")
            credentials.again()
            return await attempt()

        watch = asyncio.create_task(self._unread(task)) if watched else None
        try:
            try:
                async with asyncio.timeout(limit) as time_limit:
                    await unless_cancelled(task.cancelled, executor.open())
                    result = TurnResult(status="cancelled") if task.cancelled.is_set() else await attempts()
            except TimeoutError:
                if not time_limit.expired():
                    raise                                   # something inside it gave up waiting, not the turn's time
                result = TurnResult(status="incomplete", output=task.output, usage=task.usage)
                task.incomplete_details = {"reason": "timeout_seconds"}
                for item in task.output:
                    if item.get("status") == "in_progress":
                        item["status"] = "incomplete"
                        await listener.item_done(item)
        except Exception as e:  # noqa: BLE001  # a failed task is a 200 with status failed, never a crash
            result = TurnResult(status="failed", error={"code": "harness_error", "message": f"The turn failed ({type(e).__name__})."})
        finally:
            if watch is not None:
                watch.cancel()
            await executor.close()
            # what an operator handed for this turn alone goes as soon as it is over, however it ended
            if handed_ways:
                credentials.forget()
            if session.handed:
                _drop_secrets(session.harness)
        if task.cancelled.is_set() and result.status != "failed":
            result.status = "cancelled"
        if result.output and len(result.output) >= len(task.output):
            task.output = result.output
        task.usage = result.usage or task.usage
        task.status = result.status
        if result.status == "failed":
            err = result.error or {}
            task.error = {"type": "harness_error", "code": err.get("code") or "harness_error",
                          "message": err.get("message") or "The turn failed."}
            said = {k: v for k, v in (err.get("provider") or {}).items() if v}
            if said:
                task.error["provider"] = said           # its own type, code and param: what to do about it, for a program
        if result.status == "incomplete" and task.incomplete_details is None:
            task.incomplete_details = {"reason": "max_step"}
        if result.status in ("completed", "incomplete"):
            replay = _replayable(task.output) if result.status == "incomplete" else task.output
            session.items += earlier + [user_item] + [dict(i) for i in replay]
        session.last_response_id = task.id
        session.running = None
        if session.expires:
            self.finished[session.id] = self.clock()
            self._sweep()
        usage = task.usage or {}
        logs.line("INFO" if task.status != "failed" else "WARNING",
                  f"turn.end sid={session.id} response={task.id} status={task.status} "
                  f"code={logs.code((task.error or {}).get('code')) if task.status == 'failed' else '-'} "
                  f"attempts={task.attempts} input_tokens={int(usage.get('input_tokens') or 0)} "
                  f"output_tokens={int(usage.get('output_tokens') or 0)}"
                  + (f" cached_tokens={int(usage['cache_read_tokens'])}" if usage.get("cache_read_tokens") is not None else "")
                  + f" requests={listener.requests}"
                  + (f" provider_type={logs.code(said.get('type'))} provider_code={logs.code(said.get('code'))}"
                     if (said := (task.error or {}).get("provider")) and task.status == "failed" else ""))
        terminal = {"completed": "response.completed", "incomplete": "response.incomplete"}.get(task.status, "response.failed")
        task.publish({"type": terminal, "response": task.to_dict()})
        task.done.set()
        for q in list(task.subscribers):
            q.put_nowait(None)

    async def _unread(self, task: Task) -> None:
        """Ends an operator's streamed turn once nobody has read it for UNREAD_S: no stream is open, and nothing asked for the
        response. A stream that comes back, or a read of the response, starts that time again."""
        while True:
            left = UNREAD_S if task.readers else task.read_at + UNREAD_S - self.clock()
            if left <= 0:
                break
            await asyncio.sleep(left)
        logs.line("WARNING", f"turn.unread sid={task.session.id} response={task.id} after_s={UNREAD_S:g}")
        task.cancelled.set()

    @staticmethod
    def _again(task: Task, result: TurnResult) -> bool:
        """Whether a typed turn's first attempt is asked once more, on a new connection: it failed for a reason a new
        connection may not meet (the path's own `retry`: the provider could not be reached, or failed on its own side;
        never a timeout, a caller's cancel, a full context or another refused request), before anything reached the
        caller, so no tool ran, and with nothing billed."""
        err = result.error or {}
        return (result.status == "failed" and bool(err.get("retry")) and task.attempts == 1
                and not task.cancelled.is_set() and not task.output and not result.output and not billed(result.usage))

    def continued(self, prev: str, meta: dict, kid: str) -> Session:
        """The session a `previous_response_id` continues: a text turn's, or a call's turn's. A call and the text
        turns around it are one session, so a call can be followed in text and text by a call (design §6.1).
        Another key's session is not found, as an id this server never had (`own`)."""
        prior = self.tasks.get(prev)
        session = prior.session if prior is not None else None
        if session is None:
            for call in self.calls.values():
                if any(t.id == prev for t in call.record.turns):
                    session = call.session
                    break
        session = self.own(session, kid)
        if session is None:
            raise self.expired(prev, kid, "previous_response_id") or UhpError(
                404, "response_not_found", "No response with that id.", param="previous_response_id")
        if meta.get("harness_id") and str(meta["harness_id"]) != harness_id(session.harness):
            raise UhpError(409, "harness_mismatch", "That response belongs to another harness.", param="metadata.harness_id")
        return session

    @staticmethod
    def own(session: Session | None, kid: str) -> Session | None:
        """A session as the key `kid` sees it: the key's own session, or none at all. To any other key, an operator
        key included, a session and its responses answer as an id this server never had: the same 404, the same body."""
        return session if session is not None and session.key_id and session.key_id == kid else None

    def live_call(self, session: Session) -> bool:
        call = self.calls.get(session.id)
        return call is not None and call.status in ("connecting", "live")

    # ── realtime calls (design §6.2) ─────────────────────────────────────────────────────────
    def create_call(self, body: dict, base: str, kid: str, operator: bool = False) -> dict:
        """`base` is the server's own URL as the client reached it (scheme and host). `operator`: the request
        carried an operator key, so it may bring this call's `harness` and `upstream` (`_place`). `kid` is the id of
        the key the request carried, kept on a session the call makes."""
        self._sweep()
        earlier = _call_input(body.get("input"))
        session, h, credentials, model, handed = self._place(body, operator, "call",
                                                             "This session is already running a task or a call.", kid)
        greet = self._greet(body, model) if operator else False
        transport = str(body.get("transport") or "websocket")
        transports = ["websocket"] + (["webrtc"] if webrtc.available() else [])
        if transport not in transports:
            raise UhpError(400, "invalid_input", f"This server connects calls over {' or '.join(transports)}.", param="transport")
        if credentials is None:
            raise UhpError(503, "server_unavailable", "This server has no model connection configured.", etype="server_error")
        if session is None:
            session = Session(id=_rid("hsess"), harness=h, key_id=kid, kind="realtime", handed="harness" in handed)
            self.sessions[session.id] = session
        else:
            session.kind = "realtime"
            self.finished.pop(session.id, None)            # a session with a call is never dropped
        session.items += earlier
        token = secrets.token_urlsafe(32)
        call = Call(session=session, model=model, token=token, token_expires=time.time() + CONNECT_TOKEN_TTL_S,
                    transport=transport, credentials=credentials, greet=greet)
        call.record = CallRecord(session.id, harness_id(h), model, call.publish)
        self.calls[session.id] = call
        self.tokens[token] = session.id
        acted_on = {"model", "metadata", "transport", "voice", "previous_response_id", "input"} | (
            (OPERATOR_FIELDS | {"greet"}) if operator else set())
        ignored = sorted(k for k in body if k not in acted_on)
        if transport == "websocket":
            base = base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        return {**self.session_dict(session), "connect": {
            "transport": transport, "url": f"{base}/v1/realtime/connect", "token": token,
            "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(call.token_expires))},
            **({"metadata": {"ignored_fields": ignored}} if ignored else {})}

    @staticmethod
    def _greet(body: dict, model: str) -> bool:
        """An operator's `greet`: the model speaks first on the call, once, from its instructions (call._seeded). A
        boolean, false when left out. Refused for a Gemini Live model, which starts a turn only from the caller's
        input: the harness does not make up a caller's line for it. From any other caller it is a field this server
        does not act on, named in metadata.ignored_fields."""
        greet = body.get("greet", False)
        if not isinstance(greet, bool):
            raise UhpError(422, "invalid_input", "greet is true or false.", param="greet")
        if greet and gemini.is_gemini(model):
            raise UhpError(422, "greet_unsupported", "On Gemini Live the model speaks only after the caller; a call "
                           "there cannot greet.", param="greet")
        return greet

    def claim(self, token: str) -> Call:
        """A connect token is good for one connection, within its minute (design §6.2). A resume token is good
        for a reconnection to a call that is still on: paused within its grace, or live, when the device
        noticed a dead connection before the server did (R-11).

        A resume token is not spent by the reconnection it starts. It is spent when the device is heard from on
        that connection (`_device_heard`): over WebSocket, its first message there; over WebRTC, the new peer
        connection connecting, which it cannot do without the answer that carried the new token. A reconnection
        that dies before the device has its new token would otherwise leave the device with no way back to a
        call that is still waiting for it. So a device whose reconnection failed comes back with the token it
        holds, whichever of the two that is. A call that is ending (hung up, out of budget) takes no device
        back, and keeps no token."""
        sid = self.tokens.get(token)
        call = self.calls.get(sid or "")
        if call is not None and token in (call.resume_token, call.resume_held):
            if (call.status in ("live", "paused") and call.device is not None and not call.device.end_reason
                    and not call.end_reason):
                if call.resume_held and call.resume_held != token:
                    self.tokens.pop(call.resume_held, None)      # the device has the newer one: the older is done
                call.resume_held = token
                return call
            self._drop_resume_tokens(call)
            raise UhpError(401, "invalid_credential", "The connect token is not valid.", etype="authentication_error")
        self.tokens.pop(token, None)
        if call is None or call.token_used or time.time() > call.token_expires:
            raise UhpError(401, "invalid_credential", "The connect token is not valid.", etype="authentication_error")
        call.token_used = True
        return call

    def _issue_resume_token(self, call: Call) -> str:
        if call.resume_token and call.resume_token != call.resume_held:
            self.tokens.pop(call.resume_token, None)
        call.resume_token = secrets.token_urlsafe(32)
        self.tokens[call.resume_token] = call.session.id
        return call.resume_token

    def _device_heard(self, call: Call) -> None:
        """The device said something on the connection it came back on: it is there, and the token it came back
        with is spent."""
        self.tokens.pop(call.resume_held, None)
        call.resume_held = ""

    def _drop_resume_tokens(self, call: Call) -> None:
        for t in (call.resume_token, call.resume_held):
            self.tokens.pop(t, None)
        call.resume_token = call.resume_held = ""

    def _pause_hooks(self, call: Call):
        def lost() -> None:
            call.status = "paused"
            call.record.event({"type": "realtime.session.paused", "resume_within_seconds": RESUME_GRACE_S})

        def back() -> None:
            call.status = "live"
            call.record.event({"type": "realtime.session.resumed"})
        return lost, back

    async def _run_call(self, call: Call) -> None:
        def attach(deliver) -> None:
            call.deliver = deliver
        call.started = call.started or time.monotonic()
        await run_call(call.device, harness=call.session.harness, credentials=call.credentials or self.credentials, model=call.model,
                       record=call.record, ended=call.ended, end_reason=call.end_reason, history=list(call.session.items),
                       attach=attach, greet=call.greet)
        await call.device.close()
        self._close_call(call, call.end_reason[0] if call.end_reason else "hangup")

    async def serve_call(self, websocket, call: Call) -> None:
        """A device on the WebSocket protocol. The route that accepted it returns when the call no longer
        needs this connection."""
        # the way back in goes to the device only: it is the device's connection that may drop
        await websocket.send_text(json.dumps({"type": "realtime.session.resume_token", "token": self._issue_resume_token(call)}))
        if call.device is not None:
            # the device is back: the call never stopped, and this connection carries it from here
            await call.device.attach(websocket).wait()
            return
        lost, back = self._pause_hooks(call)
        call.device = DeviceLink(websocket, RESUME_GRACE_S, on_lost=lost, on_back=back,
                                 on_heard=lambda: self._device_heard(call))
        call.status = "live"
        await self._run_call(call)

    async def serve_webrtc(self, sdp: str, call: Call) -> tuple[str, str]:
        """A device on WebRTC: its offer in; the answer and the device's new resume token out. The call runs on
        after this returns.

        The token goes back with the answer (the route puts it in a header) as well as on the data channel. A
        device can only connect by applying the answer, so a device whose new peer connection connects has the
        token, and that is when the one it came back with is spent (`WebRTCDevice.on_heard`)."""
        if call.device is not None:
            answer = await call.device.resume(sdp)
        else:
            lost, back = self._pause_hooks(call)
            call.device, answer = await webrtc.WebRTCDevice.answer(sdp, RESUME_GRACE_S, lost, back,
                                                                   on_heard=lambda: self._device_heard(call))
            call.status = "live"
            call.task = asyncio.get_running_loop().create_task(self._run_call(call))
        token = self._issue_resume_token(call)
        call.device.send({"type": "realtime.session.resume_token", "token": token})
        return answer, token

    def _close_call(self, call: Call, reason: str) -> None:
        """The call is over: its turns join the session's history, and the stream ends with its one terminal event."""
        call.reason, call.status = reason, "ended"
        call.deliver = None
        self.tokens.pop(call.token, None)
        self._drop_resume_tokens(call)
        for t in call.record.turns:
            call.session.items += [dict(i) for i in t.input] + [dict(i) for i in t.output]
        if call.record.turns:
            call.session.last_response_id = call.record.turns[-1].id
        # what an operator handed for this call alone goes as soon as it is over; the record stays as it was
        if call.credentials is not None and call.credentials is not self.credentials:
            call.credentials.forget()
        if call.session.handed:
            _drop_secrets(call.session.harness)
        # what never reached the model because the call ended first: typed words and held audio (counted by the call),
        # and the tasks' results still waiting here, each of which is answered 409 call_ended
        undelivered = call.record.undelivered
        undelivered["results"] += call.waiting_items
        call.record.event({"type": "realtime.session.ended", "reason": reason,
                           "ignored_device_events": call.record.ignored_device_events, "undelivered": dict(undelivered)})
        u = call.record.call_usage or {}
        numbers = " ".join(f"{k}={u[k]}" for k in ("voice_seconds", "input_tokens", "output_tokens", "cache_read_tokens")
                           if isinstance(u.get(k), (int, float)))
        minutes = (time.monotonic() - call.started) / 60 if call.started else 0.0
        logs.line("INFO", f"call.ended sid={call.session.id} reason={logs.code(reason)} minutes={minutes:.3f} "
                          f"turns={len(call.record.turns)} transport={logs.code(call.transport)}" + (f" {numbers}" if numbers else "")
                  + f" undelivered_typed={undelivered['typed']} undelivered_results={undelivered['results']}"
                    f" dropped_audio_ms={undelivered['audio_ms']}")
        call.closed.set()
        for q in list(call.subscribers):
            q.put_nowait(None)

    def session_dict(self, s: Session) -> dict:
        call = self.calls.get(s.id)
        d = {"id": s.id, "object": "session", "created_at": s.created_at, "harness_id": harness_id(s.harness),
             "kind": s.kind, "status": (call.status if call else ("running" if s.running else "idle")),
             "last_response_id": s.last_response_id}
        if call is not None:
            d["model"] = call.model
            d["responses"] = [call.record.response_dict(t) for t in call.record.turns]
            # the call's whole usage, including what the provider reported while no turn was open, and what the
            # caller said that no turn has answered yet: a server bills by these, not by the turns alone
            d["usage"] = call.record.call_usage
            d["unanswered_input"] = list(call.record.pending_input)
            # the tasks' results the operator put into the call: tool data, kept apart from what the caller said
            d["tool_results"] = [dict(r) for r in call.record.tool_results]
            d["greeted"] = call.record.greeted          # the model was asked to speak first
            # what the call did when the model's context filled: drop_oldest says the oldest of the conversation may have been
            # dropped (context_dropped below says when, on the OpenAI wire and a GPT-Live brain); context_full is the
            # provider's words when the call ended for it, else null
            d["when_context_is_full"] = call.record.when_context_is_full
            # what never reached the model because the call ended first (typed words, tasks' results, ms of held audio)
            d["undelivered"] = dict(call.record.undelivered)
            d["context_full"] = call.record.context_full
            # what the harness dropped of the model's conversation to go on (drop_oldest): one entry per drop, numbers only
            d["context_dropped"] = [dict(x) for x in call.record.context_dropped]
            # results of the model's own tool calls the harness asked the answer to itself, because no response that began
            # after the provider had them came of its own (every tool result gets an answer)
            d["answered_by_harness"] = call.record.answered_by_harness
            if call.reason:
                d["ended_reason"] = call.reason
            d["last_response_id"] = call.record.turns[-1].id if call.record.turns else None
        return d

    def _sweep(self) -> None:
        """Drop the expiring sessions whose last turn ended `finished_ttl_s` ago, and the oldest past `finished_max`,
        with their responses, and remember each as dropped (`expired`). A session is in `finished` only while it has
        nothing running and no call: a turn or a call that starts on it takes it out. What is remembered is forgotten by
        the same two bounds, counted from the drop."""
        now = self.clock()
        while self.finished:
            sid, ended = next(iter(self.finished.items()))
            by_age = now - ended >= self.finished_ttl_s
            if len(self.finished) <= self.finished_max and not by_age:
                break
            del self.finished[sid]
            s = self.sessions.get(sid)
            if s is None or s.running is not None or sid in self.calls:
                continue
            del self.sessions[sid]
            ids = [sid] + [tid for tid in s.task_ids if self.tasks.pop(tid, None) is not None]
            self.dropped[sid] = Dropped(s.key_id, "ttl" if by_age else "max", ended, now, ids,
                                        self.finished_ttl_s, self.finished_max)
            self.dropped_ids.update((i, sid) for i in ids)
        while self.dropped:
            sid, d = next(iter(self.dropped.items()))
            if len(self.dropped) <= self.finished_max and now - d.dropped_at < self.finished_ttl_s:
                break
            del self.dropped[sid]
            for i in d.ids:
                self.dropped_ids.pop(i, None)

    def expired(self, some_id: str, kid: str, param: str) -> UhpError | None:
        """The error for a request that names a dropped session, or one of its responses, with the key that made it: 410
        session_expired, saying when its last turn ended and which bound dropped it. None for an id never had, a dropped
        one forgotten since, and another key's (that key gets the 404 of an id this server never had)."""
        d = self.dropped.get(self.dropped_ids.get(some_id, ""))
        if d is None or not d.key_id or d.key_id != kid:
            return None
        ago = max(self.clock() - d.ended_at, 0.0)
        kept = (f"keeps a finished session for {d.ttl_s:,.0f} seconds after its last turn (RTH_FINISHED_TTL_S)"
                if d.why == "ttl" else
                f"keeps only the {d.max:,} most recent finished sessions (RTH_FINISHED_MAX), and this was older")
        return UhpError(410, "session_expired", f"This session ended {ago:,.0f} seconds ago and was dropped: this server "
                        f"{kept}.", param=param,
                        detail={"reason": d.why, **({"kept_seconds": d.ttl_s} if d.why == "ttl" else {"kept_sessions": d.max})})

    def session(self, sid: str, kid: str) -> Session:
        self._sweep()
        s = self.own(self.sessions.get(sid), kid)
        if s is None:
            raise self.expired(sid, kid, "session_id") or UhpError(404, "session_not_found", "No session with that id.",
                                                                   param="session_id")
        return s

    async def put_tool_result(self, sid: str, kid: str, body: dict, idempotency_key: str | None = None) -> dict:
        """A task's result into the session's live call (POST /v1/sessions/{id}/items; the route lets only an operator
        key in). The session is the key's own, or 404 as for an id this server never had. The result goes to the model
        as a tool's data (run_call's `deliver`), and this answers once it is in the call, never waiting for the model's
        answer: `delivered`, the `call_id` it went in under, and `truncated`, always false: the text goes in whole. 422, in
        the provider's words, when it will not take it. With `respond` false the
        model is given the data and no answer is asked for: it knows it from its next answer on. 422 on a model that answers
        whatever it is given (Gemini Live).

        Items go in one after another, in the order they came, each kind at its own pace (ITEM_INTERVAL_S, NOTE_INTERVAL_S):
        one that comes sooner waits here, however many wait before it, and is answered when it is in.

        409 call_ended for a session with no live call (ended, still connecting, or never a call), and for every item still
        waiting when its call ends: an item waits for the device and the provider's connection for as long as the call lasts,
        and the call's record counts the ones that never went in (undelivered.results).

        `idempotency_key` (the Idempotency-Key header): a result sent again with the key of one that went in is answered
        with the first one's call_id and `duplicate` true, and is not put in again, also once the call has ended; one sent
        again while the first is still going in waits for it. A request answered 409, 422 or 503 keeps no key: sent again,
        it is tried again."""
        session = self.session(sid, kid)
        tool, text, arguments, task, respond = _tool_result_item(body)
        key = _idempotency_key(idempotency_key)
        if key is not None and (first := await self._result_in(session, key)) is not None:
            return _duplicate(first)
        call = self.calls.get(sid)
        ended = UhpError(409, "call_ended", "This session has no live call.")
        if call is None or call.status not in ("live", "paused") or call.end_reason:
            raise ended
        call.waiting_items += 1
        try:
            return await self._put_in(call, ended, tool, text, arguments, task, respond, session, key)
        finally:
            call.waiting_items -= 1

    @staticmethod
    async def _result_in(session: Session, key: str) -> str | None:
        """The call_id the result sent with `key` went in under: at once when it is in, once it is when it is still going
        in; None when it never went in (or the one going in did not get there: this one is tried)."""
        if key in session.results_in:
            return session.results_in[key]
        going = session.results_going.get(key)
        if going is not None:
            await asyncio.wait({going})          # however it ends; only this request's own cancellation is raised
        return session.results_in.get(key)

    @staticmethod
    def _went_in(session: Session, key: str, going: asyncio.Task) -> None:
        """A result's own delivery is over: its key is kept only when it went in, whatever became of the request."""
        if session.results_going.get(key) is going:
            del session.results_going[key]
        if not going.cancelled() and going.exception() is None:
            session.results_in.setdefault(key, going.result())

    async def _put_in(self, call: Call, ended: UhpError, tool, text, arguments, task, respond,
                      session: Session, key: str | None) -> dict:
        async with call.items:
            if key is not None and (first := await self._result_in(session, key)) is not None:
                return _duplicate(first)                    # it went in while this one waited its turn
            if respond in call.went_in:
                gap = ITEM_INTERVAL_S if respond else NOTE_INTERVAL_S
                with contextlib.suppress(asyncio.TimeoutError):          # the pace, or the call's end if that is sooner
                    await asyncio.wait_for(call.closed.wait(), max(call.went_in[respond] + gap - self.clock(), 0))
            try:
                deliver = await self._deliverable(call)
                # its own task: a client that goes away mid-delivery does not leave half of it sent, and its key is kept
                # when it gets there, so the client's retry is answered with it
                going = asyncio.get_running_loop().create_task(deliver(tool, text, arguments, task, respond))
                if key is not None:
                    session.results_going[key] = going
                    going.add_done_callback(lambda done: self._went_in(session, key, done))
                call_id = await asyncio.shield(going)
            except NotReady:
                if call.status == "ended" or call.end_reason:
                    if call.status != "ended":
                        # the call is ending and its record is not closed yet: counted here (after that, _close_call
                        # counts every item still waiting)
                        call.record.undelivered["results"] += 1
                    raise ended from None
                raise UhpError(503, "not_ready", "The call is not ready to take it; nothing was delivered.",
                               etype="server_error") from None
            except AnswersAll:
                raise UhpError(422, "invalid_input", "This call's model answers whatever it is given: respond cannot be false.",
                               param="respond") from None
            except TextRefused as r:
                raise UhpError(422, "invalid_input", f"The model's provider did not take this text: {r}",
                               param="text") from None
            call.went_in[respond] = self.clock()
        return {"delivered": True, "call_id": call_id, "truncated": False}

    async def _deliverable(self, call: Call):
        """The running call's way in, once its device is on it: a call whose device is away (paused) or whose pipeline
        is still starting is waited for, for as long as the call lasts (a device away ends the call after RESUME_GRACE_S).
        NotReady if the call ends first."""
        while True:
            if call.status == "ended" or call.end_reason:
                raise NotReady
            if call.status == "live" and call.deliver is not None:
                return call.deliver
            await asyncio.sleep(0.05)

    async def call_events(self, call: Call) -> AsyncIterator[bytes]:
        """The call's events from the first, with their call-wide sequence numbers, until it ends."""
        q: asyncio.Queue = asyncio.Queue()
        backlog = list(call.events)
        call.subscribers.append(q)
        try:
            for ev in backlog:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()
            if call.closed.is_set():
                return
            seen = len(backlog)
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), KEEPALIVE_S)
                except asyncio.TimeoutError:
                    yield b": keep-alive\n\n"
                    continue
                if ev is None:
                    return
                if ev["sequence_number"] < seen:
                    continue
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()
        finally:
            if q in call.subscribers:
                call.subscribers.remove(q)

    def response_of_call(self, rid: str, kid: str) -> dict | None:
        for call in self.calls.values():
            if self.own(call.session, kid) is None:
                continue
            for t in call.record.turns:
                if t.id == rid:
                    return call.record.response_dict(t)
        return None

    def get(self, rid: str, kid: str) -> Task:
        self._sweep()
        t = self.tasks.get(rid)
        if t is None or self.own(t.session, kid) is None:
            raise self.expired(rid, kid, "response_id") or UhpError(404, "response_not_found", "No response with that id.",
                                                                    param="response_id")
        return t

    async def cancel(self, rid: str, kid: str) -> Task:
        t = self.get(rid, kid)
        if t.status in TERMINAL:
            return t                    # cancelling a finished task succeeds and changes nothing
        t.cancelled.set()
        try:
            await asyncio.wait_for(t.done.wait(), 30)
        except asyncio.TimeoutError:
            pass
        return t

    async def cancel_session(self, sid: str, kid: str) -> dict:
        s = self.session(sid, kid)
        call = self.calls.get(sid)
        if call is not None:                         # hangs up; the record stays readable
            if call.status in ("live", "paused"):
                if not call.end_reason:
                    call.end_reason.append("hangup")
                call.ended.set()
                try:
                    await asyncio.wait_for(call.closed.wait(), 30)
                except asyncio.TimeoutError:
                    pass
            elif call.status == "connecting":
                self._close_call(call, "hangup")
            return self.session_dict(s)
        if s.running:
            await self.cancel(s.running, kid)
        return {"id": s.id, "object": "session", "status": "idle"}

    def delete(self, rid: str, kid: str) -> dict:
        t = self.get(rid, kid)
        if t.status not in TERMINAL:
            raise UhpError(409, "session_busy", "A running task is cancelled, not deleted.")
        self.tasks.pop(rid, None)
        return {"id": rid, "object": "response", "deleted": True}

    async def stream(self, task: Task, q: asyncio.Queue) -> AsyncIterator[bytes]:
        """The task's events from `response.created` to its terminal event, numbered from 0 with no gap. A
        client that goes away does not stop the task (Streaming §5)."""
        seq = 0

        def line(ev: dict) -> bytes:
            nonlocal seq
            ev = {**ev, "sequence_number": seq}
            seq += 1
            return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()

        task.readers += 1
        try:
            created = task.to_dict()
            created["status"] = "in_progress"
            yield line({"type": "response.created", "response": created})
            yield line({"type": "response.in_progress", "response": created})
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), KEEPALIVE_S)
                except asyncio.TimeoutError:
                    yield b": keep-alive\n\n"
                    continue
                if ev is None:
                    return
                yield line(ev)
        finally:
            task.readers -= 1
            task.read_at = self.clock()
            if q in task.subscribers:
                task.subscribers.remove(q)


def create_app(server: Server) -> FastAPI:
    app = FastAPI(title="Realtime Harness", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.uhp = server

    def version_of(request: Request) -> str:
        asked = request.headers.get("uhp-version")
        if asked and asked not in VERSIONS:
            raise UhpError(400, "unsupported_protocol_version", f"This server does not speak UHP {asked}.",
                           param="UHP-Version", detail={"supported": VERSIONS})
        return asked or VERSIONS[0]

    def answer(body, status: int = 200, version: str = VERSIONS[0]) -> JSONResponse:
        return JSONResponse(body, status_code=status, headers={"UHP-Version": version})

    def fail(e: UhpError, version: str = VERSIONS[0]) -> JSONResponse:
        return answer(e.envelope(), e.status, version)

    def auth(request: Request) -> None:
        """The request's key is one of the server's (`matching_key`); its id goes on the request, for the sessions
        the request makes or reads (`Server.own`). The key itself is kept nowhere."""
        header = request.headers.get("authorization") or ""
        if not header:
            raise UhpError(401, "missing_credential", "A bearer token is required.", etype="authentication_error")
        scheme, _, token = header.partition(" ")
        key = matching_key(token.strip(), server.api_keys) if scheme.lower() == "bearer" else None
        if key is None:
            raise UhpError(401, "invalid_credential", "The bearer token is not valid.", etype="authentication_error")
        request.state.key_id = key_id(key)

    def operator(request: Request) -> bool:
        scheme, _, token = (request.headers.get("authorization") or "").partition(" ")
        return scheme.lower() == "bearer" and matching_key(token.strip(), server.operator_keys) is not None

    @app.exception_handler(UhpError)
    async def _uhp_error(request: Request, e: UhpError):
        return fail(e)

    @app.exception_handler(Exception)
    async def _crash(request: Request, e: Exception):      # never a stack trace, a path or a host in a message
        return fail(UhpError(500, "server_error", "The server could not answer this request.", etype="server_error"))

    async def guarded(request: Request, handler, *, public: bool = False):
        try:
            version = version_of(request)
        except UhpError as e:
            return fail(e)
        try:
            if not public:
                auth(request)
            out = await handler()
            if isinstance(out, Response):
                out.headers["UHP-Version"] = version
                return out
            return answer(out, 200, version)
        except UhpError as e:
            return fail(e, version)

    async def json_body(request: Request) -> dict:
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise UhpError(400, "invalid_input", "The body is not JSON.")
        if not isinstance(body, dict):
            raise UhpError(400, "invalid_input", "The body is a JSON object.")
        return body

    @app.get("/v1/uhp")
    async def discovery(request: Request):
        async def h():
            return server.discovery()
        return await guarded(request, h, public=True)

    @app.get("/v1/harnesses")
    async def harnesses(request: Request):
        async def h():
            return {"object": "list", "harnesses": [server.harness_dict(x) for x in server.harnesses.values()]}
        return await guarded(request, h)

    @app.get("/v1/harnesses/{hid}")
    async def harness(request: Request, hid: str):
        async def h():
            return server.harness_dict(server.harness(hid))
        return await guarded(request, h)

    @app.get("/v1/harnesses/{hid}/models")
    async def harness_models(request: Request, hid: str):
        async def h():
            x = server.harness(hid)
            return {"harness_id": harness_id(x), "backend": BASE, "default": x.default_model or server.models[0],
                    "models": server.model_list()}
        return await guarded(request, h)

    @app.get("/v1/models")
    async def models(request: Request):
        async def h():
            return {"backends": {BASE: {"default": server.models[0], "models": server.model_list()}}}
        return await guarded(request, h)

    @app.post("/v1/responses")
    async def responses(request: Request):
        async def h():
            body = await json_body(request)
            task, queue = await server.create(body, request.state.key_id, subscribe=bool(body.get("stream")),
                                              operator=operator(request))
            if queue is not None:
                return StreamingResponse(server.stream(task, queue), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            if body.get("background"):
                return task.to_dict()
            await task.done.wait()
            return task.to_dict()
        return await guarded(request, h)

    @app.get("/v1/responses/{rid}")
    async def get_response(request: Request, rid: str):
        async def h():
            in_call = server.response_of_call(rid, request.state.key_id)
            if in_call is not None:
                return in_call
            task = server.get(rid, request.state.key_id)
            task.read_at = server.clock()
            return task.to_dict()
        return await guarded(request, h)

    @app.post("/v1/realtime/sessions")
    async def create_call(request: Request):
        async def h():
            body = await json_body(request)
            scheme = "https" if (request.headers.get("x-forwarded-proto") or request.url.scheme) in ("https", "wss") else "http"
            host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
            return JSONResponse(server.create_call(body, f"{scheme}://{host}", request.state.key_id,
                                                   operator=operator(request)), status_code=201)
        return await guarded(request, h)

    @app.websocket("/v1/realtime/connect")
    async def connect(websocket: WebSocket):
        token = websocket.query_params.get("token") or ""
        try:
            call = server.claim(token)
        except UhpError:
            await websocket.close(code=4401)
            return
        if call.transport != "websocket":
            await websocket.close(code=4400)
            return
        await websocket.accept()
        await server.serve_call(websocket, call)

    @app.post("/v1/realtime/connect")
    async def connect_webrtc(request: Request):
        """WHIP: the device's SDP offer in (application/sdp), the answer out, 201."""
        async def h():
            scheme, _, bearer = (request.headers.get("authorization") or "").partition(" ")
            token = request.query_params.get("token") or (bearer.strip() if scheme.lower() == "bearer" else "")
            call = server.claim(token)
            if call.transport != "webrtc":
                raise UhpError(400, "invalid_input", "This call connects over websocket.", param="transport")
            sdp = (await request.body()).decode("utf-8", "replace")
            if "v=0" not in sdp:
                raise UhpError(400, "invalid_input", "The body is not an SDP offer.")
            answer, resume = await server.serve_webrtc(sdp, call)
            return Response(answer, status_code=201, media_type="application/sdp",
                            headers={"Location": f"/v1/sessions/{call.session.id}", "UHP-Resume-Token": resume})
        return await guarded(request, h, public=True)          # the connect token is the credential here

    @app.get("/v1/sessions/{sid}")
    async def get_session(request: Request, sid: str):
        async def h():
            return server.session_dict(server.session(sid, request.state.key_id))
        return await guarded(request, h)

    @app.get("/v1/sessions/{sid}/events")
    async def session_events(request: Request, sid: str):
        async def h():
            server.session(sid, request.state.key_id)
            call = server.calls.get(sid)
            if call is None:
                raise UhpError(404, "session_not_found", "That session is not a realtime call.", param="session_id")
            return StreamingResponse(server.call_events(call), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return await guarded(request, h)

    @app.post("/v1/sessions/{sid}/items")
    async def session_items(request: Request, sid: str):
        """A task's result into a live call: the operator's alone. Any other key (an API key) is refused with 403, a
        missing or wrong one with 401 (`guarded`), and a device, which holds no key, has no way to it."""
        async def h():
            if not operator(request):
                raise UhpError(403, "operator_only", "Only the server this harness works for puts items into a call.",
                               etype="permission_error")
            return await server.put_tool_result(sid, request.state.key_id, await json_body(request),
                                                request.headers.get("idempotency-key"))
        return await guarded(request, h)

    @app.post("/v1/responses/{rid}/cancel")
    async def cancel_response(request: Request, rid: str):
        async def h():
            return (await server.cancel(rid, request.state.key_id)).to_dict()
        return await guarded(request, h)

    @app.delete("/v1/responses/{rid}")
    async def delete_response(request: Request, rid: str):
        async def h():
            return server.delete(rid, request.state.key_id)
        return await guarded(request, h)

    @app.post("/v1/sessions/{sid}/cancel")
    async def cancel_session(request: Request, sid: str):
        async def h():
            return await server.cancel_session(sid, request.state.key_id)
        return await guarded(request, h)

    return app


def _keys_from_env(name: str) -> set[str]:
    keys = {k.strip() for k in (os.environ.get(name) or "").split(",") if k.strip()}
    path = os.environ.get(name + "_FILE")
    if path:
        with open(path, encoding="utf-8") as f:
            keys |= {ln.strip() for ln in f if ln.strip()}
    return keys


def api_keys_from_env() -> set[str]:
    """RTH_API_KEYS (comma separated) or RTH_API_KEYS_FILE (one key per line)."""
    return _keys_from_env("RTH_API_KEYS")


def _positive_from_env(name: str, default, kind):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        value = 0
    if not value > 0 or value == float("inf"):
        raise ValueError(f"{name} is a positive {'whole number' if kind is int else 'number of seconds'}, not {raw!r}")
    return value


def finished_from_env() -> tuple[float, int]:
    """RTH_FINISHED_TTL_S (seconds, default FINISHED_TTL_S) and RTH_FINISHED_MAX (sessions, default FINISHED_MAX): how long,
    and how many, finished operator sessions are kept. ValueError, naming the variable, for one that is not a positive
    number (a whole one for the count)."""
    return (_positive_from_env("RTH_FINISHED_TTL_S", float(FINISHED_TTL_S), float),
            _positive_from_env("RTH_FINISHED_MAX", FINISHED_MAX, int))


def typed_run_from_env() -> float:
    """RTH_TYPED_RUN_MAX_S (seconds, default TYPED_RUN_MAX_S): the longest a text turn runs. ValueError as above."""
    return _positive_from_env("RTH_TYPED_RUN_MAX_S", float(TYPED_RUN_MAX_S), float)


def operator_keys_from_env() -> set[str]:
    """RTH_OPERATOR_KEYS or RTH_OPERATOR_KEYS_FILE: the keys of the server this harness works for."""
    return _keys_from_env("RTH_OPERATOR_KEYS")
