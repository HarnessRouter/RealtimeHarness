"""A text turn on a realtime model, over the OpenAI realtime wire (OpenAI, Azure OpenAI): design §6.4.
A connection on Gemini Live takes the same turn on its own wire (gemini.run_text_turn).

A realtime model also takes a text turn, so the `realtime` base answers `POST /v1/responses` like any
other base. One turn is one WebSocket connection: the harness's configuration first (`session.update`:
instructions, text output, the tools), then the session's earlier items, then the ask. Every function call
the model makes is run by the tool executor and answered before the model continues, as on a call. The
turn ends when the model answers without calling a tool.

The answer is text whatever the connection was opened with: a credential a server mints for a call can carry a
session set up for audio, so the turn asks for text on the session and again on every response it creates (the
response's own `output_modalities`, which a call's responses carry too), and never relies on the credential.
"""
from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import websockets

from . import call as calls_
from . import logs
from .call import no_room, openai_image_usage, transient
from .credentials import Connection
from .tools import UPDATE_TIMEOUT_S, Refreshed, ToolExecutor
from .window import count, has_room

OPEN_TIMEOUT_S = 15
EVENT_TIMEOUT_S = 120           # no event from the provider for this long ends the turn as failed
TEXT_OUT = ["text"]


def item_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


@dataclass
class TurnResult:
    status: str = "completed"               # completed | incomplete | failed | cancelled
    output: list[dict] = field(default_factory=list)
    usage: dict | None = None
    error: dict | None = None
    # the model the provider says it is running, read off its own `session.created` (on Azure, where the
    # request names a deployment, this is the model behind it); "" when the provider named none
    model: str = ""
    requests: int = 0                       # the model requests the provider answered to their end
    held: int | None = None                 # the tokens the conversation held at the latest one's end: read and written

    async def asked(self, listener: "Listener", usage: dict | None, tools: int, started: float) -> None:
        """One model request has ended: what the provider said it read, had cached and wrote. A number it did not give is
        None, never 0."""
        u = usage if isinstance(usage, dict) else {}

        def number(*names):
            return next((int(u[k]) for k in names if isinstance(u.get(k), int)), None)
        read, wrote = number("input_tokens", "prompt_tokens"), number("output_tokens", "completion_tokens")
        details = next((u[k] for k in ("input_tokens_details", "input_token_details", "prompt_tokens_details")
                        if isinstance(u.get(k), dict)), {})
        cached = details.get("cached_tokens")
        self.requests += 1
        self.held = read + (wrote or 0) if read is not None else None
        await listener.requested(self.requests, {
            "input_tokens": read, "cached_tokens": cached if isinstance(cached, int) else None, "output_tokens": wrote,
            "tools": tools, "ms": round((asyncio.get_running_loop().time() - started) * 1000)}, self.usage)


class Listener:
    """What a turn reports as it happens; the UHP layer turns these into stream events and the record, and the log."""
    async def item_added(self, item: dict) -> None: ...
    async def text_delta(self, item: dict, delta: str) -> None: ...
    async def item_done(self, item: dict) -> None: ...
    # the provider's connection is open (`code` None), or could not be opened (`code` says why); and a step began: a round
    # of `calls` tool calls the model asked for, the `step`th of the turn. Codes and numbers only: they are logged
    async def connected(self, code: str | None) -> None: ...
    async def stepped(self, step: int, calls: int) -> None: ...
    # the `n`th model request of the turn ended, with its numbers, None where the provider gave none, and the turn's
    # `usage` until then
    async def requested(self, n: int, numbers: dict, usage: dict | None = None) -> None: ...


async def refresh_tools(executor: ToolExecutor, result: TurnResult, outputs: list[dict], text: Callable[[], str],
                        offer: Callable[[Refreshed], Awaitable[bool]], most: int | None = None) -> None:
    """Between a round's results and the next request: the tools its servers added, `offer`ed to the model, and a line of it
    beside the last result. `text` is the whole conversation, counted only when the provider has not said what it holds;
    `most` is how many tools the provider takes."""
    def fits(more: list[dict]) -> bool:
        if most is not None and len(executor.tools) > most:
            return False
        window = executor.harness.context_window_tokens
        if not window:
            return True
        held = result.held if result.held is not None else count(text())
        return has_room(window, held, [json.dumps(outputs, default=str), json.dumps(more, default=str)])
    refreshed = await executor.refresh(fits)
    if refreshed is None:
        return
    if refreshed.added and not await offer(refreshed):
        executor.grows = False              # it does not take them: what it was set up with is what the turn has
        executor.withdraw(refreshed, "not offered: it could not be added to this conversation")
    outputs[-1] = {**outputs[-1], "tools": refreshed.note()}


def failure(code: str, message: str, retry: bool, provider: dict | None = None) -> dict:
    """A failed turn's error: the `code` and `message` its response gives, and for the turn's one retry on a new
    connection (uhp.Server._run) whether a new connection may not fail the same way (`retry`: the provider could not be
    reached, or failed on its own side), with the provider's own `type`, `code` and `param` when it gave them (never its
    words), which the response keeps as `first_attempt_error` when the turn was asked again."""
    p = provider if isinstance(provider, dict) else {}
    return {"code": code, "message": message, "retry": retry,
            "provider": {k: (str(p[k]) if p.get(k) is not None else None) for k in ("type", "code", "param")}}


def _add_usage(total: dict | None, u: dict | None) -> dict | None:
    """The provider's usage, summed over the turn's model responses, in UHP's names, with its image tokens as a
    call records them (`openai_image_usage`). None when the provider reported none: a fabricated zero would read
    as a free turn.

    A text turn's tokens are text, so its usage has no audio count. Audio the provider did count anyway (a
    response that came back as speech) is `input_audio_tokens` and `output_audio_tokens`, as on a call, so it is
    never billed as text; a count of zero is no key."""
    if not isinstance(u, dict):
        return total
    total = dict(total or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cache_read_tokens": 0})
    total["input_tokens"] += int(u.get("input_tokens") or 0)
    total["output_tokens"] += int(u.get("output_tokens") or 0)
    total["total_tokens"] += int(u.get("total_tokens") or 0)
    total["cache_read_tokens"] += int(((u.get("input_token_details") or {}).get("cached_tokens")) or 0)
    for k, v in openai_image_usage(u).items():
        total[k] = total.get(k, 0) + v
    for k, details in (("input_audio_tokens", "input_token_details"), ("output_audio_tokens", "output_token_details")):
        d = u.get(details)
        n = int((d.get("audio_tokens") if isinstance(d, dict) else 0) or 0)
        if n:
            total[k] = total.get(k, 0) + n
    return total


def history_events(items: list[dict]) -> list[dict]:
    """A session's earlier items as the conversation items that restore it on a new connection."""
    out = []
    for it in items:
        t = it.get("type")
        if t == "message":
            role = it.get("role") or "user"
            text = "".join(str(p.get("text") or "") for p in it.get("content") or [] if isinstance(p, dict))
            if not text:
                continue
            kind = "output_text" if role == "assistant" else "input_text"
            out.append({"type": "conversation.item.create",
                        "item": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}})
        elif t == "function_call":
            out.append({"type": "conversation.item.create", "item": {
                "type": "function_call", "call_id": it.get("call_id"), "name": it.get("name"), "arguments": it.get("arguments") or "{}"}})
        elif t == "function_call_output":
            out.append({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": it.get("call_id"), "output": it.get("output") or ""}})
    return out


async def run_text_turn(conn: Connection, *, instructions: str, executor: ToolExecutor, history: list[dict],
                        text: str, listener: Listener, cancelled: asyncio.Event, max_step: int | None = None) -> TurnResult:
    if getattr(conn, "provider", "openai") == "gemini":
        from . import gemini
        return await gemini.run_text_turn(conn, instructions=instructions, executor=executor, history=history,
                                          text=text, listener=listener, cancelled=cancelled, max_step=max_step)
    result = TurnResult()
    try:
        ws = await websockets.connect(conn.url, additional_headers=conn.headers, max_size=None, open_timeout=OPEN_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001  # the provider could not be reached; the message names no secret
        await listener.connected("provider_unavailable")
        return TurnResult(status="failed", error=failure("provider_unavailable",
                                                         f"The model could not be reached ({type(e).__name__}).", True))
    await listener.connected(None)
    try:
        async def send(ev: dict) -> None:
            await ws.send(json.dumps(ev))

        async def next_event() -> dict:
            raw = await asyncio.wait_for(ws.recv(), EVENT_TIMEOUT_S)
            return json.loads(raw)

        async def until(*types: str) -> dict:
            while True:
                ev = await next_event()
                if ev.get("type") in types:
                    return ev
                if ev.get("type") == "error":
                    raise _ProviderError(ev.get("error") or {})

        created = await until("session.created")
        result.model = str((created.get("session") or {}).get("model") or "")
        # The provider's own default ("auto") drops the oldest of what does not fit the model's window and answers from the
        # rest, as if it had read it all. A typed turn is read whole, or it fails with the provider's reason
        await send({"type": "session.update", "session": {
            "type": "realtime", "instructions": instructions, "output_modalities": TEXT_OUT,
            "tools": executor.functions(), "tool_choice": "auto", "truncation": "disabled"}})
        await until("session.updated")
        for ev in history_events(history):
            await send(ev)
        await send({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
                                                                  "content": [{"type": "input_text", "text": text}]}})
        updates: set[str] = set()           # the event ids of the tools added in the turn, to know a refusal of one

        async def offer(_: Refreshed) -> bool:
            """The tools the turn has now, the new ones last; whether the provider has them."""
            eid = item_id("evt")
            updates.add(eid)
            await send({"type": "session.update", "event_id": eid,
                        "session": {"type": "realtime", "tools": executor.functions()}})
            code = "timeout"
            try:
                async with asyncio.timeout(UPDATE_TIMEOUT_S):
                    while True:
                        ev = await next_event()
                        if ev.get("type") == "session.updated":
                            return True
                        err = ev.get("error") or {}
                        if ev.get("type") == "error" and err.get("event_id") in (eid, None):
                            code = err.get("code") or err.get("type") or "error"
                            break
            except TimeoutError:
                pass
            logs.line("WARNING", f"call.tools_refused sid={logs.code(executor.sid)} code={logs.code(code)}")
            return False

        steps = 0
        waits = list(calls_.ROOM_WAITS_S)
        while True:
            if cancelled.is_set():
                result.status = "cancelled"
                return result
            given, started = len(result.output), asyncio.get_running_loop().time()
            await send({"type": "response.create", "response": {"output_modalities": TEXT_OUT}})
            try:
                outcome, calls = await _one_response(next_event, send, listener, result, cancelled, updates,
                                                     lambda usage: result.asked(listener, usage, len(executor.tools), started))
            except _ProviderError as e:
                if not waits or len(result.output) > given or not no_room(e.error):
                    raise
                try:
                    await asyncio.wait_for(cancelled.wait(), waits.pop(0))
                except asyncio.TimeoutError:
                    continue
                result.status = "cancelled"
                return result
            waits = list(calls_.ROOM_WAITS_S)
            if cancelled.is_set():
                result.status = "cancelled"
                return result
            if outcome != "completed":
                result.status = outcome
                return result
            if not calls:
                return result
            # A step is one round of tool calls: the model asks, the calls run, the answers go back. A budget
            # of N runs N rounds and ends the turn when the model asks for one more, so the work is stopped AT
            # the budget (Tasks §1.1: "at or after the budget"). Counted before the calls ran, as this was, a
            # budget of N ran N-1 rounds, and a budget of 1 ran no tool at all.
            steps += 1
            await listener.stepped(steps, len(calls))
            if max_step is not None and steps > max_step:
                result.status = "incomplete"          # the step budget ended the turn (Tasks §1.4)
                return result
            executor.round(len(calls), result.held, lambda: instructions + json.dumps(
                [executor.functions(), history, text, result.output], default=str))
            outputs = await asyncio.gather(*(executor.call(c["name"], c["arguments"], c["call_id"] or None) for c in calls))
            await refresh_tools(executor, result, outputs,
                                lambda: instructions + json.dumps([executor.functions(), history, text, result.output],
                                                                  default=str), offer)
            for call, out in zip(calls, outputs):
                item = {"id": item_id("fco"), "type": "function_call_output", "call_id": call["call_id"],
                        "output": json.dumps(out, ensure_ascii=False)}
                result.output.append(item)
                await listener.item_added(item)
                await listener.item_done(item)
                await send({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": call["call_id"], "output": item["output"]}})
            if cancelled.is_set():
                result.status = "cancelled"
                return result
    except _ProviderError as e:
        return TurnResult(status="failed", output=result.output, usage=result.usage, model=result.model,
                          error=failure("provider_error", str(e), transient(e.error), e.error))
    except asyncio.TimeoutError as e:
        # the provider went silent: a new connection would wait as long, so the turn ends here
        return TurnResult(status="failed", output=result.output, usage=result.usage, model=result.model,
                          error=failure("provider_error", f"The model's connection ended ({type(e).__name__}).", False))
    except websockets.ConnectionClosed as e:
        return TurnResult(status="failed", output=result.output, usage=result.usage, model=result.model,
                          error=failure("provider_error", f"The model's connection ended ({type(e).__name__}).", True))
    finally:
        await ws.close()


class _ProviderError(Exception):
    def __init__(self, err: dict):
        # the provider's own code and message: they describe the request, never our credential
        self.error = err
        super().__init__(f"{err.get('code') or err.get('type') or 'error'}: {err.get('message') or ''}")


async def _one_response(next_event: Callable[[], Awaitable[dict]], send: Callable[[dict], Awaitable[None]],
                        listener: Listener, result: TurnResult, cancelled: asyncio.Event, updates: set[str],
                        ended: Callable[[dict | None], Awaitable[None]]) -> tuple[str, list[dict]]:
    """Follow one model response to its end; returns (status, the function calls it made)."""
    by_provider_id: dict[str, dict] = {}         # the provider's item id -> our item
    calls: list[dict] = []
    cancel_sent = False
    loop = asyncio.get_running_loop()
    # The wait below is cut every quarter second to look at the cancel flag, which restarts next_event()'s own
    # timer each time: without this clock of its own, a provider that went silent mid-response held the turn
    # for as long as the caller's limit allowed, never the EVENT_TIMEOUT_S that ends a silent turn elsewhere.
    last_event = loop.time()
    while True:
        if cancelled.is_set() and not cancel_sent:
            await send({"type": "response.cancel"})
            cancel_sent = True
        try:
            ev = await asyncio.wait_for(next_event(), 0.25 if not cancel_sent else EVENT_TIMEOUT_S)
        except asyncio.TimeoutError:
            if cancel_sent or loop.time() - last_event >= EVENT_TIMEOUT_S:
                raise
            continue
        last_event = loop.time()
        t = ev.get("type")
        if t == "error":
            err = ev.get("error") or {}
            if cancel_sent and "cancel" in str(err.get("code") or "").lower():
                continue        # nothing left to cancel: the response.done that follows says how it ended
            if err.get("event_id") in updates:
                continue        # tools the turn stopped waiting to have added: it goes on without them
            raise _ProviderError(err)
        if t == "response.output_item.added":
            pit = ev.get("item") or {}
            if pit.get("type") == "message":
                item = {"id": item_id("msg"), "type": "message", "role": "assistant", "status": "in_progress",
                        "content": [{"type": "output_text", "text": "", "annotations": []}]}
            elif pit.get("type") == "function_call":
                item = {"id": item_id("fc"), "type": "function_call", "status": "in_progress",
                        "call_id": pit.get("call_id") or "", "name": pit.get("name") or "", "arguments": ""}
            else:
                continue
            by_provider_id[pit.get("id") or ""] = item
            result.output.append(item)
            await listener.item_added(item)
        elif t in ("response.output_text.delta", "response.text.delta"):
            item = by_provider_id.get(ev.get("item_id") or "")
            if item is not None and item["type"] == "message":
                item["content"][0]["text"] += ev.get("delta") or ""
                await listener.text_delta(item, ev.get("delta") or "")
        elif t == "response.function_call_arguments.done":
            item = by_provider_id.get(ev.get("item_id") or "")
            if item is not None:
                item["arguments"] = ev.get("arguments") or "{}"
                item["name"] = item["name"] or ev.get("name") or ""
                item["call_id"] = item["call_id"] or ev.get("call_id") or ""
        elif t == "response.output_item.done":
            pit = ev.get("item") or {}
            item = by_provider_id.get(pit.get("id") or "")
            if item is None:
                continue
            item["status"] = "completed"
            if item["type"] == "function_call":
                item["arguments"] = pit.get("arguments") or item["arguments"] or "{}"
                calls.append({"call_id": item["call_id"], "name": item["name"], "arguments": item["arguments"]})
            await listener.item_done(item)
        elif t == "response.done":
            resp = ev.get("response") or {}
            result.usage = _add_usage(result.usage, resp.get("usage"))
            await ended(resp.get("usage"))
            status = str(resp.get("status") or "completed")
            for item in by_provider_id.values():
                if item.get("status") == "in_progress":
                    item["status"] = "incomplete"
                    await listener.item_done(item)
            if status == "completed":
                return "completed", calls
            if status == "cancelled" or cancel_sent:
                return "cancelled", []
            if status == "incomplete":
                return "incomplete", []
            details = resp.get("status_details") or {}
            err = details.get("error") or {}
            raise _ProviderError({"type": err.get("type"), "code": err.get("code") or status, "param": err.get("param"),
                                  "message": err.get("message") or details.get("reason") or status})
