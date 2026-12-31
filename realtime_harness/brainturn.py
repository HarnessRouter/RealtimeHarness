"""A text turn on a GPT-Live harness: its brain model answers it, with the harness's tools, and nothing is spoken.

A GPT-Live model only speaks and listens, so it takes no typed turn. Its brain holds the tools and does the reasoning on a
call (live.py), and a typed turn on the same harness goes to that brain: the same model, endpoint, tools and reasoning
effort. A product can then use one harness for its calls and its typed messages alike.

The brain is asked on the OpenAI Responses API (`brain_api: responses`, the default) or chat completions (`chat`), at the
endpoint `credentials.Brain` names: an operator's per-call brain, RTH_BRAIN_*, or the provider's own API. Every
function call it makes is run by the tool executor and answered before it continues, as in a realtime text turn
(textturn.py), within the same step budget. Nothing is stored at the provider (`store: false`), so each request
carries the whole conversation, the brain's reasoning included (encrypted, as the provider returns it).
"""
from __future__ import annotations

import asyncio
import json

import httpx

from . import logs
from .call import SERVER_CODES, context_full
from .credentials import Brain
from .textturn import EVENT_TIMEOUT_S, Listener, TurnResult, failure, item_id, refresh_tools
from .tools import CHAT_MOST_TOOLS, Refreshed, appends_tools, replaces_tools, tools_item

REASONING_OFF = ("", "none")
REFUSED = (400, 404, 422)       # a request the provider will not take as it is


def _history(items: list[dict]) -> list[dict]:
    """A session's earlier items as Responses API input: messages (a call's spoken words as their text), function calls
    and their outputs. Ids and statuses are this server's, and are not sent."""
    out = []
    for it in items:
        t = it.get("type")
        if t == "message":
            role = it.get("role") or "user"
            text = "".join(str(p.get("text") or p.get("transcript") or "") for p in it.get("content") or []
                           if isinstance(p, dict))
            if text:
                out.append({"role": role, "content": [{"type": "output_text" if role == "assistant" else "input_text",
                                                       "text": text}]})
        elif t == "function_call":
            out.append({"type": "function_call", "call_id": it.get("call_id"), "name": it.get("name"),
                        "arguments": it.get("arguments") or "{}"})
        elif t == "function_call_output":
            out.append({"type": "function_call_output", "call_id": it.get("call_id"), "output": it.get("output") or ""})
    return out


def _usage(total: dict | None, u: dict | None, model: str) -> dict | None:
    """The brain's usage, summed over the turn's requests, in UHP's names, with `brain_model` naming whose tokens they are, as
    on a call (CallRecord.brain_usage). None when it reported none."""
    if not isinstance(u, dict):
        return total
    total = dict(total or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cache_read_tokens": 0, "brain_model": model})
    total["input_tokens"] += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
    total["output_tokens"] += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
    total["total_tokens"] += int(u.get("total_tokens") or 0)
    details = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    total["cache_read_tokens"] += int((details.get("cached_tokens") if isinstance(details, dict) else 0) or 0)
    return total


def _as_input(it) -> dict | None:
    """One item of the brain's response as the input that carries it into the next request."""
    if not isinstance(it, dict):
        return None
    t = it.get("type")
    if t == "reasoning" and it.get("encrypted_content"):
        return {"type": "reasoning", "id": it.get("id"), "summary": it.get("summary") or [],
                "encrypted_content": it["encrypted_content"]}
    if t == "function_call":
        return {"type": "function_call", "call_id": it.get("call_id"), "name": it.get("name"),
                "arguments": it.get("arguments") or "{}"}
    if t == "message":
        text = "".join(str(p.get("text") or "") for p in it.get("content") or [] if isinstance(p, dict))
        return {"role": "assistant", "content": [{"type": "output_text", "text": text}]} if text else None
    return None


class _BrainError(Exception):
    """The brain's provider refused or failed a request: its words (the response's message), and for the turn's one
    retry (uhp.Server._run) its own type, code and param, and whether a new request may not meet it (`retry`)."""

    def __init__(self, message: str, error: dict | None = None, retry: bool = False, status: int | None = None):
        super().__init__(message)
        self.status = status                    # the HTTP status it was refused with
        self.error, self.retry = (error if isinstance(error, dict) else {}), retry


def _server_side(error: dict, status: int | None = None) -> bool:
    """Whether the brain's provider failed on its own side, or had no room just now: an HTTP 5xx or 429, or an error in
    the answer's stream that says so. Never a conversation longer than the model reads, never another 4xx."""
    if context_full(error):
        return False
    if status is not None:
        return status >= 500 or status == 429
    return (str(error.get("type") or "") == "server_error" or str(error.get("code") or "") in SERVER_CODES
            or str(error.get("code") or "") == "rate_limit_exceeded")


async def unless_cancelled(cancelled: asyncio.Event, work) -> bool:
    """Runs `work` to its end, or until `cancelled` is set, whichever is first: whether it ended. What it raises is
    raised; a caller that is itself cancelled (the turn's time is up) takes the work with it."""
    task, stop = asyncio.ensure_future(work), asyncio.ensure_future(cancelled.wait())
    try:
        await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            task.result()
            return True
        return False
    finally:
        for t in (task, stop):
            t.cancel()
        await asyncio.gather(task, stop, return_exceptions=True)


async def run_brain_turn(brain: Brain, *, api: str, effort: str, instructions: str, executor, history: list[dict],
                         text: str, listener: Listener, cancelled: asyncio.Event,
                         max_step: int | None = None) -> TurnResult:
    """One typed turn on the brain. `api` and `effort` are the call's (credentials.Brain over the harness's).

    A cancel ends the turn at once, whatever it waits for: a brain that has said nothing yet, or a tool that is still
    running. What was said until then stays, and the usage of the requests that were answered."""
    result = TurnResult(model=brain.model)
    if await unless_cancelled(cancelled, _turn(brain, result, api=api, effort=effort, instructions=instructions,
                                               executor=executor, history=history, text=text, listener=listener,
                                               cancelled=cancelled, max_step=max_step)):
        return result
    result.status, result.error = "cancelled", None
    for item in result.output:
        if item.get("status") == "in_progress":
            item["status"] = "incomplete"
            await listener.item_done(item)
    return result


async def _turn(brain: Brain, result: TurnResult, *, api: str, effort: str, instructions: str, executor,
                history: list[dict], text: str, listener: Listener, cancelled: asyncio.Event,
                max_step: int | None) -> TurnResult:
    convo = _history(history) + [{"role": "user", "content": [{"type": "input_text", "text": text}]}]
    headers = {"Authorization": f"Bearer {brain.api_key}", **(brain.headers or {})}
    steps = 0
    first = executor.functions()            # what the turn began with: `tools` in every request, and the later ones after it
    added: list[dict] = []                  # the items that added tools, in the conversation
    appends = api != "chat" and appends_tools(brain)
    known = False                           # the provider has taken a request with the tools added, either way

    async def offer(refreshed: Refreshed) -> bool:
        if appends:
            added.append(tools_item(refreshed.functions()))
            pending.append(added[-1])
        return True
    pending: list[dict] = []                # the items the next request has first, after the results
    asked = [False]                         # the first request was answered at all: the brain was reached (connected)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(EVENT_TIMEOUT_S, connect=15)) as client:
            while True:
                if cancelled.is_set():
                    result.status = "cancelled"
                    return result
                if api == "chat":
                    calls = await _chat(client, brain, headers, instructions, executor, convo, listener, result, asked)
                else:
                    try:
                        calls = await _responses(client, brain, headers, effort, instructions,
                                                 first if appends else executor.functions(), executor, convo, listener,
                                                 result, cancelled, asked)
                    except _BrainError as e:
                        if not (appends and added and not known and e.status in REFUSED and not context_full(e.error)):
                            raise
                        # it does not take the added tools as an item of the input: the same request, with all in `tools`
                        logs.line("WARNING", f"call.tools_replaced sid={logs.code(executor.sid)} status={e.status} "
                                             f"code={logs.code(e.error.get('code') or e.error.get('type'))}")
                        convo[:] = [it for it in convo if not any(it is a for a in added)]
                        appends = False
                        continue
                    if added and not known:
                        known = True
                        if not appends:
                            replaces_tools(brain.base_url, brain.model)
                if cancelled.is_set():
                    result.status = "cancelled"
                    return result
                if result.status != "completed" or not calls:
                    return result
                steps += 1
                await listener.stepped(steps, len(calls))
                if max_step is not None and steps > max_step:
                    result.status = "incomplete"          # the step budget ended the turn (Tasks §1.4)
                    return result
                executor.round(len(calls), result.held, lambda: instructions + json.dumps([first, convo], default=str))
                outputs = await asyncio.gather(*(executor.call(c["name"], c["arguments"], c["call_id"] or None)
                                                 for c in calls))
                await refresh_tools(executor, result, outputs, lambda: instructions + json.dumps([first, convo], default=str),
                                    offer, CHAT_MOST_TOOLS if api == "chat" else None)
                for call, out in zip(calls, outputs):
                    item = {"id": item_id("fco"), "type": "function_call_output", "call_id": call["call_id"],
                            "output": json.dumps(out, ensure_ascii=False)}
                    result.output.append(item)
                    await listener.item_added(item)
                    await listener.item_done(item)
                    convo.append({"type": "function_call_output", "call_id": call["call_id"], "output": item["output"]})
                convo += pending
                pending.clear()
    except _BrainError as e:
        result.status, result.error = "failed", failure("provider_error", str(e), e.retry, e.error)
    except httpx.HTTPError as e:
        # the brain could not be reached, or its connection broke: a new request may get through. Never after it went
        # silent past its time (a read timeout), which a new request would wait out as long
        if not asked[0]:
            await listener.connected("provider_unavailable")
        again = not isinstance(e, httpx.TimeoutException) or isinstance(e, httpx.ConnectTimeout)
        result.status = "failed"
        result.error = failure("provider_unavailable", f"The brain model could not be reached ({type(e).__name__}).", again)
    return result


async def _refused(r: httpx.Response) -> _BrainError:
    await r.aread()
    try:
        err = (r.json() or {}).get("error") or {}
        err = err if isinstance(err, dict) else {}
    except ValueError:
        err = {}
    why = str(err.get("message") or err.get("code") or "")
    return _BrainError(f"The brain model refused the request (HTTP {r.status_code}){': ' + why if why else ''}.", err,
                       _server_side(err, r.status_code), r.status_code)


async def _reached(listener: Listener, asked: list[bool], status: int) -> None:
    """The first request of the turn was answered: the brain was reached (`connected`), with the HTTP status as the code
    when it refused."""
    if not asked[0]:
        asked[0] = True
        await listener.connected(None if status == 200 else f"http_{status}")


async def _responses(client, brain: Brain, headers: dict, effort: str, instructions: str, tools: list[dict], executor,
                     convo: list[dict], listener: Listener, result: TurnResult, cancelled: asyncio.Event, asked: list[bool]) -> list[dict]:
    body = {"model": brain.model, "input": convo, "stream": True, "store": False}
    if instructions:
        body["instructions"] = instructions
    if tools:
        body["tools"] = tools
    if effort:
        body["reasoning"] = {"effort": effort}
        if effort not in REASONING_OFF:
            body["include"] = ["reasoning.encrypted_content"]       # carried back, since nothing is stored there
    ours: dict[str, dict] = {}                                         # the provider's item id -> our item
    calls: list[dict] = []
    started = asyncio.get_running_loop().time()
    async with client.stream("POST", f"{brain.base_url}/responses", json=body, headers=headers) as r:
        await _reached(listener, asked, r.status_code)
        if r.status_code != 200:
            raise await _refused(r)
        async for line in r.aiter_lines():
            if cancelled.is_set():
                result.status = "cancelled"
                break
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            t = ev.get("type")
            if t == "response.output_item.added" and (ev.get("item") or {}).get("type") in ("message", "function_call"):
                pit = ev["item"]
                item = ({"id": item_id("msg"), "type": "message", "role": "assistant", "status": "in_progress",
                         "content": [{"type": "output_text", "text": "", "annotations": []}]}
                        if pit["type"] == "message" else
                        {"id": item_id("fc"), "type": "function_call", "status": "in_progress",
                         "call_id": pit.get("call_id") or "", "name": pit.get("name") or "", "arguments": ""})
                ours[pit.get("id") or ""] = item
                result.output.append(item)
                await listener.item_added(item)
            elif t == "response.output_text.delta":
                item = ours.get(ev.get("item_id") or "")
                if item is not None and item["type"] == "message":
                    item["content"][0]["text"] += ev.get("delta") or ""
                    await listener.text_delta(item, ev.get("delta") or "")
            elif t == "response.output_item.done":
                pit = ev.get("item") or {}
                item = ours.get(pit.get("id") or "")
                if item is not None:
                    item["status"] = "completed"
                    if item["type"] == "function_call":
                        item["arguments"] = pit.get("arguments") or "{}"
                        item["call_id"] = item["call_id"] or pit.get("call_id") or ""
                        calls.append({"call_id": item["call_id"], "name": item["name"], "arguments": item["arguments"]})
                    await listener.item_done(item)
            elif t == "response.completed":
                resp = ev.get("response") or {}
                result.usage = _usage(result.usage, resp.get("usage"), brain.model)
                await result.asked(listener, resp.get("usage"), len(executor.tools), started)
                result.model = str(resp.get("model") or result.model)
                # what the brain said and called, its reasoning included, goes back in the next request
                convo.extend(x for x in map(_as_input, resp.get("output") or []) if x)
            elif t in ("response.failed", "response.incomplete"):
                resp = ev.get("response") or {}
                result.usage = _usage(result.usage, resp.get("usage"), brain.model)
                await result.asked(listener, resp.get("usage"), len(executor.tools), started)
                if t == "response.incomplete":
                    result.status = "incomplete"
                else:
                    err = resp.get("error") if isinstance(resp.get("error"), dict) else {}
                    raise _BrainError(str(err.get("message") or "The brain model's response failed."), err, _server_side(err))
            elif t == "error":
                said = {"code": ev.get("code"), "param": ev.get("param")}      # its own "type" is the event's
                raise _BrainError(str(ev.get("message") or "The brain model reported an error."), said, _server_side(said))
    for item in ours.values():
        if item["status"] == "in_progress":
            item["status"] = "incomplete"
            await listener.item_done(item)
    return [] if result.status != "completed" else calls


async def _chat(client, brain: Brain, headers: dict, instructions: str, executor, convo: list[dict],
                listener: Listener, result: TurnResult, asked: list[bool]) -> list[dict]:
    """The same turn on chat completions (`brain_api: chat`), unstreamed: the conversation as messages."""
    msgs = [{"role": "system", "content": instructions}] if instructions else []
    for it in convo:
        if it.get("role"):
            msgs.append({"role": it["role"], "content": "".join(p.get("text") or "" for p in it.get("content") or [])})
        elif it.get("type") == "function_call":
            msgs.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": it["call_id"], "type": "function", "function": {"name": it["name"], "arguments": it["arguments"]}}]})
        elif it.get("type") == "function_call_output":
            msgs.append({"role": "tool", "tool_call_id": it["call_id"], "content": it["output"]})
    body = {"model": brain.model, "messages": msgs}
    tools = [{"type": "function", "function": {k: f[k] for k in ("name", "description", "parameters") if k in f}}
             for f in executor.functions()]
    if tools:
        body["tools"] = tools
    started = asyncio.get_running_loop().time()
    r = await client.post(f"{brain.base_url}/chat/completions", json=body, headers=headers)
    await _reached(listener, asked, r.status_code)
    if r.status_code != 200:
        raise await _refused(r)
    d = r.json()
    result.usage = _usage(result.usage, d.get("usage"), brain.model)
    await result.asked(listener, d.get("usage"), len(executor.tools), started)
    msg = ((d.get("choices") or [{}])[0] or {}).get("message") or {}
    calls = []
    if msg.get("content"):
        item = {"id": item_id("msg"), "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": msg["content"], "annotations": []}]}
        result.output.append(item)
        await listener.item_added(item)
        await listener.text_delta(item, msg["content"])
        await listener.item_done(item)
        convo.append({"role": "assistant", "content": [{"type": "output_text", "text": msg["content"]}]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        item = {"id": item_id("fc"), "type": "function_call", "status": "completed", "call_id": tc.get("id") or "",
                "name": fn.get("name") or "", "arguments": fn.get("arguments") or "{}"}
        result.output.append(item)
        await listener.item_added(item)
        await listener.item_done(item)
        convo.append({"type": "function_call", "call_id": item["call_id"], "name": item["name"],
                      "arguments": item["arguments"]})
        calls.append({"call_id": item["call_id"], "name": item["name"], "arguments": item["arguments"]})
    return calls
