"""GPT-Live and a brain for tests, with a script instead of models.

`FakeLive` speaks enough of the GPT-Live wire for a call. It hears speech as loud audio followed by a pause, takes the
words from a list of utterances, in order, says a short line of its own ("Let me check."), and hands every request
over (`session.delegation.created`, which names no task, as the real one). It says what it is given as commentary
(the opening instruction included) or as an instruction to say it, and keeps thinking to itself. `drop_after` closes a connection, without a close
frame, once, after that many hand-overs on it. Each session's `start` is its `session.start` configuration, `sent` every
event the harness sent on it but its audio, and `auth` the credential it opened with.

`FakeBrain` is an OpenAI-compatible chat completions API (streamed): asked about the weather with a weather tool
offered, it calls the tool for the city named, then answers from the result; anything else it answers "Hello.". What
it wants said begins with Pipecat's spoken mark. `requests` holds each request's body, `auth` each one's key.
With `count` (a function from text to tokens) a Responses request is read in tokens, its instructions and every input
item's text, and its usage says how many (`input_tokens`; `reads` holds each); over `window` it is refused at once for
the model's context (HTTP 400, naming the window with `says_limit`), as a provider refuses it.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import secrets

import uvicorn
import websockets
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from conftest import free_port

CITIES = ("Paris", "Lisbon", "Tokyo")
SAMPLE_RATE = 24000
SPOKEN = ">>"
SAY_NOW = "Tell the caller now, in your own words: "


def _audio(pcm: bytes) -> str:
    return base64.b64encode(pcm).decode()


def _tone(seconds: float) -> bytes:
    return b"".join(int(3000 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE)).to_bytes(2, "little", signed=True)
                    for i in range(int(SAMPLE_RATE * seconds)))


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


TOO_LONG = "Your input exceeds the context window of this model. Please adjust your input and try again."
PIECE_TOO_LONG = "Content is over the limit of 500 tokens."
SETUP_TOO_LONG = "Invalid 'session.instructions': string too long."


class FakeLive:
    def __init__(self, utterances: list[str], drop_after: int | None = None, word_s: float = 0.0,
                 seconds: list[float] | None = None, refuse: str = "", silent_close: bool = False,
                 unfinished: str = "", refuse_setup: bool = False, start_delay: float = 0.0,
                 unsaid: str = "", late_s: float | tuple[float, ...] | None = None, talks_over: bool = False):
        self.unsaid, self.late_s = unsaid, late_s    # it takes what has these words and says nothing, or says it so much later (after each of these waits)
        self.talks_over = talks_over         # it hands a request over in the middle of its own line, and ends the line as the answer comes
        self.start_delay = start_delay       # how long the first session takes to start
        self.refuse_setup = refuse_setup     # every session.start is refused, as instructions too long for it are
        self.unfinished = unfinished         # a piece with these words is still going in when the session closes
        self.silent_close = silent_close     # a session it is asked to close, it closes with no word and no last count
        self.refuse = refuse                 # a piece with these words is refused, as one over the limit is
        self.utterances = list(utterances)
        self.word_s = word_s                 # seconds between the words it says: a voice slow enough to be stopped
        self.drop_after = drop_after
        self.seconds = list(seconds or [])   # the session's total so far, reported at each hand-over (session.usage.updated)
        self.sessions: list[dict] = []
        self.dropped = False
        self._server = None

    async def start(self) -> str:
        self._server = await websockets.serve(self._serve, "127.0.0.1", 0, max_size=None)
        port = self._server.sockets[0].getsockname()[1]
        return f"ws://127.0.0.1:{port}/openai/v1/live/sessions"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _serve(self, ws) -> None:
        h = ws.request.headers
        first = json.loads(await ws.recv())
        if first.get("type") != "session.start":
            await ws.send(json.dumps({"type": "error", "error": {"type": "invalid_request_error",
                                                                 "code": "session_not_started"}}))
            return
        s = {"start": first["session"], "sent": [], "auth": h.get("Authorization") or h.get("api-key"),
             "handovers": 0, "id": _id("live"), "drop": ws.transport.abort}
        self.sessions.append(s)
        words = [str(p.get("text") or "") for m in s["start"].get("input") or [] for p in m["content"]]
        if self.refuse_setup or len(s["start"].get("input") or []) > 128 or sum(map(len, words)) / 4 > 8192:
            await ws.send(json.dumps({"event_id": _id("event"), "type": "error", "error": {
                "type": "invalid_request_error", "code": "invalid_value", "param": "session.instructions",
                "message": SETUP_TOO_LONG, "client_event_id": first.get("event_id")}}))
            await ws.wait_closed()
            return

        async def send(ev: dict) -> None:
            await ws.send(json.dumps({"event_id": _id("event"), **ev}))
        if self.start_delay and len(self.sessions) == 1:
            await asyncio.sleep(self.start_delay)
        await send({"type": "session.started", "session": {**first["session"], "id": s["id"], "status": "active"}})
        speaking, quiet = False, 0.0
        mouth, saying = asyncio.Lock(), set()

        async def say(text: str) -> None:
            """What it is told to say comes after all it is saying already (as gpt-live-1.2, where an answer waited over 35 s
            for the end of a long result); a slow voice goes on hearing its session meanwhile."""
            async def one() -> None:
                with contextlib.suppress(websockets.ConnectionClosed):
                    async with mouth:
                        await self._say(send, text)
            if not self.word_s:
                await one()
                return
            saying.add(asyncio.create_task(one()))
        try:
            async for raw in ws:
                ev = json.loads(raw)
                if ev.get("type") == "session.input_audio.append":
                    pcm = base64.b64decode(ev["audio"])
                    n = len(pcm) // 2
                    if not n:
                        continue
                    rms = math.sqrt(sum(int.from_bytes(pcm[i:i + 2], "little", signed=True) ** 2
                                        for i in range(0, n * 2, 2)) / n)
                    if rms > 500:
                        speaking, quiet = True, 0.0
                    elif speaking:
                        quiet += n / SAMPLE_RATE
                        if quiet >= 0.3:
                            speaking, quiet = False, 0.0
                            if await self._hear(s, send, ws):
                                return
                    continue
                s["sent"].append(ev)
                t = ev.get("type")
                if self.refuse and self.refuse in str(ev.get("content") or ""):
                    await send({"type": "error", "client_event_id": ev.get("event_id"),
                                "error": {"type": "invalid_request_error", "code": "string_above_max_length",
                                          "message": PIECE_TOO_LONG}})
                    continue
                if t in ("session.commentary.append", "session.thinking.append", "session.instructions.append"):
                    await send({"type": t.replace(".append", ".appended"), "start_ms": 0, "end_ms": 0})
                    if s.get("rest"):
                        await say(s.pop("rest"))
                    if self.unsaid and self.unsaid in ev["content"]:
                        if self.late_s is not None:
                            async def later(text=ev["content"].removeprefix(SAY_NOW)) -> None:
                                for wait in self.late_s if isinstance(self.late_s, tuple) else (self.late_s,):
                                    await asyncio.sleep(wait)
                                    await say(text)
                            saying.add(asyncio.create_task(later()))
                    elif t == "session.commentary.append":
                        await say(ev["content"])
                    elif t == "session.instructions.append" and ev["content"].startswith(SAY_NOW):
                        await say(ev["content"][len(SAY_NOW):])
                elif t == "session.close":
                    if self.silent_close:
                        await ws.close()
                        return
                    for e in s["sent"]:
                        if self.unfinished and self.unfinished in str(e.get("content") or ""):
                            await send({"type": "error", "client_event_id": e.get("event_id"), "error": {
                                "type": "server_error", "code": "context_injection_incomplete",
                                "message": "The session closed before the estimated context injection completed."}})
                    await send({"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 3}})
                    await ws.close()
                    return
        except websockets.ConnectionClosed:
            pass
        finally:
            for task in saying:
                task.cancel()

    async def _hear(self, s: dict, send, ws) -> bool:
        """The caller's next utterance: its words, the voice's own line, and the hand-over. True: the connection went."""
        text = self.utterances.pop(0) if self.utterances else "Hello?"
        for w in text.split(" "):
            await send({"type": "session.input_transcript.delta", "delta": " " + w})
        await self._say(send, "Let me" if self.talks_over else "Let me check.")
        s["rest"] = "check." if self.talks_over else ""
        if self.drop_after is not None and s["handovers"] >= self.drop_after and not self.dropped:
            self.dropped = True
            ws.transport.abort()
            return True
        s["handovers"] += 1
        if self.seconds:
            await send({"type": "session.usage.updated", "usage": {"seconds": self.seconds.pop(0)}})
        await send({"type": "session.delegation.created", "offset_ms": 0,
                    "delegation": {"id": _id("item"), "type": "delegation", "target": "client"}})
        return False

    async def _say(self, send, text: str) -> None:
        for w in text.split(" "):
            await send({"type": "session.output_transcript.delta", "delta": " " + w})
            await send({"type": "session.output_audio.delta", "delta": _audio(_tone(max(self.word_s, 0.02)))})
            if self.word_s:
                await asyncio.sleep(self.word_s)
        await send({"type": "session.output_audio.delta", "delta": _audio(bytes(SAMPLE_RATE))})      # half a second of silence


class FakeBrain:
    def __init__(self, think_s: float = 0.0, refuse_over: int | None = None, refuse_in_stream: bool = False,
                 fail: int = 0, count=None, window: int | None = None, says_limit: bool = False, fail_status: int = 503,
                 takes_item: bool = True, thinks: str = ""):
        self.thinks = thinks                 # its reasoning summary, before an answer in words
        self.takes_item = takes_item         # tools added as an item of the input are taken, or refused (HTTP 400)
        self.item_refusals = 0
        self.fail_status = fail_status       # what each of the `fail` requests is answered with: 503, 429, or a 400
        self.count, self.window, self.says_limit = count, window, says_limit
        self.reads: list[int] = []           # with `count`: what each request read, in tokens
        self.refusals = 0                    # requests refused for the window
        self.fail, self.failed = fail, 0     # how many requests the provider cannot answer at all (HTTP 503), and has not
        self.refuse_over = refuse_over       # an input with more characters than this is refused, as one too long is,
        self.refuse_in_stream = refuse_in_stream     # at once (HTTP 400), or in the stream of an answer that had begun
        self.think_s = think_s               # seconds before each answer: a brain slower than the voice's sentence
        self.requests: list[dict] = []
        self.auth: list[str | None] = []
        self.cached = 0                      # of each request's 40 input tokens
        self._task = self._uv = None

    def _answer(self, body: dict) -> dict:
        msgs = body.get("messages") or []
        last = msgs[-1] if msgs else {}
        tools = {t["function"]["name"] for t in body.get("tools") or [] if t.get("type") == "function"}
        asked = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user").lower()
        ran = json.dumps([m.get("tool_calls") for m in msgs if m.get("tool_calls")])
        if "the tide" in asked and "load_tools" in tools:
            if "load_tools" not in ran or ("tide" in tools and '"tide"' not in ran):
                return {"call": ("tide" if "load_tools" in ran else "load_tools", {})}
            return {"text": f"{SPOKEN} High at noon." if '"tide"' in ran else f"{SPOKEN} I have no tide table."}
        if last.get("role") == "tool":
            try:
                r = json.loads(last.get("content") or "{}")
                if isinstance(r.get("output"), str):          # the harness's executor answers {"status", "output"}
                    r = json.loads(r["output"])
                return {"text": f"{SPOKEN} The weather in {r['city']}: {r['sky']}, {r['celsius']} degrees."}
            except (ValueError, KeyError, TypeError):
                return {"text": f"{SPOKEN} The tool did not answer."}
        text = json.dumps(last.get("content") or "")
        if "story" in text.lower():
            return {"text": f"{SPOKEN} " + " ".join(f"word{i}" for i in range(40))}
        if "weather" in text.lower() and "weather" in tools:
            city = next((c for c in CITIES if c in text), "Paris")
            return {"call": ("weather", {"city": city})}
        return {"text": f"{SPOKEN} Hello."}

    @staticmethod
    def _as_chat(body: dict) -> dict:
        """A Responses API request read as the chat completions one _answer reads: its input items as messages, its
        function tools in the chat shape."""
        msgs = []
        for it in body.get("input") or []:
            if it.get("type") == "function_call_output":
                msgs.append({"role": "tool", "content": it.get("output") or ""})
            elif it.get("type") == "function_call":
                msgs.append({"role": "assistant", "tool_calls": [it]})
            elif it.get("role"):
                content = it.get("content")
                if isinstance(content, list):
                    content = " ".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
                msgs.append({"role": it["role"], "content": content})
        given = [*(body.get("tools") or []), *(t for it in body.get("input") or [] if it.get("type") == "additional_tools"
                                               for t in it["tools"])]
        tools = [{"type": "function", "function": {"name": t.get("name")}} for t in given if t.get("type") == "function"]
        return {"messages": msgs, "tools": tools}

    def _read(self, body: dict) -> int:
        """What a Responses request reads, in `count`'s tokens: its instructions and the text of every input item."""
        n = self.count(str(body.get("instructions") or ""))
        for it in body.get("input") or []:
            content = it.get("content")
            if isinstance(content, list):
                content = " ".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
            n += self.count(str(content or "")) + self.count(str(it.get("arguments") or "")) \
                + self.count(str(it.get("output") or "")) + self.count(str(it.get("name") or ""))
        return n

    def app(self) -> FastAPI:
        app = FastAPI()

        @app.post("/v1/responses")
        async def responses(request: Request):
            body = await request.json()
            self.requests.append(body)
            self.auth.append(request.headers.get("api-key") or request.headers.get("authorization"))
            if self.think_s:
                await asyncio.sleep(self.think_s)
            if self.failed < self.fail:
                self.failed += 1
                kind = ("server_error" if self.fail_status >= 500 else "rate_limit_error" if self.fail_status == 429
                        else "invalid_request_error")
                return JSONResponse({"error": {"type": kind, "message": "Overloaded." if self.fail_status >= 500 else "No."}},
                                    self.fail_status, {"x-should-retry": "false"})
            if not self.takes_item and any(it.get("type") == "additional_tools" for it in body.get("input") or []):
                self.item_refusals += 1
                return JSONResponse({"error": {"type": "invalid_request_error", "code": "invalid_value", "param": "input",
                                               "message": "Invalid value: 'additional_tools'."}}, 400)
            read = self._read(body) if self.count is not None else 40
            if self.count is not None:
                self.reads.append(read)
                if self.window is not None and read > self.window:
                    self.refusals += 1
                    said = (f"This model's maximum context length is {self.window} tokens. " if self.says_limit else "") + TOO_LONG
                    return JSONResponse({"error": {"type": "invalid_request_error", "code": "context_length_exceeded",
                                                   "param": "input", "message": said}}, 400)
            long = self.refuse_over is not None and len(json.dumps(body.get("input"))) > self.refuse_over
            if long and not self.refuse_in_stream:
                return JSONResponse({"error": {"type": "invalid_request_error", "code": "context_length_exceeded",
                                               "param": "input", "message": TOO_LONG}}, 400)
            a = self._answer(self._as_chat(body))
            rid, model, n = _id("resp"), body.get("model"), [0]

            def ev(e: dict) -> str:
                n[0] += 1
                return f"event: {e['type']}\ndata: " + json.dumps({**e, "sequence_number": n[0]}) + "\n\n"

            def response(status: str, output: list) -> dict:
                return {"id": rid, "object": "response", "created_at": 0, "model": model, "status": status,
                        "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                        "usage": {"input_tokens": read, "output_tokens": 10, "total_tokens": read + 10,
                                  "input_tokens_details": {"cached_tokens": self.cached},
                                  "output_tokens_details": {"reasoning_tokens": 0}}}

            async def stream():
                yield ev({"type": "response.created", "response": response("in_progress", [])})
                if long:
                    yield ev({"type": "response.failed", "response": {**response("failed", []), "error": {
                        "code": "invalid_prompt", "message": TOO_LONG}}})
                    return
                if "call" in a:
                    name, args = a["call"]
                    item = {"type": "function_call", "id": _id("fc"), "call_id": _id("call"), "name": name,
                            "arguments": "", "status": "in_progress"}
                    yield ev({"type": "response.output_item.added", "output_index": 0, "item": item})
                    done = {**item, "arguments": json.dumps(args), "status": "completed"}
                    yield ev({"type": "response.function_call_arguments.done", "output_index": 0,
                              "item_id": item["id"], "arguments": done["arguments"]})
                    yield ev({"type": "response.output_item.done", "output_index": 0, "item": done})
                    out = [done]
                else:
                    if self.thinks:
                        rs = {"type": "reasoning", "id": _id("rs"), "summary": []}
                        yield ev({"type": "response.output_item.added", "output_index": 0, "item": rs})
                        yield ev({"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0,
                                  "item_id": rs["id"], "delta": self.thinks})
                        yield ev({"type": "response.output_item.done", "output_index": 0, "item": {
                            **rs, "summary": [{"type": "summary_text", "text": self.thinks}]}})
                    mid = _id("msg")
                    item = {"type": "message", "id": mid, "role": "assistant", "status": "in_progress", "content": []}
                    yield ev({"type": "response.output_item.added", "output_index": 0, "item": item})
                    yield ev({"type": "response.output_text.delta", "output_index": 0, "content_index": 0,
                              "item_id": mid, "delta": a["text"], "logprobs": []})
                    done = {**item, "status": "completed",
                            "content": [{"type": "output_text", "text": a["text"], "annotations": []}]}
                    yield ev({"type": "response.output_item.done", "output_index": 0, "item": done})
                    out = [done]
                yield ev({"type": "response.completed", "response": response("completed", out)})
            return StreamingResponse(stream(), media_type="text/event-stream")

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            body = await request.json()
            self.requests.append(body)
            self.auth.append(request.headers.get("api-key") or request.headers.get("authorization"))
            a = self._answer(body)
            cid, model = _id("chatcmpl"), body.get("model")
            if not body.get("stream"):  # typed brain turns ask for a single JSON completion
                message = {"role": "assistant", "content": a.get("text")}
                if "call" in a:
                    name, args = a["call"]
                    message["tool_calls"] = [{"id": _id("call"), "type": "function",
                                              "function": {"name": name, "arguments": json.dumps(args)}}]
                return {"id": cid, "model": model, "choices": [{"index": 0, "message": message}],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}}


            def chunk(delta: dict, finish=None) -> str:
                return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": 0,
                                              "model": model, "choices": [{"index": 0, "delta": delta,
                                                                           "finish_reason": finish}]}) + "\n\n"

            async def stream():
                yield chunk({"role": "assistant", "content": ""})
                if "call" in a:
                    name, args = a["call"]
                    yield chunk({"tool_calls": [{"index": 0, "id": _id("call"), "type": "function",
                                                 "function": {"name": name, "arguments": json.dumps(args)}}]})
                    yield chunk({}, "tool_calls")
                else:
                    yield chunk({"content": a["text"]})
                    yield chunk({}, "stop")
                yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": 0, "model": model,
                                             "choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 10,
                                                                      "total_tokens": 50}}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(stream(), media_type="text/event-stream")
        return app

    @contextlib.asynccontextmanager
    async def serving(self):
        port = free_port()
        self._uv = uvicorn.Server(uvicorn.Config(self.app(), host="127.0.0.1", port=port, log_level="warning"))
        self._task = asyncio.create_task(self._uv.serve())
        while not self._uv.started:
            await asyncio.sleep(0.05)
        try:
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            self._uv.should_exit = True
            await self._task
