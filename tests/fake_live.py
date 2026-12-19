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
from fastapi.responses import StreamingResponse

from conftest import free_port

CITIES = ("Paris", "Lisbon", "Tokyo")
SAMPLE_RATE = 24000
SPOKEN = ">>"
SAY_NOW = "Tell the caller now, in your own words: "


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


class FakeLive:
    def __init__(self, utterances: list[str], drop_after: int | None = None):
        self.utterances = list(utterances)
        self.drop_after = drop_after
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
             "handovers": 0, "id": _id("live")}
        self.sessions.append(s)

        async def send(ev: dict) -> None:
            await ws.send(json.dumps({"event_id": _id("event"), **ev}))
        await send({"type": "session.started", "session": {**first["session"], "id": s["id"], "status": "active"}})
        speaking, quiet = False, 0.0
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
                if t in ("session.commentary.append", "session.thinking.append", "session.instructions.append"):
                    await send({"type": t.replace(".append", ".appended"), "start_ms": 0, "end_ms": 0})
                    if t == "session.commentary.append":
                        await self._say(send, ev["content"])
                    elif t == "session.instructions.append" and ev["content"].startswith(SAY_NOW):
                        await self._say(send, ev["content"][len(SAY_NOW):])
                elif t == "session.close":
                    await send({"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 3}})
                    await ws.close()
                    return
        except websockets.ConnectionClosed:
            pass

    async def _hear(self, s: dict, send, ws) -> bool:
        """The caller's next utterance: its words, the voice's own line, and the hand-over. True: the connection went."""
        text = self.utterances.pop(0) if self.utterances else "Hello?"
        for w in text.split(" "):
            await send({"type": "session.input_transcript.delta", "delta": " " + w})
        await self._say(send, "Let me check.")
        if self.drop_after is not None and s["handovers"] >= self.drop_after and not self.dropped:
            self.dropped = True
            ws.transport.abort()
            return True
        s["handovers"] += 1
        await send({"type": "session.delegation.created", "offset_ms": 0,
                    "delegation": {"id": _id("item"), "type": "delegation", "target": "client"}})
        return False

    async def _say(self, send, text: str) -> None:
        for w in text.split(" "):
            await send({"type": "session.output_transcript.delta", "delta": " " + w})
            await send({"type": "session.output_audio.delta", "delta": base64.b64encode(bytes(960)).decode()})


class FakeBrain:
    def __init__(self):
        self.requests: list[dict] = []
        self.auth: list[str | None] = []
        self._task = self._uv = None

    def _answer(self, body: dict) -> dict:
        msgs = body.get("messages") or []
        last = msgs[-1] if msgs else {}
        tools = {t["function"]["name"] for t in body.get("tools") or [] if t.get("type") == "function"}
        if last.get("role") == "tool":
            try:
                r = json.loads(last.get("content") or "{}")
                if isinstance(r.get("output"), str):          # the harness's executor answers {"status", "output"}
                    r = json.loads(r["output"])
                return {"text": f"{SPOKEN} The weather in {r['city']}: {r['sky']}, {r['celsius']} degrees."}
            except (ValueError, KeyError, TypeError):
                return {"text": f"{SPOKEN} The tool did not answer."}
        text = json.dumps(last.get("content") or "")
        if "weather" in text.lower() and "weather" in tools:
            city = next((c for c in CITIES if c in text), "Paris")
            return {"call": ("weather", {"city": city})}
        return {"text": f"{SPOKEN} Hello."}

    def app(self) -> FastAPI:
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def completions(request: Request):
            body = await request.json()
            self.requests.append(body)
            self.auth.append(request.headers.get("api-key") or request.headers.get("authorization"))
            a = self._answer(body)
            cid, model = _id("chatcmpl"), body.get("model")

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
