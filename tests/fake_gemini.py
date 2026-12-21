"""A Gemini Live provider for tests: `BidiGenerateContent`, enough of it for a call and a typed turn, with a script
instead of a model, shaped on what gemini-3.8-live sent on 2026-11-30 (design §1.8). Like fake_provider.py it
answers only from what its session holds:

- a question about the weather, with a weather tool declared: it calls the tool, then answers from the result
- "which city": it names the last city its session mentions, or says it does not know
- anything else: "Hello."

Speech is loud audio followed by a pause; the words are the next of `utterances`, transcribed in pieces (two
sentences, word by word), as the Live API transcribes. A BLOCKING call keeps the turn open until its result and
the answer; a NON_BLOCKING one closes the turn at once and answers in a generation of its own (both measured).
Usage comes with each turnComplete.

`drop_after` aborts a connection (no close frame) after that many answers on it. `resumable` hands out session
resumption handles, and a connection opened with one continues that session. `go_away_after` sends goAway after
that many answers and closes the connection a second later. `setup_delay` holds setupComplete that long; each
connection's `ready` is set once it has said setupComplete, and its `pcm` holds the caller's audio as heard, in order,
at `rate`.
`late_transcript` sends what the caller said only after the response to it has begun (the Live API's transcript
can lag the model), and `barge_in` sends `interrupted` when the caller speaks while a response is under way.
`usage_extra` is merged into every usageMetadata (a modality list given there replaces the default one).
`call_ids` False sends each function call without an id, as Vertex AI does. `window` is how many characters a
session's turns may hold: past it, a setup that asked for context window compression has the oldest turns dropped
(`compressed` counts them), and one that did not has its connection closed, with why, as a model's context fills.
`close_with` closes the next connections that many times, as a client turn arrives, with that close code (1011, the
server's own failure; 1007, a request it will not take), before anything is said.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import secrets

import websockets

CITIES = ("Paris", "Lisbon", "Tokyo")
OUT_RATE = 24000


def _tone(seconds: float) -> bytes:
    n = int(OUT_RATE * seconds)
    return b"".join(int(3000 * math.sin(2 * math.pi * 440 * i / OUT_RATE)).to_bytes(2, "little", signed=True)
                    for i in range(n))


def _camel(v):
    """A client message's keys in the API's JSON names: the Live API's proto JSON takes lowerCamelCase and
    snake_case alike, and Google's client library sends some of each (`realtime_input`, `mime_type`)."""
    if isinstance(v, list):
        return [_camel(x) for x in v]
    if not isinstance(v, dict):
        return v
    return {re.sub(r"_([a-z])", lambda m: m.group(1).upper(), k): (x if k in ("args", "response") else _camel(x))
            for k, x in v.items()}


def _text(turn: dict) -> str:
    out = []
    for p in turn.get("parts") or []:
        out.append(str(p.get("text") or ""))
        if p.get("functionCall"):
            out.append(json.dumps(p["functionCall"].get("args") or {}))
        if p.get("functionResponse"):
            out.append(json.dumps(p["functionResponse"].get("response") or {}))
    return " ".join(x for x in out if x)


TOO_LONG = "The input token count exceeds the maximum number of tokens allowed."


class FakeGemini:
    def __init__(self, utterances: list[str] | None = None, drop_after: int | None = None, resumable: bool = True,
                 go_away_after: int | None = None, setup_delay: float = 0.0, late_transcript: bool = False,
                 barge_in: bool = False, usage_extra: dict | None = None, call_ids: bool = True, refuse_over: int | None = None,
                 slow: list[float] | None = None, tone_s: float = 0.4, window: int | None = None,
                 close_with: int | None = None, closes: int = 1, think_after_tool: float = 0.0):
        self.think_after_tool = think_after_tool  # how long the model is silent after a tool's results, before it answers
        self.close_with, self.closes = close_with, closes if close_with is not None else 0
        self.window, self.compressed = window, 0
        self.slow = list(slow or [])              # how many seconds each next answer takes to come, as it is spoken
        self.tone_s = tone_s                      # how long the audio of an answer is that comes at once
        self.empty_turns = 0                      # turns marked complete with nothing in them, and no answer under way
        self.refuse_over = refuse_over            # a text with more characters than this closes the connection, with why
        self.setup_delay, self.late_transcript, self.barge_in = setup_delay, late_transcript, barge_in
        self.usage_extra = dict(usage_extra or {})
        self.call_ids = call_ids
        self.interruptions = 0
        self.utterances = list(utterances or [])
        self.drop_after = drop_after
        self.resumable = resumable
        self.go_away_after = go_away_after
        self.connections: list[dict] = []        # per connection: path, auth, setup
        self.sessions: dict[str, list[dict]] = {}   # resumption handle -> the session's turns
        self.dropped = 0
        self.went_away = 0
        self.cancels = 0                          # client turns marked complete with nothing in them

    async def start(self) -> str:
        self._server = await websockets.serve(self._serve, "127.0.0.1", 0, max_size=None)
        return f"ws://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def stop(self) -> None:
        self._server.close()
        await self._server.wait_closed()

    async def _serve(self, ws) -> None:
        req = ws.request
        conn = {"path": req.path, "headers": {k.lower(): v for k, v in req.headers.raw_items()}, "setup": None,
                "answers": 0, "loud": 0.0, "quiet": 0.0, "speaking": False, "generating": None, "turns": [], "ws": ws,
                "pcm": bytearray(), "rate": 0, "ready": False}
        self.connections.append(conn)

        async def send(m: dict) -> None:
            await ws.send(json.dumps(m))
        try:
            async for raw in ws:
                m = _camel(json.loads(raw))
                if "setup" in m:
                    conn["setup"] = m["setup"]
                    handle = (m["setup"].get("sessionResumption") or {}).get("handle")
                    if handle and handle in self.sessions:
                        conn["turns"] = list(self.sessions[handle])
                        conn["resumed"] = handle
                    await asyncio.sleep(self.setup_delay)
                    await send({"setupComplete": {}})
                    conn["ready"] = True
                elif "clientContent" in m:
                    cc = m["clientContent"]
                    turns = cc.get("turns") or []
                    if turns and self.closes:
                        self.closes -= 1
                        await ws.close(self.close_with, "Internal error encountered." if self.close_with == 1011
                                       else "Request contains an invalid argument.")
                        return
                    conn["turns"] += turns
                    if cc.get("turnComplete"):
                        if not turns and conn["generating"]:
                            self.cancels += 1
                            conn["generating"].cancel()
                            conn["generating"] = None
                            await send({"serverContent": {"outputTranscription": {"text": "toolate"}}})       # on its way already
                            await send({"serverContent": {"interrupted": True}})
                            await send({"serverContent": {"turnComplete": True}, "usageMetadata": self._usage(5)})
                        elif turns:
                            await self._respond(conn, send)
                        else:
                            self.empty_turns += 1
                elif "realtimeInput" in m:
                    conn["realtime_inputs"] = conn.get("realtime_inputs", 0) + 1
                    typed = m["realtimeInput"].get("text")
                    if typed and self.refuse_over is not None and len(typed) > self.refuse_over:
                        await ws.close(1007, TOO_LONG)
                        return
                    if typed:                          # realtime text input: the caller's turn, answered as speech is
                        conn["typed"] = conn.get("typed", []) + [typed]
                        conn["turns"].append({"role": "user", "parts": [{"text": typed}]})
                        await self._respond(conn, send)
                    audio = (m["realtimeInput"].get("audio") or {}).get("data")
                    if audio:
                        # Google's client sends the URL-safe alphabet: read as standard base64, its - and _ were dropped,
                        # and a frame came out short and garbled
                        await self._hear(conn, send, base64.urlsafe_b64decode(audio),
                                         m["realtimeInput"]["audio"].get("mimeType") or "")
                elif "toolResponse" in m:
                    conn["pending_call"] = None
                    if self.think_after_tool:
                        await asyncio.sleep(self.think_after_tool)
                    for r in m["toolResponse"].get("functionResponses") or []:
                        conn["turns"].append({"role": "user", "parts": [{"functionResponse": r}]})
                    await self._respond(conn, send, after_tool=True)
        except websockets.ConnectionClosed:
            return

    async def _after_answer(self, conn: dict, send) -> None:
        ws = conn["ws"]
        if self.drop_after is not None and conn["answers"] >= self.drop_after and self.dropped < 1:
            self.dropped += 1
            await asyncio.sleep(0.3)            # what was sent reaches the harness first
            ws.transport.abort()
        elif self.go_away_after is not None and conn["answers"] >= self.go_away_after and self.went_away < 1:
            self.went_away += 1
            await send({"goAway": {"timeLeft": "1s"}})
            await asyncio.sleep(1.0)
            await ws.close(1000, "the connection's lifetime ended")

    def _usage(self, out_audio: int) -> dict:
        return {"promptTokenCount": 546, "responseTokenCount": out_audio, "totalTokenCount": 546 + out_audio,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 304}, {"modality": "AUDIO", "tokenCount": 222}],
                "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": out_audio}], "thoughtsTokenCount": 37,
                **self.usage_extra}

    async def _hear(self, conn: dict, send, pcm: bytes, mime: str) -> None:
        rate = int((re.search(r"rate=(\d+)", mime) or [0, 16000])[1])
        peak = max((abs(int.from_bytes(pcm[i:i + 2], "little", signed=True)) for i in range(0, len(pcm) - 1, 2)), default=0)
        ms = len(pcm) / 2 / rate * 1000
        conn["pcm"] += pcm
        conn["rate"] = rate
        conn["largest_input"] = max(conn.get("largest_input", 0), len(pcm))
        conn["heard_ms"] = conn.get("heard_ms", 0.0) + ms
        if peak > 1000:
            conn["loud"] += ms
            conn["quiet"] = 0
            if not conn["speaking"] and conn["loud"] >= 200:
                conn["speaking"] = True
                if self.barge_in and (conn["generating"] or conn.get("pending_call")):
                    self.interruptions += 1
                    if conn["generating"]:
                        conn["generating"].cancel()
                    await send({"serverContent": {"interrupted": True}})
        else:
            conn["quiet"] += ms
            if conn["speaking"] and conn["quiet"] >= 500:
                conn["speaking"], conn["loud"] = False, 0
                words = self.utterances.pop(0) if self.utterances else ""

                async def transcribe() -> None:
                    # transcribed in pieces, as the Live API does: one sentence, then the next, word by word
                    for piece in re.findall(r"\S+\s*", f"Hello there. {words}"):
                        await send({"serverContent": {"inputTranscription": {"text": piece}}})
                if not self.late_transcript:
                    await transcribe()
                conn["turns"].append({"role": "user", "parts": [{"text": words}]})
                await self._respond(conn, send)            # its own turn detection answers
                if self.late_transcript:
                    await asyncio.sleep(0.2)
                    await transcribe()

    def _declared(self, conn: dict) -> dict:
        decls = {}
        for t in (conn["setup"] or {}).get("tools") or []:
            for d in t.get("functionDeclarations") or []:
                decls[d["name"]] = d
        return decls

    def _resumption(self, conn: dict) -> dict | None:
        if not self.resumable:
            return None
        handle = secrets.token_hex(8)
        self.sessions[handle] = list(conn["turns"])
        return {"sessionResumptionUpdate": {"newHandle": handle, "resumable": True}}

    async def _respond(self, conn: dict, send, after_tool: bool = False) -> None:
        held = lambda: sum(len(_text(t)) for t in conn["turns"])  # noqa: E731
        if self.window is not None and held() > self.window:
            if (conn["setup"] or {}).get("contextWindowCompression") is None:
                await conn["ws"].close(1007, TOO_LONG)
                return
            while len(conn["turns"]) > 1 and held() > self.window:      # a sliding window: the oldest go
                conn["turns"].pop(0)
                self.compressed += 1
        turns = conn["turns"]
        last = turns[-1] if turns else {}
        weather = self._declared(conn).get("weather")
        if after_tool:
            asked = next((_text(t) for t in reversed(turns) if t.get("role") == "user"
                          and not any(p.get("functionResponse") for p in t.get("parts") or [])), "")
            called = " ".join(_text(t) for t in turns if any(p.get("functionCall") for p in t.get("parts") or []))
            left = [c for c in CITIES if c in asked and c not in called]
            if left and weather:
                await self._call(conn, send, weather, {"city": left[0]})
                return
            out = _text(last)
            city = next((c for c in CITIES if c in out), "the city")
            celsius = re.search(r'celsius\\?"?:\s*(\d+)', out)
            await self._say(conn, send, f"{city} is clear and {celsius.group(1) if celsius else 'mild'} degrees.")
            return
        heard = _text(last) if last.get("role") == "user" else ""
        order = self._declared(conn).get("order_status")
        if "order" in heard.lower() and order:
            await self._call(conn, send, order, {"order": "4417", "delay_s": 1})
            return
        if "weather" in heard.lower() and weather:
            await self._call(conn, send, weather, {"city": next((c for c in CITIES if c in heard), "Paris")})
            return
        if "which city" in heard.lower():
            said = [c for t in turns[:-1] for c in CITIES if c in _text(t)]
            await self._say(conn, send, f"You asked about {said[-1]}." if said else "I do not know which city.")
            return
        await self._say(conn, send, "Hello.")

    async def _say(self, conn: dict, send, text: str) -> None:
        async def speak() -> None:
            for k in range(int((self.slow.pop(0) if self.slow else 0.0) / 0.2)):
                await send({"serverContent": {"outputTranscription": {"text": f"word{k} "}, "modelTurn": {"parts": [{"inlineData": {
                    "mimeType": f"audio/pcm;rate={OUT_RATE}", "data": base64.b64encode(_tone(0.2)).decode()}}]}}})
                await asyncio.sleep(0.2)
            pcm = _tone(self.tone_s)
            words = re.findall(r"\S+\s*", text)
            for i, at in enumerate(range(0, len(pcm), 4800)):
                sc = {"modelTurn": {"parts": [{"inlineData": {"mimeType": f"audio/pcm;rate={OUT_RATE}",
                                                              "data": base64.b64encode(pcm[at:at + 4800]).decode()}}]}}
                if i < len(words):
                    sc["outputTranscription"] = {"text": words[i]}
                await send({"serverContent": sc})
                await asyncio.sleep(0.01)
            rest = "".join(words[len(range(0, len(pcm), 4800)):])
            if rest:
                await send({"serverContent": {"outputTranscription": {"text": rest}}})
            await send({"serverContent": {"generationComplete": True}})
            conn["turns"].append({"role": "model", "parts": [{"text": text}]})
            await asyncio.sleep(0.05)                   # the server sends turnComplete after the audio has played
            await send({"serverContent": {"turnComplete": True}, "usageMetadata": self._usage(30)})
            conn["answers"] += 1
            if (r := self._resumption(conn)) is not None:
                await send(r)
            conn["generating"] = None
            await self._after_answer(conn, send)

        async def guarded() -> None:
            try:
                await speak()
            except (asyncio.CancelledError, websockets.ConnectionClosed):
                pass
        conn["generating"] = asyncio.ensure_future(guarded())       # the connection is read meanwhile

    async def _call(self, conn: dict, send, decl: dict, args: dict) -> None:
        cid = f"fc_{secrets.token_hex(8)}" if self.call_ids else ""
        fc = {"name": decl["name"], "args": args, **({"id": cid} if cid else {})}
        conn["turns"].append({"role": "model", "parts": [{"functionCall": dict(fc)}]})
        await send({"serverContent": {}})
        await send({"toolCall": {"functionCalls": [fc]}})
        conn["pending_call"] = cid or True
        if decl.get("behavior") != "BLOCKING" and self.nonblocking_default(conn):
            # NON_BLOCKING: the turn closes at once; the result is answered in a generation of its own
            await send({"serverContent": {"generationComplete": True}})
            await send({"serverContent": {"turnComplete": True}, "usageMetadata": self._usage(10)})

    def nonblocking_default(self, conn: dict) -> bool:
        """3.8 Live models run a call NON_BLOCKING unless it is declared BLOCKING."""
        m = re.search(r"gemini(?:-[a-z]+)*-(\d+)(?:\.(\d+))?", str((conn["setup"] or {}).get("model") or ""))
        return bool(m) and (int(m.group(1)), int(m.group(2) or 0)) >= (3, 8)
