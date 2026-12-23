"""A realtime provider for tests: the OpenAI realtime wire, enough of it for a call, with a script instead of a
model. It hears speech as loud audio followed by a pause, and takes the words from a list of utterances, in
order. It answers from what its conversation holds, so a test can tell whether the conversation reached it:

- a question about the weather, with a weather tool offered: it calls the tool, then answers from the result;
  a question that names several cities asks about one city per response, so it is a chain of that many rounds
- "ask me" with ask_user offered: it puts a question on the caller's screen (a set of two when it hears "two things"),
  says so when the tool returns, and repeats what it is told the caller answered
- "which city": it names the last city its conversation mentions, or says it does not know
- anything else: "Hello."

It answers in the modality it is asked for: a response's own `output_modalities`, else the session's, which is
audio until a `session.update` names another. A text answer is `response.output_text.*` events, and its usage counts
no audio.

`drop_after` closes a connection, without a close frame, after that many answers on it: a provider that goes.
`refuse_after` sends an `error` event (a refused request) after that many answers, and carries on.
`input_details` is the `input_token_details` of each answer's usage, in place of the default.
`minted_for_audio`: each session was set up for audio by whoever minted its credential, says so in
`session.created`, and keeps it whatever a `session.update` asks: only a response's own `output_modalities` changes
what that response answers in.
`session_delays`: per connection, in order, how many seconds `session.updated` waits (a session slow to be ready; a
connection past the list's end waits none).
Each session's `sent` holds every event the harness sent on it but its audio, in order; its `pcm` the audio itself, as
heard, in order; and `ready` is set once it has said session.updated.

The conversation's size: `window` is how much a response reads at most. Without `count` it is characters of the items'
words and the usage is a fixed 100 tokens in, 30 out. With `count` (a function from text to tokens) the fake reads in
tokens, as a provider does: what a response reads is its instructions and every item (a spoken item's words and
`audio_tokens` more for its audio, a function call its name and arguments, an output its text), and each response.done's
usage says it exactly (`input_tokens`), with what the response wrote (`output_tokens`). Over `window`, a session whose
`truncation` is "disabled" refuses the response (context_length_exceeded; naming the limit with `says_limit`), and one on
"auto" drops its oldest items until it fits, and tells nobody.
`server_fail` fails that many responses, from the `server_fail_from`th asked for (counted from 0 across connections), on
the provider's own side (`server_error`) before any output, with no usage (or with some, `server_fail_usage`).
`tool_delay`: "order" with order_status offered calls it with that many seconds to take (a slow tool), and the answer to
its result says the order has shipped. An utterance that is None is a sound taken at first for speech that comes to
nothing: speech_started, then speech_stopped, and no turn and no answer. `ack_delay` holds each item the harness puts
that long before the conversation has it and says so (conversation.item.added): a response begun meanwhile does not
read it. "both" with weather offered calls it for Paris and Lisbon in one response (parallel calls). "the weather and my
order", with both tools offered, is one response that calls weather (fast) and order_status (`tool_delay`), thinks
`think_s`, then says a line whose audio is `tone_s` long: the next answers (one the harness asks for the first result) are
under way while the second result comes. "the weather while you talk" is one response that calls weather, thinks, then
speaks the same way. `barge_in`: the provider's own turn detection cuts off an answer under way (a slow one) when
it hears the caller start to speak, as `interrupt_response` does: the answer ends `cancelled`, with no output when none
of its audio had begun, else with what it had said (counted in `barged`). `drop_on_output`: the
connection goes, once, soon after the provider has a tool's result (function_call_output). Each session's `began` holds,
per response asked for or begun on its own, the ids of the items the conversation held as it began.
`conversation.item.delete` deletes an item by id and says so (conversation.item.deleted); an id the conversation does not
hold is refused, as a provider refuses it. "the tide" with load_tools offered calls it, then `tide` once that is offered.
`new_tools`: tools added after the set-up are "taken", "refused" (an error event), met with silence ("silent"), or refused only as the next answer
is asked for ("late"), or refused after a session.updated that names the tools it had ("stale"). Each
session's `offers` holds the names of every tool list it was given. Each session's `deleted` holds the ids it deleted (`gone` the items), `orphans` the
function call outputs a delete left without their call, at most, at any moment.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import re
import secrets

import websockets

CITIES = ("Paris", "Lisbon", "Tokyo")
SAMPLE_RATE = 24000


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def _tone(seconds: float) -> bytes:
    n = int(SAMPLE_RATE * seconds)
    return b"".join(int(3000 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE)).to_bytes(2, "little", signed=True)
                    for i in range(n))


TOO_LONG = "Invalid 'item': string too long. Expected a string with maximum length 5000."


NO_ROOM = "Rate limit reached for this deployment. Try again in a moment."
TOO_LARGE = "Request too large for throttling key. Capacity limit: 150000."
OVER_WINDOW = "The conversation is longer than the model can read."
SERVER_FAILED = "The server had an error while processing your request."
SETUP_TOO_LONG = "Invalid 'session.instructions': string too long."


class FakeRealtime:
    def __init__(self, utterances: list[str], drop_after: int | None = None, refuse_after: int | None = None,
                 model: str = "", input_details: dict | None = None, say_delay: float = 0.0,
                 minted_for_audio: bool = False, session_delays: list[float] | None = None, refuse_over: int | None = None,
                 drop_on_item: bool = False, quiet_items: bool = False, slow: list[float] | None = None, tone_s: float = 0.4,
                 refuse_setup: bool = False, window: int | None = None, no_room: int = 0, no_room_says: str = NO_ROOM,
                 count=None, audio_tokens: int = 0, says_limit: bool = False, lose: str = "",
                 server_fail: int = 0, server_fail_from: int = 0, server_fail_usage: bool = False,
                 tool_delay: float = 0.0, ack_delay: float = 0.0, drop_on_output: bool = False, think_s: float = 0.3,
                 barge_in: bool = False, new_tools: str = "taken"):
        self.new_tools = new_tools
        self.think_s = think_s
        self.barge_in, self.barged = barge_in, 0
        self.tool_delay, self.ack_delay, self.drop_on_output = tool_delay, ack_delay, drop_on_output
        self.server_fail, self.server_fail_from, self.server_fail_usage = server_fail, server_fail_from, server_fail_usage
        self.asked = 0                          # responses asked for, across connections
        self.lose = lose                        # an item whose words hold this is lost at once, and nobody is told
        self.refusals = 0                       # responses refused for the window
        self.count = count                      # text -> tokens: the fake reads in tokens, and its usage says how many
        self.audio_tokens = audio_tokens        # with `count`: what a spoken item costs beyond its words
        self.says_limit = says_limit            # a refusal for a full context names the window
        self.no_room = no_room                  # how many next answers it has no room for: each fails, saying so, with nothing given
        self.no_room_says = no_room_says
        self.window = window                    # how many characters a response reads: over it, as `truncation` says
        self.refuse_setup = refuse_setup        # every session.update is refused, as instructions too long for it are
        self.slow = list(slow or [])            # how many seconds each next answer takes to come, as it is spoken (then at once)
        self.tone_s = tone_s                    # how long the audio of an answer is that comes at once
        self.cancels = 0                        # answers cut off by a response.cancel
        self.drop_on_item = drop_on_item        # the connection goes, once, as an item comes: nothing is said of it
        self.quiet_items = quiet_items          # an item is taken and nothing is said of it
        self.refuse_over = refuse_over          # an item with more characters than this is refused, as one too long is
        self.utterances = list(utterances)
        self.say_delay = say_delay              # how long an answer stays in progress before its audio (a slow answer)
        self.speaking = False                   # an answer is in progress, held by say_delay
        self.input_details = input_details
        self.minted_for_audio = minted_for_audio
        self.session_delays = list(session_delays or [])
        self.model = model                      # what session.created names as the model, when it names one
        self.drop_after = drop_after
        self.refuse_after = refuse_after
        self.refused = 0
        self.connections = 0
        self.dropped = 0
        self.sessions: list[dict] = []          # per connection: what it was told and what it holds

    async def start(self) -> str:
        # any size, as the provider takes up to 15 MiB of audio in one append (the harness sends a second at most)
        self._server = await websockets.serve(self._serve, "127.0.0.1", 0, max_size=None)
        port = self._server.sockets[0].getsockname()[1]
        return f"ws://127.0.0.1:{port}/v1/realtime"

    async def stop(self) -> None:
        self._server.close()
        await self._server.wait_closed()

    async def _serve(self, ws) -> None:
        self.connections += 1
        s = {"items": [], "tools": [], "instructions": "", "answers": 0, "loud": 0, "quiet": 0, "speaking": False,
             "modalities": ["audio"], "asked": [], "responses": [], "sent": [], "deleted": [], "gone": [], "orphans": 0, "reads": [],
             "began": [], "pcm": bytearray(), "ready": False}
        delay = self.session_delays[self.connections - 1] if self.connections <= len(self.session_delays) else 0.0
        self.sessions.append(s)

        async def send(ev: dict) -> None:
            await ws.send(json.dumps({"event_id": _id("event"), **ev}))

        await send({"type": "session.created", "session": {"type": "realtime", "id": _id("sess"),
                                                            **({"model": self.model} if self.model else {}),
                                                            **({"output_modalities": ["audio"]} if self.minted_for_audio else {})}})
        try:
            async for raw in ws:
                m = json.loads(raw)
                t = m.get("type")
                if t != "input_audio_buffer.append":
                    s["sent"].append(m)
                if t == "session.update" and self.refuse_setup:
                    await send({"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_value",
                                                           "param": "session.instructions", "event_id": m.get("event_id"),
                                                           "message": SETUP_TOO_LONG}})
                elif t == "session.update" and s["ready"] and self.new_tools != "taken":
                    refusal = {"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_value",
                                                          "param": "session.tools", "event_id": m.get("event_id"),
                                                          "message": "Too many."}}
                    if self.new_tools == "stale":
                        await send({"type": "session.updated", "session": {"type": "realtime", "tools": [
                            {"type": "function", "name": n, "parameters": {"type": "object"}} for n in s["tools"]]}})
                        await asyncio.sleep(0.05)
                    if self.new_tools in ("refused", "stale"):
                        await send(refusal)
                    s["late"] = refusal if self.new_tools == "late" else None
                elif t == "session.update":
                    sess = m.get("session") or {}
                    s["instructions"] = sess.get("instructions") or s["instructions"]
                    s["truncation"] = sess.get("truncation") or s.get("truncation") or "auto"
                    if sess.get("tools") is not None:
                        s["tools"] = [x.get("name") for x in sess["tools"]]
                        s.setdefault("offers", []).append(s["tools"])
                        s["described"] = {x.get("name"): x.get("description") for x in sess["tools"]}
                    if sess.get("audio") is not None:
                        s["audio"] = sess["audio"]
                    if sess.get("output_modalities") is not None:
                        s["asked"].append(sess["output_modalities"])
                        if not self.minted_for_audio:
                            s["modalities"] = list(sess["output_modalities"])
                    if delay:                               # slow to be ready, once: the first update waits
                        delay, waited = 0.0, delay
                        try:
                            await asyncio.wait_for(ws.wait_closed(), waited)
                        except asyncio.TimeoutError:
                            pass
                    await send({"type": "session.updated", "session": {"type": "realtime", "output_modalities": s["modalities"]}})
                    s["ready"] = True
                elif t == "conversation.item.create" and self.drop_on_item and not self.dropped:
                    self.dropped += 1
                    ws.transport.abort()
                    return
                elif t == "conversation.item.create" and self.refuse_over is not None \
                        and len(str(m["item"].get("output") or self._text(m["item"]))) > self.refuse_over:
                    await send({"type": "error", "error": {"type": "invalid_request_error", "code": "string_above_max_length",
                                                           "event_id": m.get("event_id"), "message": TOO_LONG}})
                elif t == "response.cancel":
                    if s.get("answering") is None or s["answering"].done():
                        await send({"type": "error", "error": {"type": "invalid_request_error", "code": "response_cancel_not_active",
                                                               "message": "Cancellation failed: no active response found"}})
                        continue
                    self.cancels += 1
                    s["answering"].cancel()
                    await asyncio.gather(s["answering"], return_exceptions=True)
                    where = {"response_id": s["rid"], "item_id": s["iid"], "output_index": 0, "content_index": 0}
                    await send({"type": "response.output_audio.delta", **where, "delta": base64.b64encode(_tone(0.1)).decode()})
                    await send({"type": "response.output_audio_transcript.delta", **where, "delta": "toolate"})    # on its way already
                    await send({"type": "response.done", "response": {"id": s["rid"], "status": "cancelled", "output": []}})
                elif t == "conversation.item.delete":
                    if not any(i["id"] == m.get("item_id") for i in s["items"]):
                        await send({"type": "error", "error": {
                            "type": "invalid_request_error", "code": "item_delete_invalid_item_id", "param": "item_id",
                            "event_id": m.get("event_id"), "message": "The conversation has no item with that id."}})
                        continue
                    s["gone"] += [i for i in s["items"] if i["id"] == m["item_id"]]
                    s["items"] = [i for i in s["items"] if i["id"] != m["item_id"]]
                    s["deleted"].append(m["item_id"])
                    calls = {i.get("call_id") for i in s["items"] if i.get("type") == "function_call"}
                    s["orphans"] = max(s["orphans"], sum(1 for i in s["items"] if i.get("type") == "function_call_output"
                                                         and i.get("call_id") not in calls))
                    await send({"type": "conversation.item.deleted", "item_id": m["item_id"]})
                elif t == "conversation.item.create" and self.ack_delay:
                    async def later(item: dict) -> None:
                        await asyncio.sleep(self.ack_delay)
                        s["items"].append(item)
                        with contextlib.suppress(websockets.ConnectionClosed):
                            await send({"type": "conversation.item.added", "item": item})
                            await send({"type": "conversation.item.done", "item": item})
                    asyncio.get_running_loop().create_task(later({**m["item"], "id": m["item"].get("id") or _id("item")}))
                elif t == "conversation.item.create":
                    item = {**m["item"], "id": m["item"].get("id") or _id("item")}
                    s["items"].append(item)
                    if not self.quiet_items:
                        await send({"type": "conversation.item.added", "item": item})
                        await send({"type": "conversation.item.done", "item": item})
                    if self.lose and self.lose in self._text(item):
                        s["items"].remove(item)
                    if self.drop_on_output and item.get("type") == "function_call_output" and not self.dropped:
                        self.dropped += 1
                        await asyncio.sleep(0.3)        # the harness has it first
                        ws.transport.abort()
                        return
                elif t == "input_audio_buffer.append":
                    pcm = base64.b64decode(m.get("audio") or "")
                    s["pcm"] += pcm
                    s["largest_append"] = max(s.get("largest_append", 0), len(pcm))
                    await self._hear(s, send, pcm)
                elif t == "response.create":
                    s["creates"] = s.get("creates", 0) + 1
                    if s.get("late"):
                        await send(s.pop("late"))
                    asked = (m.get("response") or {}).get("output_modalities")
                    s["responses"].append(asked)
                    await self._answer(s, send, asked or s["modalities"])
                if self.refuse_after is not None and s["answers"] >= self.refuse_after and self.refused < 1:
                    self.refused += 1
                    await send({"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_value",
                                                           "message": "Audio content of 5200ms is already shorter than 5993ms"}})
                if self.drop_after is not None and s["answers"] >= self.drop_after and self.dropped < 1:
                    self.dropped += 1
                    await asyncio.sleep(0.3)            # what was sent reaches the harness first
                    ws.transport.abort()
                    return
        except websockets.ConnectionClosed:
            return

    async def _hear(self, s: dict, send, pcm: bytes) -> None:
        if not pcm:
            return
        peak = max(abs(int.from_bytes(pcm[i:i + 2], "little", signed=True)) for i in range(0, len(pcm) - 1, 2))
        ms = len(pcm) / 2 / SAMPLE_RATE * 1000
        if peak > 1000:
            s["loud"] += ms
            s["quiet"] = 0
            if not s["speaking"] and s["loud"] >= 200:
                s["speaking"] = True
                s["speech_item"] = _id("item")
                await send({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0, "item_id": s["speech_item"]})
                if self.barge_in and s.get("answering") is not None and not s["answering"].done():
                    s["answering"].cancel()
                    await asyncio.gather(s["answering"], return_exceptions=True)
                    self.barged += 1
                    self.speaking = False
                    out = []
                    if s.get("voiced") == s["rid"]:     # its audio had begun: what it said stays in the conversation
                        out = [{"id": s["iid"], "type": "message", "role": "assistant", "status": "incomplete",
                                "content": [{"type": "output_audio", "transcript": "word0 "}]}]
                        s["items"] += out
                    await send({"type": "response.done", "response": {
                        "id": s["rid"], "status": "cancelled", "output": out,
                        "status_details": {"type": "cancelled", "reason": "turn_detected"}}})
        else:
            s["quiet"] += ms
            if s["speaking"] and s["quiet"] >= 500:
                s["speaking"], s["loud"] = False, 0
                words = self.utterances.pop(0) if self.utterances else ""
                iid = s["speech_item"]
                await send({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 0, "item_id": iid})
                if words is None:                       # it came to nothing: no turn, no answer
                    s["false_starts"] = s.get("false_starts", 0) + 1
                    return
                await send({"type": "input_audio_buffer.committed", "item_id": iid})
                item = {"id": iid, "type": "message", "role": "user", "content": [{"type": "input_audio", "transcript": words}]}
                s["items"].append(item)
                await send({"type": "conversation.item.added", "item": item})
                # gpt-4o-transcribe streams the transcript of the committed audio before it completes
                pieces = [w + " " for w in words.split(" ")] if words else []
                for piece in pieces:
                    await send({"type": "conversation.item.input_audio_transcription.delta", "item_id": iid,
                                "content_index": 0, "delta": piece})
                await send({"type": "conversation.item.input_audio_transcription.completed", "item_id": iid,
                            "content_index": 0, "transcript": words})
                await self._answer(s, send, s["modalities"])      # server turn detection answers on its own

    def _size(self, item: dict) -> int:
        """What an item counts: its characters without `count`, else its tokens."""
        if self.count is None:
            return len(self._text(item))
        if item.get("type") == "function_call":
            return self.count(str(item.get("name") or "")) + self.count(str(item.get("arguments") or ""))
        if item.get("type") == "function_call_output":
            return self.count(str(item.get("output") or ""))
        spoken = any(p.get("type") in ("input_audio", "output_audio") for p in item.get("content") or [])
        return self.count(self._text(item)) + (self.audio_tokens if spoken else 0)

    def _read(self, s: dict) -> int:
        """What a response reads now: every item, and with `count` the instructions too."""
        return (self.count(s["instructions"]) if self.count is not None else 0) + sum(self._size(i) for i in s["items"])

    async def _answer(self, s: dict, send, modalities: list[str]) -> None:
        """One response. A slow one (say_delay) is given while the provider goes on reading, as a real one does. Over the
        window it is refused (truncation "disabled"), or the oldest items go first ("auto")."""
        self.asked += 1
        s["began"].append([i["id"] for i in s["items"]])
        if self.server_fail and self.asked > self.server_fail_from:
            self.server_fail -= 1
            rid = _id("resp")
            await send({"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
            await send({"type": "response.done", "response": {
                "id": rid, "status": "failed", "output": [], **({"usage": {"total_tokens": 12, "input_tokens": 12,
                                                                        "output_tokens": 0}} if self.server_fail_usage else {}),
                "status_details": {"type": "failed", "error": {"type": "server_error", "code": "server_error",
                                                               "message": SERVER_FAILED}}}})
            return
        if self.window is not None and self._read(s) > self.window and s.get("truncation") == "disabled":
            said = (f"This model's maximum context length is {self.window} tokens. " if self.says_limit else "") + OVER_WINDOW
            self.refusals += 1
            await send({"type": "response.done", "response": {"id": _id("resp"), "status": "failed", "output": [],
                        "status_details": {"type": "failed", "error": {"type": "invalid_request_error",
                                                                       "code": "context_length_exceeded", "message": said}}}})
            return
        while self.window is not None and self._read(s) > self.window and s["items"]:   # "auto": the oldest go, untold
            s["items"].pop(0)
        if not self.say_delay and not self.slow:
            await self._respond(s, send, modalities)
            return
        if s.get("answering") is not None and not s["answering"].done():
            await send({"type": "error", "error": {"type": "invalid_request_error", "code": "conversation_already_has_active_response",
                                                   "message": "Conversation already has an active response in progress"}})
            return

        async def respond() -> None:
            with contextlib.suppress(websockets.ConnectionClosed):
                await self._respond(s, send, modalities)
        s["answering"] = asyncio.create_task(respond())

    def _text(self, item: dict) -> str:
        return " ".join(str(p.get("text") or p.get("transcript") or "") for p in item.get("content") or [])

    async def _respond(self, s: dict, send, modalities: list[str]) -> None:
        last = s["items"][-1] if s["items"] else {}
        if last.get("type") == "function_call_output" and '"shown"' in str(last.get("output") or ""):
            await self._say(s, send, "Pick one on your screen, or just tell me.", modalities)   # ask_user returned at once
            return
        about = next((self._text(it) for it in reversed(s["items"]) if it.get("role") == "user"), "").lower()
        ran = [it.get("name") for it in s["items"] if it.get("type") == "function_call"]
        if "the tide" in about and "load_tools" in s["tools"]:
            if "load_tools" not in ran or ("tide" in s["tools"] and "tide" not in ran):
                await self._call(s, send, "tide" if "load_tools" in ran else "load_tools", {})
                return
            await self._say(s, send, "High at noon." if "tide" in ran else "I have no tide table.", modalities)
            return
        if last.get("type") == "function_call_output":
            asked = next((self._text(it) for it in reversed(s["items"]) if it.get("role") == "user"), "")
            called = " ".join(str(it.get("arguments") or "") for it in s["items"] if it.get("type") == "function_call")
            left = [c for c in CITIES if c in asked and c not in called]
            if left and "weather" in s["tools"]:
                await self._call(s, send, "weather", {"city": left[0]})         # the next round of the chain
                return
            out = str(last.get("output") or "")
            if "has shipped" in out:
                await self._say(s, send, "Your order has shipped.", modalities)
                return
            city = next((c for c in CITIES if c in out), "the city")
            celsius = re.search(r'celsius\\?"?:\s*(\d+)', out)
            await self._say(s, send, f"{city} is clear and {celsius.group(1) if celsius else 'mild'} degrees.", modalities)
            return
        heard = self._text(last) if last.get("role") == "user" else ""
        if "weather and my order" in heard.lower() and {"weather", "order_status"} <= set(s["tools"]):
            await self._calls_then_say(s, send, [("weather", {"city": "Paris"}),
                                                 ("order_status", {"order": "A1", "delay_s": self.tool_delay})],
                                       "Checking both now.", modalities)
            return
        if "weather while you talk" in heard.lower() and "weather" in s["tools"]:
            await self._calls_then_say(s, send, [("weather", {"city": "Paris"})], "Let me look.", modalities)
            return
        if "order" in heard.lower() and "order_status" in s["tools"]:
            await self._call(s, send, "order_status", {"order": "A1", "delay_s": self.tool_delay})
            return
        if "both" in heard.lower() and "weather" in s["tools"]:
            await self._calls(s, send, [("weather", {"city": "Paris"}), ("weather", {"city": "Lisbon"})])
            return
        if "weather" in heard.lower() and "weather" in s["tools"]:
            city = next((c for c in CITIES if c in heard), "Paris")
            await self._call(s, send, "weather", {"city": city})
            return
        if "manual" in heard.lower() and "manual" in s["tools"]:
            await self._call(s, send, "manual", {})
            return
        if "ask me" in heard.lower() and "ask_user" in s["tools"]:
            sets = "two things" in heard.lower()
            await self._call(s, send, "ask_user", {"title": "Trip", "questions": [
                {"question": "Which city?", "options": ["Paris", "Lisbon"]},
                {"question": "How many nights?", "kind": "number", "min": 1, "max": 14}]} if sets else
                {"question": "Which city?", "options": [{"label": "Paris", "description": "The capital"}, "Lisbon"]})
            return
        if heard.startswith("The caller answered") or heard.startswith("The caller skipped"):
            await self._say(s, send, "Noted: " + heard.split(":", 1)[-1].strip()[:200], modalities)
            return
        if "which city" in heard.lower():
            said = [c for it in s["items"][:-1] for c in CITIES if c in self._text(it) or c in str(it.get("arguments") or "")]
            await self._say(s, send, f"You asked about {said[-1]}." if said else "I do not know which city.", modalities)
            return
        await self._say(s, send, "Hello.", modalities)

    async def _say(self, s: dict, send, text: str, modalities: list[str]) -> None:
        rid, iid = s["rid"], s["iid"] = _id("resp"), _id("item")
        read = self._read(s)                    # what this response reads: the conversation as it begins
        if self.no_room:
            self.no_room -= 1
            await send({"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
            await send({"type": "response.done", "response": {"id": rid, "status": "failed", "output": [], "status_details": {
                "type": "failed", "error": {"type": "invalid_request_error", "code": "inference_rate_limit_exceeded",
                                            "message": self.no_room_says}}}})
            return
        await send({"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
        if self.say_delay:                      # an answer still being given: the harness has seen it begin
            self.speaking = True
            await asyncio.sleep(self.say_delay)
            self.speaking = False
        item = {"id": iid, "type": "message", "role": "assistant", "status": "in_progress", "content": []}
        await send({"type": "response.output_item.added", "response_id": rid, "output_index": 0, "item": item})
        await send({"type": "conversation.item.added", "item": item})
        where = {"response_id": rid, "item_id": iid, "output_index": 0, "content_index": 0}
        s["voiced"] = rid                       # its output begins
        if modalities == ["text"]:
            await send({"type": "response.output_text.delta", **where, "delta": text})
            await send({"type": "response.output_text.done", **where, "text": text})
            done = {**item, "status": "completed", "content": [{"type": "output_text", "text": text}]}
            details_in = {"text_tokens": 100, "audio_tokens": 0, "cached_tokens": 0}
            details_out = {"text_tokens": 30, "audio_tokens": 0}
        else:
            slow = self.slow.pop(0) if self.slow else 0.0
            for k in range(int(slow / 0.2)):
                await send({"type": "response.output_audio.delta", **where, "delta": base64.b64encode(_tone(0.2)).decode()})
                await send({"type": "response.output_audio_transcript.delta", **where, "delta": f"word{k} "})
                await asyncio.sleep(0.2)
            pcm = _tone(self.tone_s)
            for i in range(0, len(pcm), 4800):
                await send({"type": "response.output_audio.delta", **where, "delta": base64.b64encode(pcm[i:i + 4800]).decode()})
            await send({"type": "response.output_audio_transcript.delta", **where, "delta": text})
            await send({"type": "response.output_audio.done", **where})
            await send({"type": "response.output_audio_transcript.done", **where, "transcript": text})
            done = {**item, "status": "completed", "content": [{"type": "output_audio", "transcript": text}]}
            details_in = {"text_tokens": 80, "audio_tokens": 20, "cached_tokens": 0}
            details_out = {"text_tokens": 10, "audio_tokens": 20}
        s["items"].append(done)
        await send({"type": "response.output_item.done", "response_id": rid, "output_index": 0, "item": done})
        usage = {"total_tokens": 130, "input_tokens": 100, "output_tokens": 30}
        if self.count is not None:
            usage = {"total_tokens": read + self._size(done), "input_tokens": read, "output_tokens": self._size(done)}
            s["reads"].append(read)
        await send({"type": "response.done", "response": {"id": rid, "status": "completed", "output": [done], "usage": {
            **usage, "input_token_details": self.input_details or details_in, "output_token_details": details_out}}})
        s["answers"] += 1

    async def _calls_then_say(self, s: dict, send, calls: list[tuple[str, dict]], text: str, modalities: list[str]) -> None:
        """One response that calls tools, thinks `think_s`, then says `text` with `tone_s` of audio, all of it at once."""
        rid = _id("resp")
        await send({"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
        out = []
        for n, (name, args) in enumerate(calls):
            iid, cid, arguments = _id("item"), _id("call"), json.dumps(args)
            item = {"id": iid, "type": "function_call", "status": "in_progress", "call_id": cid, "name": name, "arguments": ""}
            await send({"type": "response.output_item.added", "response_id": rid, "output_index": n, "item": item})
            await send({"type": "conversation.item.added", "item": item})
            await send({"type": "response.function_call_arguments.done", "response_id": rid, "item_id": iid,
                        "output_index": n, "call_id": cid, "arguments": arguments})
            done = {**item, "status": "completed", "arguments": arguments}
            s["items"].append(done)
            out.append(done)
            await send({"type": "response.output_item.done", "response_id": rid, "output_index": n, "item": done})
        await asyncio.sleep(self.think_s)
        iid = _id("item")
        item = {"id": iid, "type": "message", "role": "assistant", "status": "in_progress", "content": []}
        await send({"type": "response.output_item.added", "response_id": rid, "output_index": len(out), "item": item})
        await send({"type": "conversation.item.added", "item": item})
        where = {"response_id": rid, "item_id": iid, "output_index": len(out), "content_index": 0}
        pcm = _tone(self.tone_s)
        for i in range(0, len(pcm), 4800):
            await send({"type": "response.output_audio.delta", **where, "delta": base64.b64encode(pcm[i:i + 4800]).decode()})
        await send({"type": "response.output_audio_transcript.delta", **where, "delta": text})
        await send({"type": "response.output_audio.done", **where})
        await send({"type": "response.output_audio_transcript.done", **where, "transcript": text})
        done = {**item, "status": "completed", "content": [{"type": "output_audio", "transcript": text}]}
        s["items"].append(done)
        await send({"type": "response.output_item.done", "response_id": rid, "output_index": len(out), "item": done})
        await send({"type": "response.done", "response": {"id": rid, "status": "completed", "output": out + [done],
                                                          "usage": {"total_tokens": 130, "input_tokens": 100, "output_tokens": 30}}})

    async def _calls(self, s: dict, send, calls: list[tuple[str, dict]]) -> None:
        """One response with several function calls in it, one after the other, as a model calls tools in parallel."""
        rid = _id("resp")
        await send({"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
        out = []
        for n, (name, args) in enumerate(calls):
            iid, cid, arguments = _id("item"), _id("call"), json.dumps(args)
            item = {"id": iid, "type": "function_call", "status": "in_progress", "call_id": cid, "name": name, "arguments": ""}
            await send({"type": "response.output_item.added", "response_id": rid, "output_index": n, "item": item})
            await send({"type": "conversation.item.added", "item": item})
            await send({"type": "response.function_call_arguments.done", "response_id": rid, "item_id": iid,
                        "output_index": n, "call_id": cid, "arguments": arguments})
            done = {**item, "status": "completed", "arguments": arguments}
            s["items"].append(done)
            out.append(done)
            await send({"type": "response.output_item.done", "response_id": rid, "output_index": n, "item": done})
        await send({"type": "response.done", "response": {"id": rid, "status": "completed", "output": out,
                                                          "usage": {"total_tokens": 110, "input_tokens": 100, "output_tokens": 10}}})

    async def _call(self, s: dict, send, name: str, args: dict) -> None:
        rid, iid, cid = _id("resp"), _id("item"), _id("call")
        read = self._read(s)
        await send({"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
        item = {"id": iid, "type": "function_call", "status": "in_progress", "call_id": cid, "name": name, "arguments": ""}
        await send({"type": "response.output_item.added", "response_id": rid, "output_index": 0, "item": item})
        await send({"type": "conversation.item.added", "item": item})
        arguments = json.dumps(args)
        await send({"type": "response.function_call_arguments.done", "response_id": rid, "item_id": iid,
                    "output_index": 0, "call_id": cid, "arguments": arguments})
        done = {**item, "status": "completed", "arguments": arguments}
        s["items"].append(done)
        await send({"type": "response.output_item.done", "response_id": rid, "output_index": 0, "item": done})
        usage = {"total_tokens": 110, "input_tokens": 100, "output_tokens": 10}
        if self.count is not None:
            usage = {"total_tokens": read + self._size(done), "input_tokens": read, "output_tokens": self._size(done)}
            s["reads"].append(read)
        await send({"type": "response.done", "response": {"id": rid, "status": "completed", "output": [done], "usage": usage}})
