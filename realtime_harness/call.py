"""One realtime call: the device's audio, the provider's model, the harness's tools, and the record (design §4).

The pipeline is Pipecat's: its transport carries the device's audio (WebSocket, through a `DeviceLink`, or
WebRTC, through a `WebRTCDevice`; either way a dropped device can come back to the same call), its realtime
service speaks the provider's wire, and its context aggregators send the follow-up response after a tool
result.
What this module adds is what a harness owns (design §2):

- The configuration is the harness's. Instructions, voice and tools are set when the provider connection
  opens; the device can narrow a call (mute, cancel the model's answer, hang up) and nothing else. Any
  other event it sends is ignored and counted in the record.
- Every tool call is run here, by the tool executor, through one catch-all handler: the model's call, the
  harness's MCP server, the result back to the model.
- The record is written as the call happens: each model turn is a UHP response in the call's session, with
  what the person said (the provider's transcript) as its input, and the turn's function_call,
  function_call_output and message items as its output.
- The budget: a call ends at the harness's max_call_minutes, with reason `budget`.
- A call that continues a session starts with what each side said before, as conversation items on the
  provider (measured on Azure gpt-realtime-2.1: the model answers in audio, from that context).
- The provider follows the call's model: the OpenAI realtime wire (OpenAI, Azure OpenAI), or Gemini Live
  (gemini_call.py). Both produce the same record and the same events, so nothing downstream knows which.

The device protocol (design §6.2): over WebSocket, binary messages are PCM16 mono audio at 24 kHz, both
ways, and text messages are JSON events; over WebRTC, the audio is Opus and the events go on a data channel.
From the device: `realtime.input.mute`, `realtime.input.unmute`, `realtime.response.cancel`,
`realtime.session.end`, and `realtime.input.text` {text}: words the caller typed, taken as said (the model answers them
aloud, and the record keeps them as the caller's message). To the device: the session's events, the same ones `GET /v1/sessions/{id}/events`
streams.

From the operator (the server this harness works for), and never from the device: a task's result, put into the live
call by `POST /v1/sessions/{id}/items` (uhp.py). It goes to the model as a tool's data, never as a system message or
as the caller's words: on the OpenAI realtime wire a `function_call` item and its `function_call_output`; on Gemini
Live, which takes a function response only for a call it made, the caller's text input in a fixed wrapper that says
it is a tool's data. The model then answers it, and the record keeps it as a tool result (`CallRecord.tool_result`).
Data it is only to know (`respond` false; the OpenAI realtime wire and GPT-Live, not Gemini Live) goes in the same way and asks for no answer.
"""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import math
import re
import secrets
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import live, logs
from . import window as window_
from .config import transcription_language
from .credentials import Connection, CredentialError, Credentials
from .device import SAMPLE_RATE, in_stream_mute
from . import ask
from .tools import NOTICE_WAIT_S, REFRESH_TIMEOUT_S, UPDATE_TIMEOUT_S, ToolExecutor

# The provider says a response is done before Pipecat has started the tool calls it made, so the end of a
# turn waits this long for a call that belongs to it (one turn: the model's words, its calls, and its
# answer to their results).
TURN_END_GRACE_S = 0.6
# A turn whose last item is a tool's result waits for the model's answer to it, which comes in the provider's
# next response; this bounds that wait for a model that never answers.
ANSWER_WAIT_S = 20.0
# ... and this much is enough when the model went on speaking after the result came: what it said since may be the answer
# already, run into the sentence it was saying as the result came, or only that sentence's end.
SPOKE_ON_WAIT_S = 3.0
# A provider connection that drops mid-call is replaced this many times per call (design §9 item 2), each new
# one seeded with what was said so far; after that the call ends with reason `provider_closed`.
MAX_PROVIDER_RECONNECTS = 2
# characters of one earlier message in one conversation item; a longer one goes as consecutive items of the same role.
# The provider takes 256,000 characters in an item (measured on gpt-realtime-2.1, 2026-12-20), so no server sending a
# call's earlier messages needs to know that limit.
SEED_PART = 20_000

# A provider that keeps the session across connections (Gemini Live: it closes a connection after about ten
# minutes, and the session resumes on a new one) is resumed this many times per call at most: a 30-minute call
# needs three, and the rest are for connections that drop early.
MAX_PROVIDER_RESUMES = 8
# Design §5.2: the provider waits on a tool in silence, so the caller hears why before the wait starts, in their own terms.
# And while a call of the model's is still running, the model says only that it is on it: with two calls under way, the
# first result is answered as it comes (Pipecat answers each result on its own), and the model told a caller that the
# other "search" was "still running" and what "tool list" it had meanwhile (a hosted call, 2026-12-21): the caller is told
# nothing of how the work is done, nor of what is not there yet.
WHILE_YOU_WORK = ("Before you look something up or act for the caller, say in a few words, in their terms, what you are "
                  "doing for them. Until it answers, say only that you are on it: never name what you use, what you have "
                  "so far, or what you cannot do yet.")
# What a result of the model's own call carries when another of its calls is still running (_send_tool_result; Gemini's
# _tool_result): that more is coming, so that what it says now is only that it is on it. It names nothing of the work: what
# the model is given to say is the caller's to hear (test_pending_words)
STILL_COMING = ("(More of what you started is still running, and its answer will come to you. If you speak before it does, "
                "say only, in a few words, that you are on it, then stop. Never describe the work, what you have so far or "
                "what you cannot do yet.)")


def still_coming(result: str) -> str:
    """A result of the model's call, with STILL_COMING after it: another of its calls has not answered yet."""
    return f"{result}\n\n{STILL_COMING}"


DEVICE_EVENTS = {"realtime.input.mute", "realtime.input.unmute", "realtime.response.cancel", "realtime.session.end",
                 "realtime.input.text", "realtime.input_response"}
# What a caller types and what an operator puts into a call have no length limit of the harness's: the provider has each
# whole, and one it will not take comes back in its own words (TextRefused, CallRecord.refused). How long an item waits for
# the provider to say it has it; one that says nothing has it, as far as the call knows.
ITEM_ACK_S = 5.0
# Every tool result gets an answer (the OpenAI realtime wire, _seeded): a result of the model's own call, one an operator puts
# with respond, and words the caller types are answered by a response that began after the provider had them; when none
# has, the harness asks for one itself, once the call is idle. ANSWER_GRACE_S: how long the call is idle first, so that
# Pipecat's own ask, made in this process within milliseconds, always comes first when it comes at all. TURN_CHANCE_S: after
# the caller's speech stops (speech_stopped) or a response is cut off, how long the caller's own turn has to bring its
# response. The provider's turn detection says speech_stopped once it has waited out the silence, commits the audio with it,
# and its own response.created follows within a few hundred milliseconds: two seconds without one means it made no turn of
# it. SPEECH_MAX_S: a start of speech that never stops (a sound that goes on) holds the answer no longer than that.
# ANSWER_ASKS: how often the harness asks for one answer that never begins before it gives up (the call's end counts it).
ANSWER_GRACE_S = 1.0
TURN_CHANCE_S = 2.0
SPEECH_MAX_S = 20.0
ANSWER_ASKS = 3
ANSWER_TICK_S = 0.1
# A response takes in what is owed an answer as it begins (response.created), and is its answer once it ends having said
# something, or completed. One that ends cut off, refused or failed (these statuses) with no output at all (no audio, no
# text, no function call) never spoke to it: what it took in is owed an answer again, from when the provider had it, and
# the next response to begin takes it in (call.tool_result_requeued).
UNSPOKEN_STATUSES = ("cancelled", "incomplete", "failed")


def gave_output(items) -> bool:
    """Whether a response's output (response.done) holds anything the model gave: a function call, or a message with
    words in it (text, or the transcript of its audio)."""
    for i in items or []:
        if getattr(i, "type", None) == "function_call":
            return True
        if any(getattr(c, "text", None) or getattr(c, "transcript", None) for c in getattr(i, "content", None) or []):
            return True
    return False
# Words the caller types and a task's result that come while the provider's connection is not ready (the call is starting,
# or the connection is being replaced) wait for it for as long as the call lasts, never on a timer (hold_until). If the call
# ends first they were not delivered, and the record counts them (CallRecord.undelivered).
# The image tokens in a usage, beside the audio ones: `input_image_tokens` (inside `input_tokens`, cached ones
# included) and `cache_read_image_tokens` (inside `cache_read_tokens` and `input_image_tokens`). Each is there
# only when the provider reported it.
IMAGE_USAGE_KEYS = ("input_image_tokens", "cache_read_image_tokens")


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


class AnswersAll(Exception):
    """This call's model answers whatever it is given, so data it is only to know cannot be put into the call."""


class NotReady(Exception):
    """A text or a task's result did not go into the call: the call ended before its provider connection was ready, or
    the connection went before the provider said it had it. Nothing of it was sent, or the provider did not say it had it."""


class TextRefused(Exception):
    """The provider would not take a text put into the call; this says why, in the provider's words."""


async def hold_until(ready: Callable[[], bool], over: asyncio.Event | None) -> bool:
    """Whether `ready()` comes to hold before the call is `over`, looked at every tenth of a second. There is no timer: the
    wait lasts as long as the call does (the harness's max_call_minutes ends it at the latest)."""
    while True:
        if over is not None and over.is_set():
            return False
        if ready():
            return True
        await asyncio.sleep(0.1)


# The most of the caller's audio held for a session that cannot hear it yet (HeldAudio), in seconds. Two minutes keep whole
# what a person says to a call that is waking up or reconnecting: the sentence that woke a call on 2026-12-21 was 15 s, and
# a page that holds what the person says until the call is live sends up to a minute of it at once, before the provider's
# session is ready (0.6 s after live), with the rest of what they say after it. It also bounds what one call keeps for a
# session that never becomes ready: two minutes of 24 kHz 16-bit audio are 5.8 MB. Past it the oldest goes first, to the
# sample, so what the session hears is the latest two minutes, and what went is counted (`dropped_ms`) with what the model
# never had.
HELD_AUDIO_MAX_S = 120.0


# The longest piece of the caller's audio that goes to a provider in one message, in seconds. A device message may hold
# minutes: a page that held what the person said until the call was live sends it at once, and the server takes a message
# of up to 16 MiB (uvicorn's default), over eight minutes of 24 kHz 16-bit audio. A provider takes audio in pieces (OpenAI
# realtime: at most 15 MiB of base64 in one input_audio_buffer.append, about four minutes of it), so what is longer goes
# on as consecutive pieces of this length, in order, on every wire (MicGate).
AUDIO_PIECE_S = 1.0


def audio_pieces(frame) -> list:
    """`frame` as pieces of at most AUDIO_PIECE_S, in order, never splitting a sample; itself when it is no longer."""
    step = max(int((frame.sample_rate or 1) * AUDIO_PIECE_S), 1) * (frame.num_channels or 1) * 2
    if len(frame.audio) <= step:
        return [frame]
    return [dataclasses.replace(frame, audio=frame.audio[i:i + step]) for i in range(0, len(frame.audio), step)]


class HeldAudio:
    """The caller's audio while the provider's session cannot hear it yet (the call is starting, or its connection is being
    resumed or replaced): held in order, and sent once the session is ready (`flush`), before anything the caller says
    after. Nothing is dropped on a timer. At most HELD_AUDIO_MAX_S is held, the latest of it; what went to make room
    (`dropped_ms`) and what is still held when the call ends (`ms`) are counted as audio the model never had (`lost_ms`)."""

    def __init__(self):
        self.frames: list = []
        self.ms = 0.0
        self.dropped_ms = 0.0
        self.flushing = False

    @staticmethod
    def _ms(frame) -> float:
        rate = (frame.sample_rate or 1) * (frame.num_channels or 1) * 2
        return len(frame.audio) / rate * 1000

    def busy(self) -> bool:
        """Some is held, or being sent: what comes now goes after it."""
        return self.flushing or bool(self.frames)

    def hold(self, frame) -> None:
        self.frames.append(frame)
        self.ms += self._ms(frame)
        while self.frames and self.ms > HELD_AUDIO_MAX_S * 1000 + 1e-6:
            # the oldest goes first, to the sample: a frame is one device message, and one message may hold a minute
            first = self.frames[0]
            width = (first.num_channels or 1) * 2
            over = math.ceil((self.ms - HELD_AUDIO_MAX_S * 1000) / 1000 * (first.sample_rate or 1) - 1e-6) * width
            if over >= len(first.audio):
                self.frames.pop(0)
                gone = self._ms(first)
            else:
                self.frames[0] = dataclasses.replace(first, audio=first.audio[over:])
                gone = self._ms(first) - self._ms(self.frames[0])
            self.ms = max(self.ms - gone, 0.0)
            self.dropped_ms += gone

    def lost_ms(self) -> float:
        """What of the caller's audio the session has not had: still held, or gone to make room."""
        return self.ms + self.dropped_ms

    async def flush(self, send) -> None:
        if self.flushing:
            return
        self.flushing = True
        try:
            while self.frames:
                frame = self.frames.pop(0)
                self.ms = max(self.ms - self._ms(frame), 0.0)
                await send(frame)
        finally:
            self.flushing = False


@dataclass
class Turn:
    """One model turn of a call, as a UHP response."""
    id: str
    created_at: int
    previous_response_id: str | None
    input: list[dict] = field(default_factory=list)
    output: list[dict] = field(default_factory=list)
    status: str = "in_progress"
    usage: dict | None = None
    error: dict | None = None                # why it failed, when the provider said so
    message: dict | None = None          # the item carrying what the model said
    calls: dict[str, dict] = field(default_factory=dict)
    spoke_on: bool = False               # words were said after the latest result, in the message that was open as it came

    def calls_pending(self) -> bool:
        """A turn whose calls are not all answered goes on: the model's answer to the results is the same turn."""
        answered = {i.get("call_id") for i in self.output if i.get("type") == "function_call_output"}
        return any(cid not in answered for cid in self.calls)


class CallRecord:
    """A realtime session's record and its event stream: one `sequence_number` across the whole call."""

    def __init__(self, session_id: str, harness_id: str, model: str, publish: Callable[[dict], None]):
        self.speaking = False               # the model's voice is being played to the caller (_recorder_class)
        self.session_id = session_id
        self.harness_id = harness_id
        self.model = model
        self.turns: list[Turn] = []
        self.current: Turn | None = None
        self.pending_input: list[dict] = []
        # what the caller is saying now, as the provider transcribes it, before it is final: per utterance (the
        # provider's own item id when it names one), its message id and the words so far
        self._saying: dict[str, dict] = {}
        # every usage the provider reported on this call, whether or not a turn was open to take it: a caller
        # who cuts off every answer before its first word still had their speech transcribed and the model's
        # tokens spent, and a server that bills the call reads this total, not only the turns'
        self.call_usage: dict | None = None
        self._usage_ahead: dict | None = None       # a brain's usage for the turn it is about to open (brain_usage)
        self.ignored_device_events = 0
        # the tasks' results the operator put into the call (tool_result): which tool, under which call_id, how long
        self.tool_results: list[dict] = []
        self.tasks: list[str] = []  # the tasks this call's tools started (task_started), by id
        self.greeted = False        # the model was asked to speak first (the operator placed the call with greet)
        # what the call does when the model's context fills (the harness's when_context_is_full): `drop_oldest` says the
        # provider was allowed to drop the oldest of the conversation; and, when the call ended for it, what the provider
        # said (context_full_record)
        self.when_context_is_full = "end_call"
        self.context_full: dict | None = None
        # what the harness dropped of the model's conversation to go on (drop_oldest, window.py): one entry per drop, numbers
        # only, never what was dropped
        self.context_dropped: list[dict] = []
        # what did not reach the model because the call ended first: words the caller typed, tasks' results the operator
        # put in (counted by the server, uhp.py), and milliseconds of the caller's audio held for a session that was not ready
        self.undelivered = {"typed": 0, "results": 0, "audio_ms": 0}
        # results of the model's own tool calls whose answer the harness asked for itself, because no response that began
        # after the provider had them came of its own (every tool result gets an answer, _seeded)
        self.answered_by_harness = 0
        # the provider's service is still working on the turn though it said its part (GPT-Live while its brain works
        # on a hand-over, live.py): the turn does not end until it is not
        self.held: Callable[[], bool] | None = None
        self._publish = publish
        self._ending: asyncio.TimerHandle | None = None

    def event(self, ev: dict) -> None:
        self._publish(ev)

    def response_dict(self, t: Turn) -> dict:
        return {"id": t.id, "object": "response", "created_at": t.created_at, "status": t.status, "error": t.error,
                "incomplete_details": None, "previous_response_id": t.previous_response_id, "model": self.model,
                "input": t.input, "output": t.output, "store": True, "usage": t.usage,
                "metadata": {"session_id": self.session_id, "harness_id": self.harness_id, "realtime": True}}

    def open_turn(self) -> Turn:
        if self.current is None:
            prev = self.turns[-1].id if self.turns else None
            t = Turn(id=_id("resp"), created_at=int(time.time()), previous_response_id=prev, input=self.pending_input,
                     usage=self._usage_ahead)
            self.pending_input, self._usage_ahead = [], None
            self.turns.append(t)
            self.current = t
            self.event({"type": "response.created", "response": self.response_dict(t)})
        return self.current

    def user_typed(self, text: str) -> dict:
        """Words the caller typed during the call: the caller's message, which the next turn (the model's answer to it)
        takes as its input; on the stream as realtime.input_transcript.done, marked typed, so a client draws it as it
        draws the caller's spoken words."""
        item = {"id": _id("msg"), "type": "message", "role": "user", "status": "completed",
                "content": [{"type": "input_text", "text": text}]}
        self.pending_input.append(item)
        self.event({"type": "realtime.input_transcript.done", "item_id": item["id"], "transcript": text, "typed": True})
        return item

    def harness_answered(self, n: int) -> None:
        self.answered_by_harness += n

    def note_greeted(self) -> None:
        self.greeted = True

    def task_started(self, name: str, task_id: str, call_id: str | None) -> None:
        """A tool of this call started a task that goes on beside it. On the stream as realtime.task.started, ids only; the
        same task is said once. Its end is the result that names it (tool_result), in this call or a later one."""
        if task_id in self.tasks:
            return
        self.tasks.append(task_id)
        self.event({"type": "realtime.task.started", "task_id": task_id, "name": name, "call_id": call_id})

    def tool_result(self, name: str, call_id: str, chars: int, task: dict | None = None, respond: bool = True) -> None:
        """A task's result the operator put into the call: a tool's data, never the caller's words, so no turn takes it as
        its input. Kept as which tool it is the result of, the call_id it went in under, its length in characters and, when
        the operator named it, the task it ends (`task_id`, `status`); the text is the operator's, and is not kept here.
        On the stream as realtime.tool_result.delivered, with `respond` false when no answer to it was asked for."""
        ends = {"task_id": task["id"], "status": task["status"]} if task else {} if respond else {"respond": False}
        entry = {"type": "tool_result", "call_id": call_id, "name": name, "chars": int(chars), **ends,
                 "created_at": int(time.time())}
        self.tool_results.append(entry)
        self.event({"type": "realtime.tool_result.delivered", "call_id": call_id, "name": name, "chars": int(chars), **ends})

    def dropped(self, entry: dict) -> None:
        """The harness dropped the oldest of the model's conversation to go on (window.dropped): kept in the record, and on
        the stream as realtime.context.dropped. The record's turns still hold all of it; the model no longer does."""
        self.context_dropped.append({**entry, "created_at": int(time.time())})
        self.event({"type": "realtime.context.dropped", **entry})

    def refused(self, why: str, call_id: str | None = None, name: str = "") -> None:
        """A text the provider would not take, in its own words, on the stream: the caller's typed words
        (realtime.input_text.refused), or, with its `call_id` and tool, one the operator put into the call, when the provider
        says so only after it was delivered (realtime.tool_result.refused)."""
        said = {"code": "provider_refused", "message": f"The model's provider did not take this text: {why}"}
        self.event({"type": "realtime.tool_result.refused", "call_id": call_id, "name": name, **said} if call_id else
                   {"type": "realtime.input_text.refused", **said})

    def user_saying(self, delta: str, source: str | None = None) -> None:
        """The caller's words as the provider transcribes them, before the transcript is final: each piece is a
        realtime.input_transcript.delta on the message the final words will be (user_said, same item_id), so a
        client can show the caller's words while they speak, as it shows the model's."""
        if not delta:
            return
        key = source or ""
        live = self._saying.get(key)
        if live is None:
            delta = delta.lstrip()
            if not delta:
                return
            live = self._saying[key] = {"id": _id("msg"), "text": ""}
        live["text"] += delta
        self.event({"type": "realtime.input_transcript.delta", "item_id": live["id"], "delta": delta})

    def user_saying_whole(self, text: str, source: str | None = None) -> None:
        """As user_saying, where the provider's piece is all of the utterance so far (GPT-Live's) and not what is new in it:
        what it adds to the words already sent goes on the stream. Words the provider changed that were already sent stay as
        they were until the final ones (user_said) take their place."""
        live = self._saying.get(source or "")
        had, text = live["text"] if live else "", text.lstrip()
        self.user_saying(text[len(had):], source)

    def user_said(self, text: str, source: str | None = None) -> None:
        live = self._saying.pop(source or "", None)
        item = {"id": live["id"] if live else _id("msg"), "type": "message", "role": "user", "status": "completed",
                "content": [{"type": "input_text", "text": text}]}
        # the provider transcribes the caller's speech after the model has started answering it, often:
        # the turn that answered it takes it as its input. Words after a barge-in are the interruption, and
        # belong to the turn that answers them, not to the one they cut off.
        if self.current is not None and not self.current.input:
            self.current.input.append(item)
        elif (self.current is None and self.turns and not self.turns[-1].input
              and (self.turns[-1].status == "completed" or self.turns[-1].error)):
            self.turns[-1].input.append(item)
        else:
            self.pending_input.append(item)
        self.event({"type": "realtime.input_transcript.done", "item_id": item["id"], "transcript": text})

    def model_said(self, delta: str) -> None:
        self._cancel_ending()
        t = self.open_turn()
        if t.message is None:
            t.message = {"id": _id("msg"), "type": "message", "role": "assistant", "status": "in_progress",
                         "content": [{"type": "output_text", "text": "", "annotations": []}]}
            t.output.append(t.message)
            self.event({"type": "response.output_item.added", "response_id": t.id,
                        "output_index": len(t.output) - 1, "item": {**t.message, "content": []}})
        t.message["content"][0]["text"] += delta
        t.spoke_on = True
        self.event({"type": "realtime.output_transcript.delta", "response_id": t.id, "item_id": t.message["id"], "delta": delta})

    def model_unsaid(self, text: str) -> None:
        """An answer the model finished and its voice never said (GPT-Live, live.py): the turn's words all the same, in a
        message of its own, so the caller has it to read. The turn ends with it, unless there is more to come in it."""
        t = self.open_turn()
        self._close_message(t)
        self.model_said(" " + text)             # with the space a voice's own words come with, as they follow others
        self._close_message(t)
        self._end_if_settled()

    def _close_message(self, t: Turn, status: str = "completed") -> None:
        """What the model said so far in this turn is one message item; it closes when the model calls a tool
        or the turn ends, and anything it says after a tool's result is a new item."""
        if t.message is None:
            return
        m, t.message = t.message, None
        m["status"] = status
        self.event({"type": "realtime.output_transcript.done", "response_id": t.id, "item_id": m["id"],
                    "transcript": m["content"][0]["text"]})
        self.event({"type": "response.output_item.done", "response_id": t.id, "output_index": t.output.index(m), "item": m})

    def call_started(self, call_id: str, name: str, arguments) -> None:
        self._cancel_ending()
        t = self.open_turn()
        if call_id in t.calls:
            return                                   # a broadcast frame is seen once per direction
        self._close_message(t)
        args = arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False)
        item = {"id": _id("fc"), "type": "function_call", "status": "completed", "call_id": call_id, "name": name,
                "arguments": args}
        t.calls[call_id] = item
        t.output.append(item)
        idx = len(t.output) - 1
        self.event({"type": "response.output_item.added", "response_id": t.id, "output_index": idx, "item": item})
        self.event({"type": "response.function_call_arguments.done", "response_id": t.id, "output_index": idx,
                    "item_id": item["id"], "arguments": args})
        self.event({"type": "response.output_item.done", "response_id": t.id, "output_index": idx, "item": item})

    def call_finished(self, call_id: str, result) -> None:
        t = next((x for x in reversed(self.turns) if call_id in x.calls), None)
        if t is None or any(i.get("type") == "function_call_output" and i.get("call_id") == call_id
                            for x in self.turns for i in x.output):
            return
        if t.status != "in_progress":
            # its turn was cut off by the caller while the call ran (design §5.4): the result is recorded in
            # the turn that takes it, where the model answers it, never after a turn's terminal event
            self._cancel_ending()
            t = self.open_turn()
        item = {"id": _id("fco"), "type": "function_call_output", "call_id": call_id,
                "output": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)}
        t.output.append(item)
        t.spoke_on = False
        self.event({"type": "response.output_item.added", "response_id": t.id, "output_index": len(t.output) - 1, "item": item})
        self.event({"type": "response.output_item.done", "response_id": t.id, "output_index": len(t.output) - 1, "item": item})

    @staticmethod
    def _add(total: dict | None, u) -> dict:
        total = dict(total or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cache_read_tokens": 0})
        total["input_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
        total["output_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
        total["total_tokens"] += int(getattr(u, "total_tokens", 0) or 0)
        total["cache_read_tokens"] += int(getattr(u, "cache_read_input_tokens", 0) or 0)
        for k in ("input_audio_tokens", "output_audio_tokens") + IMAGE_USAGE_KEYS:
            v = getattr(u, k, None)
            if v:
                total[k] = total.get(k, 0) + int(v)
        return total

    def usage(self, u) -> None:
        self.call_usage = self._add(self.call_usage, u)
        t = self.current or (self.turns[-1] if self.turns else None)
        if t is None:
            return                  # counted on the call (call_usage), with no turn to show it on
        t.usage = self._add(t.usage, u)

    def brain_usage(self, u, model: str) -> None:
        """One response of a GPT-Live call's brain: its tokens, with `brain_model` naming whose they are (the voice counts
        none). The brain works ahead of the voice, so tokens with no turn open are the next turn's."""
        def add(total):
            return {**self._add(total, u), "brain_model": model}
        self.call_usage = add(self.call_usage)
        if self.current is None:
            self._usage_ahead = add(self._usage_ahead)
        else:
            self.current.usage = add(self.current.usage)

    def voice_seconds(self, seconds: float) -> None:
        """`seconds` more of a GPT-Live voice, which its provider counts in time: the whole session's, listening included.
        On the call, and on the turn they were reported in."""
        def add(total):
            total = self._add(total, None)
            return {**total, "voice_seconds": round(total.get("voice_seconds", 0) + seconds, 3)}
        self.call_usage = add(self.call_usage)
        t = self.current or (self.turns[-1] if self.turns else None)
        if t is not None:
            t.usage = add(t.usage)

    def speech_started(self) -> None:
        self.event({"type": "realtime.speech_started"})

    def _cancel_ending(self) -> None:
        if self._ending is not None:
            self._ending.cancel()
            self._ending = None

    def response_ended(self) -> None:
        """The provider finished one response: what it said is one message item, and the turn ends unless a call
        of this turn follows."""
        if self.current is None:
            return
        self._close_message(self.current)
        self._cancel_ending()
        self._ending = asyncio.get_running_loop().call_later(TURN_END_GRACE_S, self._end_if_settled)

    def _end_if_settled(self, waited: bool = False) -> None:
        self._ending = None
        t = self.current
        if t is None or t.calls_pending():
            return
        if self.held is not None and self.held():
            self._ending = asyncio.get_running_loop().call_later(TURN_END_GRACE_S, self._end_if_settled, waited)
            return
        if not waited and t.output and t.output[-1].get("type") == "function_call_output":
            # the results are in, and the model's answer to them is the rest of this turn
            self._ending = asyncio.get_running_loop().call_later(
                SPOKE_ON_WAIT_S if t.spoke_on else ANSWER_WAIT_S, self._end_if_settled, True)
            return
        self.end_turn("completed")

    def provider_lost(self) -> None:
        """The provider's connection dropped: a turn it had finished answering (only the end-of-turn grace was
        left) is complete; a turn it was still producing is cut off, and fails."""
        t = self.current
        if t is None:
            return
        answered = (self._ending is not None and not t.calls_pending()
                    and bool(t.output) and t.output[-1].get("type") == "message")
        self.end_turn("completed" if answered else "failed")

    def answer_failed(self, error: dict, begun: bool) -> None:
        """The provider gave no answer and said why: a turn that fails with its words. A turn opens as the model speaks, so
        without this the caller's words had no turn at all. `begun`: some of the answer was given before it failed."""
        t = self.current
        if t is not None and t.calls_pending():
            return                                  # the model has not been asked for this turn's answer yet
        if t is not None and not begun and t.output and t.output[-1].get("type") == "message":
            self.end_turn("completed")              # it had its answer: this one was to what came after
        t = self.open_turn()
        t.error = {"code": str(error.get("code") or error.get("type") or "provider_error"),
                   "message": str(error.get("message") or "The model gave no answer.")}
        self.end_turn("failed")

    def end_turn(self, status: str = "completed") -> None:
        self._cancel_ending()
        t = self.current
        if t is None:
            return
        self.current = None
        self._close_message(t, "completed" if status == "completed" else "incomplete")
        t.status = status
        terminal = "response.completed" if status == "completed" else ("response.incomplete" if status == "incomplete" else "response.failed")
        self.event({"type": terminal, "response": self.response_dict(t)})


def _count(v) -> int:
    try:
        return max(int(v or 0), 0)
    except (TypeError, ValueError):
        return 0


def openai_image_usage(usage) -> dict:
    """The image tokens of one `response.done` usage on the OpenAI realtime wire, in the harness's names:
    `input_token_details.image_tokens` is `input_image_tokens` (cached ones included) and
    `input_token_details.cached_tokens_details.image_tokens` is `cache_read_image_tokens`. A count the provider
    did not report is no key: never a made-up zero."""
    d = usage.get("input_token_details") if isinstance(usage, dict) else None
    if not isinstance(d, dict):
        return {}
    cached = d.get("cached_tokens_details")
    u = {}
    image_in = _count(d.get("image_tokens"))
    image_cached = _count(cached.get("image_tokens")) if isinstance(cached, dict) else 0
    if image_in:
        u["input_image_tokens"] = image_in
    if image_cached:
        u["cache_read_image_tokens"] = image_cached
    return u


@functools.cache
def _image_token_usage():
    from pipecat.metrics.metrics import LLMTokenUsage

    class ImageTokenUsage(LLMTokenUsage):
        """Pipecat's usage with the image counts it has no field for (`CallRecord._add` reads them)."""
        input_image_tokens: int | None = None
        cache_read_image_tokens: int | None = None
    return ImageTokenUsage


def with_images(tokens, images: dict | None):
    """A response's usage as Pipecat reported it, with the image tokens the provider reported for it. Pipecat
    1.14.0's `LLMTokenUsage` has no image fields, so its realtime services leave them out; the harness reads them
    from the provider's own usage (`_seeded`, gemini_call.py) and carries them on to the record here."""
    if not images:
        return tokens
    return _image_token_usage()(**tokens.model_dump(), **images)


class _ResponseUsageTap:
    """The provider's connection as Pipecat reads it, with each `response.done`'s usage, as the provider sent it,
    handed to `note` before Pipecat parses the event. Pipecat's parse drops `cached_tokens_details.image_tokens`
    (its model of that object has no such field), and its usage metrics drop `image_tokens`."""

    def __init__(self, ws, note: Callable[[dict | None], None]):
        self._ws, self._note, self._it = ws, note, None

    def __getattr__(self, name):
        return getattr(self._ws, name)

    def __aiter__(self):
        self._it = self._ws.__aiter__()
        return self

    async def __anext__(self):
        message = await self._it.__anext__()
        if isinstance(message, str) and "response.done" in message:
            try:
                evt = json.loads(message)
            except ValueError:
                evt = None
            if isinstance(evt, dict) and evt.get("type") == "response.done":
                response = evt.get("response")
                self._note(response.get("usage") if isinstance(response, dict) else None)
        return message


# A provider that has no room for an answer says so and gives none (measured on Azure, 2026-12-20: a response.done that
# failed with `inference_rate_limit_exceeded`; its tokens are counted by the minute, for every call of the deployment). It is
# asked again after each of these waits, a minute in all: the caller waits for an answer rather than getting none.
ROOM_WAITS_S = (2.0, 4.0, 8.0, 15.0, 15.0, 15.0)


# What a provider says when the conversation is longer than the model can read: OpenAI's code, and the words OpenAI and
# Gemini Live use for it.
_CONTEXT_FULL = re.compile(r"context.?(window|length)|maximum context|input token count exceeds|maximum number of tokens", re.I)
# the provider's own limit, where its words name one ("maximum context length is 32000 tokens")
_LIMIT = re.compile(r"(?:maximum|limit)\D{0,40}?(\d[\d,]*)", re.I)


def context_full(error: dict) -> bool:
    """Whether the provider's error says the conversation is longer than the model can read."""
    return (str(error.get("code") or "") == "context_length_exceeded"
            or bool(_CONTEXT_FULL.search(str(error.get("message") or ""))))


def context_full_record(error: dict) -> dict:
    """What the call record keeps of it: the provider's code and words, whole, and its limit when the words name one."""
    message = str(error.get("message") or "")
    out = {"code": str(error.get("code") or error.get("type") or ""), "message": message}
    m = _LIMIT.search(message)
    if m:
        out["limit_tokens"] = int(m.group(1).replace(",", ""))
    return out


def no_room(error: dict) -> bool:
    """Whether the provider had no room for an answer just now. One too large for a whole minute never gets any."""
    return "rate_limit" in str(error.get("code") or error.get("type") or "") and "too large" not in str(error.get("message") or "")


# A provider's own failure, as its error names it: what a new request (an answer asked for once more, a typed turn on a
# new connection) may not meet again.
SERVER_CODES = frozenset({"server_error", "internal_error", "internal_server_error", "service_unavailable"})


def transient(error: dict) -> bool:
    """Whether the provider's error is its own failure (`server_error`), which the same request asked once more may not
    meet. Never the request's own fault (`invalid_request_error`, a conversation longer than the model reads), and never a
    lack of room, which is waited out where it comes (ROOM_WAITS_S)."""
    if context_full(error) or no_room(error):
        return False
    return str(error.get("type") or "") == "server_error" or str(error.get("code") or "") in SERVER_CODES


def billed(usage: dict | None) -> bool:
    """Whether a response's usage, as the provider sent it, counts any token: one that does was billed."""
    if not isinstance(usage, dict):
        return False
    return any(int(usage.get(k) or 0) > 0 for k in ("input_tokens", "output_tokens", "total_tokens"))


def seed_parts(text: str, most: int = SEED_PART) -> list[str]:
    """`text` in consecutive parts of at most `most` characters that join back to it, each cut after a line's end, else a
    sentence's, else a space, where one falls in the part's second half."""
    parts: list[str] = []
    while len(text) > most:
        cut = 0
        for mark in ("\n", ". ", " "):
            at = text.rfind(mark, most // 2, most)
            if at >= 0:
                cut = at + len(mark)
                break
        cut = cut or most
        parts.append(text[:cut])
        text = text[cut:]
    parts.append(text)
    return parts


def _seeded(cls, earlier: list[dict], connections: "Callable[[], Awaitable[Connection]]", greet: bool = False):
    """The provider's realtime service as this harness runs it:

    - It starts from the session's earlier messages: each is a conversation item, sent once the provider
      session is configured and before anything is said. Pipecat's own way packs a history into one user
      message and asks the model to answer it, which speaks first and races the caller.
    - The model does not speak first, unless the operator placed the call with `greet` (`greet`): then, once the
      first provider session is configured and seeded, one response is asked for, with no item added, so what the
      model says comes from its instructions and the earlier messages. Once per call: a connection that replaces a
      dropped one does not greet again.
    - Every connection, the first and any after a drop, authenticates with a fresh credential from the
      harness's credentials (a server's mint gives one per connection).
    - A provider connection that ends without the harness ending it calls `_rth_dropped`.
    - A request the provider refuses (an `error` event) does not end the connection. Pipecat stops reading at
      any error, so one refused request (a barge-in's truncate, measured on Azure) left the call deaf.
    - A response's usage carries its image tokens, read from the provider's own `response.done`
      (`_ResponseUsageTap`): Pipecat drops them.
    - On a call that may drop the oldest of the conversation (`_rth_window`, when_context_is_full: drop_oldest), every item
      the provider adds is known by its id, and the ones the call starts from (`earlier`, and the same first messages of a
      replacement connection's seed) are marked placed: window.py says what may go, and when. The provider's own
      truncation stays "disabled"."""
    from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
    from pipecat.processors.frame_processor import FrameDirection
    from pipecat.services.openai.realtime import events as ev
    placed_count = len(earlier)         # a seed's first messages are the call's own: every seed starts with them

    # the items the harness puts into the conversation and the provider has not answered for yet, each by its own id and by
    # its event's: "" once the provider has it, its words when it will not take it, None when the connection went first
    waits: dict[str, asyncio.Future] = {}
    unanswered: set[str] = set()            # and the ones no response begun since they went in has taken in
    # what is owed an answer, by item id: a result of the model's own call ("model"), an operator's put with respond
    # ("operator"), words the caller typed ("typed"). `acked` is when the provider said it had it: the first response that
    # begins after that takes it in (_rth_took_in), and none before does. `ms` is how long the tool took.
    owed: dict[str, dict] = {}
    tool_ms: dict[str, int] = {}            # how long each of the model's calls took to run, by its call id (run_call)
    # what each response under way took in as it began, by its id: whose response it is (`by`), when it began (`at`), and
    # the entries it took from `owed`; settled at its end (_rth_settle). `spoken`: the responses whose audio or text began.
    taking: dict[str, dict] = {}
    spoken: set[str] = set()

    def now() -> float:
        return asyncio.get_running_loop().time()

    def answered(key, said: str | None) -> bool:
        w = waits.get(key or "")
        if w is not None and not w.done():
            w.set_result(said)
        return w is not None

    class Seeded(cls):
        _rth_seed = list(earlier)
        _rth_dropped = None
        _rth_images = None          # the image tokens of the `response.done` being handled, as the provider sent them
        _rth_answer_owed = False    # a response the harness asked for (a task's result, the greeting) is owed
        _rth_greet = greet          # the model speaks first on this call, once (cleared when it is asked to)
        _rth_on_greet = None        # told when the greeting is asked for (the record's `greeted`)
        _rth_on_failed = None       # told the provider's error when it gave no answer (CallRecord.answer_failed)
        _rth_refused = None         # told (the provider's message, its param) when it refuses the session's own set-up
        # told the provider's error when it says the conversation is longer than the model can read, on a call that lets it
        # drop nothing (when_context_is_full: end_call); None on one that lets it
        _rth_context_full = None
        _rth_over = None            # run_call's: set once the call is over; a wait for the connection ends with it
        _rth_alive = False          # the connection is set up (session.updated) and its socket has not ended
        _rth_audio = None           # the caller's audio held while the connection cannot take it (HeldAudio)
        # drop_oldest (window.py): the conversation as the provider holds it, or None on a call that drops none of it
        _rth_window: window_.Window | None = None
        _rth_room = None            # what the conversation has left for tools' answers (room.Room)
        _rth_placed: frozenset = frozenset()    # the ids of the items this connection was seeded with from the call's start
        _rth_drops: frozenset = frozenset()     # the event ids of the harness's deletes, to know a refusal of one
        _rth_refit = False          # an answer refused for a full context is asked for again, after a drop, and not done yet
        _rth_once = False           # an answer the provider failed on its own side is asked for once more, and not done yet
        _rth_on_dropped = None      # told each drop (CallRecord.dropped)
        _rth_usage = None           # the usage of the response.done being handled, as the provider sent it
        _rth_ask_id = None          # the event id of the latest response.create, to know a refusal of it
        # every tool result gets an answer (`owed`): what says whether the call is idle, and the watch that asks
        _rth_on_answered = None     # told how many of the model's results the harness's own ask answered (CallRecord)
        _rth_speech_at = None       # the caller's speech began (speech_started) and has not stopped: when
        _rth_turn_until = 0.0       # the caller's own turn has until then to bring its response (speech_stopped, a cut)
        _rth_bot_speaking = None    # the model's audio is being played to the caller since then (Bot*SpeakingFrame)
        _rth_guard = None           # the watch over what is owed an answer (_rth_guard_run), while anything is
        _rth_own_ask = False        # the harness's own response.create went out, and its response has not begun
        _rth_results_owed = False   # a result came while a response begun before it was under way: asked for at its end
        _rth_asks = 0               # the harness's own asks since anything was last answered or newly owed
        _rth_late = None            # the call id of a result Pipecat sends as a message (_send_message_item), while it does

        def _rth_owe(self, item_id: str, kind: str, ms: int | None = None) -> None:
            owed[item_id] = {"kind": kind, "ms": ms, "acked": None}

        def rth_tool_ms(self, tool_call_id, ms: int) -> None:
            """How long the model's call ran (run_call's run_tool), for its result's log line."""
            tool_ms[str(tool_call_id)] = ms

        def rth_unanswered(self) -> int:
            """The results (the model's own, an operator's) still owed an answer: at the call's end, never answered. A
            response still under way then answered what it took in only if it had begun to speak."""
            self._rth_unsettled(carried=False)
            return sum(1 for o in owed.values() if o["kind"] != "typed")

        def rth_stop_guard(self) -> None:
            guard, self._rth_guard = self._rth_guard, None
            if guard is not None and not guard.done():
                guard.cancel()

        def _rth_acked(self, item_id: str) -> None:
            o = owed.get(item_id)
            if o is not None and o["acked"] is None:
                o["acked"] = now()
                self._rth_asks = 0
                self._rth_watch()

        def _rth_took_in(self, evt) -> None:
            """A response begins: it takes in everything owed an answer that the provider had before (`acked`), and is that
            answer once it ends having said something (_rth_settle). Whose response it is: the harness's own ask (`rth`), or
            any other (`response`: Pipecat's ask, the provider's own on the caller's turn)."""
            by = "rth" if self._rth_own_ask else "response"
            self._rth_own_ask, self._rth_turn_until = False, 0.0
            took = {k: o for k, o in owed.items() if o["acked"] is not None}
            for k in took:
                del owed[k]
            if took:
                taking[evt.response.id] = {"by": by, "at": now(), "items": took}

        def _rth_answered(self, held: dict) -> None:
            """What a response took in is answered: one line per result of the model's own calls."""
            self._rth_asks = 0
            mine = 0
            for o in held["items"].values():
                if o["kind"] == "model":
                    mine += 1
                    logs.line("INFO", f"call.tool_result sid={self._rth_sid} ms={o['ms'] if o['ms'] is not None else '-'} "
                                      f"answered_by={held['by']} wait_ms={round((held['at'] - o['acked']) * 1000)}")
            if held["by"] == "rth" and mine and self._rth_on_answered is not None:
                self._rth_on_answered(mine)

        def _rth_settle(self, response) -> None:
            """A response ends. Having said anything, or completed, it answered what it took in as it began. Cut off,
            refused or failed (UNSPOKEN_STATUSES) with no output at all, it spoke to none of it: that is owed an answer
            again, from when the provider had it, and the next response to begin takes it in (the caller's own turn, or
            the harness's ask once the call is idle). A caller who barges in a few milliseconds after a result's answer
            began cancels it so, and the result was never spoken to."""
            held = taking.pop(response.id, None)
            voiced = response.id in spoken
            spoken.discard(response.id)
            if held is None:
                return
            if response.status in UNSPOKEN_STATUSES and not voiced and not gave_output(response.output):
                owed.update(held["items"])
                n = sum(1 for o in held["items"].values() if o["kind"] != "typed")
                if n:
                    logs.line("INFO", f"call.tool_result_requeued sid={self._rth_sid} count={n} "
                                      f"reason={logs.code(response.status)}_no_output")
                self._rth_watch()
                return
            self._rth_answered(held)

        def _rth_unsettled(self, carried: bool) -> None:
            """The responses under way when their connection goes (or the call ends) never end: what one that had begun to
            speak took in is answered, and what the others took in is owed an answer again (on the new connection, carried)."""
            for rid, held in list(taking.items()):
                if rid in spoken:
                    self._rth_answered(held)
                else:
                    for o in held["items"].values():
                        if carried:
                            o["acked"], o["carried"] = None, True
                    owed.update(held["items"])
            taking.clear()
            spoken.clear()

        def _rth_hold(self, t: float) -> bool:
            """Whether the caller's own turn may still bring the response: they are speaking (for at most SPEECH_MAX_S), or
            their speech stopped or a response was cut off less than TURN_CHANCE_S ago. Whether the caller is speaking is
            the provider's word only (speech_started, speech_stopped), never Pipecat's aggregators': after a barge-in the
            assistant aggregator can go on taking the caller for speaking, and an extra interruption frame drops its ask
            (Pipecat 1.19.0, llm_response_universal.py, LLMAssistantAggregator._handle_interruptions and the
            UserStarted/UserStoppedSpeakingFrame branches of process_frame), so neither may hold the answer here."""
            if self._rth_speech_at is not None and t - self._rth_speech_at < SPEECH_MAX_S:
                return True
            return t < self._rth_turn_until

        def _rth_idle(self, t: float) -> bool:
            """No response is under way or being cut off, the model's audio has played, no answer of the harness's own is
            waiting to be asked again (rth_busy: no room, a full context, a provider failure), the connection can take a
            request, and the caller's own turn has had its chance."""
            bot = self._rth_bot_speaking is not None and t - self._rth_bot_speaking < SPEECH_MAX_S
            return not (getattr(self, "_response_active", False) or self._rth_cut or bot or self.rth_busy()
                        or not self._rth_can_send() or self._rth_hold(t))

        def _rth_watch(self) -> None:
            if (self._rth_guard is None or self._rth_guard.done()) and any(o["acked"] is not None for o in owed.values()):
                self._rth_guard = asyncio.get_running_loop().create_task(self._rth_guard_run())

        async def _rth_guard_run(self) -> None:
            """The guarantee that every tool result gets an answer. Pipecat asks for the answer to a result of the model's
            own call through its assistant aggregator, which can lose the ask (each way is named where it is handled):

            - the aggregator holds its ask while the caller speaks, until its next result: a start of speech that comes to
              nothing (no turn, no response) leaves the result unanswered;
            - Pipecat clears an ask it holds behind a response when the caller starts to speak (speech_started), betting that
              their turn brings the next response;
            - in realtime mode, the aggregator's ask deferred while the model's audio plays is cleared by the next response's
              start (LLMFullResponseStartFrame), also when that response began before the result was in and never read it
              (Pipecat 1.19.0, llm_response_universal.py, the LLMFullResponseStartFrame branch of process_frame: re-check
              this on an upgrade).

            So while anything the provider has is still owed an answer, and the call has been idle (_rth_idle) for
            ANSWER_GRACE_S, the harness asks for the answer itself; at most ANSWER_ASKS times until something is answered
            or newly owed (answers that never begin, or that end with nothing said).
            Another call of the model's still running holds nothing: on this wire Pipecat runs each call on its own and
            answers each result as it comes, and so does this."""
            idle_since = None
            while any(o["acked"] is not None for o in owed.values()):
                if self._rth_over is not None and self._rth_over.is_set():
                    return
                t = now()
                if not self._rth_idle(t):
                    idle_since = None
                else:
                    idle_since = t if idle_since is None else idle_since
                    oldest = min(o["acked"] for o in owed.values() if o["acked"] is not None)
                    if t - idle_since >= ANSWER_GRACE_S and t - oldest >= ANSWER_GRACE_S:
                        if self._rth_asks >= ANSWER_ASKS:
                            logs.line("WARNING", f"call.answer_unasked sid={self._rth_sid} asks={self._rth_asks}")
                            return
                        self._rth_asks += 1
                        logs.line("INFO", f"call.answer_asked sid={self._rth_sid} owed={sum(1 for o in owed.values() if o['acked'] is not None)}")
                        await self._rth_ask_answer()
                        idle_since = None
                await asyncio.sleep(ANSWER_TICK_S)

        async def process_frame(self, frame, direction):
            # The model's audio still playing holds the harness's own ask (Pipecat's assistant aggregator asks when it
            # ends), for at most SPEECH_MAX_S: a stop that never comes holds nothing for ever, and an ask while the audio
            # plays only puts the answer after it
            if isinstance(frame, BotStartedSpeakingFrame):
                self._rth_bot_speaking = now()
            elif isinstance(frame, BotStoppedSpeakingFrame):
                self._rth_bot_speaking = None
            await super().process_frame(frame, direction)

        async def _handle_evt_speech_started(self, evt):
            self._rth_speech_at = now()
            await super()._handle_evt_speech_started(evt)

        async def _handle_evt_speech_stopped(self, evt):
            self._rth_speech_at, self._rth_turn_until = None, now() + TURN_CHANCE_S
            await super()._handle_evt_speech_stopped(evt)

        async def _send_user_audio(self, frame):
            # Pipecat sends it on whatever connection there is, and drops it while there is none (a replacement): it is
            # held instead, and sent once the connection is set up
            if self._rth_audio is None:
                self._rth_audio = HeldAudio()
            over = self._rth_over is not None and self._rth_over.is_set()
            if not over and (not self._rth_can_send() or self._rth_audio.busy()):
                self._rth_audio.hold(frame)
                return
            await super()._send_user_audio(frame)

        def rth_held_audio_ms(self) -> float:
            return self._rth_audio.lost_ms() if self._rth_audio is not None else 0.0
        # the event ids of the session updates sent on this connection, and of the messages the call starts with
        _rth_setups: frozenset = frozenset()
        _rth_sid = "-"              # the call's session id, for the log (logs.py: sizes and codes only)
        _rth_updates: frozenset = frozenset()   # the event ids of the updates that added tools: refused, the call goes on
        _rth_update: tuple | None = None        # tools added to the call, not answered yet: event id, their names, the answer

        def rth_fits(self, more: list[dict]) -> bool:
            """Whether the conversation has room for these tools too (window.py's own count; True when no window is known)."""
            w = self._rth_window
            return w is None or window_.has_room(w.tokens, w.estimate(), [json.dumps(more, default=str)])

        async def rth_offer(self, more: list[dict]) -> bool:
            """Adds tools to the provider's session, after the ones it has: nothing else of the session is named, so all it
            has cached of the conversation stays. True once the provider says it has them; else the call has the tools it
            had, on this connection and on any after it."""
            if not await hold_until(self._rth_can_send, self._rth_over):
                return False
            props = self._settings.session_properties
            tools = [*(props.tools or []), *more]
            update = ev.SessionUpdateEvent(session=ev.SessionProperties(tools=tools, tool_choice="auto"))
            answer = asyncio.get_running_loop().create_future()
            self._rth_update = (update.event_id, {f["name"] for f in more}, answer)
            try:
                await self.send_client_event(update)
                code = await asyncio.wait_for(answer, UPDATE_TIMEOUT_S)
            except TimeoutError:
                code = "timeout"
            finally:
                self._rth_update = None
            if code:
                logs.line("WARNING", f"call.tools_refused sid={self._rth_sid} code={logs.code(code)}")
                return False
            props.tools, props.tool_choice = tools, "auto"         # a connection that replaces this one is set up with them
            if getattr(self, "_rth_context", None) is not None:
                self._rth_context.set_tools(tools_schema(tools))
            if self._rth_window is not None:
                self._rth_window.base += window_.count(json.dumps(more, default=str))      # until the next read says better
            return True

        async def send_client_event(self, event):
            adding = self._rth_update is not None and getattr(event, "event_id", None) == self._rth_update[0]
            if isinstance(event, ev.SessionUpdateEvent) and adding:
                self._rth_updates = self._rth_updates | {event.event_id}
                logs.line("INFO", f"call.sent sid={self._rth_sid} event=session.update instructions=unchanged "
                                  f"tools={len(event.session.tools or [])}")
            elif isinstance(event, ev.SessionUpdateEvent):
                self._rth_setups = self._rth_setups | {event.event_id}
                s = event.session
                said = getattr(s, "instructions", None)
                logs.line("INFO", f"call.sent sid={self._rth_sid} event=session.update "
                                  + (f"{logs.size(said, 'instructions')}" if said is not None else "instructions=unchanged")
                                  + f" tools={len(getattr(s, 'tools', None) or [])}")
                if self._rth_window is not None and said is not None:
                    tools = getattr(s, "tools", None) or []
                    self._rth_window.set_up(window_.count(said) + window_.count(json.dumps(tools, default=str)))
            elif isinstance(event, ev.ConversationItemDeleteEvent) and self._rth_window is not None:
                self._rth_window.forget(event.item_id)
            elif isinstance(event, ev.ResponseCreateEvent):
                self._rth_ask_id = event.event_id
            await super().send_client_event(event)

        async def _auth_headers(self) -> dict[str, str]:
            return dict((await connections()).headers)

        def _rth_can_send(self) -> bool:
            return (self._rth_alive and bool(getattr(self, "_api_session_ready", False)) and self._websocket is not None
                    and not getattr(self, "_disconnecting", False))

        async def _handle_evt_session_updated(self, evt):
            self._rth_alive = True
            if self._rth_update is not None and not self._rth_update[2].done():
                # the answer to the tools just added, unless it names tools and they are not among them: an earlier update's
                has = {t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
                       for t in getattr(evt.session, "tools", None) or []}
                if not has or self._rth_update[1] <= has:
                    self._rth_update[2].set_result("")
            seed, self._rth_seed = self._rth_seed, []
            logs.line("INFO", f"call.accepted sid={self._rth_sid} event=session.updated earlier_messages={len(seed or [])}")
            for n, m in enumerate(seed):
                kind = "output_text" if m["role"] == "assistant" else "input_text"
                for part in seed_parts(m["content"]):         # a long message as consecutive items, in order
                    item = ev.ConversationItem(type="message", role=m["role"], content=[ev.ItemContent(type=kind, text=part)])
                    if n < placed_count:
                        self._rth_placed = self._rth_placed | {item.id}      # what the call was placed with: kept in place
                    self._messages_added_manually[item.id] = True        # Pipecat's mark for an item it did not hear
                    create = ev.ConversationItemCreateEvent(item=item)
                    self._rth_setups = self._rth_setups | {create.event_id}      # refused, the model would not know what came before
                    await self.send_client_event(create)
            await super()._handle_evt_session_updated(evt)
            carried = [o for o in owed.values() if o.pop("carried", False) and o["acked"] is None]
            for o in carried:
                o["acked"] = now()              # what was owed an answer on the old connection is in this one's seed
            if carried:
                self._rth_watch()
            if self._rth_audio is not None and self._rth_audio.frames:
                await self._rth_audio.flush(super()._send_user_audio)       # what the caller said while it was not set up
            if self._rth_greet:
                # configured and seeded: the model speaks first, from its instructions and the earlier messages, with
                # nothing added for it to answer. Cleared first: the session update the first response sends comes back
                # here, and so does a replacement connection's, and neither greets again.
                self._rth_greet = False
                await self._rth_ask_answer()
                if self._rth_on_greet is not None:
                    self._rth_on_greet()

        async def _handle_context(self, context, direction):
            if not self._context:
                # The first context reaches the service after the caller's first words. Pipecat would send them
                # again as a text item and ask for a response, so the model hears the question twice and
                # answers twice. The provider already heard the caller and answers on its own turn detection,
                # and the earlier conversation is seeded above: adopt the context for bookkeeping, send nothing.
                self._context = context
                self._llm_needs_conversation_setup = False
                await self._process_completed_function_calls(send_new_results=False)
                # Unless it is the assistant aggregator asking for the answer to a tool's result (upstream): a fast tool's
                # result can come before the caller's turn has given the service any context, and that ask was lost here
                if direction == FrameDirection.UPSTREAM and getattr(self, "_results_awaiting_response", False):
                    await self._create_response()
                return
            await super()._handle_context(context, direction)

        async def _maybe_handle_evt_retrieve_conversation_item_error(self, evt) -> bool:
            if await super()._maybe_handle_evt_retrieve_conversation_item_error(evt):
                return True
            # On the OpenAI realtime wire the session goes on after an error event; only the socket closing
            # ends it, and that is handled as a drop. Report it, and keep reading.
            err = getattr(evt, "error", None)
            said = {"code": getattr(err, "code", None), "message": getattr(err, "message", None)}
            full = context_full(said) and self._rth_context_full is not None
            if getattr(err, "event_id", None) in self._rth_updates:
                if self._rth_update is not None and err.event_id == self._rth_update[0] and not self._rth_update[2].done():
                    self._rth_update[2].set_result(said["code"] or getattr(err, "type", None) or "refused")
                return True             # tools the provider did not take: the call has the ones it had (rth_offer)
            if getattr(err, "event_id", None) in self._rth_drops:
                # a delete of the harness's the provider would not do: the item was no longer there, or it stays; either way
                # the next read sets the estimate right
                self._rth_drops = self._rth_drops - {err.event_id}
                logs.line("WARNING", f"call.drop_refused sid={self._rth_sid} code={logs.code(getattr(err, 'code', None))} "
                                     f"param={logs.code(getattr(err, 'param', None))}")
                return True
            if answered(getattr(err, "event_id", None), getattr(err, "message", None) or getattr(err, "code", None) or "refused"):
                logs.line("WARNING", f"call.item_refused sid={self._rth_sid} code={logs.code(getattr(err, 'code', None))} "
                                     f"param={logs.code(getattr(err, 'param', None))}")
                if full and self._rth_window is None:
                    self._rth_context_full(said)
                return True                   # an item of the harness's: whoever put it in is told (_rth_put)
            if full:
                logs.line("WARNING", f"call.context_full sid={self._rth_sid} code={logs.code(said['code'])}")
                if self._rth_window is not None and not self._rth_refit:
                    if getattr(err, "event_id", None) and err.event_id == self._rth_ask_id:
                        self._response_active = False       # the response.create refused: no response.done will follow
                    if await self._rth_drop("refused", self._rth_window.refused_plan(context_full_record(said).get("limit_tokens"))):
                        self._rth_refit = True
                        await self._rth_ask_answer()
                        return True
                self._rth_context_full(said)
                return True
            if getattr(err, "code", None) == "response_cancel_not_active":
                return True                   # the response ended as it was cancelled (rth_cancel_response)
            if self._rth_own_ask and getattr(err, "event_id", None) and err.event_id == self._rth_ask_id:
                # the harness's own ask for an answer was refused: one already under way (the caller's turn came at the
                # same moment) is the answer; otherwise no response.done follows, and the watch asks again
                self._rth_own_ask = False
                if getattr(err, "code", None) != "conversation_already_has_active_response":
                    self._response_active = False
                logs.line("WARNING", f"call.answer_ask_refused sid={self._rth_sid} code={logs.code(getattr(err, 'code', None))}")
                return True
            code = getattr(err, "code", None) or getattr(err, "type", None)
            message, param = str(getattr(err, "message", None) or ""), getattr(err, "param", None)
            if getattr(err, "event_id", None) in self._rth_setups or str(param or "").startswith("session."):
                # the session's own set-up was refused: going on would leave the caller with a model that has none of
                # the harness's instructions or tools, so the call ends and says why
                logs.line("WARNING", f"call.refused sid={self._rth_sid} code={logs.code(code)} param={logs.code(param)}")
                if self._rth_refused is not None:
                    self._rth_refused(message or str(code), param)
                return True
            logs.line("WARNING", f"call.provider_error sid={self._rth_sid} code={logs.code(code)} param={logs.code(param)}")
            await self.push_error(error_msg=f"The provider refused a request ({code}): {message}"
                                            + (f" [{param}]" if param else ""))
            return True

        def _rth_note_usage(self, usage: dict | None) -> None:
            self._rth_images = openai_image_usage(usage)
            self._rth_usage = usage if isinstance(usage, dict) else None

        async def start_llm_usage_metrics(self, tokens):
            # called once per `response.done`, from Pipecat's handler of the event the tap has just noted
            images, self._rth_images = self._rth_images, None
            await super().start_llm_usage_metrics(with_images(tokens, images))

        async def _receive_task_handler(self):
            if self._websocket is not None and not isinstance(self._websocket, _ResponseUsageTap):
                self._websocket = _ResponseUsageTap(self._websocket, self._rth_note_usage)
            try:
                await super()._receive_task_handler()
            except Exception:  # noqa: BLE001  # the provider's connection failed: the same as it closing
                pass
            self._rth_alive = False
            for key in list(waits):
                answered(key, None)
            if not self._disconnecting and self._rth_dropped is not None:
                # not from inside this task: reconnecting cancels it
                asyncio.get_running_loop().create_task(self._rth_dropped())

        def _rth_resumable(self) -> bool:
            return False                      # the OpenAI wire has no session to resume: a drop is a replacement

        def rth_call_id(self, tool_call_id) -> str | None:
            """The provider's id for a function call: on this wire Pipecat's id is the provider's own call_id."""
            return tool_call_id or None

        async def _rth_replace(self, messages: list[dict]) -> bool:
            """A new provider connection, on a fresh credential, seeded with `messages` (what each side said)."""
            self._rth_seed = list(messages)
            self._rth_answer_owed = self._rth_taken_over = self._rth_cut = False       # the new connection has no response for them to follow
            self._rth_stop_waiting()
            if self._rth_window is not None:
                self._rth_window.restart()      # a new provider session: none of the old one's items, the window kept
            self._rth_placed, self._rth_drops, self._rth_refit, self._rth_once = frozenset(), frozenset(), False, False
            # what is owed an answer goes to the new connection in its seed, and is owed an answer there (session.updated)
            self._rth_unsettled(carried=True)
            for o in owed.values():
                o["acked"], o["carried"] = None, True
            self._rth_results_owed, self._rth_own_ask, self._rth_speech_at, self._rth_turn_until = False, False, None, 0.0
            await self._disconnect()
            self._llm_needs_conversation_setup = False          # seeded as items, not Pipecat's packed message
            await self._connect()
            return self._websocket is not None

        _rth_cut = False            # the response under way was cancelled: what still comes of it is not heard
        _rth_taken_over = False     # an answer was owed as typed words cut in: theirs is the answer to it too

        async def rth_cancel_response(self, typed: bool = False) -> None:
            """The model is cut off. The provider cancels a response by itself only when it hears the caller speak over it,
            and Pipecat leaves it to the provider: a response still under way is cancelled here, and what comes of it until
            the provider has the cancel is dropped. (One that is all here is only playing: the InterruptionFrame ends that.)
            An answer owed at its end, to a result that came meanwhile, is left to the `typed` words' own (rth_send_text)."""
            if typed and (getattr(self, "_rth_typed_owed", False) or self._rth_answer_owed):
                self._rth_taken_over, self._rth_typed_owed, self._rth_answer_owed = True, False, False
            if getattr(self, "_response_active", False):
                self._rth_cut = True
                await self.send_client_event(ev.ResponseCancelEvent())

        async def _handle_evt_audio_delta(self, evt):
            if not self._rth_cut:
                spoken.add(evt.response_id)         # the caller hears it: what its response took in is answered
                await super()._handle_evt_audio_delta(evt)

        async def _handle_evt_audio_transcript_delta(self, evt):
            if not self._rth_cut:
                spoken.add(evt.response_id)
                await super()._handle_evt_audio_transcript_delta(evt)

        async def _handle_evt_text_delta(self, evt):
            if evt.delta:
                spoken.add(evt.response_id)
            await super()._handle_evt_text_delta(evt)

        _rth_full = 0               # how often in a row the provider had no room for an answer
        _rth_again: asyncio.Task | None = None      # the wait before it is asked for again, until that answer begins

        def rth_busy(self) -> bool:
            """Whether the turn goes on although its response ended: an answer there was no room for is asked for again, one
            refused for a full context is, after a drop, and one the provider failed on its own side is, once."""
            return self._rth_again is not None or self._rth_refit or self._rth_once

        def _rth_room_in(self, response) -> float | None:
            """How long to wait before an answer the provider had no room for is asked for again (no_room), or None: the
            response is no such one, some of it was given, or it was asked for often enough."""
            error = ((response.status_details or {}).get("error") or {}) if response.status == "failed" else {}
            if response.output or not no_room(error) or self._rth_full >= len(ROOM_WAITS_S):
                self._rth_full = 0
                return None
            self._rth_full += 1
            return ROOM_WAITS_S[self._rth_full - 1]

        async def _rth_when_there_is_room(self, wait: float) -> None:
            await asyncio.sleep(wait)
            if not getattr(self, "_response_active", False):
                await self._create_response()

        def _rth_stop_waiting(self) -> None:
            again, self._rth_again = self._rth_again, None
            if again is not None and again is not asyncio.current_task():
                again.cancel()

        async def _handle_evt_response_created(self, evt):
            self._rth_took_in(evt)
            logs.line("INFO", f"call.response sid={self._rth_sid} id={logs.code(evt.response.id)} event=created "
                              f"status={logs.code(evt.response.status)} output_items={len(evt.response.output or [])}")
            unanswered.clear()                  # it takes in everything put in before it
            self._rth_stop_waiting()            # and what an answer is still owed to
            if self._rth_window is not None:
                self._rth_window.started()      # it reads what the conversation holds now
            if self._rth_room is not None:
                self._rth_room.asked()
            await super()._handle_evt_response_created(evt)

        async def _rth_put(self, *items) -> bool:
            """Items of the harness's into the conversation, marked as its own (Pipecat takes one it did not mark for the
            model's), until the provider has them. One it will not take raises TextRefused, and the others are taken out
            again; NotReady when the connection went before it said. False when a response begun since they went in (one
            that was owed) has taken them in already, and is their answer."""
            mine = []
            for item in items:
                e = ev.ConversationItemCreateEvent(item=item)
                w = waits[item.id] = waits[e.event_id] = asyncio.get_running_loop().create_future()
                mine.append((item, e, w))
            sock = self._websocket
            try:
                for item, e, _ in mine:
                    self._messages_added_manually[item.id] = True
                    unanswered.add(item.id)
                    await self.send_client_event(e)
                await asyncio.wait([w for _, _, w in mine], timeout=ITEM_ACK_S)
            finally:
                for item, e, _ in mine:
                    waits.pop(item.id, None)
                    waits.pop(e.event_id, None)
            said = [w.result() if w.done() else "" for _, _, w in mine]
            gone = not self._rth_alive or self._websocket is not sock or getattr(self, "_disconnecting", False)
            if None in said or (gone and not all(w.done() for _, _, w in mine)):
                raise NotReady                  # the connection went before the provider said it had them
            if any(said):
                for (item, _, _), why in zip(mine, said):
                    self._messages_added_manually.pop(item.id, None)
                    if not why:
                        await self.send_client_event(ev.ConversationItemDeleteEvent(item_id=item.id))
                raise TextRefused(next(why for why in said if why))
            return mine[-1][0].id in unanswered

        async def _send_tool_result(self, tool_call_id, result) -> None:
            """A tool's result, whole, for the model's own call of it. Pipecat sends it and asks for the answer at once, so a
            result the provider would not take left the model to answer without one. Here the provider has it first, and one
            it will not take is replaced, under the same call, by a short one that says so."""
            self._open_function_calls.discard(tool_call_id)
            ms = tool_ms.pop(str(tool_call_id), None)
            if self._open_function_calls:
                result = still_coming(result)       # another call of the model's is still running (STILL_COMING)

            def output(text) -> ev.ConversationItem:
                item = ev.ConversationItem(type="function_call_output", call_id=tool_call_id, output=text)
                self._rth_owe(item.id, "model", ms)
                return item
            item = output(result)
            try:
                try:
                    waiting = await self._rth_put(item)
                except TextRefused as r:
                    owed.pop(item.id, None)
                    item = output(json.dumps({"error": "refused", "detail": f"The result did not reach you. {r}"},
                                             ensure_ascii=False))
                    waiting = await self._rth_put(item)
            except NotReady:
                if item.id in owed:
                    owed[item.id]["carried"] = True     # the connection went: the new one is told it in its seed
                return
            except TextRefused:
                owed.pop(item.id, None)                 # nothing of it reached the model
                return
            # A response begun before the provider had it is under way: that one never reads it. Pipecat's assistant
            # aggregator asks for the answer, but defers its ask while the model's audio plays, and in realtime mode the
            # next response's start (LLMFullResponseStartFrame) clears that deferred ask, also when that response began
            # before the result was in (Pipecat 1.19.0, llm_response_universal.py, the LLMFullResponseStartFrame branch of
            # process_frame: re-check on an upgrade). So the answer is asked for at that response's end, here, if the
            # result is still unanswered then (_handle_evt_response_done)
            if waiting and getattr(self, "_response_active", False):
                self._rth_results_owed = True

        async def _handle_function_call_result(self, frame):
            # A final result for a call the provider no longer waits on (its connection was replaced while the call ran)
            # goes in as a message, which Pipecat sends without waiting to hear the provider has it: it is put here
            # instead (_send_message_item), and owed an answer as any result
            final = frame.properties.is_final if frame.properties else True
            late = final and frame.tool_call_id not in self._open_function_calls
            self._rth_late = str(frame.tool_call_id) if late else None
            try:
                await super()._handle_function_call_result(frame)
            finally:
                self._rth_late = None

        async def _send_message_item(self, text: str, role: str = "system"):
            late, self._rth_late = self._rth_late, None
            if late is None:
                await super()._send_message_item(text, role)
                return
            item = ev.ConversationItem(type="message", role=role,  # type: ignore[arg-type]
                                       content=[ev.ItemContent(type="output_text" if role == "assistant" else "input_text",
                                                               text=text)])
            self._rth_owe(item.id, "model", tool_ms.pop(late, None))
            try:
                if await self._rth_put(item) and getattr(self, "_response_active", False):
                    self._rth_results_owed = True
            except NotReady:
                owed[item.id]["carried"] = True
            except TextRefused:
                owed.pop(item.id, None)

        async def rth_send_text(self, text: str) -> None:
            """Words the caller typed: a user message in the conversation, then the model's answer to it. Pipecat's own
            message append sends a user's words as a system item, so the item is sent here. TextRefused, with no answer
            asked for, when the provider will not take them. Typed before the provider's session is ready, or while its
            connection is being replaced, they wait for it for as long as the call lasts; NotReady if it ends first, or if
            the connection goes before the provider says it has them."""
            if not await hold_until(self._rth_can_send, self._rth_over):
                raise NotReady
            taken, self._rth_taken_over = self._rth_taken_over, False
            item = ev.ConversationItem(type="message", role="user", content=[ev.ItemContent(type="input_text", text=text)])
            self._rth_owe(item.id, "typed")
            try:
                waiting = await self._rth_put(item)
            except TextRefused:
                owed.pop(item.id, None)
                if taken:
                    await self._rth_ask_answer()
                raise
            except NotReady:
                owed.pop(item.id, None)             # not delivered: the record counts it
                raise
            if not waiting:
                return
            # then the answer, as Pipecat creates one (it holds it while a response is still being given). It needs the
            # context the aggregators share, which Pipecat takes in only with their first frame: a call that begins
            # with typed words has had none yet, and a tool's result would then have no answer after it
            if self._context is None and getattr(self, "_rth_context", None) is not None:
                self._context = self._rth_context
            await self._create_response()
            # Pipecat holds a create while a response is still being given, and at that response's end makes the held
            # one only for a tool's result: words typed while the model spoke were never answered (measured on
            # gpt-realtime-2.1, 2026-12-03). Owed here, and made at the end of the response that held it
            # (_handle_evt_response_done) unless a response begun after the words took them in.
            self._rth_typed_owed = bool(getattr(self, "_response_create_owed", False))

        async def rth_send_tool_result(self, name: str, text: str, arguments: str = "{}", respond: bool = True) -> str:
            """A task's result the operator put into the call: a tool's data, as a function call named for the tool and
            its output, never a system or user message; then the model's answer to it, asked for as for typed words, unless
            `respond` is false (the model then knows it from its next answer on, and one being given goes on). The
            items are sent here (Pipecat's own way would send the text as a system item). Returns the call_id they went in
            under, a fresh one (`rth_res_…`) that no call of the model's has; TextRefused when the provider will not take it.

            A result that comes while the connection is being replaced waits for the new one, for as long as the call lasts;
            raises NotReady, having sent nothing, if the call ends first. A result that comes while the model is
            still answering is answered when that answer ends, once, as typed words are (_handle_evt_response_done)."""
            if not await hold_until(self._rth_can_send, self._rth_over):
                raise NotReady
            call_id = "rth_res_" + secrets.token_hex(8)
            out = ev.ConversationItem(type="function_call_output", call_id=call_id, output=text)
            if respond:
                self._rth_owe(out.id, "operator")
            try:
                waiting = await self._rth_put(ev.ConversationItem(type="function_call", call_id=call_id, name=name,
                                                                  arguments=arguments), out)
            except (NotReady, TextRefused):
                owed.pop(out.id, None)
                raise
            if respond and waiting:
                await self._rth_ask_answer()
            return call_id

        async def _rth_ask_answer(self) -> None:
            """The model's answer, asked for as Pipecat creates one (rth_send_text's way): with the context the
            aggregators share, which Pipecat takes in only with their first frame. Pipecat holds a create while a
            response is being given, and at its end makes it only for a result of the model's own calls: owed here,
            and made at that end unless a response begun meanwhile took in what it was for (_handle_evt_response_done)."""
            if self._context is None and getattr(self, "_rth_context", None) is not None:
                self._context = self._rth_context
            under_way = getattr(self, "_response_active", False)
            await self._create_response()
            if not under_way and getattr(self, "_response_active", False):
                self._rth_own_ask = True        # its response, when it begins, is the harness's own (_rth_took_in)
            if getattr(self, "_response_create_owed", False):
                self._rth_answer_owed = True

        async def _rth_drop(self, trigger: str, plan: list) -> bool:
            """Deletes the items `plan` names (window.Window.plan: units, oldest first), each by its id; the drop is in the
            record and the log, as numbers. Whether anything was dropped."""
            w = self._rth_window
            gone = [item for unit in plan for item in unit]
            if w is None or not gone:
                return False
            for item in gone:
                delete = ev.ConversationItemDeleteEvent(item_id=item.id)
                self._rth_drops = self._rth_drops | {delete.event_id}
                await self.send_client_event(delete)        # and the window forgets it
            if self._rth_room is not None:
                self._rth_room.freed(sum(i.tokens or 0 for i in gone))
            entry = window_.dropped(trigger, "realtime", len(gone), sum(i.tokens or 0 for i in gone), w, w.read,
                                    w.estimate(), w.placed_count())
            logs.line("INFO", window_.log_line(self._rth_sid, entry))
            if self._rth_on_dropped is not None:
                self._rth_on_dropped(entry)
            return True

        async def _handle_evt_conversation_item_added(self, evt):
            if self._rth_window is not None:
                self._rth_window.added(evt.item, getattr(evt, "previous_item_id", None), placed=evt.item.id in self._rth_placed)
            # A function call the harness put in to carry a task's result: no model asked for it and nothing runs for
            # it, so Pipecat, which tracks every function call item it is told of, is not told of it.
            if answered(evt.item.id, ""):
                unanswered.add(evt.item.id)         # a response begun while it was on its way did not have it
                self._rth_acked(evt.item.id)
            if evt.item.type == "function_call" and self._messages_added_manually.pop(evt.item.id, None):
                return
            await super()._handle_evt_conversation_item_added(evt)

        async def _handle_evt_response_done(self, evt):
            answer_owed = getattr(self, "_rth_typed_owed", False) or self._rth_answer_owed
            said = ((evt.response.status_details or {}).get("error") or {}) if evt.response.status == "failed" else {}
            logs.line("INFO", f"call.response sid={self._rth_sid} id={logs.code(evt.response.id)} event=done "
                              f"status={logs.code(evt.response.status)} output_items={len(evt.response.output or [])}"
                              + (f" type={logs.code(said.get('type'))} code={logs.code(said.get('code'))}" if said else ""))
            self._rth_settle(evt.response)
            if self._rth_cut:
                self._rth_turn_until = now() + TURN_CHANCE_S       # cut off: the caller's own turn comes first
            # a result that came while this response was under way, having begun before it, and that no response since
            # has taken in (_send_tool_result)
            results = self._rth_results_owed and any(o["acked"] is not None and o["kind"] == "model" for o in owed.values())
            self._rth_results_owed = False
            self._rth_cut = False
            wait = self._rth_room_in(evt.response)
            failed = (evt.response.status_details or {}).get("error") if evt.response.status == "failed" else None
            full = bool(failed) and context_full(failed) and self._rth_context_full is not None
            if full:
                logs.line("WARNING", f"call.context_full sid={self._rth_sid} code={logs.code(failed.get('code'))}")
            again = False                       # refused for a full context, it is asked for again after a drop
            usage, self._rth_usage = self._rth_usage, None
            if self._rth_room is not None and isinstance(usage, dict):
                self._rth_room.read(int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0))
            once, self._rth_once = self._rth_once, False
            if self._rth_window is not None:
                # what the model read for this response, and what it wrote. Before Pipecat's own handling, which may ask for
                # the next response at once (a tool's result): what is dropped goes before it
                refit, self._rth_refit = self._rth_refit, False
                read = self._rth_window.done(usage, evt.response.output or [])
                if full and not refit:
                    limit = context_full_record(failed).get("limit_tokens")
                    again = await self._rth_drop("refused", self._rth_window.refused_plan(limit))
                elif not full and self._rth_window.over(read):
                    await self._rth_drop("proactive", self._rth_window.plan(self._rth_window.goal()))
            # The provider failed on its own side before the answer began (no output item) and billed nothing: the same
            # answer is asked for once more on the same connection. Never one that gave anything, whose tool may have
            # run or whose words were heard, never one the provider counted tokens for, never twice in a row, and never
            # for a full context or a lack of room, which have their own ways on above
            retry = (bool(failed) and not full and wait is None and not again and not once and transient(failed)
                     and not evt.response.output and not billed(usage))
            if retry:
                logs.line("WARNING", f"call.answer_retry sid={self._rth_sid} type={logs.code(failed.get('type'))} "
                                     f"code={logs.code(failed.get('code'))}")
            if wait is not None or again or retry:
                evt.response.status = "incomplete"      # not the failure Pipecat would report: it is asked for again
            await super()._handle_evt_response_done(evt)
            if failed and wait is None and not again and not retry and self._rth_on_failed is not None:
                self._rth_on_failed(failed, bool(evt.response.output))
            if full and not again:
                self._rth_context_full(failed)
            if again or retry:
                self._rth_typed_owed = self._rth_answer_owed = False        # the answer asked for again is theirs too
                if again:
                    self._rth_refit = True
                else:
                    self._rth_once = True
                await self._rth_ask_answer()
                return
            if wait is not None and not getattr(self, "_response_active", False):
                self._rth_typed_owed = self._rth_answer_owed = False        # that answer is the one to these too
                self._rth_stop_waiting()
                self._rth_again = asyncio.get_running_loop().create_task(self._rth_when_there_is_room(wait))
                return
            if answer_owed or results:
                self._rth_typed_owed = self._rth_answer_owed = False
                # Pipecat made none for a tool's result. A result's answer waits for the caller's own turn when they are
                # speaking or have just stopped, or this response was cut off: the watch asks once it has had its chance
                if not getattr(self, "_response_active", False) and (answer_owed or not self._rth_hold(now())):
                    await self._rth_ask_answer()
    return Seeded


def tools_schema(functions: list[dict]):
    """The tools as Pipecat's shared context holds them; None for none."""
    from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
    return ToolsSchema(standard_tools=[FunctionSchema(
        name=f["name"], description=f["description"], properties=dict(f["parameters"].get("properties") or {}),
        required=list(f["parameters"].get("required") or [])) for f in functions]) if functions else None


def _openai_service(first: Connection, connections, harness, functions: list[dict], instructions: str | None,
                    earlier: list[dict], greet: bool = False):
    """The OpenAI realtime wire's service (OpenAI, Azure OpenAI) and the context its aggregators share. `greet`: the
    model speaks first (`_seeded`)."""
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService
    from pipecat.services.openai.realtime import events as ev
    from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService, OpenAIRealtimeLLMSettings
    settings = OpenAIRealtimeLLMSettings(
        system_instruction=instructions,
        session_properties=ev.SessionProperties(
            instructions=instructions,
            audio=ev.AudioConfiguration(
                input=ev.AudioInput(transcription=ev.InputAudioTranscription(
                    model=harness.transcription_model, language=transcription_language(harness.languages)))
                if harness.transcription_model else None,
                output=ev.AudioOutput(voice=harness.voice)),
            tools=functions or None, tool_choice="auto" if functions else None,
            # the provider's own default ("auto") drops the oldest of the conversation once it outgrows the model, and
            # nobody is told; what it drops first is what the call was placed with, its first items. So the provider is
            # never asked to drop anything: on end_call a full context ends the call (context_full), and on drop_oldest
            # the harness deletes the oldest of the conversation itself, and never a placed item (window.py)
            truncation="disabled"))
    base = first.url.split("?", 1)[0]
    settings.model = first.model
    # the executor's own limit answers first, and what its servers added is offered in the time after: this is only a backstop
    timeout = harness.tool_timeout_seconds + 5 + NOTICE_WAIT_S + REFRESH_TIMEOUT_S + UPDATE_TIMEOUT_S
    host = (urllib.parse.urlsplit(base).hostname or "").lower()
    cls = AzureRealtimeLLMService if host.endswith(".azure.com") else OpenAIRealtimeLLMService
    # the key passed here is never sent: every connection authenticates through `connections`
    llm = _seeded(cls, earlier, connections, greet)(api_key="per-connection", base_url=base, settings=settings,
                                                    function_call_timeout_secs=timeout)
    if harness.when_context_is_full == "drop_oldest":
        llm._rth_window = window_.Window(harness.context_window_tokens, harness.context_reserve_percent,
                                         harness.context_target_percent)
    tools = tools_schema(functions)
    context = LLMContext([], tools) if tools else LLMContext([])          # the earlier messages are seeded as items
    llm._rth_context = context            # the context the aggregators share: typed words may come before any of theirs
    return llm, context


async def provider_service(credentials: Credentials, model: str, harness, functions: list[dict],
                           instructions: str | None, opened: list[Connection], earlier: list[dict] | None = None,
                           greet: bool = False):
    """The provider's realtime service for one call, and the context its aggregators share: the OpenAI realtime
    wire's, GPT-Live's (with the harness's brain model, live.py) or Gemini Live's, as the first connection says. Each
    connection uses a fresh credential from the harness's credentials, and every one is recorded in `opened`, to be
    released.

    `greet`: the model speaks first, on the OpenAI wire. Gemini Live starts a turn only from the caller's input, so a
    call there does not greet (the server refuses `greet` for a Gemini model; this covers an upstream that answers
    with Gemini for another model's name), and the record says it did not."""
    brain = None
    if live.is_live(model):
        if not harness.brain_model and getattr(credentials, "handed_brain", None) is None:
            raise CredentialError(f"{model} hands its reasoning to a brain model, and the harness names none")
        brain = credentials.brain(harness.brain_model)          # before any connection: a call without one never starts
    first = await credentials.connect(model)
    opened.append(first)
    ready = [first]

    async def connections() -> Connection:
        if ready:
            return ready.pop()
        nxt = await credentials.connect(model)
        opened.append(nxt)
        return nxt
    if first.provider == "gemini":
        from .gemini_call import gemini_service
        return gemini_service(connections, first.model, harness, functions, instructions, earlier or [])
    if first.provider == "openai-live":
        if brain is None:
            raise CredentialError(f"the provider answered {model!r} with GPT-Live, and the call has no brain model")
        return live.live_service(connections, first, harness, functions, instructions, earlier or [], greet, brain)
    return _openai_service(first, connections, harness, functions, instructions, earlier or [], greet)


def _transcript_source(frame) -> str | None:
    """The provider's own id for the utterance a transcript frame is part of (OpenAI's item_id on the event the frame
    carries), so the pieces and the final words of one utterance meet; None where the provider names none."""
    src = getattr(getattr(frame, "result", None), "item_id", None)
    return src if isinstance(src, str) and src else None


def _is_whole(frame) -> bool:
    """Whether an interim transcript's text is all of the utterance so far: Pipecat's GPT-Live service accumulates it, and its
    event is the wire's session transcript delta; the realtime and Gemini Live services pass each piece as it comes."""
    return type(getattr(frame, "result", None)).__module__.startswith("pipecat.services.openai.live.")


def _recorder_class():
    from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame,
                                       ExternalFunctionCallCancelFrame, ExternalFunctionCallInProgressFrame,
                                       ExternalFunctionCallResultFrame, FunctionCallCancelFrame,
                                       FunctionCallInProgressFrame, FunctionCallResultFrame, InterimTranscriptionFrame,
                                       InterruptionFrame, LLMFullResponseEndFrame, MetricsFrame, TranscriptionFrame,
                                       TTSTextFrame)
    from pipecat.metrics.metrics import LLMUsageMetricsData
    from pipecat.observers.base_observer import BaseObserver

    class Recorder(BaseObserver):
        """Watches the call's frames and writes the record (an observer sees the upstream transcript too)."""

        def __init__(self, record: CallRecord, interrupted: Callable[[], None]):
            super().__init__(observe_every_push=False)
            self.record = record
            self.interrupted = interrupted
            self._seen: set = set()

        async def on_push_frame(self, data) -> None:
            f = data.frame
            key = getattr(f, "id", None)          # Pipecat's own frame id: a Python id() is reused after a frame is freed
            if key in self._seen:
                return
            self._seen.add(key)
            if len(self._seen) > 200000:
                self._seen.clear()
            if isinstance(f, InterimTranscriptionFrame):
                # the caller's words before they are final (OpenAI's input_audio_transcription.delta, Gemini Live's
                # input_transcription pieces): shown live, recorded only once final
                if f.text:
                    (self.record.user_saying_whole if _is_whole(f) else self.record.user_saying)(f.text, _transcript_source(f))
            elif isinstance(f, TranscriptionFrame):
                if f.text and f.text.strip():
                    self.record.user_said(f.text.strip(), _transcript_source(f))
            elif isinstance(f, TTSTextFrame):
                if f.text:
                    self.record.model_said(f.text)
            elif isinstance(f, FunctionCallInProgressFrame):
                self.record.call_started(f.tool_call_id, f.function_name, f.arguments)
            elif isinstance(f, FunctionCallResultFrame):
                self.record.call_finished(f.tool_call_id, f.result)
            elif isinstance(f, FunctionCallCancelFrame):
                self.record.call_finished(f.tool_call_id, {"error": "cancelled"})
            # a GPT-Live call's tools run on its brain, in a pipeline of the brain's own: the voice's service reports
            # each call here as an external one
            elif isinstance(f, ExternalFunctionCallInProgressFrame):
                self.record.call_started(f.tool_call_id, f.function_name, f.arguments)
            elif isinstance(f, ExternalFunctionCallResultFrame):
                if getattr(f, "is_final", True):
                    self.record.call_finished(f.tool_call_id, f.result)
            elif isinstance(f, ExternalFunctionCallCancelFrame):
                self.record.call_finished(f.tool_call_id, {"error": "cancelled"})
            elif isinstance(f, MetricsFrame):
                for d in f.data or []:
                    if isinstance(d, LLMUsageMetricsData):
                        self.record.usage(d.value)
            elif isinstance(f, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
                self.record.speaking = isinstance(f, BotStartedSpeakingFrame)       # as it is played, not as it comes
            elif isinstance(f, InterruptionFrame):
                self.record.speech_started()
                self.interrupted()
            elif isinstance(f, LLMFullResponseEndFrame):
                self.record.response_ended()
    return Recorder


def context_messages(history: list[dict]) -> list[dict]:
    """A session's earlier items as the conversation a call starts with: what each side said. Tool calls and
    their results are not replayed as calls (their outcome is in what the model said about them)."""
    out = []
    for it in history:
        if it.get("type") != "message":
            continue
        text = "".join(str(p.get("text") or "") for p in it.get("content") or [] if isinstance(p, dict)).strip()
        if text:
            out.append({"role": "assistant" if it.get("role") == "assistant" else "user", "content": text})
    return out


def call_instructions(owner: str, has_tools: bool, asking: bool = False) -> str | None:
    """The owner's instructions, and, when the call has tools, the lines design §5.2 adds (WHILE_YOU_WORK), and the one on
    questions on the caller's screen when the call can put them (realtime_harness/ask.py)."""
    parts = [p for p in ((owner or "").strip(), WHILE_YOU_WORK if has_tools else "",
                         ask.INSTRUCTION if asking else "") if p]
    return "\n\n".join(parts) or None


# what the model hears after a mute: longer than the pause by which a provider's turn detection ends a turn (half a second
# by default), so that words said right up to the mute are answered
MUTE_SILENCE_S = 1.0
_SILENCE_FRAME_S = 0.1


def _gate_class():
    from pipecat.frames.frames import InputAudioRawFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    mark = in_stream_mute()

    class MicGate(FrameProcessor):
        """The device's mute, on every transport: while muted, none of the caller's audio reaches the model. A mute after
        the caller was heard is followed by a moment of silence, then nothing: a provider hears the end of a turn in the
        audio it gets, and audio that only stops leaves the turn open (hold-to-talk, let go right after the last word).

        On the WebSocket device the mute and unmute come among its audio (device.in_stream_mute) and are taken here, where
        they came: the audio before a mute has passed, and the silence follows it. Over WebRTC they come on the data
        channel, apart from the audio, and are taken as they come (run_call's on_device_event)."""

        def __init__(self):
            super().__init__()
            self.muted = False
            self._heard = None                  # the last of the caller's frames since the last mute

        def passes(self, frame) -> bool:
            return not (self.muted and isinstance(frame, InputAudioRawFrame))

        async def mute(self) -> None:
            """The silence after a mute; the gate was shut where the mute was taken. The device's latest word is the one in
            force: when an unmute came before this ran (a mute and the unmute after it, read in one go, as a page's mute
            as its socket opens and its unmute as the person talks are when both wait for the call to start), the gate
            stays open. Shutting it again here muted the whole of the call woken on 2026-12-21."""
            if not self.muted:
                return
            heard, self._heard = self._heard, None
            if heard is None:
                return
            samples = int(heard.sample_rate * _SILENCE_FRAME_S)
            for _ in range(round(MUTE_SILENCE_S / _SILENCE_FRAME_S)):
                if not self.muted:              # unmuted already: the caller's own audio goes on
                    return
                await self.push_frame(InputAudioRawFrame(audio=bytes(samples * heard.num_channels * 2),
                                                         sample_rate=heard.sample_rate, num_channels=heard.num_channels),
                                      FrameDirection.DOWNSTREAM)

        def unmute(self) -> None:
            self.muted = False

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, mark):
                if frame.muted:
                    self.muted = True
                    await self.mute()
                else:
                    self.unmute()
                return
            if not self.passes(frame):
                return
            if isinstance(frame, InputAudioRawFrame):
                for piece in audio_pieces(frame):           # a long device message goes on as pieces, in order
                    self._heard = piece
                    await self.push_frame(piece, direction)
                return
            await self.push_frame(frame, direction)
    return MicGate


async def run_call(device, *, harness, credentials: Credentials, model: str, record: CallRecord,
                   ended: asyncio.Event, end_reason: list[str], history: list[dict] | None = None,
                   attach: Callable[[Callable[[str, str, str], Awaitable[str]] | None], None] | None = None,
                   greet: bool = False) -> None:
    """Serve one call on the device (a WebSocket `DeviceLink` or a `WebRTCDevice`) until the device hangs up or
    does not come back, the client cancels, the budget ends it, or the provider closes. `end_reason[0]` says
    which.

    `attach` is handed the call's way in for a task's result, `deliver(name, text, arguments) -> call_id`, once the
    call runs, and None once it is over (uhp.py's `POST /v1/sessions/{id}/items`). `greet`: the model speaks first,
    once, when the provider session is set up (`_seeded`); the record's `greeted` says whether it was asked to."""
    from pipecat.frames.frames import InterruptionFrame, OutputTransportMessageUrgentFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
    from pipecat.workers.runner import WorkerRunner

    executor = ToolExecutor(harness, on_task=record.task_started, sid=record.session_id)
    opened: list[Connection] = []
    released: set[int] = set()

    async def release(c: Connection) -> None:
        if id(c) not in released:
            released.add(id(c))
            await credentials.release(c)
    worker: PipelineWorker | None = None
    loop = asyncio.get_running_loop()
    # set once the call is over: what waits for the provider's connection (typed words, a task's result, held audio) stops
    # waiting then, and is counted as undelivered (CallRecord.undelivered); it is never dropped on a timer
    over = asyncio.Event()

    def finish(reason: str) -> None:
        if not end_reason:
            end_reason.append(reason)
        over.set()
        if worker is not None:
            loop.create_task(worker.cancel(reason=reason))

    gate = _gate_class()()
    llm = None
    # the question standing on the call's screen (realtime_harness/ask.py); None: the call puts none
    questions = ask.CallQuestions() if harness.ask_user else None

    async def stop_speaking(typed: bool = False) -> None:
        """The model is cut off, by the device's Stop or by words `typed` while it speaks: its answer stops at the provider,
        and what is queued of it is dropped, here and on the device (realtime.output_audio.cleared)."""
        if llm is not None:
            await llm.rth_cancel_response(typed)
        await worker.queue_frame(InterruptionFrame())

    typing = asyncio.Lock()                 # what the caller types goes in one after another, in the order it came
    typed_tasks: set[asyncio.Task] = set()

    async def send_typed(text: str, item: dict) -> None:
        """Words the caller typed (`item`, the record's message of them), to the model. They wait for the provider's
        connection while the call lasts; when it goes before the provider said it had them, they go again on the one that
        replaces it, unless a turn took them in meanwhile (the new connection starts from that turn). If the call ends
        first, the record counts them as undelivered."""
        async with typing:
            try:
                if record.speaking and worker is not None and not over.is_set():
                    await stop_speaking(typed=True)           # typed words cut in, as spoken ones do
                while True:
                    try:
                        await llm.rth_send_text(text)
                        return
                    except NotReady:
                        if over.is_set():
                            record.undelivered["typed"] += 1
                            return
                        if not any(i is item for i in record.pending_input):
                            return                          # in a turn now: the next connection starts from it
                        await asyncio.sleep(0.1)            # the connection went before it had them: again, on the next
            except TextRefused as r:
                record.refused(str(r))
            except asyncio.CancelledError:
                record.undelivered["typed"] += 1
                raise

    def type_in(text: str, item: dict) -> None:
        task = loop.create_task(send_typed(text, item))
        typed_tasks.add(task)
        task.add_done_callback(typed_tasks.discard)

    def on_device_event(e: dict) -> None:
        t = str(e.get("type") or "")
        if t not in DEVICE_EVENTS:
            record.ignored_device_events += 1           # a device narrows a call and never widens it
            return
        if t == "realtime.input.mute":
            # over WebRTC, as it comes (the WebSocket device's comes among its audio, to the gate itself); the silence
            # follows, unless an unmute came first
            gate.muted = True
            loop.create_task(gate.mute())
        elif t == "realtime.input.unmute":
            gate.unmute()
        elif t == "realtime.response.cancel" and worker is not None:
            loop.create_task(stop_speaking())
        elif t == "realtime.session.end":
            finish("hangup")
        elif t == "realtime.input.text":
            text = str(e.get("text") or "").strip()
            if not text or llm is None:
                record.ignored_device_events += 1
                return
            type_in(text, record.user_typed(text))
        elif t == "realtime.input_response":
            # the caller's tapped answer to the question on their screen: checked against it, then their words
            if questions is None or llm is None:
                record.ignored_device_events += 1
                return
            try:
                item, told = questions.answer(e)
            except ask.Refused as r:
                record.event({"type": "realtime.input_response.refused",
                              "input_request_id": str(e.get("input_request_id") or ""),
                              "code": "input_response_invalid", "param": r.param, "message": r.detail})
                return
            record.event(ask.done_event(item, told))
            type_in(told, record.user_typed(told))

    try:
        await executor.open()
        functions = executor.functions()
        if questions is not None and any(f.get("name") == ask.TOOL_NAME for f in functions):
            questions = None            # an MCP server's own ask_user keeps the name, and the call puts no question
        if questions is not None:
            functions = [*functions, ask.function()]
        instructions = call_instructions(harness.instructions, bool(functions), questions is not None)
        llm, context = await provider_service(credentials, model, harness, functions, instructions, opened,
                                              earlier=context_messages(history or []), greet=greet)
        llm._rth_sid = record.session_id
        # what the conversation has left for tools' answers: counted from its text until the provider says what it read
        setup = window_.count(instructions or "") + window_.count(json.dumps(functions, default=str))

        def room_from(messages: list[dict]) -> None:
            executor.room.restart(setup + window_.count(json.dumps(messages, default=str, ensure_ascii=False)))
        room_from(context_messages(history or []))
        llm._rth_room = executor.room
        executor.room.of(getattr(llm, "_rth_brain", llm))
        llm._rth_over = over
        record.when_context_is_full = harness.when_context_is_full
        logs.line("INFO", f"call.setup sid={record.session_id} harness={logs.code(record.harness_id)} model={logs.code(model)} "
                          f"{logs.size(instructions, 'instructions')} tools={len(functions)} earlier_messages={len(history or [])} "
                          f"greet={str(bool(greet)).lower()} max_minutes={harness.max_call_minutes} "
                          f"when_context_is_full={logs.code(harness.when_context_is_full)} "
                          f"context_window_tokens={harness.context_window_tokens}")
        llm._rth_on_greet, llm._rth_on_refused = record.note_greeted, record.refused
        record.held = getattr(llm, "rth_busy", None)
        llm._rth_on_failed = record.answer_failed
        llm._rth_on_unsaid = record.model_unsaid        # GPT-Live: an answer its voice never said
        llm._rth_on_dropped = record.dropped            # drop_oldest: each drop of the oldest of the conversation
        llm._rth_on_answered = record.harness_answered  # every tool result gets an answer: the ones the harness asked for
        llm._rth_on_brain_usage, llm._rth_on_voice_seconds = record.brain_usage, record.voice_seconds     # GPT-Live's two

        async def run_tool(params) -> None:
            started = time.monotonic()
            if questions is not None and params.function_name == ask.TOOL_NAME:
                out = show_question(dict(params.arguments or {}))
            else:
                out = await executor.call(params.function_name, dict(params.arguments or {}),
                                          llm.rth_call_id(params.tool_call_id))
            if hasattr(llm, "rth_tool_ms"):
                llm.rth_tool_ms(params.tool_call_id, round((time.monotonic() - started) * 1000))
            if questions is None or params.function_name != ask.TOOL_NAME:
                out = await grown(out)
            await params.result_callback(out)

        # the tools its servers add during the call are offered before the result goes in, so the answer to it has them
        executor.grows = hasattr(llm, "rth_offer")          # Gemini Live takes a session's tools once, in its setup
        if questions is not None:
            executor.reserved.add(ask.TOOL_NAME)
        growing = asyncio.Lock()

        async def grown(out: dict) -> dict:
            async with growing:
                refreshed = await executor.refresh(llm.rth_fits if executor.grows else lambda more: True)
                if refreshed is None:
                    return out
                if refreshed.added and not await llm.rth_offer(refreshed.functions()):
                    executor.grows = False              # it does not take them: what it was set up with is what the call has
                    executor.withdraw(refreshed, "not offered: it could not be added to this conversation")
                return {**out, "tools": refreshed.note()}

        def show_question(args: dict) -> dict:
            """The model's question, on the caller's screen at once: the tool returns, and the call goes on."""
            try:
                item, replaced = questions.ask(args)
            except ask.Refused as r:
                return {"error": "refused", "detail": f"{ask.TOOL_NAME}: {r.detail}"}
            if replaced is not None:
                record.event({"type": "realtime.input_request.closed", "input_request_id": replaced["id"],
                              "reason": "replaced"})
            record.event({"type": "realtime.input_request", "item": item})
            return ask.tool_output(item)
        # a barge-in does not cancel a running tool (design §5.4): the provider answers the caller while the
        # call is open, and takes the late result afterwards; the result is always recorded
        llm.register_function(None, run_tool, cancel_on_interruption=False)

        reconnects = 0
        resumes = 0
        switching = asyncio.Lock()

        async def provider_dropped() -> None:
            """The provider's connection ended without the harness ending it (design §9 item 2): what was being
            said is cut off, and the call goes on on a new connection. The record holds the seam.

            - A provider that keeps the session for a new connection (Gemini Live's session resumption) is
              resumed on the same credential: the conversation is the provider's own, nothing is replayed, and
              nothing is released. Gemini closes a connection every ten minutes or so, so this is also how a
              long call goes on; it does not count as a replacement.
            - Otherwise the dropped connection is released at once (its meter stops), and a new one starts, on a
              fresh credential, from what was said so far. After MAX_PROVIDER_RECONNECTS replacements the call
              ends with reason `provider_closed`."""
            nonlocal reconnects, resumes
            async with switching:
                if end_reason:
                    return
                if hasattr(llm, "rth_show_unsaid"):
                    llm.rth_show_unsaid()               # the voice that had it is gone
                record.provider_lost()
                if llm._rth_resumable() and resumes < MAX_PROVIDER_RESUMES:
                    resumes += 1
                    try:
                        if await llm._rth_resume():
                            record.event({"type": "realtime.session.provider_reconnected", "resumed": True,
                                          "seeded_messages": 0})
                            return
                    except Exception:  # noqa: BLE001  # not resumed: replaced below, as any other drop
                        pass
                await release(opened[-1])
                if reconnects >= MAX_PROVIDER_RECONNECTS:
                    finish("provider_closed")
                    return
                reconnects += 1
                await replace_connection()

        async def replace_connection(**how) -> None:
            """A new provider connection, started from what was said so far; without one the call ends."""
            said = context_messages(list(history or []) + [dict(i) for t in record.turns for i in t.input + t.output])
            if not how.get("keep_brain"):
                room_from(said)                     # it holds what was said, and no tool's answer
            try:
                ok = await llm._rth_replace(said, **how)
            except Exception:  # noqa: BLE001  # no new connection (the mint refused): the call cannot go on
                ok = False
            if not ok:
                finish("provider_closed")
                return
            record.event({"type": "realtime.session.provider_reconnected", "seeded_messages": len(said)})

        async def new_voice() -> None:
            """GPT-Live: the voice still talks, unheard, after the caller cut it off, and would say what comes next only after
            all of that. A new one takes its place. It is the harness's own doing, so no drop is counted. Its connection is
            opened first: when there is none to be had (the mint refused one more), the voice there is goes on."""
            async with switching:
                if end_reason or not llm._rth_talking():
                    return
                old, had = opened[-1], len(opened)
                if not await llm._rth_prepare():
                    for c in opened[had:]:
                        await release(c)
                    del opened[had:]
                    return
                if end_reason:
                    await llm._rth_unprepare()
                    return
                await replace_connection(keep_brain=True)
                await release(old)
        llm._rth_dropped, llm._rth_new_voice = provider_dropped, new_voice

        def session_refused(message: str, param: str | None) -> None:
            """The provider refused the session's set-up (its instructions, tools or settings): the call ends with
            `session_refused`, and the record has the provider's reason."""
            if end_reason:
                return
            record.event({"type": "error", "error": {"type": "provider_error", "code": "session_refused",
                                                     "message": f"The model's provider refused the call's set-up: {message}",
                                                     "param": param}})
            finish("session_refused")
        if hasattr(llm, "_rth_refused"):
            llm._rth_refused = session_refused

        def brain_gone(status: int) -> None:
            """The brain model a GPT-Live call thinks with cannot be used (its provider's 401, 402, 403 or 404): the caller has
            been told, the call ends with `brain_refused`, and the record has the status. Never the provider's own words: a
            refused credential's can quote a part of it."""
            if end_reason:
                return
            record.event({"type": "error", "error": {"type": "provider_error", "code": "brain_refused", "param": "brain_model",
                                                     "message": f"The brain model cannot be used: its provider answered HTTP {status}."}})
            finish("brain_refused")
        if hasattr(llm, "_rth_brain_gone"):
            llm._rth_brain_gone = brain_gone

        def context_is_full(error: dict, dropping: bool = False) -> None:
            """The provider says the conversation is longer than the model can read, on a call that lets it drop none of it
            (when_context_is_full: end_call), or, `dropping`, on one that has nothing more it may drop (the placed context
            fills the model alone, or the answer asked for again after a drop was refused too): the call ends with
            `context_full`, the caller is told, and the record has the provider's words and its limit when they name one."""
            if end_reason:
                return
            record.context_full = context_full_record(error)
            why = ("nothing more of it can be dropped" if dropping else "this call drops none of it")
            record.event({"type": "error", "error": {
                "type": "provider_error", "code": "context_full", "param": None,
                "message": f"The conversation is longer than the model can read, and {why}: "
                           f"{record.context_full['message'] or record.context_full['code']}"}})
            finish("context_full")
        if harness.when_context_is_full == "end_call":
            llm._rth_context_full = context_is_full
        elif getattr(llm, "_rth_window", None) is not None:
            llm._rth_context_full = functools.partial(context_is_full, dropping=True)

        transport = device.transport(on_device_event, finish)
        user_agg, assistant_agg = LLMContextAggregatorPair(context)
        pipeline = Pipeline([transport.input(), gate, user_agg, llm, transport.output(), assistant_agg])
        recorder = _recorder_class()(record, interrupted=lambda: record.end_turn("cancelled") if record.current else None)
        worker = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE,
                                                                enable_metrics=True, enable_usage_metrics=True),
                                observers=[recorder], enable_rtvi=False, idle_timeout_secs=None)

        def publish_to_device(e: dict) -> None:
            if worker is not None:
                loop.create_task(worker.queue_frame(OutputTransportMessageUrgentFrame(message=e)))
        record_publish = record._publish

        def both(e: dict) -> None:
            record_publish(e)
            publish_to_device(e)
        record._publish = both

        async def deliver(name: str, text: str, arguments: str = "{}", task: dict | None = None, respond: bool = True) -> str:
            """A task's result, from the operator, into this call as a tool's data (rth_send_tool_result on either
            wire); the record keeps it as a tool result, never as the caller's words. It waits for the provider's
            connection while the call lasts, and goes again on a new one when the connection goes before the provider
            said it had it. NotReady once the call is over."""
            while True:
                if over.is_set():
                    raise NotReady
                try:
                    call_id = await llm.rth_send_tool_result(name, text, arguments, respond)
                    break
                except NotReady:
                    if over.is_set():
                        raise
                    await asyncio.sleep(0.1)
            record.tool_result(name, call_id, len(text), task, respond)
            return call_id

        budget = loop.call_later(harness.max_call_minutes * 60, finish, "budget")
        stop_watch = loop.create_task(_wait_and(ended, lambda: finish(end_reason[0] if end_reason else "hangup")))
        record.event({"type": "realtime.session.live", "session_id": record.session_id, "model": record.model,
                      "tools": [f["name"] for f in functions], "max_call_minutes": harness.max_call_minutes})
        if attach is not None:
            attach(deliver)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        try:
            await runner.run()
        finally:
            budget.cancel()
            stop_watch.cancel()
        if not end_reason:
            end_reason.append("provider_closed")
    except Exception as e:  # noqa: BLE001  # the call ends, and the record says why
        if not end_reason:
            end_reason.append("error")
        record.event({"type": "error", "error": {"type": "harness_error", "code": "call_failed",
                                                 "message": f"The call could not continue ({type(e).__name__})."}})
    finally:
        over.set()
        if attach is not None:
            attach(None)
        if typed_tasks:
            # each sees at once that the call is over, or ends when the provider says whether it had what it is sending
            _, pending = await asyncio.wait(set(typed_tasks), timeout=ITEM_ACK_S + 1)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        if llm is not None and hasattr(llm, "rth_held_audio_ms"):
            record.undelivered["audio_ms"] += round(llm.rth_held_audio_ms())
        if llm is not None and hasattr(llm, "rth_unanswered"):
            llm.rth_stop_guard()
            left = llm.rth_unanswered()
            if left:
                logs.line("WARNING", f"call.tool_result_unanswered sid={record.session_id} count={left}")
        if record.current is not None:
            record.end_turn("cancelled")
        for c in list(opened):
            await release(c)
        await executor.close()


async def _wait_and(event: asyncio.Event, then: Callable[[], None]) -> None:
    await event.wait()
    then()
