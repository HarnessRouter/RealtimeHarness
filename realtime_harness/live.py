"""GPT-Live: a voice model that speaks and listens, and hands the reasoning to a brain model.

A GPT-Live model (`gpt-live-1.1`, `gpt-live-1.2`) holds the conversation: it hears the caller, says a short line
of its own when a request needs work ("let me check"), and speaks the answer when it arrives. It has no tools. When
the caller asks for something that needs facts, a tool or careful thought, it hands the request over (client
delegation): the harness's brain model works it out with the harness's tools, its MCP servers (memory and plugins
among them), and what the brain wants said goes back for the voice to say in its own words.

Measured on Azure OpenAI (2026-12-19, gpt-live-1.1 and 1.2, a gpt-5.5 brain at low effort): the hand-over comes
0.7 to 1.0 s after the caller stops and names no task (the brain works from what the caller said since the last
one); the voice's own short line comes at about 1 s; its first words of the answer 0.55 to 0.85 s after the brain's
answer reaches it. The session's usage is reported in seconds, not tokens. The wire takes no typed turn from the
caller, so typed words go to the brain, and its answer is spoken (`rth_send_text`).

Pipecat's OpenAILiveLLMService and BackendLLMWorker do the wire and the hand-over. The harness adds what it adds to
every wire (call._seeded): a fresh credential for each connection, the session set up at once with the earlier
conversation, a drop that becomes a new connection seeded with what was said, the tools run by the harness's
executor, and the record.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import re
import secrets
import time
from typing import TYPE_CHECKING, Awaitable, Callable

import httpx

from . import logs

if TYPE_CHECKING:  # pragma: no cover
    from .credentials import Brain, Connection

LIVE_PREFIX = "gpt-live"
# what the voice is told besides the owner's instructions: it hands over what needs work, and speaks the answer
VOICE_NOTE = ("You have a backend that holds the tools and does the reasoning. Hand it any request that needs facts, a "
              "lookup, a tool or careful thought, tell the caller briefly that you are on it, and say its answer when "
              "it comes. While you wait, say only that you are on it, in their terms: never how the work is done, what "
              "you have so far, or what you cannot do yet. Never make up an answer the backend has not given. Your "
              "backend also has the whole conversation so far and all that was given to it for this call, and you may "
              "have only the latest part: when something is not here, hand the request over rather than say that you do "
              "not know it.")
# What a session may start with, as gpt-live-1.2 takes it (measured on Azure, 2026-12-20): 128 messages and 8,192 tokens
# (o200k_base) in all. The voice gets the latest of the conversation, filled to both (voice_start); the brain has all of it.
START_MESSAGES, START_TOKENS = 128, 8_192
# What each message is allowed besides its text: the provider counts some tokens of its own for one, and does not say how many.
MESSAGE_TOKENS = 8
# _count is exact, o200k_base's own count, once that tokenizer is loaded (load_tokenizer: the `tokens` extra, tiktoken).
# Without it, _count is an estimate that runs high on most text and at most 12% low (_tokens; against o200k_base: prose,
# JSON, code, ids, names, ten languages), and a start is filled to this share of START_TOKENS, so that it never holds more
# than a session takes.
ESTIMATE_SHARE = 0.88
_ENCODING = None                   # tiktoken's o200k_base, once loaded
_PIECE = re.compile(r"[A-Za-z]+|[0-9]{1,3}|[^\sA-Za-z0-9]|\n+|[ \t]{2,}")
GREETING = "Greet the caller now, briefly, as your instructions describe."
# how the brain works with the voice, in place of Pipecat's own: everything it writes is told to the caller. Pipecat's
# asks the brain to mark what the caller should hear, and a brain that leaves its answer unmarked (measured: gpt-5.5,
# 2026-12-19, twice in four hand-overs) has it kept from the caller; so nothing it answers is unmarked here, and it is
# told to write nothing the caller should not hear. Pipecat's also leaves small talk to the assistant; but gpt-live-1.2 hands
# every turn over, a lone "Hi there!" too (measured 2026-12-20), and what the brain leaves unsaid nobody says
BRAIN_PAIRING = ("You are the backend of a voice assistant on a call. The assistant talks with the caller and sends you "
                 "requests: the conversation so far, or words the caller typed. Do what needs your tools or careful "
                 "reasoning. Everything you write is told to the caller, in the assistant's own words, and the caller "
                 "waits for it: answer every request, one that needs no tool too (a greeting, thanks, small talk) in a "
                 "few friendly words, never with nothing. Write only the answer, a question you cannot go on without, "
                 "or news the caller should have now, as short plain spoken sentences, with no headings, lists, "
                 "Markdown or raw JSON. Never describe your steps or say that you are using a tool. While something you "
                 "started has not answered yet, write nothing about it, what you have so far, or what you cannot do yet: "
                 "write once it has answered. A request may arrive while you work on an earlier one: follow the latest, "
                 "and do not repeat work already done. A result "
                 "that came in by itself says whether the caller is told of it: answer what the request asks, and never recite a "
                 "result they did not ask for.")
# What comes before a result the operator put into the call, in the brain's conversation: whether the caller hears it. Without
# this the brain took the result for one it still had to give, and wrote it out whole behind its answer to the next question,
# which the voice has only when all of it is written (measured on Azure, 2026-12-20, gpt-6.1-sol at low effort: 1,300 tokens,
# over 9 s, for an answer of two sentences)
TOLD = "(The assistant is telling the caller this now. Do not say it again unless they ask.)\n"
NOT_TOLD = "(The caller has not been told this. It is for you to know when they ask about it.)\n"
# What is said outside a hand-over (the brain's answer to typed words, a task's result) goes to the voice as an
# instruction to say it. Measured on Azure (2026-12-19): commentary that answers no hand-over is spoken by
# gpt-live-1.1 and not by gpt-live-1.2, which keeps it as context; an instruction to say it is spoken by both at once,
# and starts no hand-over. A greeting as commentary is spoken by both, so the greeting stays commentary.
SAY_NOW = "Tell the caller now, in your own words: "
# words the caller typed are not answered yet after ANSWER_WAIT_S: the voice says this much, as it does by itself after a
# spoken request, so that they are not met with silence
ANSWER_WAIT_S = 3.0
ON_IT = "that you have what they typed and are on it. Say only that, in a few words: the answer is still to come."
# told to a voice the caller cut off that no new one could replace, before what it is to say next: by itself it went back to
# what it had been reading after the answer (measured on Azure, 2026-12-20)
CUT_OFF = "The caller has cut off what you were saying. It ends there: do not take it up again unless they ask."
# the session's word for a text that was still going in as the session closed: the harness closed it for a new voice
NOT_ALL_IN = "context_injection_incomplete"
# The voice may say nothing at all of an answer of the brain's that it took, a hand-over's as well as one to typed words, and
# the wire says only that it has it. Its first words come 0.55 to 0.85 s after (measured, above): FIRST_WORD_S, sooner than
# any, so that a word this soon from a voice that was talking already is still what it was saying before; FIRST_WORD_BY_S,
# later than any, so that an answer unsaid by then is given as text before anything else goes on; and UNSAID_S, over three
# times the slowest and as long as typed words wait (ANSWER_WAIT_S), after which it is given as text in any case
FIRST_WORD_S, FIRST_WORD_BY_S, UNSAID_S = 0.5, 1.0, 3.0
TALKING_S = 1.0                    # a voice whose last word is longer ago than this has stopped talking
USAGE_WAIT_S = 2.0                 # how long a call that ends waits for the voice's last count of its seconds
# How a provider says no to a text, when the brain's request fails: the status of a request it will not take, or, in a stream
# that had begun, words that say it is too long. Any other failure is not the text's, which stays in the conversation.
REFUSED_STATUS = (400, 413, 422)
# ... and the statuses that say the brain cannot be used at all (its credential, its account or the model's name): asking
# again would be refused again, so the call says so and ends. Every other failure leaves the call on, and the caller is told.
GONE_STATUS = (401, 402, 403, 404)
BRAIN_DOWN = "Something went wrong while working that out, so there is no answer yet. The caller can ask again."
BRAIN_GONE = "This call has to end now: the model it thinks with cannot be used. Another can be chosen in the agent's settings."
# A brain that says nothing for this long, in one request, has failed: it is asked once more, and then the caller is told. The
# client's own limit is ten minutes, and the caller is waiting on the line
BRAIN_SILENT_S = 60.0
BRAIN_RETRIES = 1
# ... and until then the caller is not left in silence: this much is said once the brain has worked on one request this long,
# and again as it is asked the second time
STILL_AFTER_S = 8.0
STILL_ON_IT = "Still working on that."
GONE_START_S, GONE_SAY_S = 5.0, 15.0        # how long the voice may take to begin saying that, and to say it, before the call ends
TOO_LONG = re.compile(r"context.?(window|length)|too (long|large)|maximum (context|length)", re.IGNORECASE)
LEFT_OUT = "(Left out: the model's provider would not take this text.)"


@dataclasses.dataclass(eq=False)
class Answer:
    """What the brain wants said, until the voice begins to say it."""
    text: str
    at: float | None = None        # when the voice was given it; None while it waits for a voice
    talking: bool = False          # the voice was saying something else then


def is_live(model: str) -> bool:
    return str(model or "").lower().startswith(LIVE_PREFIX)


def chunks(text: str) -> list[str]:
    """What the voice is told to say, whole, in pieces that each fit one append with SAY_NOW before it (the wire takes 500
    tokens), cut where Pipecat cuts its own: at the end of a sentence, else at a space. Counted in tokens, not characters: a
    language written without Latin letters takes about a token for each character, and a piece over the limit is refused."""
    from pipecat.services.openai.live.llm import MAX_CONTEXT_APPEND_TOKENS, _chunk_text, _estimated_tokens
    return _chunk_text(text, MAX_CONTEXT_APPEND_TOKENS - _estimated_tokens(SAY_NOW))


def callers_speak(languages: list[str]) -> str:
    """The harness's `languages` in words, for the voice and the brain alike ("" when it names none). The GPT-Live session
    has no field for a language (Pipecat's SessionConfig, and the wire refuses a field it does not know), so what the other
    wires take as the transcription's setting is an instruction here."""
    if not languages:
        return ""
    if len(languages) == 1:
        return f"The caller speaks {languages[0]}: take what they say as that language."
    return (f"The caller speaks one of these languages, the most likely first: {', '.join(languages)}. Take what they say "
            "as one of them.")


def brain_service(brain: "Brain", harness):
    """The brain's LLM service: the Responses API (`brain_api: responses`, the default), where a reasoning model takes
    tools and a reasoning effort together, or chat completions (`brain_api: chat`). Azure refuses function tools with a
    reasoning effort on chat completions for a reasoning model (measured on gpt-6.1, 2026-10-19), so a brain that must
    reason and call tools runs on Responses. Nothing is stored at the provider (Pipecat sends store false)."""
    system = "\n\n".join(p for p in ((harness.instructions or "").strip(), callers_speak(harness.languages)) if p) or None
    # an operator's per-call brain says how it is asked and how much it reasons (credentials.Brain), over the harness's
    api = getattr(brain, "api", "") or getattr(harness, "brain_api", "responses")
    if api == "chat":
        from pipecat.services.openai.llm import OpenAILLMService
        return _bounded(OpenAILLMService(
            api_key=brain.api_key, base_url=brain.base_url, default_headers=brain.headers or None,
            settings=OpenAILLMService.Settings(model=brain.model, system_instruction=system)))
    from pipecat.services.openai.responses.llm import OpenAIResponsesHttpLLMService, OpenAIResponsesReasoningConfig
    effort = brain.reasoning_effort if getattr(brain, "reasoning_effort", None) is not None \
        else getattr(harness, "brain_reasoning_effort", "low")
    settings = OpenAIResponsesHttpLLMService.Settings(model=brain.model, system_instruction=system)
    if effort:
        settings.reasoning = OpenAIResponsesReasoningConfig(effort=effort)
    return _bounded(OpenAIResponsesHttpLLMService(api_key=brain.api_key, base_url=brain.base_url,
                                                  default_headers=brain.headers or None, settings=settings))


def _bounded(service):
    """The brain's service with its provider's client held to BRAIN_SILENT_S and BRAIN_RETRIES: a refusal for now (429, 5xx) and
    a silence are asked again so often and no more."""
    service._client = service._client.with_options(timeout=httpx.Timeout(BRAIN_SILENT_S, connect=10.0), max_retries=BRAIN_RETRIES)
    return service


def _tokens(piece: str) -> int:
    """About how many tokens one _PIECE of a text is."""
    if piece[0].isascii():
        return 1 + (len(piece) - 1) // 6 if piece[0].isalpha() else 1
    return 3 if piece[0] > "\uffff" else 1


def load_tokenizer() -> bool:
    """Load o200k_base, so that _count is exact: True once it is. It needs the `tokens` extra (tiktoken), which reads the
    encoding from its cache or fetches it once, so the server calls this off its event loop as it starts (cli.py). Without
    it, False, and _count stays the estimate."""
    global _ENCODING
    if _ENCODING is None:
        try:
            import tiktoken
            _ENCODING = tiktoken.get_encoding("o200k_base")
        except Exception:  # noqa: BLE001  # not installed, or its data cannot be had: the estimate is used
            return False
    return True


def counted_exactly() -> bool:
    return _ENCODING is not None


def _count(text: str) -> int:
    """How many o200k_base tokens `text` is: exact once the tokenizer is loaded, else the estimate (_tokens)."""
    if _ENCODING is not None:
        return len(_ENCODING.encode_ordinary(text))
    return sum(_tokens(p.group()) for p in _PIECE.finditer(text))


def start_tokens() -> int:
    """How many tokens a voice's start is filled to: all START_TOKENS counted exactly, ESTIMATE_SHARE of them by the estimate."""
    return START_TOKENS if _ENCODING is not None else int(START_TOKENS * ESTIMATE_SHARE)


def _latest(text: str, room: int) -> str:
    """The latest part of `text` that `room` tokens hold, beginning where a token of it begins (a run of letters, by the
    estimate, where its tokens would): what comes before it and the part join back to `text`, and nothing is changed or
    left out of either. A part never begins in the middle of a character, and a text without a space is split as any other."""
    if room <= 0 or not text:
        return ""
    if _count(text) <= room:
        return text
    enc = _ENCODING
    if enc is not None:
        data = text.encode("utf-8")
        starts, at = [], 0
        for t in enc.encode_ordinary(text):
            if (data[at] & 0xC0) != 0x80:           # a token that begins a character, not one inside it
                starts.append(at)
            at += len(enc.decode_single_token_bytes(t))
        # A part is counted again on its own, and can come out at more tokens than it had inside the whole (a long run
        # of one letter does): the earliest start whose part fits, found by halving.
        lo, hi, best = 0, len(starts), ""
        while lo < hi:
            mid = (lo + hi) // 2
            part = data[starts[mid]:].decode("utf-8")
            if _count(part) <= room:
                best, hi = part, mid
            else:
                lo = mid + 1
        return best
    left, start = room, len(text)
    for p in reversed(list(_PIECE.finditer(text))):
        cost = _tokens(p.group())
        if cost <= left:
            left, start = left - cost, p.start()
            continue
        if p.group()[0].isascii() and p.group()[0].isalpha() and left > 0:
            start = p.end() - 6 * left                  # the latest letters of the run that `left` tokens are (_tokens)
        break
    return text[start:]


def voice_start(messages: list[dict], items: int = START_MESSAGES, tokens: int | None = None) -> list[dict]:
    """What a voice starts with of `messages` (what each side said, oldest first): the latest of them, each whole, filled to
    a session's start (`items` messages, `tokens` tokens: START_MESSAGES and start_tokens()); then, of the one before them
    that it holds only in part, its latest part, split from the rest where a token begins (_latest). What does not fit
    stays with the brain, which has all of it."""
    room = start_tokens() if tokens is None else tokens
    kept: list[dict] = []
    for m in reversed(messages):
        if len(kept) >= items:
            break
        size = MESSAGE_TOKENS + _count(m["content"])
        if size <= room:
            kept.append(m)
            room -= size
            continue
        part = _latest(m["content"], room - MESSAGE_TOKENS)
        if part:
            kept.append({**m, "content": part})
        break
    return kept[::-1]


def live_service(connections: "Callable[[], Awaitable[Connection]]", first: "Connection", harness, functions: list[dict],
                 instructions: str | None, earlier: list[dict], greet: bool, brain: "Brain"):
    """The GPT-Live service for one call, with its brain, and the context the call's aggregators share."""
    from pipecat.frames.frames import LLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
    from pipecat.services.openai.live import events as ev
    from pipecat.workers.llm.backend_llm_worker import BackendError, BackendOutput
    from pipecat.services.openai.live.llm import ClientDelegation, OpenAILiveLLMService, OpenAILiveLLMSettings
    from pipecat.utils.errors import extract_http_status_code
    from pipecat.workers.llm.backend_llm_worker import BackendLLMWorker
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.exceptions import ConnectionClosed

    from .call import HeldAudio, NotReady, hold_until, tools_schema
    from .tools import CHAT_MOST_TOOLS, appends_tools, replaces_tools, tools_item

    tools = tools_schema(functions)
    from pipecat.frames.frames import LLMMessagesAppendFrame

    from . import window as window_
    from .call import context_full, context_full_record

    said = [dict(m) for m in earlier]
    # the brain: the owner's instructions, the tools, and how it works with the voice (BRAIN_PAIRING). The line a
    # realtime model gets about speaking before a tool (call.call_instructions) is the voice's to follow, not the brain's
    brain_llm = brain_service(brain, harness)
    # drop_oldest: the brain's input is the harness's to build (its whole conversation, sent whole on every request), so the
    # oldest of it is taken out before a request that would pass the window less the reserve, never the messages the call
    # was placed with, which are its first (window.BrainWindow). The voice has no such control: its provider keeps its own
    # context, and the wire has no way to take anything out of it
    trim = (window_.BrainWindow(harness.context_window_tokens, harness.context_reserve_percent,
                                harness.context_target_percent, placed=len(said),
                                base=window_.count(harness.instructions or "") + window_.count(BRAIN_PAIRING)
                                + window_.count(json.dumps(functions, default=str)))
            if harness.when_context_is_full == "drop_oldest" else None)
    # a request refused for a full context is asked again once, after a drop; and whether the one under way failed
    refit = {"again": False, "failed": False, "gone": None, "told": False}

    # the tools added as the call went: all the brain has now; the items that added them; whether its provider takes such an
    # item (else all of them go in `tools`), and whether it has taken a request with the added ones, either way
    chat = (getattr(brain, "api", "") or getattr(harness, "brain_api", "responses")) == "chat"
    grown = {"all": list(functions), "items": [], "appends": not chat and appends_tools(brain),
             "asked": False, "known": False}

    async def told(output):
        # what the brain answers is for the caller; only its reasoning summaries are kept from them
        return output if output.is_thought else dataclasses.replace(output, prefers_spoken=True)
    worker = BackendLLMWorker(llm=brain_llm, context=LLMContext(list(said), tools) if tools else LLMContext(list(said)),
                              name=f"rth-brain-{secrets.token_hex(6)}", pairing_instruction=BRAIN_PAIRING,
                              transform_output=told)

    # what was put into the brain's conversation and no answered request has held yet, by an id of its own: the tool ("" for
    # the caller's typed words) and the text; and the ones the request being answered holds
    given: dict[str, tuple[str, str]] = {}
    held: list[str] = []

    def brain_knows(call_id: str, name: str, arguments: str, text: str, told: bool) -> None:
        """Data the operator put into the call, in the brain's conversation as a tool's: a call of `name` and its output,
        never a message of the caller's or an instruction, with whether the caller is `told` it. Nothing runs on it; the
        brain has it in its next request."""
        given[call_id] = (name, text)
        worker.context.add_messages([
            {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function",
                                                                   "function": {"name": name, "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": call_id, "content": (TOLD if told else NOT_TOLD) + text}])

    def without(ctx, positions: list[int]) -> None:
        """Takes the messages at `positions` out of the brain's conversation (`ctx`, the worker's own, changed in place)."""
        ctx.set_messages(window_.take_out(ctx.messages, positions))
        # the worker keeps where a request held for the current step lands, as a position in this conversation: it moves
        # back by what was taken out before it, or it would wait on a message that is not coming and run the model again
        waiting = getattr(worker, "_request_awaiting_run", None)
        if waiting is not None:
            worker._request_awaiting_run = waiting - sum(1 for k in positions if k < waiting)

    def brain_dropped(ctx, trigger: str, positions: list[int], freed: int) -> None:
        """Takes the oldest out of the brain's conversation, and says so in the record and the log."""
        without(ctx, positions)
        if llm._rth_room is not None:
            llm._rth_room.freed(freed)
        entry = window_.dropped(trigger, "brain", len(positions), freed, trim, trim.read, trim.estimate(ctx.messages),
                                trim.placed)
        logs.line("INFO", window_.log_line(llm._rth_sid, entry))
        if llm._rth_on_dropped is not None:
            llm._rth_on_dropped(entry)

    @brain_llm.event_handler("on_before_process_frame")
    async def brain_asked(_llm, frame):
        if isinstance(frame, LLMContextFrame):
            # The worker's own handler, registered before this one, has read the conversation's length for the request it
            # holds; taking the oldest out after it leaves that in order
            if trim is not None:
                positions, freed = trim.before(frame.context.messages)
                if positions:
                    brain_dropped(frame.context, "proactive", positions, freed)
                trim.asked(frame.context.messages)
            if llm._rth_room is not None:
                llm._rth_room.asked()
            refit["failed"] = False
            grown["asked"] = bool(grown["items"])       # this request has the tools added so far
            held[:] = given
            llm._rth_still(True)

    @brain_llm.event_handler("on_after_process_frame")
    async def brain_answered(_llm, frame):
        if isinstance(frame, LLMContextFrame):      # without an error: the provider took what was new in it
            llm._rth_still(False)
            if not refit["failed"]:
                refit["again"] = False
                if grown["asked"] and not grown["known"]:
                    grown["known"] = True
                    if not grown["appends"]:
                        replaces_tools(brain.base_url, brain.model)
            for key in held:
                given.pop(key, None)
            held.clear()

    push_error_frame = brain_llm.push_error_frame

    async def ask_again() -> None:
        """The request that was refused, asked again as the worker asks for one of its own: counted as pending until the
        conversation has it, so the worker is never seen idle between the refusal and the request asked again (the voice
        would be told the brain is done)."""
        worker._requests_pending += 1
        await worker.queue_frame(LLMMessagesAppendFrame(messages=[], run_llm=True))

    async def brain_failed(error, **kw):
        """A request of the brain's that failed. One the provider would not take would be refused again with every question
        after it: the texts new in it are left out of the conversation, and whoever gave them is told why
        (CallRecord.refused). After any other failure they stay."""
        status = extract_http_status_code(error.exception) if error.exception is not None else None
        body = getattr(error.exception, "body", None)
        why = str((body.get("message") if isinstance(body, dict) else None) or error.error)
        refit["failed"], refit["told"] = True, False
        refit["gone"] = status if status in GONE_STATUS else None
        code = body.get("code") if isinstance(body, dict) else None
        if (trim is not None and not refit["again"] and (status in REFUSED_STATUS or error.exception is None)
                and (TOO_LONG.search(why) or context_full({"code": code, "message": why}))):
            # drop_oldest: the brain's conversation is too long for it. The oldest of it goes, and the same request is asked
            # again, once, with all that was new in it; nothing is left out and nobody is told of a failure
            positions, freed = trim.refused(worker.context.messages, context_full_record({"message": why}).get("limit_tokens"))
            logs.line("WARNING", f"call.context_full sid={llm._rth_sid} code={logs.code(code)} context=brain")
            if positions:
                brain_dropped(worker.context, "refused", positions, freed)
                refit["again"] = True
                held.clear()                    # what was new in it is new still, for the request asked again
                await ask_again()
                return
        if (grown["asked"] and grown["appends"] and not grown["known"] and status in REFUSED_STATUS
                and not TOO_LONG.search(why) and not context_full({"code": code, "message": why})):
            # it does not take the added tools as an item of its input: the same request, with all of them in `tools`
            logs.line("WARNING", f"call.tools_replaced sid={llm._rth_sid} status={status} code={logs.code(code)}")
            grown["appends"] = False
            at = [k for k, m in enumerate(worker.context.messages) if any(m is i for i in grown["items"])]
            without(worker.context, at)
            worker.context.set_tools(tools_schema(grown["all"]))
            held.clear()
            await ask_again()
            return
        new = [k for k in held if k in given]
        if new and (status in REFUSED_STATUS or (error.exception is None and TOO_LONG.search(error.error))):
            refit["told"] = llm._rth_on_refused is not None
            for key in new:
                name, text = given.pop(key)
                for m in worker.context.messages:
                    if not isinstance(m, dict):
                        continue
                    if m.get("tool_call_id") == key or (not name and m.get("role") == "user" and m.get("content") == text):
                        m["content"] = LEFT_OUT
                if llm._rth_on_refused is not None:
                    llm._rth_on_refused(why, key if name else None, name)
        held.clear()
        await push_error_frame(error, **kw)
    brain_llm.push_error_frame = brain_failed

    voice = "\n\n".join(p for p in ((harness.instructions or "").strip(), callers_speak(harness.languages), VOICE_NOTE) if p)
    start = said + ([{"role": "developer", "content": GREETING}] if greet else [])

    # an item's pieces given to the voice, by event id: its call_id and tool, and the piece itself when it is data to know
    pieces: dict[str, tuple[tuple[str, str], str | None]] = {}

    class Live(OpenAILiveLLMService):
        _rth_seed: list[dict] | None = start       # what the next session starts from (None: the shared context)
        _rth_dropped = None
        _rth_on_greet = None
        _rth_greet = greet
        _rth_on_refused = None                     # (why, call_id, tool): a text the provider would not take (CallRecord.refused)
        _rth_on_dropped = None                     # drop_oldest: told each drop of the brain's oldest (CallRecord.dropped)
        _rth_refused = None                        # (message, param): the provider refused the session's own set-up (call._seeded)
        _rth_on_unsaid = None                      # (text): an answer the voice never said (CallRecord.model_unsaid)
        _rth_room = None                           # what the brain's conversation has left for tools' answers (room.Room)
        _rth_on_brain_usage = None                 # (tokens, model): one response of the brain (CallRecord.brain_usage)
        _rth_on_voice_seconds = None               # (seconds): that much more of the voice (CallRecord.voice_seconds)
        _rth_seconds = 0.0                         # what this connection's session has reported so far
        _rth_sid = "-"                             # the call's session id, for the log (logs.py: sizes and codes only)
        _rth_over = None                           # run_call's: set once the call is over; a wait for the session ends with it
        _rth_audio = None                          # the caller's audio held while no session can hear it (call.HeldAudio)

        async def _send_user_audio(self, frame):
            # Pipecat drops what the caller says until the session has started, at the call's start and while a new voice
            # takes the old one's place: it is held instead, and the session has it as soon as it has started
            if self._rth_audio is None:
                self._rth_audio = HeldAudio()
            over = self._rth_over is not None and self._rth_over.is_set()
            closing = self._disconnecting and not self._rth_replacing          # the call's end: nothing to hold it for
            if not over and not closing and (not self._session_started or self._websocket is None or self._rth_replacing
                                             or self._rth_audio.busy()):
                self._rth_audio.hold(frame)
                return
            await super()._send_user_audio(frame)

        def rth_held_audio_ms(self) -> float:
            return self._rth_audio.lost_ms() if self._rth_audio is not None else 0.0

        _rth_started_with = None                   # (messages in the voice's start, of how many, one in part) for the log

        def rth_fits(self, more: list[dict]) -> bool:
            """Whether the brain has room for these tools too: its provider's own limit on how many, and its window."""
            if chat and len(grown["all"]) + len(more) > CHAT_MOST_TOOLS:
                return False
            return trim is None or window_.has_room(trim.tokens, trim.estimate(worker.context.messages),
                                                    [json.dumps(more, default=str)])

        async def rth_offer(self, more: list[dict]) -> bool:
            """Adds tools to the brain's conversation, from its next request on: as an item of its input, which leaves all its
            provider has cached as it was, or in `tools` where the provider takes no such item. The voice has no tools."""
            grown["all"] += more
            if grown["appends"]:
                item = LLMSpecificMessage(llm="openai_responses", message=tools_item(more))
                grown["items"].append(item)
                worker.context.add_message(item)
            else:
                worker.context.set_tools(tools_schema(grown["all"]))
                if trim is not None:
                    trim.base += window_.count(json.dumps(more, default=str))       # until the next read says better
            return True

        async def send_client_event(self, event):
            if isinstance(event, ev.SessionStartEvent):
                s = event.session
                items = s.input or []
                said = "".join(getattr(c, "text", "") or "" for i in items for c in (i.content or []))
                kind = getattr(s.delegation, "type", None) or "client"
                started, self._rth_started_with = self._rth_started_with, None
                logs.line("INFO", f"call.sent sid={self._rth_sid} event=session.start {logs.size(s.instructions, 'instructions')} "
                                  f"input_items={len(items)} {logs.size(said, 'input')} delegation={logs.code(kind)}"
                                  + (f" voice_start_messages={started[0]} of {started[1]} in_part={started[2]}"
                                     f" count={'exact' if counted_exactly() else 'estimate'}" if started else ""))
            await super().send_client_event(event)

        def register_function(self, function_name, handler, *args, **kwargs):
            # the voice has no tools: the brain runs them (client delegation)
            return brain_llm.register_function(function_name, handler, *args, **kwargs)

        async def _connect(self):
            await self._attach_backend()
            if self._websocket:
                return
            try:
                ready, self._rth_next = self._rth_next, None
                self._websocket = ready or await self._rth_open()
            except Exception as e:  # noqa: BLE001  # no connection: the call ends, and says so without the cause's text
                self._websocket = None
                await self.push_error(error_msg=f"The provider could not be reached ({type(e).__name__}).",
                                      force_treat_as_permanent=True)
                return
            self._receive_task = self.create_task(self._receive_task_handler())
            # The session is set up at once: GPT-Live hears nothing until it has started, and Pipecat would start it
            # only with the aggregators' first context, which comes after the caller's first words.
            if self._context is None:
                self._context = self._rth_context
            self._needs_session_config = True
            await self._send_session_config()

        _rth_next = None                    # a connection that is open already, for the voice that takes this one's place

        async def _rth_open(self):
            """A connection to the provider, on a fresh credential."""
            conn = await connections()
            self.base_url = conn.url
            return await websocket_connect(uri=conn.url, additional_headers=dict(conn.headers), max_size=None)

        async def _rth_prepare(self) -> bool:
            """The connection for a new voice, opened while the old one goes on: False when there is none to be had."""
            try:
                self._rth_next = await self._rth_open()
            except Exception:  # noqa: BLE001  # the mint refused, or no socket: the voice there is goes on
                return False
            return True

        async def _rth_unprepare(self) -> None:
            """The call ended while that connection was being opened: nothing will be said on it."""
            ready, self._rth_next = self._rth_next, None
            if ready is not None:
                await ready.close()

        async def _send_session_config(self):
            seed, self._rth_seed = self._rth_seed, None
            if seed is None:
                await super()._send_session_config()
                return
            shared = self._context
            ask = seed[-1:] if seed and seed[-1]["role"] == "developer" else []       # GREETING: no message of the conversation
            said = seed[:len(seed) - len(ask)]
            start = await asyncio.to_thread(voice_start, said)        # counting a long conversation takes a moment
            in_part = int(bool(start) and start[0]["content"] != said[len(said) - len(start)]["content"])
            self._rth_started_with = (len(start), len(said), in_part)
            self._context = LLMContext(start + ask)
            try:
                await super()._send_session_config()
            finally:
                self._context = shared

        async def _open_turn(self, role: str):
            if role != "user":
                # what the caller said so far is the turn's input before the voice speaks: Pipecat closes the caller's
                # turn only after a gap in their words, so the voice's first line ("let me check") came first
                await self._close_turn("user")
            await super()._open_turn(role)

        async def _handle_evt_session_started(self, evt):
            greeting = bool(self._opening_instruction)
            logs.line("INFO", f"call.accepted sid={self._rth_sid} event=session.started")
            await super()._handle_evt_session_started(evt)
            if self._rth_audio is not None and self._rth_audio.frames:
                await self._rth_audio.flush(super()._send_user_audio)       # what the caller said while it was starting
            again, self._rth_again = self._rth_again, []
            for result, chunk in again:
                await self._rth_piece(ev.SessionThinkingAppendEvent(delegation_id=None, content=chunk), result, chunk)
            if greeting and self._rth_greet:
                self._rth_greet = False                  # a replacement connection does not greet again
                if self._rth_on_greet is not None:
                    self._rth_on_greet()

        async def _receive_task_handler(self):
            # Pipecat ends the call when the socket closes; here a close the harness did not ask for is a drop, and
            # the call goes on on a new connection (call.run_call's provider_dropped)
            try:
                async for message in self._websocket:
                    try:
                        evt = ev.parse_server_event(message)
                    except ValueError:
                        continue
                    await self._handle_server_event(evt)
            except ConnectionClosed:
                pass
            except Exception:  # noqa: BLE001  # the provider's connection failed: the same as it closing
                pass
            if not self._disconnecting and not self._rth_leaving and self._rth_dropped is not None:
                asyncio.get_running_loop().create_task(self._rth_dropped())

        async def _on_backend_event(self, event):
            """A failure of the brain's is told to the caller whichever way they asked. Pipecat says one only for a spoken
            question (a hand-over): words the caller typed have none, and were met with silence. A brain that cannot be
            used at all ends the call once the voice has said so."""
            if not isinstance(event, BackendError):
                if (isinstance(event, BackendOutput) and event.text and event.prefers_spoken
                        and (self._rth_resume or not self._rth_quiet)):          # else the caller stopped it: it is not said
                    self._rth_unsaid.append(Answer(event.text))
                await super()._on_backend_event(event)
                return
            current, gone = self._current_delegation, refit["gone"]
            logs.line("WARNING", f"call.brain_failed sid={self._rth_sid} status={gone or 'other'}")
            # a typed text the provider would not take is told of where it was typed, in the provider's words (_rth_on_refused)
            if self._rth_ending or (current is None and refit["told"]):
                return
            self._rth_ending = bool(gone)
            await self._send_context_append(current.id if current else None, BRAIN_GONE if gone else BRAIN_DOWN, spoken=True)
            if current is not None:
                await self._finish_delegation()
            if gone:
                self.create_task(self._rth_end_unthinking(gone), "rth-brain-gone")

        _rth_waiting: "asyncio.Task | None" = None      # says that the brain is still at it, while one request of its is out

        def _rth_still(self, asked: bool) -> None:
            if self._rth_waiting is not None:
                self._rth_waiting.cancel()
                self._rth_waiting = None
            if asked:
                self._rth_waiting = asyncio.get_running_loop().create_task(self._rth_say_still())

        async def _rth_say_still(self) -> None:
            for wait in (STILL_AFTER_S, max(BRAIN_SILENT_S - STILL_AFTER_S, 0.0)):
                await asyncio.sleep(wait)
                if self._disconnecting or self._rth_ending or not worker.working:
                    return
                if not self._rth_quiet and not self._rth_talking():
                    current = self._current_delegation
                    await self._send_context_append(current.id if current else None, STILL_ON_IT, spoken=True)

        _rth_ending = False                     # the brain cannot be used: the voice says so, and the call ends
        _rth_brain_gone = None                  # (status): ends the call for it (call.py)

        async def _rth_end_unthinking(self, status: int) -> None:
            began = time.monotonic()
            while time.monotonic() - began < GONE_START_S and not self._rth_talking():
                await asyncio.sleep(0.1)
            while time.monotonic() - began < GONE_START_S + GONE_SAY_S and self._rth_talking():
                await asyncio.sleep(0.1)
            if self._rth_brain_gone is not None:
                self._rth_brain_gone(status)

        async def _send_context_append(self, delegation_id, text: str, *, spoken: bool, result: tuple[str, str] | None = None):
            if spoken:
                self._rth_unanswered = None       # something is said: no line to bridge the wait
            if spoken and self._rth_quiet:
                if not self._rth_resume:
                    return                        # the answer the caller stopped, come late: it is not said
                if await self._rth_make_way():
                    delegation_id = None                        # the hand-over it was for went with the voice before it
                elif self._rth_talking():
                    await self.send_client_event(ev.SessionInstructionsAppendEvent(delegation_id=None, content=CUT_OFF))
                self._rth_quiet = self._rth_resume = False      # what the caller asked next: the voice is heard again
            if self._rth_replacing and await self._rth_ready():
                delegation_id = None                            # as above: its hand-over went with the voice before it
            if spoken:
                self._rth_giving()
            if delegation_id is not None or text == GREETING or (not spoken and result is None):
                await super()._send_context_append(delegation_id, text, spoken=spoken)
                return
            for chunk in chunks(text):
                piece = (ev.SessionInstructionsAppendEvent(delegation_id=None, content=SAY_NOW + chunk) if spoken else
                         ev.SessionThinkingAppendEvent(delegation_id=None, content=chunk))
                await self._rth_piece(piece, result, None if spoken else chunk)

        _rth_unsaid: list[Answer] = []          # the brain's answers the voice has not begun to say
        _rth_shown = False                      # one was given as text: what the voice says next, by itself, is that one, late
        _rth_late_at: float | None = None       # when it last said a word of that

        def _rth_giving(self) -> None:
            """The voice is given something to say now: from here an answer in it has UNSAID_S to begin."""
            loop = asyncio.get_running_loop()
            self.rth_show_unsaid(FIRST_WORD_BY_S)
            self._rth_shown = False
            for a in self._rth_unsaid:
                if a.at is None:
                    a.at, a.talking = loop.time(), self._rth_talking()
                    loop.call_later(UNSAID_S, self.rth_show_unsaid, UNSAID_S - 0.05)       # a loop's clock may be coarse

        def rth_show_unsaid(self, after: float | None = None) -> None:
            """The answers the voice was given `after` seconds ago or more and has not begun to say (None: every one, given or
            not) go to the caller, and into the record, as text."""
            now = asyncio.get_running_loop().time()
            due = [a for a in self._rth_unsaid if after is None or (a.at is not None and now - a.at >= after)]
            if not due:
                return
            self._rth_unsaid = [a for a in self._rth_unsaid if a not in due]
            self._rth_shown, self._rth_late_at = True, None
            logs.line("WARNING", f"call.answer_unsaid sid={self._rth_sid} count={len(due)}")
            if self._rth_on_unsaid is not None:
                self._rth_on_unsaid("\n\n".join(a.text for a in due))

        _rth_again: list[tuple[tuple[str, str], str]] = []      # data the closing session had not taken in: the next one has it

        async def _rth_piece(self, piece, result: tuple[str, str] | None, data: str | None) -> None:
            if result is not None:
                pieces[piece.event_id] = result, data
            await self.send_client_event(piece)

        async def _handle_evt_error(self, evt):
            result, data = pieces.pop(evt.client_event_id or evt.error.client_event_id or "", (None, None))
            if evt.error.code == NOT_ALL_IN:
                # nobody refused it: the harness closed the session for a new voice. What was to be said was cut off by the
                # caller, and data to know goes to the new voice
                if data is not None:
                    self._rth_again = [*self._rth_again, (result, data)]
                return
            if result is not None and self._rth_on_refused is not None:      # the voice does not have this piece of it
                self._rth_on_refused(str(evt.error.message or evt.error.code), *result)
            setup = not self._session_started_on_connection and evt.error.type == "invalid_request_error"
            what = ("call.refused" if setup or str(evt.error.param or "").startswith("session.")
                    else "call.item_refused" if result is not None else "call.provider_error")
            logs.line("WARNING", f"{what} sid={self._rth_sid} code={logs.code(evt.error.code)} param={logs.code(evt.error.param)}")
            if (setup or str(evt.error.param or "").startswith("session.")) and self._rth_refused is not None:
                # session.start refused: its instructions or settings, which a new connection would only have refused
                # again. The call ends and says why, as on the OpenAI wire.
                self._rth_refused(str(evt.error.message or evt.error.code or ""), evt.error.param)
                return
            await super()._handle_evt_error(evt)

        async def _report_usage(self, usage):
            """The voice's seconds, as the wire counts them: each report is the session's total so far."""
            more, self._rth_seconds = (usage.seconds or 0.0) - self._rth_seconds, max(usage.seconds or 0.0, self._rth_seconds)
            if more > 0 and self._rth_on_voice_seconds is not None:
                self._rth_on_voice_seconds(more)

        async def cancel(self, frame):
            """The call is over. The session is closed in the wire's own way first, because its answer is the voice's
            last count; Pipecat only drops the connection here, and the seconds since the last report were lost."""
            self._rth_unanswered = None
            self.rth_show_unsaid()                # nothing more will be said
            await self._rth_unprepare()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._close_session(), USAGE_WAIT_S)
            await super().cancel(frame)

        def rth_busy(self) -> bool:
            """Still on the turn: a hand-over the brain has not finished, the brain at work on typed words, an answer the
            voice has not begun to say, or the voice mid-sentence. The voice says its short line and goes quiet while the
            brain works, and the record keeps the turn open until the answer has been said (CallRecord.held)."""
            return (self._current_delegation is not None or bool(self._queued_delegations) or worker.working
                    or bool(self._rth_unsaid) or self._assistant_turn.open)

        def _rth_resumable(self) -> bool:
            return False                      # a GPT-Live session is not resumed on a new connection: it is replaced

        def rth_call_id(self, tool_call_id) -> str | None:
            """The brain's own id for a function call."""
            return tool_call_id or None

        async def _rth_replace(self, messages: list[dict], keep_brain: bool = False) -> bool:
            """A new session, on a fresh credential, started from `messages` (what each side said). With `keep_brain` only
            the voice is new (run_call's new_voice): the brain stays at its work, with what it has not been told yet of the
            call, and the old session, still open, is closed in the wire's own way, for its last count of seconds."""
            self._rth_replacing = True
            try:
                return await self._rth_swap(messages, keep_brain)
            finally:
                self._rth_replacing = False

        async def _rth_swap(self, messages: list[dict], keep_brain: bool) -> bool:
            await self._close_open_turns()
            untold = list(self._transcript_fragments), self._delegated_before
            self._rth_leaving = keep_brain
            try:
                if keep_brain:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._close_session(), USAGE_WAIT_S)
                await self._disconnect()
            finally:
                self._rth_leaving = False
            if keep_brain:
                self._transcript_fragments[:], self._delegated_before = untold
            self._rth_seed, self._rth_seconds, self._rth_word_at = list(messages), 0.0, None
            await self._connect()
            return self._websocket is not None

        _rth_leaving = False                # the voice is being replaced, and the brain is not
        # from before the old session is closed until the new one has been opened: what comes to be said meanwhile waits for
        # the new voice (_rth_ready). Written to the closing connection it was lost, and a closed one ended the call
        _rth_replacing = False
        _rth_word_at = None                 # when the voice's last word came, heard or not
        _rth_new_voice = None               # run_call's: a new voice in place of one that talks on

        async def _rth_make_way(self) -> bool:
            """A new voice in place of one that talks on, unheard: whether there is one. One that is on its way already is
            waited for."""
            if self._rth_replacing:
                return await self._rth_ready()
            before = self._websocket
            if self._rth_new_voice is not None and await self._rth_talks_on():
                await self._rth_new_voice()
                await self._rth_ready()
            return self._websocket is not before

        def _rth_talking(self) -> bool:
            return self._rth_word_at is not None and asyncio.get_running_loop().time() - self._rth_word_at < TALKING_S

        async def _rth_talks_on(self) -> bool:
            """Whether the voice is still at it: True at its next word, False once none has come for TALKING_S."""
            last = self._rth_word_at
            while self._rth_talking():
                if self._rth_word_at != last:
                    return True
                await asyncio.sleep(0.05)
            return False

        async def _detach_backend(self):
            if not self._rth_leaving:
                await super()._detach_backend()

        # the caller pressed Stop (rth_cancel_response): the voice is silent until they speak, or until the answer to
        # what they typed next (or a new result) is said (_rth_resume)
        _rth_quiet = False
        _rth_resume = False

        async def rth_cancel_response(self, typed: bool = False) -> None:
            """The voice is cut off, by the device's Stop or by words the caller typed. The GPT-Live wire has no cancel, so
            the harness stops the voice itself. Its audio goes on
            as silence of the same length, so the stream keeps its pace. Its words are dropped, and its turn closes where
            the caller stopped it. This lasts until the caller speaks, or until the answer to what they type next is said,
            or a new result: the rest of the stopped answer, still coming from the voice in the meantime, is not heard
            (measured on Azure: its last word came 4 s after Stop). The voice would say that next answer only once it is
            through with the stopped one (over 35 s into a long result, measured on gpt-live-1.2): while it still talks, a new
            voice takes its place, at once for typed words (rth_send_text), else when there is something to say
            (_send_context_append). An answer to the stopped request that comes later is not said."""
            self._rth_quiet, self._rth_resume, self._rth_unanswered = True, False, None
            self._rth_unsaid = []
            await self._close_turn("assistant")

        async def _handle_evt_audio_delta(self, evt):
            if self._rth_quiet:
                evt = evt.model_copy(update={"delta": base64.b64encode(bytes(len(base64.b64decode(evt.delta)))).decode()})
            await super()._handle_evt_audio_delta(evt)

        async def _handle_evt_transcript_delta(self, evt):
            if evt.role != "user" and (evt.delta or "").strip():
                self._rth_word_at = asyncio.get_running_loop().time()
            if evt.role == "user" and (evt.delta or "").strip():
                self._rth_quiet = self._rth_resume = False    # the caller speaks: the conversation goes on
                self.rth_show_unsaid(FIRST_WORD_BY_S)         # ... and what the voice says next answers that
                self._rth_shown = False
            elif self._rth_quiet:
                return                                        # words the caller stopped, and does not hear
            elif evt.role != "user" and self._rth_shown:
                if (evt.delta or "").strip():                 # the answer, late: the caller has it as text already
                    now = asyncio.get_running_loop().time()
                    if self._rth_late_at is None or now - self._rth_late_at >= TALKING_S:
                        logs.line("WARNING", f"call.answer_said_late sid={self._rth_sid} count=1")
                    self._rth_late_at = now
                return
            elif evt.role != "user" and (evt.delta or "").strip():
                now = asyncio.get_running_loop().time()       # the voice begins on what it was given
                self._rth_unsaid = [a for a in self._rth_unsaid
                                    if a.at is None or (a.talking and now - a.at < FIRST_WORD_S)]
            await super()._handle_evt_transcript_delta(evt)

        async def _rth_ready(self) -> bool:
            """Whether a session is ready for what is to be said, waiting for one for as long as the call lasts (no timer):
            False once the call is over."""
            return await hold_until(lambda: (self._session_started and self._websocket is not None and not self._disconnecting
                                             and not self._rth_replacing), self._rth_over)

        async def rth_send_text(self, text: str) -> None:
            """Words the caller typed. The wire takes no typed turn, so they go to the brain, as a request in the
            caller's words, and its answer is spoken (SAY_NOW). While the brain is busy with a hand-over, they join
            that work. (Told to the voice instead, gpt-live-1.1 said it was checking and handed nothing over.)

            When they cut the voice off, a new voice takes its place while the brain works, so that the answer is said as it
            comes. When the brain is not through after ANSWER_WAIT_S, the voice says that it is on it."""
            self._rth_resume = self._rth_quiet
            # typed before the session or the brain is ready (both come as the call starts): they wait for them for as
            # long as the call lasts, and NotReady says they did not reach the brain when it ends first
            if not await self._rth_ready() or not await hold_until(lambda: self._backend_session is not None, self._rth_over):
                raise NotReady
            request = f"The caller typed: {text}"
            given["typed_" + secrets.token_hex(8)] = ("", request)
            await self._backend_session.send(request)
            asked = self._rth_unanswered = object()
            self.create_task(self._rth_bridge(asked), "rth-bridge")
            if self._rth_quiet:
                await self._rth_make_way()

        _rth_unanswered = None              # the typed words nothing has been said to yet

        async def _rth_bridge(self, asked: object) -> None:
            await asyncio.sleep(ANSWER_WAIT_S)
            if self._rth_unanswered is asked and worker.working:
                await self._send_context_append(None, ON_IT, spoken=True)

        async def rth_send_tool_result(self, name: str, text: str, arguments: str = "{}", respond: bool = True) -> str:
            """A task's result the operator put into the call: the voice is told to say it, in its own words, as the
            result of `name` (SAY_NOW), and the brain has it whole for what the caller asks next. Returns a fresh call_id
            (`rth_res_…`) for the record. It waits for a session for as long as the call lasts; raises NotReady, having
            sent nothing, when the call ends first.

            With `respond` false it is data the call is only to know, and nothing is said: the voice keeps it to itself
            (its thinking), and the brain has it with the caller's next request, spoken or typed."""
            if respond:
                self._rth_resume = self._rth_quiet
            if not await self._rth_ready():
                raise NotReady
            call_id = "rth_res_" + secrets.token_hex(8)
            brain_knows(call_id, name, arguments, text, told=respond)
            about = "A result for the caller" if respond else "For this call to know, not said by the caller"
            await self._send_context_append(None, f"{about}, from {name}: {text}", spoken=respond, result=(call_id, name))
            return call_id

    settings = OpenAILiveLLMSettings(model=first.model, voice=harness.voice or None, system_instruction=voice)
    # the key passed here is never sent: every connection opens with its own credential (`connections`)
    llm = Live(api_key="per-connection", base_url=first.url, settings=settings,
               delegation=ClientDelegation(backend=worker))
    context = LLMContext([])                    # the voice's side: what the aggregators record; no tools
    llm._rth_context = context
    llm._rth_brain = brain_llm                  # whose conversation the tools' answers go into

    # the brain runs in a pipeline of its own, which the call's recorder does not see: its count is taken at the source
    report = brain_llm.start_llm_usage_metrics

    async def metered(tokens):
        if trim is not None:
            trim.after(int(getattr(tokens, "prompt_tokens", 0) or 0))      # what the brain read for the request
        if llm._rth_room is not None:
            llm._rth_room.read(int(getattr(tokens, "prompt_tokens", 0) or 0) + int(getattr(tokens, "completion_tokens", 0) or 0))
        if llm._rth_on_brain_usage is not None:
            llm._rth_on_brain_usage(tokens, brain.model)
        await report(tokens)
    brain_llm.start_llm_usage_metrics = metered
    return llm, context
