"""A configured harness: what a call runs with, decided by its owner and never by the caller.

A harness file (YAML) holds one harness or a list of them:

    id: support
    name: Store support
    instructions: You answer questions about the store.
    voice: marin
    languages: [en-US]             # what callers speak; left out, the provider detects it
    tool_timeout_seconds: 10
    max_call_minutes: 20
    when_context_is_full: end_call # or drop_oldest: what happens when the model's context fills
    context_window_tokens: 32000   # the model's context window, as you state it (drop_oldest uses it)
    mcp_servers:
      - name: orders
        url: https://orders.example/mcp
        transport: http            # http (Streamable HTTP) or sse
        headers: {Authorization: "Bearer ${ORDERS_TOKEN}"}
        disabled_tools: [refund]
      - name: weather
        url: https://weather.example/mcp
        enabled: false             # never contacted
    disabled_tools: [delete_account]
    ask_user: true                 # questions on the caller's screen during a call (default false: none)

`${NAME}` in a header value reads the environment when the file is loaded, so a secret is never
written in the file. Everything here holds for every call on the harness (design §2.1): the person on
the call can narrow a call (mute, cancel, hang up) and never widen it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import yaml

DEFAULT_TOOL_TIMEOUT_S = 10            # design §13 decision 7, from the Azure measurements in §1.7
DEFAULT_MAX_CALL_MINUTES = 30
DEFAULT_VOICE = "marin"
# What a call does when the model's context fills (HarnessConfig.when_context_is_full): `end_call` (the default) asks the
# provider to drop nothing, so a call whose context is full ends, with reason `context_full`; `drop_oldest` has the harness
# drop the oldest of the conversation to go on (window.py), never what the call was placed with, and the record says so.
CONTEXT_FULL = ("end_call", "drop_oldest")
# Under drop_oldest, with the model's window given (context_window_tokens): the harness starts dropping once the model has
# read more than the window less a reserve of this share of it, and drops until its estimate is at most the target share.
# The reserve is room for what the next response reads and writes: the caller's next words, a tool's result, the model's
# own answer (a realtime model's spoken answer is hundreds to a few thousand tokens). The target is well below the point
# where dropping starts, so a drop happens once in a while and frees a good part of the window, not a few items before
# every answer: each drop changes the conversation the provider has cached from the dropped item on, so the next answer
# reads all after it again uncached, and dropping in large steps keeps that rare. Percentages of the window, so one
# setting holds for a model with a small window and one with a large one.
DEFAULT_RESERVE_PERCENT = 20
DEFAULT_TARGET_PERCENT = 60
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    pass


def _env(value: str) -> str:
    def sub(m: re.Match) -> str:
        name = m.group(1)
        if name not in os.environ:
            raise ConfigError(f"the environment has no {name} (named in a header)")
        return os.environ[name]
    return _ENV_REF.sub(sub, value)


@dataclass
class McpServer:
    name: str
    url: str
    transport: str = "http"
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    disabled_tools: list[str] = field(default_factory=list)
    # its tools may start tasks (tools.py TASK_META): said by whoever wrote this entry, never by the server itself, so no
    # other server's result can make a call look as if work were going on
    starts_tasks: bool = False
    # above 0: each call to it says how much the conversation still has room for (room.py), and this is the window of the
    # model that reads the answers. Said by whoever wrote this entry; no other server is told
    answer_window_tokens: int = 0

    @classmethod
    def from_dict(cls, d: dict, env: bool = True) -> "McpServer":
        """`env` False takes a header's value as written: `${NAME}` is this process's environment, which a
        file's author may read and a request must not (a header goes to a URL the same request names)."""
        name = str(d.get("name") or "").strip()
        url = str(d.get("url") or "").strip()
        if not name or not url:
            raise ConfigError("an MCP server needs a name and a url")
        transport = str(d.get("transport") or "http").lower()
        if transport not in ("http", "sse"):
            raise ConfigError(f"MCP server {name!r}: transport is http or sse, not {transport!r}")
        headers = {str(k): (_env(str(v)) if env else str(v)) for k, v in (d.get("headers") or {}).items()}
        window = d.get("answer_window_tokens")
        return cls(name=name, url=url, transport=transport, headers=headers,
                   enabled=bool(d.get("enabled", True)),
                   disabled_tools=[str(t) for t in d.get("disabled_tools") or d.get("disabledTools") or []],
                   starts_tasks=d.get("starts_tasks") is True,
                   answer_window_tokens=window if type(window) is int and window > 0 else 0)


@dataclass
class HarnessConfig:
    id: str
    name: str
    instructions: str = ""
    voice: str = DEFAULT_VOICE
    mcp_servers: list[McpServer] = field(default_factory=list)
    disabled_tools: list[str] = field(default_factory=list)
    tool_timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_S
    max_call_minutes: float = DEFAULT_MAX_CALL_MINUTES
    # what a call does when the model's context fills: one of CONTEXT_FULL. `end_call` never drops any of the conversation:
    # OpenAI's truncation is "disabled" and Gemini's context window compression is off, and the call ends with reason
    # `context_full` when the provider says the context is full. `drop_oldest` goes on: on the OpenAI realtime wire the
    # harness deletes the oldest conversation items itself, never the ones the call was placed with (window.py; the
    # provider's truncation stays "disabled"); on GPT-Live the same for the brain's input; Gemini compresses with a sliding
    # window, as before
    when_context_is_full: str = "end_call"
    # the model's context window in tokens, as the operator states it (on GPT-Live, the brain model's): the harness has no
    # number of its own for any model. 0, not given: under drop_oldest the harness then drops only when the provider
    # refuses an answer for a full context, and learns the window from the provider's words when they name it
    context_window_tokens: int = 0
    # under drop_oldest with a window: dropping starts once the model read more than (100 - reserve)% of the window, and
    # goes on until the harness's estimate is at most target% of it (DEFAULT_RESERVE_PERCENT, DEFAULT_TARGET_PERCENT)
    context_reserve_percent: int = DEFAULT_RESERVE_PERCENT
    context_target_percent: int = DEFAULT_TARGET_PERCENT
    default_model: str = ""
    # the provider's model (on Azure, the deployment) that transcribes the caller's speech for the record;
    # empty leaves the provider session's own setting
    transcription_model: str = ""
    # the languages callers speak, as BCP-47 codes (en-US, es-ES), the most likely first: the caller's words are
    # transcribed as one of them. Empty, the provider detects the language of each thing said, and a short line can
    # come out in another language (measured on gemini-3.8-live: an English caller's "Perfect, thanks for
    # confirming everything" was transcribed "perfecto Gracias. Por confirmar todo.").
    languages: list[str] = field(default_factory=list)
    # the model a voice-only model (GPT-Live) hands its reasoning to: it holds the harness's tools and answers what the
    # caller asks, and the voice speaks its answer (realtime_harness/live.py). Any model an OpenAI-compatible endpoint
    # serves; a GPT-Live call needs one, other models do not use it
    brain_model: str = ""
    # whether the model may put a question on the caller's screen during a call (realtime_harness/ask.py). Off unless the
    # harness turns it on: the question is an event the caller's app must show (realtime.input_request), and an app that
    # does not know it would hear "pick one on your screen" with nothing there. False: no such tool, and the call is a
    # conversation only
    ask_user: bool = False
    # how the brain is asked: the OpenAI Responses API (`responses`, the default: a reasoning model takes tools and a
    # reasoning effort together only there), or chat completions (`chat`) for an endpoint that serves nothing else
    brain_api: str = "responses"
    # how much the brain reasons before it answers (Responses API only): one of BRAIN_EFFORTS, or "" for the model's own
    # default. Low by default: the caller is waiting on the line
    brain_reasoning_effort: str = "low"

    @classmethod
    def from_dict(cls, d: dict, env: bool = True) -> "HarnessConfig":
        hid = str(d.get("id") or "").strip()
        if not hid:
            raise ConfigError("a harness needs an id")
        brain = str(d.get("brain_model") or "").strip()
        if len(brain) > 200:
            raise ConfigError(f"harness {hid!r}: brain_model names one model")
        api = str(d.get("brain_api") or "responses").strip().lower()
        if api not in BRAIN_APIS:
            raise ConfigError(f"harness {hid!r}: brain_api is one of {', '.join(BRAIN_APIS)}")
        effort = str(d.get("brain_reasoning_effort", "low") or "").strip().lower()
        if effort and effort not in BRAIN_EFFORTS:
            raise ConfigError(f"harness {hid!r}: brain_reasoning_effort is one of {', '.join(BRAIN_EFFORTS)}, or empty")
        timeout = float(d.get("tool_timeout_seconds") or DEFAULT_TOOL_TIMEOUT_S)
        minutes = float(d.get("max_call_minutes") or DEFAULT_MAX_CALL_MINUTES)
        if timeout <= 0 or minutes <= 0:
            raise ConfigError(f"harness {hid!r}: tool_timeout_seconds and max_call_minutes are positive")
        full = d.get("when_context_is_full")
        if full is None or full == "":
            full = "end_call"
        if full not in CONTEXT_FULL:
            raise ConfigError(f"harness {hid!r}: when_context_is_full is {CONTEXT_FULL[0]!r} or {CONTEXT_FULL[1]!r}, "
                              f"not {full!r}")
        window = _count_of(d, "context_window_tokens", 0, hid)
        reserve = _count_of(d, "context_reserve_percent", DEFAULT_RESERVE_PERCENT, hid, most=99)
        target = _count_of(d, "context_target_percent", DEFAULT_TARGET_PERCENT, hid, most=99)
        if target > 100 - reserve:
            raise ConfigError(f"harness {hid!r}: context_target_percent ({target}) is at most 100 less "
                              f"context_reserve_percent ({reserve}): dropping goes on until the conversation is below "
                              "the point where it starts")
        return cls(id=hid, name=str(d.get("name") or hid), instructions=str(d.get("instructions") or ""),
                   voice=str(d.get("voice") or DEFAULT_VOICE),
                   mcp_servers=[McpServer.from_dict(s, env) for s in d.get("mcp_servers") or []],
                   disabled_tools=[str(t) for t in d.get("disabled_tools") or []],
                   tool_timeout_seconds=timeout, max_call_minutes=minutes, when_context_is_full=full,
                   context_window_tokens=window, context_reserve_percent=reserve, context_target_percent=target,
                   default_model=str(d.get("default_model") or ""),
                   transcription_model=str(d.get("transcription_model") or ""),
                   languages=languages_of(d.get("languages"), hid), brain_model=brain, brain_api=api,
                   brain_reasoning_effort=effort,
                   ask_user=str(d.get("ask_user", False)).strip().lower() in ("true", "1", "yes", "on"))


def _count_of(d: dict, name: str, default: int, hid: str, most: int | None = None) -> int:
    """A harness's whole-number field: an integer, 0 or left out meaning `default`. Anything else (a negative number, a
    fraction, a string, true or false) is refused naming the field, never read as something near it."""
    value = d.get(name)
    if value is None:
        return default
    what = f"a whole number from 1 to {most}, or 0 for the default" if most else "a whole number of tokens, or 0 for none"
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"harness {hid!r}: {name} is {what}, not a {type(value).__name__}")
    if value < 0 or (most is not None and value > most):
        raise ConfigError(f"harness {hid!r}: {name} is {what}, not {value}")
    return value or default


BRAIN_APIS = ("responses", "chat")
BRAIN_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_LANGUAGE = re.compile(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*")
# What a harness may name at all, checked before any code is read: callers speak a handful of languages, so a list longer
# than this, a string longer than this, or a code longer than any real one is refused whole. Without these bounds a
# harness naming 100,000 distinct codes took seconds to read (its dedupe went over every code kept so far).
MAX_LANGUAGE_ITEMS = 32
MAX_LANGUAGES_TEXT = 512
MAX_LANGUAGE_CODE = 35


def languages_of(value, hid: str = "") -> list[str]:
    """A harness's `languages`: a list of BCP-47 codes, or one string of them separated by commas. Each is kept as
    written, once, in order; a code that is not one is refused, so a typo is not sent to the provider as a hint; so are
    more than MAX_LANGUAGE_ITEMS of them, a string longer than MAX_LANGUAGES_TEXT and a code longer than
    MAX_LANGUAGE_CODE."""
    if isinstance(value, str):
        if len(value) > MAX_LANGUAGES_TEXT:
            raise ConfigError(f"harness {hid!r}: languages is at most {MAX_LANGUAGES_TEXT} characters")
        items = value.split(",")
    else:
        items = value or []
    if not isinstance(items, (list, tuple)):
        raise ConfigError(f"harness {hid!r}: languages is a list of language codes such as en-US")
    if len(items) > MAX_LANGUAGE_ITEMS:
        raise ConfigError(f"harness {hid!r}: languages names at most {MAX_LANGUAGE_ITEMS} codes; this names {len(items)}")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item is None:
            continue
        if not isinstance(item, str) or len(item) > MAX_LANGUAGE_CODE + 64:
            raise ConfigError(f"harness {hid!r}: each language is a code such as en-US or es")
        code = item.strip()
        if not code:
            continue
        if len(code) > MAX_LANGUAGE_CODE or not _LANGUAGE.fullmatch(code):
            raise ConfigError(f"harness {hid!r}: {code!r} is not a language code such as en-US or es")
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def transcription_language(languages: list[str]) -> str | None:
    """The one language an OpenAI transcription model takes (ISO-639-1, `en`): the first code's language, when it
    has a two-letter form. Mandarin and Cantonese (cmn, yue) are `zh`; another three-letter code has none."""
    if not languages:
        return None
    primary = languages[0].split("-", 1)[0].lower()
    if primary in ("cmn", "yue"):
        return "zh"
    return primary if len(primary) == 2 else None


def load(path: str) -> list[HarnessConfig]:
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    items = doc if isinstance(doc, list) else (doc.get("harnesses") if isinstance(doc, dict) and "harnesses" in doc else [doc])
    harnesses = [HarnessConfig.from_dict(d or {}) for d in items]
    ids = [h.id for h in harnesses]
    if len(set(ids)) != len(ids):
        raise ConfigError("two harnesses share an id")
    return harnesses
