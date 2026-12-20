"""What `rth serve` writes to its log, and at what level.

The harness's own lines are at INFO, one per step of a call: its set-up (`call.setup`: the sizes of the instructions,
the tools and the conversation it starts from), what went to the provider (`call.sent`), the provider's answer
(`call.accepted`, or `call.refused` with the provider's code and the field it named), a provider error later in the call
(`call.provider_error`, its code), and the end (`call.ended`: the reason, the minutes, the usage numbers). They carry
sizes, counts, codes and reasons, never what was said, the instructions themselves or a provider's message.

Every other library's lines (Pipecat, the HTTP server) are written at WARNING and above, and only as where they came
from: the module, function and line, the length of their message, and an exception's type. Their messages are never
written: Pipecat's hold conversation text at every level it logs (the context it sends to the model, what the caller
said, a provider's error that quotes the request), and so can an exception's own text. No setting writes them.
"""
from __future__ import annotations

import logging
import os
import re
import sys

from loguru import logger

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _own(r) -> bool:
    """A line of the harness's own, written through `line`; any other line, the harness's modules' included, is not."""
    return r["extra"].get("rth") is True


def _format(r) -> str:
    # loguru fills the returned template from the record: the line's text goes in through `extra`, never into the
    # template itself, and no {exception} field is in it, so no traceback or exception text is written
    exc = r["exception"]
    r["extra"]["rth_kind"] = f" [{exc.type.__name__}]" if exc is not None and exc.type is not None else ""
    r["extra"]["rth_text"] = (r["message"].replace("\n", " ") if _own(r)
                              else f"{r['function']}:{r['line']} message withheld ({len(r['message'])} chars)")
    return "{time:YYYY-MM-DDTHH:mm:ss.SSS!UTC}Z | {level: <7} | {name} - {extra[rth_text]}{extra[rth_kind]}\n"


class _ToLoguru(logging.Handler):
    """The standard library's records (the HTTP server's, httpx's) into the same log, under their logger's name."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.patch(lambda r: r.update(name=record.name, function=record.funcName, line=record.lineno)).opt(
            exception=record.exc_info).log(level, record.getMessage())


def setup(level: str | None = None, sink=None) -> str:
    """The log of a server: the harness's own lines (`line`) at `level` (RTH_LOG_LEVEL, default INFO), every other
    line at WARNING and above with its message withheld, the standard library's logging included. Tracebacks are
    never written, only an exception's type. Returns the level in force."""
    level = (level or os.environ.get("RTH_LOG_LEVEL") or "INFO").strip().upper()
    if level not in LEVELS:
        level = "INFO"
    own, others = logger.level(level).no, logger.level("WARNING").no

    def keep(r) -> bool:
        return r["level"].no >= (own if _own(r) else others)
    logger.remove()
    logger.add(sink or sys.stderr, level=0, filter=keep, format=_format, colorize=False, backtrace=False, diagnose=False)
    logging.basicConfig(handlers=[_ToLoguru()], level=logging.WARNING, force=True)
    return level


def line(level: str, text: str) -> None:
    """One of the harness's own lines: sizes, counts, codes and reasons only (the module's rule)."""
    logger.opt(depth=1).bind(rth=True).log(level, text)


def tokens_est(text: str | None) -> int:
    """About how many tokens `text` is: live.py's estimate (high on most text, at most 12% low against o200k_base)."""
    from .live import _count
    return _count(text or "")


def size(text: str | None, what: str) -> str:
    """`<what>_chars=N <what>_tokens_est=N` of a text, the only things a log line says of it."""
    return f"{what}_chars={len(text or '')} {what}_tokens_est={tokens_est(text)}"


def code(value) -> str:
    """A provider's code or a field name as a log line may print it: a short token, or `-`."""
    s = str(value or "")
    return s if s and len(s) <= 80 and re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+", s) else "-"
