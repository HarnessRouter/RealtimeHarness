"""A question on the caller's screen during a call: the `ask_user` tool (UHP Tasks §3.2 and §3.2.1, as a call takes it).

A typed task ends its turn on a question and waits for the answer. A call cannot: ending the turn would hang up on the
caller. So on a call the tool puts the question on the caller's screen and returns at once, and the voice asks it aloud
too. The caller answers either way:

- by tapping on the screen: the device sends `realtime.input_response` {input_request_id, answer | answers}, which is
  checked against the question as a typed task's answer is, and reaches the model as the caller's words;
- by saying it: the model hears it, as it hears anything the caller says.

On the session's event stream the question is `realtime.input_request` {item}, an answer the device sent is
`realtime.input_response.done` {input_request_id, answers}, and one that did not fit the question is
`realtime.input_response.refused` {input_request_id, code, param, message}, with the question still standing. A
question is replaced by the model's next one (`realtime.input_request.closed`, reason `replaced`), and goes with the call.

A call takes no `secret`: what the caller typed would reach the model as their words, so it would be in the
conversation. Only a harness whose owner set `ask_user: true` is given the tool.
"""
from __future__ import annotations

import json
import math
import re
import secrets

TOOL_NAME = "ask_user"
KINDS = ("choice", "confirm", "free_text", "number")
TEXTS = ("header", "description", "placeholder")
# Every text, option and question the model asks with goes on the screen whole: nothing is cut and nothing is dropped. The
# one bound is on the whole ask, so that one tool call cannot hold the server's memory: its arguments, as JSON, past this
# many characters are refused, saying so.
ARGUMENTS_MAX = 1_000_000

INSTRUCTION = ("When the caller has to choose or confirm something, or give a number or a short answer, call ask_user: it "
               "puts the question on the caller's screen. Ask it aloud as well, in a few words, then wait: they may tap "
               "the answer or say it.")

DESCRIPTION = ("Put a question, or a short set of them, on the caller's screen, and return at once. Ask it aloud as well; "
               "the caller taps or says the answer, and a tapped answer reaches you as their words. Use it for a choice "
               "between options, a yes or no, a number, or a short answer. Never for a password or a key.")

_QUESTION = {
    "question": {"type": "string", "description": "The question, as the caller reads it."},
    "header": {"type": "string", "description": "A short name for it."},
    "description": {"type": "string", "description": "A helper line under the question."},
    "kind": {"type": "string", "enum": list(KINDS),
             "description": "choice when it has options, free_text when it has none, unless you say."},
    "options": {"type": "array", "items": {"anyOf": [
        {"type": "string"},
        {"type": "object", "properties": {"label": {"type": "string"}, "description": {"type": "string"}},
         "required": ["label"]}]}},
    "multiple": {"type": "boolean", "description": "The caller may pick several options."},
    "allow_other": {"type": "boolean", "description": "The caller may answer in their own words (default true)."},
    "placeholder": {"type": "string"},
    "min": {"type": "number"}, "max": {"type": "number"}, "step": {"type": "number"},
}
PARAMETERS = {"type": "object", "properties": {
    **_QUESTION,
    "title": {"type": "string", "description": "A short line above the question or the set."},
    "questions": {"type": "array", "description": "Several questions, asked together.",
                  "items": {"type": "object", "properties": _QUESTION, "required": ["question"]}},
}}


class Refused(Exception):
    """A question the tool cannot put, or an answer that does not fit the question: `detail` says why."""

    def __init__(self, detail: str, param: str = "answer"):
        super().__init__(detail)
        self.detail, self.param = detail, param


def function() -> dict:
    """The tool as a realtime session's function definition."""
    return {"type": "function", "name": TOOL_NAME, "description": DESCRIPTION, "parameters": PARAMETERS}


def _text(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _slug(label: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:40] or "option"
    oid, n = base, 2
    while oid in taken:
        oid, n = f"{base}_{n}", n + 1
    taken.add(oid)
    return oid


def _question(q: dict, where: str) -> dict:
    prompt = _text(q.get("question") or q.get("prompt"))
    if not prompt:
        raise Refused(f"{where} has no question", "question")
    opts, taken = [], set()
    for o in q.get("options") or []:
        o = {"label": o} if isinstance(o, str) else o if isinstance(o, dict) else {}
        label = _text(o.get("label"))
        if not label:
            continue
        opt = {"id": _slug(label, taken), "label": label}       # the id is the harness's own; the label is shown whole
        if _text(o.get("description")):
            opt["description"] = _text(o.get("description"))
        opts.append(opt)
    kind = str(q.get("kind") or ("choice" if opts else "free_text")).strip().lower()
    if kind == "secret":
        raise Refused("a call cannot take a secret: what the caller types would be in the conversation. Ask them "
                      "to add it in their settings instead.", "kind")
    if kind not in KINDS:
        raise Refused(f"{where}: kind is one of {', '.join(KINDS)}", "kind")
    if kind == "confirm" and not opts:
        opts = [{"id": "yes", "label": "Yes"}, {"id": "no", "label": "No"}]
    if kind == "choice" and len(opts) < 2:
        raise Refused(f"{where}: a choice needs at least two options", "options")
    out = {"kind": kind, "prompt": prompt}
    for k in TEXTS:
        if _text(q.get(k)):
            out[k] = _text(q.get(k))
    if kind in ("choice", "confirm"):
        out["options"] = opts
    if kind == "choice":
        if q.get("multiple") is True or q.get("multiSelect") is True:
            out["multiple"] = True
        if q.get("allow_other") is not False:
            out["allow_other"] = True
    if kind == "number":
        for k in ("min", "max", "step"):
            if _num(q.get(k)) is not None:
                out[k] = _num(q.get(k))
        if "min" in out and "max" in out and out["min"] > out["max"]:
            raise Refused(f"{where}: min is above max", "min")
    return out


def question_of(args: dict) -> dict:
    """The question the model asked for, as an `input_request` item (without its id): one question, or a `form` of
    several. A set of one is that question."""
    if not isinstance(args, dict):
        raise Refused("the arguments are not an object", "arguments")
    size = len(json.dumps(args, ensure_ascii=False, default=str))
    if size > ARGUMENTS_MAX:
        raise Refused(f"the question's arguments are {size:,} characters, and a question takes at most {ARGUMENTS_MAX:,}",
                      "arguments")
    title = _text(args.get("title"))
    qs = args.get("questions")
    if isinstance(qs, list) and qs:
        made = [_question(q if isinstance(q, dict) else {}, f"question {i + 1}") for i, q in enumerate(qs)]
        if len(made) == 1:
            return {**made[0], **({"title": title} if title else {})}
        return {"kind": "form", "prompt": title or made[0]["prompt"], **({"title": title} if title else {}),
                "questions": [{"id": f"q{i + 1}", **m} for i, m in enumerate(made)]}
    one = _question(args, "the question")
    return {**one, **({"title": title} if title else {})}


def _labels(q: dict) -> dict[str, str]:
    return {o["id"]: o["label"] for o in q.get("options") or []}


def _one(q: dict, value, param: str) -> str | None:
    """What the caller answered to one question, as the model is told it; None when they skipped it."""
    if value is None:
        return None
    kind, labels = q["kind"], _labels(q)
    if kind == "number":
        n = _num(value)
        if n is None and isinstance(value, str):
            try:
                n = _num(float(value.strip()))
            except ValueError:
                n = None
        if n is None:
            raise Refused("the answer is not a number", param)
        if ("min" in q and n < q["min"]) or ("max" in q and n > q["max"]):
            raise Refused(f"the answer is outside {q.get('min', '…')} to {q.get('max', '…')}", param)
        return str(int(n)) if float(n).is_integer() else str(n)
    if kind == "free_text":
        text = _text(value)
        if not text:
            raise Refused("the answer is empty", param)
        return f'"{text}"'
    values = value if isinstance(value, list) else [value]
    if kind != "choice" or not q.get("multiple"):
        if isinstance(value, list):
            raise Refused("this question takes one answer", param)
    if not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise Refused("the answer is empty", param)
    shown, own = [], 0
    for v in values:
        v = v.strip()
        if v in labels:
            shown.append(labels[v])
        elif q.get("allow_other"):
            own += 1
            shown.append(f'(in their own words) "{v}"')
        else:
            raise Refused(f"{v!r} is not one of the options", param)
    if own > 1:
        raise Refused("at most one answer in their own words", param)
    return ", ".join(shown)


class CallQuestions:
    """The question standing on a call: at most one, the model's latest."""

    def __init__(self) -> None:
        self.pending: dict | None = None

    def ask(self, args: dict) -> tuple[dict, dict | None]:
        """The `input_request` item to show, and the question it replaced, if one stood."""
        item = {"id": "inreq_" + secrets.token_hex(8), "type": "input_request", **question_of(args)}
        replaced, self.pending = self.pending, item
        return item, replaced

    def answer(self, event: dict) -> tuple[dict, str]:
        """The caller's tapped answer: the item it answers, and what the model is told. Raises Refused when there is no
        such question standing or the answer does not fit it; the question then still stands."""
        q = self.pending
        rid = str(event.get("input_request_id") or "")
        if q is None or rid != q["id"]:
            raise Refused("no such question is waiting", "input_request_id")
        if q["kind"] == "form":
            lines = self._form(q, event)
        else:
            if "answer" not in event:
                raise Refused("the answer is missing", "answer")
            got = _one(q, event.get("answer"), "answer")
            lines = [f'The caller skipped your question "{q["prompt"]}", and left it to you.' if got is None
                     else f'The caller answered your question "{q["prompt"]}" on their screen: {got}']
        self.pending = None
        return q, "\n".join(lines)

    def _form(self, q: dict, event: dict) -> list[str]:
        if isinstance(event.get("answer"), str) and "answers" not in event:
            text = _text(event["answer"])
            if not text:
                raise Refused("the answer is empty", "answer")
            return [f'The caller answered your questions "{q["prompt"]}" in their own words, not one by one: "{text}"']
        given = event.get("answers")
        if not isinstance(given, dict):
            raise Refused("a set of questions takes answers", "answers")
        ids = {s["id"] for s in q["questions"]}
        stray = [k for k in given if k not in ids]
        if stray:
            raise Refused(f"the set has no question {stray[0]!r}", "answers")
        lines = [f'The caller answered your questions "{q["prompt"]}" on their screen:']
        for i, s in enumerate(q["questions"]):
            got = _one(s, given.get(s["id"]), f"answers.{s['id']}")
            lines.append(f"{i + 1}. {s['prompt']} {'(skipped)' if got is None else got}")
        return lines


def done_event(item: dict, told: str) -> dict:
    return {"type": "realtime.input_response.done", "input_request_id": item["id"], "told": told}


def tool_output(item: dict) -> dict:
    """What the tool returns to the model: the question is shown, and how the answer will come."""
    return {"status": "shown", "input_request_id": item["id"],
            "detail": "The question is on the caller's screen. Ask it aloud in a few words, then wait for their "
                      "answer: they may tap it or say it."}
