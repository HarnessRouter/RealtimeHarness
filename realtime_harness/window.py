"""What a call keeps of the model's conversation when it fills (`when_context_is_full: drop_oldest`): on the OpenAI realtime
wire (`Window`, call._seeded) and in the input a GPT-Live call's brain is asked with (`BrainWindow`, live.py).

The provider is never asked to drop anything. On the OpenAI realtime wire its `truncation` is "disabled" whatever the
harness says, so a conversation the model cannot read whole is refused, never cut where nobody sees it. The harness drops
instead, and only what it may:

- **Placed items are kept, always, and where they are.** They are the messages the call was placed with (its `input`, and
  the session's earlier conversation when the call continues one), which the call starts from as its first items. They are
  never deleted, and never sent again while the provider's session lasts: sent again in the middle of a call they would
  come after the conversation, and text in them would be read in a place nobody framed it for.
- **What may go is the conversation**, oldest first: what the caller said or typed, the model's answers, function calls
  with their outputs, and the tasks' results put into the call. Never the latest exchange (from the caller's last words, or
  the last task's result, to the end), never an item of a response under way, and a function call only together with its
  output, so that neither is left without the other.

When it drops (each drop is a `realtime.context.dropped` event, kept in the session's record, and a `call.context_dropped`
log line with counts and token numbers only):

- `proactive`: every response.done carries `usage.input_tokens`, the exact size of what the model just read. When the
  harness gives a window (`context_window_tokens`) and that read passes the window less the reserve
  (`context_reserve_percent`), the oldest are deleted before the next response, until the estimate is at most the target
  (`context_target_percent`).
- `refused`: the provider refuses an answer because the context is full. With something to drop, the harness drops, to the
  target of the window it knows, and asks for that answer again, once. A refusal that names the provider's limit gives the
  window for the rest of the call. With nothing to drop (the placed items fill the window alone), or when the answer asked
  for again is refused too, the call ends with `context_full`, as on `end_call`.

The estimate is a base (the instructions, the tools, and what the provider counts of its own) and each item's tokens. A
text is counted (o200k_base: exact with the `tokens` extra, else live.py's estimate). Audio is counted only by the
provider: a response's own items are what its `usage.output_tokens` says, and the caller's audio is what the next read grew
by beyond what is known, shared among the items it came with. After each read the base is set so that the estimate of what
was read is the read itself: whatever an item's count misses is in the base, and the next read sets it right again.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

TRIGGERS = ("proactive", "refused")
# the call_id the harness gives a task's result it puts into the call (call._seeded rth_send_tool_result, live.py): an
# exchange starts there, as it does at the caller's words
RESULT_PREFIX = "rth_res_"


def count(text: str) -> int:
    """How many o200k_base tokens `text` is: exact with the `tokens` extra, else the estimate (live._count)."""
    from .live import _count
    return _count(text or "")


def _get(obj: Any, name: str, default=None):
    """A field of a conversation item as the provider's event has it: a parsed item (Pipecat's) or a dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class Item:
    """One item of the provider's conversation, as the harness knows it: never its text, only what it costs."""
    id: str
    kind: str                       # message, function_call or function_call_output
    role: str = ""
    call_id: str = ""
    placed: bool = False            # the call was placed with it: never dropped
    caller: bool = False            # the caller's words, or a task's result put into the call: an exchange starts here
    tokens: int | None = None       # None: not counted yet (the caller's audio, until a read counts it)


def _text_tokens(item: Any) -> int | None:
    """What an item's text counts, or None when what it holds is audio, which only the provider counts (or an answer still
    being given, which its response's usage counts)."""
    kind = _get(item, "type")
    if kind == "function_call":
        return count(str(_get(item, "name") or "")) + count(str(_get(item, "arguments") or ""))
    if kind == "function_call_output":
        return count(str(_get(item, "output") or ""))
    parts = _get(item, "content") or []
    if any(str(_get(p, "type") or "") in ("input_audio", "output_audio", "audio") for p in parts):
        return None
    texts = [str(_get(p, "text") or "") for p in parts]
    if _get(item, "role") == "assistant" and not any(texts):
        return None
    return count("".join(texts))


class _Budget:
    """The window and the two shares of it, as the harness gives them (config.HarnessConfig)."""

    def __init__(self, tokens: int, reserve_percent: int, target_percent: int):
        self.tokens = max(int(tokens or 0), 0)      # 0: none given, and none learned yet
        self.learned = False                        # the provider's own words named it
        self.reserve_percent = reserve_percent
        self.target_percent = target_percent

    def threshold(self) -> int:
        """Past this many tokens read, dropping starts."""
        return self.tokens * (100 - self.reserve_percent) // 100

    def goal(self, of: int | None = None) -> int:
        """What dropping goes down to: the target share of the window (or of `of`, the room a model is known to have)."""
        return (self.tokens if of is None else of) * self.target_percent // 100

    def learn(self, limit: int | None) -> bool:
        """The provider named its limit: it is the window from now on. Whether that changed it."""
        if not limit or limit <= 0 or limit == self.tokens:
            return False
        self.tokens, self.learned = int(limit), True
        return True

    def source(self) -> str:
        return "provider" if self.learned else ("harness" if self.tokens else "none")


class Window(_Budget):
    """The OpenAI realtime wire's conversation, as one provider session holds it: every item by id, in order, and whether
    it was placed. Told of each item the provider adds (`added`), each response's start and end (`started`, `done`), and
    each item deleted (`forget`). `plan` says what to delete."""

    def __init__(self, tokens: int, reserve_percent: int, target_percent: int):
        super().__init__(tokens, reserve_percent, target_percent)
        self.items: list[Item] = []
        self.base = 0                       # the tokens no item holds: instructions, tools, the provider's own
        self.read: int | None = None        # the latest response's usage.input_tokens: what the model read
        self.wrote = 0                      # and its usage.output_tokens
        self._reading: list[Item] | None = None     # what the response under way read: the items at its start
        self._read_here = False             # a read was had in this provider session (restart)

    def restart(self) -> None:
        """A new provider session (a dropped connection replaced): it holds none of the old one's items. The window, and the
        last read as a measure of the room the model had, stay."""
        self.items, self._reading, self.base, self._read_here = [], None, 0, False

    def set_up(self, tokens: int) -> None:
        """What the session's set-up (instructions, tools) counts, as the base until a read says better."""
        if not self._read_here:
            self.base = max(int(tokens), 0)

    def _find(self, item_id: str) -> Item | None:
        return next((e for e in self.items if e.id == item_id), None)

    def added(self, item: Any, after: str | None = None, placed: bool = False) -> None:
        """An item the provider says it added (conversation.item.added), after `after` (its previous_item_id) when it names
        one this conversation holds, else at the end."""
        item_id = str(_get(item, "id") or "")
        if not item_id or self._find(item_id) is not None:
            return
        kind, role, call_id = str(_get(item, "type") or ""), str(_get(item, "role") or ""), str(_get(item, "call_id") or "")
        entry = Item(id=item_id, kind=kind, role=role, call_id=call_id, placed=placed, tokens=_text_tokens(item),
                     caller=not placed and ((kind == "message" and role == "user") or call_id.startswith(RESULT_PREFIX)))
        at = next((k + 1 for k, e in enumerate(self.items) if after and e.id == after), len(self.items))
        self.items.insert(at, entry)

    def forget(self, item_id: str) -> None:
        """An item deleted (by the harness, or one it put in and took out again): not in the conversation now."""
        self.items = [e for e in self.items if e.id != item_id]

    def started(self) -> None:
        """A response began (response.created): it reads what the conversation holds now."""
        self._reading = list(self.items)

    def done(self, usage: dict | None, output: list) -> int | None:
        """A response ended (response.done), with its usage as the provider sent it and its output items. Returns what the
        model read for it (usage.input_tokens), or None when the response reported none.

        The read counts what had no count yet (the caller's audio): what it holds beyond the base and the items already
        counted, shared among those items. Then the base is what the read holds beyond all of them. The response's own
        items are what it wrote: its function calls by their text, its messages (audio) by the rest of output_tokens."""
        reading, self._reading = self._reading, None
        usage = usage if isinstance(usage, dict) else {}
        read, wrote = int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
        if read > 0 and reading is not None:
            unknown = [e for e in reading if e.tokens is None]
            if unknown:
                share = max(read - self.base - sum(e.tokens for e in reading if e.tokens is not None), 0) // len(unknown)
                for e in unknown:
                    e.tokens = share
            self.base = read - sum(e.tokens or 0 for e in reading)
            self.read, self.wrote, self._read_here = read, wrote, True
        made: list[Item] = []
        for o in output or []:
            e = self._find(str(_get(o, "id") or ""))
            if e is None:
                self.added(o)
                e = self._find(str(_get(o, "id") or ""))
            if e is None:
                continue
            if e.kind == "function_call":
                e.tokens = _text_tokens(o)      # its name and arguments, whole now
            made.append(e)
        calls = [e for e in made if e.kind == "function_call"]
        said = [e for e in made if e.kind == "message" and e.tokens is None]
        if said:
            share = max(wrote - sum(e.tokens or 0 for e in calls), 0) // len(said)
            for e in said:
                e.tokens = share
        return read if read > 0 and reading is not None else None

    def estimate(self) -> int:
        """About what the model would read now: the base and every item."""
        return self.base + sum(e.tokens or 0 for e in self.items)

    def over(self, read: int | None) -> bool:
        """Whether a read passed the window less the reserve: dropping starts."""
        return bool(self.tokens) and read is not None and read > self.threshold()

    def units(self) -> list[list[Item]]:
        """What may be dropped, oldest first, each unit going as one: an item, or a function call with its output."""
        items = self.items
        under_way = None if self._reading is None else {id(e) for e in self._reading}
        start = max((k for k, e in enumerate(items) if e.caller), default=len(items) - 1)
        head = items[:max(start, 0)]
        in_head = {id(e) for e in head}
        calls = {e.call_id: e for e in items if e.kind == "function_call" and e.call_id}
        outputs = {e.call_id: e for e in items if e.kind == "function_call_output" and e.call_id}
        out: list[list[Item]] = []
        for e in head:
            if e.placed or e.role == "system" or (under_way is not None and id(e) not in under_way):
                continue
            if e.kind == "function_call":
                o = outputs.get(e.call_id)
                if o is None or id(o) not in in_head or o.placed:
                    continue                    # its result is still to come, or in the latest exchange: it stays with it
                # the output first: deleted one at a time, a call waiting for its output is what the provider holds
                # while a tool runs, and an output without its call is never there
                out.append([o, e])
            elif e.kind == "function_call_output" and e.call_id in calls:
                continue                        # it goes with its call, or stays with it
            else:
                out.append([e])
        return out

    def plan(self, goal: int, size: int | None = None) -> list[list[Item]]:
        """The oldest units to delete so that the estimate (or `size`, when the provider said the conversation is larger
        than that) comes down to `goal`."""
        total = max(self.estimate(), size or 0)
        chosen: list[list[Item]] = []
        for unit in self.units():
            if total <= goal:
                break
            chosen.append(unit)
            total -= sum(e.tokens or 0 for e in unit)
        return chosen

    def refused_plan(self, limit: int | None) -> list[list[Item]]:
        """What to delete after the provider refused an answer for a full context, its words naming `limit` or not. The
        conversation is over the window, whatever the estimate says, so this drops down to the target of it. With no window
        known, the room the model had for its last answer (what it read and wrote) stands for it; with no answer read yet,
        everything that may go goes."""
        self.learn(limit)
        if self.tokens:
            return self.plan(self.goal(), self.tokens + 1)
        if self.read:
            room = self.read + self.wrote
            return self.plan(self.goal(room), room + 1)
        return self.plan(0)

    def placed_count(self) -> int:
        return sum(1 for e in self.items if e.placed)


def dropped(trigger: str, what: str, items: int, freed: int, budget: _Budget, read: int | None, estimate: int,
            placed: int) -> dict:
    """A drop as the session's record and its event stream keep it (realtime.context.dropped, without its type): numbers
    only, never what was dropped."""
    return {"context": what, "trigger": trigger, "items": items, "freed_tokens_est": max(int(freed), 0),
            "window_tokens": budget.tokens or None, "window_from": budget.source(), "read_tokens": read,
            "estimate_tokens": max(int(estimate), 0), "placed_items": placed}


def log_line(sid: str, entry: dict) -> str:
    """The `call.context_dropped` log line of a drop: its counts and token numbers, as logs.py allows."""
    return (f"call.context_dropped sid={sid} context={entry['context']} trigger={entry['trigger']} items={entry['items']} "
            f"freed_tokens_est={entry['freed_tokens_est']} window_tokens={entry['window_tokens'] or 0} "
            f"window_from={entry['window_from']} read_tokens={entry['read_tokens'] if entry['read_tokens'] is not None else '-'} "
            f"estimate_tokens={entry['estimate_tokens']} placed_items={entry['placed_items']}")


def has_room(window: int, held: int, texts: list[str]) -> bool:
    """Whether a conversation of `held` tokens has room for these texts too, in a model's window; True when none is known."""
    return not window or held + sum(count(t) for t in texts) <= window


# ── a GPT-Live call's brain ───────────────────────────────────────────────────────────────────────────────────────────

def _is_specific(m: Any) -> bool:
    """A message in a service's own format (the brain's encrypted reasoning, which goes back on its next request)."""
    return not isinstance(m, dict)


def _stays(m: Any) -> bool:
    """The tools added to the brain's conversation as it went (tools.tools_item): what they offer holds to the end, so they
    are never taken out."""
    said = getattr(m, "message", None) if _is_specific(m) else None
    return isinstance(said, dict) and said.get("type") == "additional_tools"


def _message_tokens(m: Any) -> int:
    """What a message of the brain's conversation counts: its text, its tool calls' names and arguments. Reasoning the
    provider returned encrypted is counted by the provider only, so it is in the base."""
    if _stays(m):
        return count(json.dumps(m.message.get("tools"), default=str))
    if _is_specific(m):
        return 0
    content = m.get("content")
    if isinstance(content, list):
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    n = count(str(content or ""))
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {} if isinstance(tc, dict) else {}
        n += count(str(fn.get("name") or "")) + count(str(fn.get("arguments") or ""))
    return n


class BrainWindow(_Budget):
    """The input a GPT-Live call's brain is asked with: the harness builds it whole for every request (Pipecat's Responses
    and chat completions services send the whole conversation each time, nothing stored at the provider), from the brain's
    conversation, whose first `placed` messages are the ones the call was placed with. Before each request (`before`), when
    the estimate passes the window less the reserve, the oldest of the rest are taken out of that conversation, down to the
    target: the same rule as on the realtime wire. After it (`after`), the provider's count of what it read sets the base."""

    def __init__(self, tokens: int, reserve_percent: int, target_percent: int, placed: int, base: int = 0):
        super().__init__(tokens, reserve_percent, target_percent)
        self.placed = placed
        self.base = base                    # the brain's instructions and tools, until a read says better
        self.read: int | None = None
        self._asked: list | None = None     # the messages of the request under way
        self._placed_tokens: int | None = None

    def _cost(self, messages: list) -> int:
        if self._placed_tokens is None:
            self._placed_tokens = sum(_message_tokens(m) for m in messages[:self.placed])
        return self._placed_tokens + sum(_message_tokens(m) for m in messages[self.placed:])

    def estimate(self, messages: list) -> int:
        return self.base + self._cost(messages)

    def asked(self, messages: list) -> None:
        self._asked = list(messages)

    def after(self, read: int) -> None:
        """The provider read `read` tokens for the request under way."""
        asked, self._asked = self._asked, None
        if read > 0 and asked is not None:
            self.base = read - self._cost(asked)
            self.read = read

    def units(self, messages: list) -> list[list[int]]:
        """What may be taken out, oldest first, as positions in `messages`, each unit going as one: a message; an assistant's
        tool calls with every result answering them; the reasoning before an answer with that answer (the provider refuses
        reasoning without the item that followed it). Never a placed message, and never the latest exchange (from the last
        request, the caller's words or a task's result, to the end)."""
        n = len(messages)
        requests = [k for k in range(self.placed, n) if isinstance(messages[k], dict) and (
            messages[k].get("role") == "user" or str(messages[k].get("tool_call_id") or "").startswith(RESULT_PREFIX))]
        start = requests[-1] if requests else n - 1
        if requests and str(messages[start].get("tool_call_id") or "").startswith(RESULT_PREFIX):
            start = next((k for k in range(start - 1, self.placed - 1, -1) if isinstance(messages[k], dict) and any(
                tc.get("id") == messages[start]["tool_call_id"] for tc in messages[k].get("tool_calls") or [])), start)
        out: list[list[int]] = []
        taken: set[int] = set()
        k = self.placed
        while k < start:
            if k in taken:
                k += 1
                continue
            unit = []
            j = k
            while j < start and _is_specific(messages[j]):
                if not _stays(messages[j]):
                    unit.append(j)                  # reasoning goes with what it led to
                j += 1
            if j >= start:
                break                               # what it led to is in the latest exchange: it stays with it
            m = messages[j]
            unit.append(j)
            ok = m.get("role") != "tool"            # a result goes with its call, never alone
            ids = {tc.get("id") for tc in m.get("tool_calls") or [] if isinstance(tc, dict)}
            if ids:
                results = [r for r in range(j + 1, n) if isinstance(messages[r], dict) and messages[r].get("role") == "tool"
                           and messages[r].get("tool_call_id") in ids]
                answered = {messages[r].get("tool_call_id") for r in results}
                ok = ok and answered >= ids and all(r < start for r in results)
                unit += results
            taken.update(unit)
            if ok:
                out.append(sorted(unit))
            k = j + 1
        return out

    def before(self, messages: list) -> tuple[list[int], int]:
        """Before a request: the positions to take out of `messages` (none unless the estimate passes the threshold), and
        the tokens that frees by the estimate."""
        if not self.tokens:
            return [], 0
        total = self.estimate(messages)
        if total <= self.threshold():
            return [], 0
        return self._down_to(messages, self.goal(), total)

    def refused(self, messages: list, limit: int | None) -> tuple[list[int], int]:
        """After the provider refused a request for a full context: down to the target of the window it named, or of the
        window given; else of what it last read; else all that may go."""
        self.learn(limit)
        if self.tokens:
            return self._down_to(messages, self.goal(), max(self.estimate(messages), self.tokens + 1))
        if self.read:
            return self._down_to(messages, self.goal(self.read), max(self.estimate(messages), self.read + 1))
        return self._down_to(messages, 0, self.estimate(messages))

    def _down_to(self, messages: list, goal: int, total: int) -> tuple[list[int], int]:
        out: list[int] = []
        freed = 0
        for unit in self.units(messages):
            if total - freed <= goal:
                break
            out += unit
            freed += sum(_message_tokens(messages[k]) for k in unit)
        return out, freed


def take_out(messages: list, positions: list[int]) -> list:
    """`messages` without the ones at `positions`, in order."""
    gone = set(positions)
    return [m for k, m in enumerate(messages) if k not in gone]


Dropped = Callable[[dict], None]
