"""How much of a conversation's window is left for what a tool answers, told to the servers that ask to know it
(`answer_window_tokens` in a server's entry, config.McpServer): each call to one carries it as ANSWER_TOKENS_META, a whole
number of tokens, so that a long answer can be kept to what the model can still read. No other server is told.

What is left is the window, less the reserve (`context_reserve_percent`), less what the conversation holds: what the
provider said the model read and wrote last, and what tools answered since. Calls of one request share it equally; a call
under way keeps its share until it ends, however it ends. Without a provider's count, the conversation's text is counted."""
from __future__ import annotations

import itertools

ANSWER_TOKENS_META = "ai.harnessrouter/answer_tokens"
# the most one call keeps for itself, so that a second one started beside it is not left with nothing
MOST_PER_CALL = 64_000


class Room:
    def __init__(self, reserve_percent: int):
        self.reserve_percent = reserve_percent
        self.held = 0                               # what the conversation held at the latest count
        self._since: list[int] = []                 # what tools answered after it
        self._reading: int | None = None            # how many of those the answer under way reads; None: none is under way
        self._shares: dict[int, int] = {}           # calls under way
        self._ids = itertools.count()
        self._waiting = 0                           # calls of the latest request that have not started yet

    def restart(self, held: int = 0) -> None:
        """A new conversation at the provider, or one counted from its text: it holds `held`."""
        self.held, self._since, self._reading, self._waiting = max(int(held), 0), [], None, 0

    def asked(self) -> None:
        """The model begins an answer: it reads all that is in by now."""
        self._reading = len(self._since)

    def read(self, tokens: int | None) -> None:
        """An answer's count, what the model read and wrote. What came in while it was given is not in that count."""
        reading, self._reading = self._reading, None
        if tokens and tokens > 0:
            self.held = int(tokens)
            del self._since[:len(self._since) if reading is None else reading]

    def freed(self, tokens: int) -> None:
        """The oldest of the conversation was taken out."""
        self.held = max(self.held - max(int(tokens), 0), 0)

    def answered(self, tokens: int) -> None:
        """A tool's answer goes into the conversation."""
        self._since.append(max(int(tokens), 0))

    def expect(self, calls: int) -> None:
        """One request asks for this many calls."""
        self._waiting = max(int(calls), 0)

    def of(self, llm) -> None:
        """Told how many calls each request of this service's model asks for, as it starts them."""
        run = llm.run_function_calls

        async def counted(calls, *a, **kw):
            if self._reading is None:
                self.asked()                        # a count still to come is of the answer that asked for them
            self.expect(len(calls))
            await run(calls, *a, **kw)
        llm.run_function_calls = counted

    def left(self, window: int) -> int:
        return max(window * (100 - self.reserve_percent) // 100 - self.held - sum(self._since)
                   - sum(self._shares.values()), 0)

    def take(self, window: int) -> tuple[int | None, int | None]:
        """A call starts: its key, to give the share back with, and its share. A call to a server that is not told
        (`window` 0) counts as one of its request's and keeps nothing."""
        calls, self._waiting = max(self._waiting, 1), max(self._waiting - 1, 0)
        if not window:
            return None, None
        key = next(self._ids)
        self._shares[key] = min(self.left(window) // calls, MOST_PER_CALL)
        return key, self._shares[key]

    def give_back(self, key: int | None) -> None:
        self._shares.pop(key, None)
