"""What a GPT-Live voice starts with when the call has more to it than a session's start takes: the latest of it, filled to
the session's own limits (128 messages, 8,192 tokens), on the first connection and on every one that replaces it. A message
the start holds only in part is split where a token begins, and its latest part goes in; nothing is cut off or changed. The
brain has all of it."""
import asyncio
import json
import logging
import sys

import httpx
import pytest
from loguru import logger

from fake_live import FakeBrain, FakeLive
from realtime_harness import live, logs
from test_live_call import MODEL, OPH, OperatorPhone, serving

NOTES = "What the caller's account says: " + " ".join(f"Order {i} was delivered on time." for i in range(6_000)) + " LAST-NOTE"


def _texts(session: dict) -> list[str]:
    return [p["text"] for m in session["start"].get("input") or [] for p in m["content"]]


async def _call(base: str, **body) -> OperatorPhone:
    p = OperatorPhone(base)
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/realtime/sessions", headers=OPH, json={"model": MODEL, **body})
    assert r.status_code == 201, r.text
    s = r.json()
    p.id, p.url = s["id"], s["connect"]["url"]
    p._follow = asyncio.create_task(p._stream())
    return await p.connect(s["connect"]["token"])


class CharTokens:
    """An exact count for a test: each character is one token (o200k_base counts many CJK characters so)."""

    def encode_ordinary(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode_single_token_bytes(self, token: int) -> bytes:
        return chr(token).encode("utf-8")


@pytest.fixture(autouse=True)
def by_the_estimate(monkeypatch):
    """A test that started the service may have loaded the exact count: these begin with the estimate, whatever ran first."""
    monkeypatch.setattr(live, "_ENCODING", None)


@pytest.fixture
def exact(by_the_estimate, monkeypatch):
    monkeypatch.setattr(live, "_ENCODING", CharTokens())


def _cost(got: list[dict]) -> int:
    return sum(live.MESSAGE_TOKENS + live._count(m["content"]) for m in got)


def _joins(said: list[dict], got: list[dict]) -> bool:
    """The start is the latest of the conversation: whole messages after the latest part of the one before them."""
    if not got:
        return True
    k = len(said) - len(got)
    return got[1:] == said[k + 1:] and said[k]["content"].endswith(got[0]["content"]) and got[0]["role"] == said[k]["role"]


def test_a_long_input_is_the_brains_whole_and_the_voices_as_far_as_it_fits_on_every_connection(mcp_url):
    fake = FakeLive(["What is the weather in Paris?", "Are you still there?", "What is the weather in Tokyo?"], drop_after=1)
    brain = FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _call(base, input=NOTES)
            await p.say()
            await p.answers(1)
            await p.say()                                             # heard, then the connection goes
            await p.until("realtime.session.provider_reconnected")
            await p.say()
            await p.answers(2)
            return await p.hang_up()
    rec = asyncio.run(go())
    assert "LAST-NOTE" in json.dumps(brain.requests[0]["input"])                  # all of it, in its first request
    first, second = map(_texts, fake.sessions)
    # the latest of the notes, to the session's limit: its end, which leads into what the caller says
    assert len(first) == 1 and NOTES.endswith(first[0]) and first[0].endswith("LAST-NOTE")
    assert live._count(first[0]) + live.MESSAGE_TOKENS == live.start_tokens()
    # the voice that took its place: what was said in the call, after less of the notes
    assert "What is the weather in Paris?" in " ".join(second[1:]) and "18 degrees" in " ".join(second[1:])
    assert NOTES.endswith(second[0]) and len(second[0]) < len(first[0])
    assert "Order 12 " not in json.dumps(rec)                                      # and nobody said them


def test_a_greeting_is_asked_for_after_a_long_input_too(mcp_url):
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _call(base, input=NOTES, greet=True)
            await p.answers(1)
            await p.hang_up()
    asyncio.run(go())
    assert len(_texts(fake.sessions[0])) == 1 and live.GREETING not in json.dumps(fake.sessions[0]["start"])
    assert any(live.GREETING in json.dumps(e) for e in fake.sessions[0]["sent"])


def test_the_session_start_line_says_how_many_messages_of_the_conversation_the_voice_has(mcp_url):
    out: list[str] = []
    logs.setup(None, sink=lambda m: out.append(str(m)))
    said = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Line {i}. " + "word " * 300} for i in range(60)]
    fake, brain = FakeLive([]), FakeBrain()

    async def go():
        async with serving(mcp_url, fake, brain) as (base, server, creds):
            p = await _call(base, input=said)
            await p.until("realtime.session.live")
            await asyncio.sleep(0.5)
            await p.hang_up()
    try:
        asyncio.run(go())
    finally:
        logger.remove()
        logger.add(sys.stderr)
        logging.root.handlers.clear()
    n = len(_texts(fake.sessions[0]))
    line = next(o for o in out if "event=session.start" in o)
    assert 1 < n < 60 and f"voice_start_messages={n} of 60 in_part=1 count=estimate" in line
    assert "word word" not in "".join(out)


def _said(*texts: str) -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)]


def test_a_conversation_that_fits_goes_as_it_is():
    said = _said("Hello.", "Hi there.", "你好，下一步是什么？", "🚲 " * 100)
    assert live.voice_start(said) == said and live.voice_start([]) == []


def test_the_voice_starts_with_as_many_messages_as_a_session_takes():
    """128, the session's own limit (it was 120)."""
    said = _said(*[f"Yes {i}." for i in range(500)])
    got = live.voice_start(said)
    assert len(got) == live.START_MESSAGES == 128 and got == said[-128:]


def test_counted_exactly_a_start_is_filled_to_the_sessions_8192_tokens(exact):
    said = _said("a" * 5_000, "b" * 5_000, "Hi")
    got = live.voice_start(said)
    assert live.start_tokens() == live.START_TOKENS == 8_192 and _cost(got) == 8_192
    assert _joins(said, got) and got[0]["content"] == "a" * (8_192 - 3 * live.MESSAGE_TOKENS - 5_000 - 2)


def test_by_the_estimate_a_start_is_filled_to_the_share_that_never_holds_more_than_a_session_takes():
    said = _said("old " * 4_000, "word " * 4_000, "And now?")
    got = live.voice_start(said)
    assert live.start_tokens() == int(8_192 * 0.88) == 7_208 and _cost(got) == 7_208
    assert _joins(said, got) and got[1:] == said[1:] and got[0]["content"].strip()


def test_a_message_longer_than_the_room_left_goes_in_as_its_latest_part_never_cut_off():
    """It was cut at a word, or left out: now the part of it the start holds goes in, from where a token begins to its
    end, as it was written. What comes before stays with the brain."""
    said = _said("old " * 9_000, "word " * 5_000, "And now?")
    got = live.voice_start(said)
    assert [m["role"] for m in got] == ["user", "assistant", "user"] and _joins(said, got)
    assert "…" not in got[0]["content"] and _cost(got) == live.start_tokens()


@pytest.mark.parametrize("text", ["x" * 60_000, "这一行是页面的内容。" * 9_000, "🚲🧑‍🚀" * 9_000],
                         ids=["no-space", "chinese", "emoji"])
def test_a_text_without_a_space_is_split_as_any_other_never_left_out(text):
    got = live.voice_start(_said(text, "Yes."))
    assert len(got) == 2 and got[0]["content"] and text.endswith(got[0]["content"]) and got[1]["content"] == "Yes."
    assert live.start_tokens() - 2 <= _cost(got) <= live.start_tokens()      # but for a character the estimate counts 3


@pytest.mark.parametrize("text", ["这一行是页面的内容。" * 9_000, "🚲🧑‍🚀" * 9_000, "old " * 9_000], ids=["chinese", "emoji", "words"])
def test_counted_exactly_a_part_begins_where_a_character_does_and_fills_the_start(exact, text):
    got = live.voice_start(_said(text, "Yes."))
    assert _cost(got) == 8_192 and text.endswith(got[0]["content"]) and "\ufffd" not in got[0]["content"]


def test_an_operators_text_keeps_the_line_that_says_where_it_ends(exact):
    """An operator can put a text that is not the caller's between two lines of its own. The voice has its latest part, so
    the line that ends it is there, and what the caller says next does not read as more of it."""
    first, last = "The app says this, not the caller, up to the line END [4f1c].", "END [4f1c]."
    said = _said(f"{first}\n" + "A line of the page. " * 9_000 + f"\n{last}", "I have that.", "Hello?")
    got = live.voice_start(said)
    assert [m["content"] for m in got[1:]] == ["I have that.", "Hello?"] and got[0]["content"].endswith(f"\n{last}")
    assert _joins(said, got) and _cost(got) == 8_192


def test_without_the_tokens_extra_the_count_is_the_estimate_and_says_so():
    import importlib.util
    if importlib.util.find_spec("tiktoken") is not None:
        pytest.skip("the tokens extra is installed here")
    assert live.load_tokenizer() is False and not live.counted_exactly() and live._count("Hello there") == 2
