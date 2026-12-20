"""What a GPT-Live voice starts with when the call has more to it than a session's start takes: the latest part that fits,
on the first connection and on every one that replaces it. The brain has all of it."""
import asyncio
import json

import httpx

import pytest

from fake_live import FakeBrain, FakeLive
from realtime_harness import live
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
    assert len(first) == 1 and NOTES.startswith(first[0]) and 15_000 < len(first[0]) < 8192 * 4
    # the voice that took its place: what was said in the call, and less of the notes
    assert "What is the weather in Paris?" in " ".join(second[1:]) and "18 degrees" in " ".join(second[1:])
    assert NOTES.startswith(second[0]) and len(second[0]) < len(first[0])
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


def _said(*texts: str) -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)]


def test_a_conversation_that_fits_goes_as_it_is():
    said = _said("Hello.", "Hi there.", "你好，下一步是什么？", "🚲 " * 100)
    assert live.voice_start(said) == said and live.voice_start([]) == []


def test_a_message_that_a_start_could_hold_is_never_cut():
    said = _said("old " * 4_000, "word " * 4_000, "And now?")
    assert live.voice_start(said) == said[1:]


@pytest.mark.parametrize("line", ["A line of the page. ", "这一行是页面的内容。"], ids=["english", "chinese"])
def test_a_message_no_start_can_hold_keeps_the_line_that_says_where_it_ends(line):
    """An operator can put a text that is not the caller's between two lines of its own. Without the last one, what the
    caller says next would read to the voice as more of that text."""
    first, last = "The app says this, not the caller, up to the line END [4f1c].", "END [4f1c]."
    got = live.voice_start(_said(f"{first}\n" + line * 9_000 + f"\n{last}", "I have that.", "Hello?"))
    assert [m["content"] for m in got[1:]] == ["I have that.", "Hello?"]
    assert got[0]["content"].startswith(first + "\n" + line) and got[0]["content"].endswith(f"\n…\n{last}")
    assert 0.9 * live.START_TOKENS < sum(live.MESSAGE_TOKENS + live._count(m["content"]) for m in got) <= live.START_TOKENS


def test_the_latest_goes_first_and_one_too_long_for_any_start_is_cut_at_a_word():
    said = _said("old " * 9_000, "word " * 5_000, "And now?")
    got = live.voice_start(said)
    assert [m["role"] for m in got] == ["user", "assistant", "user"] and got[1:] == said[1:]
    assert got[0]["content"].endswith("old") and said[0]["content"].startswith(got[0]["content"])
    assert len(live.voice_start(_said(*["Yes."] * 500))) == live.START_MESSAGES


def test_one_long_run_without_a_space_is_left_out_rather_than_cut_in_half():
    assert [m["content"] for m in live.voice_start(_said("x" * 60_000, "Yes."))] == ["Yes."]
