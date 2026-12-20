"""Words the caller types while the model speaks cut in, as spoken words do, on every wire: the speech stops, at the provider and
on the device (realtime.output_audio.cleared), and the words are answered at once, once. What was put into the call stays known.
Typed while nothing is spoken, they change nothing but the conversation."""
import asyncio
import json

import pytest

import test_call_ask as ask_call
import test_live_call as live_call
import test_operator_items as openai_call
import test_operator_items_gemini as gemini_call
from fake_gemini import FakeGemini
from fake_live import FakeBrain, FakeLive
from fake_provider import FakeRealtime
from realtime_harness import live as live_mod
from realtime_harness import uhp as uhp_mod
from realtime_harness.credentials import CredentialError
from test_call_e2e import Phone
from test_gemini_call import loopback  # noqa: F401  (the autouse fixture)

READING_S = 20.0                        # how long what is being said would go on


@pytest.fixture(autouse=True)
def no_pace(monkeypatch):
    monkeypatch.setattr(uhp_mod, "ITEM_INTERVAL_S", 0.0)


async def _type(p, text: str) -> None:
    await p.ws.send(json.dumps({"type": "realtime.input.text", "text": text}))


def _said(p) -> str:
    return "".join(e.get("delta", "") for e in p.events if e["type"] == "realtime.output_transcript.delta")


async def _heard(p, word: str, timeout: float = 10) -> None:
    async with asyncio.timeout(timeout):
        while word not in _said(p):
            await asyncio.sleep(0.02)


async def _quiet(server, p) -> None:
    async with asyncio.timeout(10):
        while server.calls[p.id].record.speaking:
            await asyncio.sleep(0.02)


def _cleared(p) -> int:
    return sum(1 for m in p.page if m["type"] == "realtime.output_audio.cleared")


def _typed_input(turn: dict) -> list[str]:
    return [i["content"][0]["text"] for i in turn["input"]]


# ── the OpenAI realtime wire ───────────────────────────────────────────────────────────────────────
def test_typed_words_cut_in_on_an_answer_still_being_given(mcp_url):
    async def go():
        fake = FakeRealtime([], slow=[READING_S])
        async with openai_call.serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            assert (await openai_call._put(c, p.id, tool="research", text="A long result.")).status_code == 200
            await _heard(p, "word2")
            before, at = _cleared(p), asyncio.get_running_loop().time()
            await _type(p, "What is the weather in Tokyo?")
            await p.answers(1)
            took = asyncio.get_running_loop().time() - at
            return fake, p, before, took, await p.hang_up()
    fake, p, before, took, rec = asyncio.run(go())
    assert took < READING_S / 3 and (before, _cleared(p)) == (0, 1) and fake.cancels == 1
    assert "toolate" not in _said(p)                                         # nor what was on its way when it was cancelled
    cut, answer = rec["responses"]
    assert (cut["status"], answer["status"]) == ("cancelled", "completed")
    assert _typed_input(answer) == ["What is the weather in Tokyo?"] and "Tokyo" in p.said(answer)
    assert "A long result." in [i.get("output") for i in fake.sessions[0]["items"]]


def test_typed_words_and_a_result_that_waits_for_the_speech_they_cut_off_get_one_answer(mcp_url):
    async def go():
        fake = FakeRealtime([], slow=[READING_S])
        async with openai_call.serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await openai_call._put(c, p.id, tool="research", text="A long result.")
            await _heard(p, "word1")
            await openai_call._put(c, p.id, tool="research", text="Another.")
            await _type(p, "Hello?")
            await p.answers(1)
            await asyncio.sleep(1.5)                                         # no other answer follows
            return fake, await p.hang_up()
    fake, rec = asyncio.run(go())
    assert [t["status"] for t in rec["responses"]] == ["cancelled", "completed"] and fake.sessions[0]["creates"] == 2


def test_a_result_that_waits_is_still_answered_when_the_words_that_cut_in_are_refused(mcp_url):
    async def go():
        fake = FakeRealtime([], slow=[READING_S], refuse_over=5000)
        async with openai_call.serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await openai_call._put(c, p.id, tool="research", text="A long result.")
            await _heard(p, "word1")
            await openai_call._put(c, p.id, tool="research", text="Another.")
            await _type(p, "y" * 6000)
            await p.until("realtime.input_text.refused")
            await p.answers(1)
            return fake, await p.hang_up()
    fake, rec = asyncio.run(go())
    assert fake.sessions[0]["creates"] == 2 and [t["status"] for t in rec["responses"]] == ["cancelled", "completed"]


def test_typed_words_cut_in_on_an_answer_that_is_all_here_and_only_playing(mcp_url):
    async def go():
        fake = FakeRealtime([], tone_s=8.0)
        async with openai_call.serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await openai_call._put(c, p.id, tool="research", text="A result.")
            await p.answers(1)
            before = _cleared(p)
            await _type(p, "What is the weather in Tokyo?")
            await p.answers(2)
            return fake, p, before, await p.hang_up()
    fake, p, before, rec = asyncio.run(go())
    assert (before, _cleared(p), fake.cancels) == (0, 1, 0)
    assert not [m for m in fake.sessions[0]["sent"] if m["type"] == "response.cancel"]        # nothing is left to cancel
    assert [t["status"] for t in rec["responses"]] == ["completed", "completed"]


def test_an_answer_tapped_on_the_screen_cuts_in_too(mcp_url):
    async def go():
        async with ask_call.serving(mcp_url, FakeRealtime(["Please ask me."], tone_s=8.0), ask_user=True) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)                                               # "Pick one on your screen", still being said
            item = next(e["item"] for e in p.events if e["type"] == "realtime.input_request")
            before = _cleared(p)
            await ask_call._tap(p, input_request_id=item["id"], answer="paris")
            await p.answers(2)
            await p.hang_up()
            return _cleared(p) - before                                      # (the caller's own speech cleared it before)
    assert asyncio.run(go()) == 1


def test_words_typed_while_nothing_is_spoken_cut_nothing_off(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with openai_call.serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await _type(p, "Hello?")
            await p.answers(1)
            await _quiet(server, p)
            await _type(p, "What is the weather in Tokyo?")
            await p.answers(2)
            return fake, p, await p.hang_up()
    fake, p, rec = asyncio.run(go())
    assert _cleared(p) == 0 and not [m for m in fake.sessions[0]["sent"] if m["type"] == "response.cancel"]
    assert [t["status"] for t in rec["responses"]] == ["completed", "completed"]


def test_the_devices_stop_ends_an_answer_still_being_given(mcp_url):
    """The same path: the provider is told, so that nothing more of the answer comes."""
    async def go():
        fake = FakeRealtime([], slow=[READING_S])
        async with openai_call.serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await openai_call._put(c, p.id, tool="research", text="A long result.")
            await _heard(p, "word1")
            await p.ws.send(json.dumps({"type": "realtime.response.cancel"}))
            async with asyncio.timeout(10):
                while not fake.cancels:
                    await asyncio.sleep(0.02)
            stopped = _said(p)
            await asyncio.sleep(1.0)
            return p, stopped, await p.hang_up()
    p, stopped, rec = asyncio.run(go())
    assert _said(p) == stopped and _cleared(p) == 1 and [t["status"] for t in rec["responses"]] == ["cancelled"]


# ── Gemini Live ────────────────────────────────────────────────────────────────────────────────────
def test_typed_words_cut_in_on_gemini(mcp_url):
    async def go():
        fake = FakeGemini([], slow=[READING_S])
        async with gemini_call.serving(mcp_url, fake) as (base, c):
            p = await Phone(base).call()
            await _type(p, "Hello?")
            await _heard(p, "word2")
            before, at = _cleared(p), asyncio.get_running_loop().time()
            await _type(p, "What is the weather in Tokyo?")
            await p.answers(1)
            took = asyncio.get_running_loop().time() - at
            return fake, p, before, took, await p.hang_up()
    fake, p, before, took, rec = asyncio.run(go())
    assert took < READING_S / 3 and before == 0 and _cleared(p) >= 1 and (fake.cancels, fake.empty_turns) == (1, 0)
    assert "toolate" not in _said(p)
    cut, answer = rec["responses"]
    assert (cut["status"], answer["status"]) == ("cancelled", "completed")
    assert _typed_input(answer) == ["What is the weather in Tokyo?"] and "Tokyo" in p.said(answer)


@pytest.mark.parametrize("playing", [True, False])
def test_words_typed_after_a_gemini_answer_is_all_here_ask_for_one_answer_only(mcp_url, playing):
    """An empty turn interrupts an answer under way; after one it would ask for another, so none is sent."""
    async def go():
        fake = FakeGemini([], tone_s=6.0 if playing else 0.4)
        async with gemini_call.serving(mcp_url, fake) as (base, c):
            p = await Phone(base).call()
            await _type(p, "Hello?")
            await p.answers(1)
            if not playing:
                await asyncio.sleep(1.0)
            await _type(p, "What is the weather in Tokyo?")
            await p.answers(2)
            return fake, p, await p.hang_up()
    fake, p, rec = asyncio.run(go())
    assert (fake.cancels, fake.empty_turns) == (0, 0) and _cleared(p) == (1 if playing else 0)
    assert [t["status"] for t in rec["responses"]] == ["completed", "completed"]


# ── GPT-Live ───────────────────────────────────────────────────────────────────────────────────────
def test_typed_words_cut_in_on_a_long_result_the_voice_reads(mcp_url):
    """The wire has no cancel, and the voice takes what it is told to say only after all it is saying. The brain has the
    question at once, and a new voice says its answer. Cutting in again and again ends no call: it is no dropped connection."""
    fake, brain = FakeLive([], word_s=0.05), FakeBrain()
    cities = ["Paris", "Lisbon", "Tokyo"]

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p, asked, took, loop = await live_call._placed(base), [], [], asyncio.get_running_loop()
            for n, city in enumerate(cities):
                await live_call._put(base, p, tool="research", text=" ".join(f"r{n}line{i}" for i in range(400)))     # 20 s
                await _heard(p, f"r{n}line5")
                at, before = loop.time(), len(brain.requests)
                await _type(p, f"What is the weather in {city}?")
                async with asyncio.timeout(10):
                    while len(brain.requests) == before:
                        await asyncio.sleep(0.01)
                asked.append(loop.time() - at)
                await _heard(p, f"in {city}", READING_S / 2)
                took.append(loop.time() - at)
                await p.answers(n + 1)
            return p, asked, took, await p.hang_up()
    p, asked, took, rec = asyncio.run(go())
    assert max(asked) < 1.0 and max(took) < READING_S / 2 and _cleared(p) == 3 and "on it" not in _said(p)
    assert not [n for n in range(3) if f"r{n}line150" in _said(p)]                       # the rest of it is never heard
    assert len(fake.sessions) == 4 and rec["usage"]["voice_seconds"] == 12.0               # each closed with its last count
    assert "r0line399" in json.dumps(brain.requests[0]["input"])                           # what was cut off is known, whole
    assert [t["status"] for t in rec["responses"]] == ["cancelled", "completed"] * 3
    assert [_typed_input(t) for t in rec["responses"][1::2]] == [[f"What is the weather in {c}?"] for c in cities]


def test_a_voice_that_is_through_before_the_answer_comes_says_it_itself(mcp_url):
    """Its last word is under a second old when the answer is there: it is looked at for another, and none comes."""
    fake, brain = FakeLive([], word_s=0.05), FakeBrain(think_s=0.3)

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p = await live_call._placed(base)
            await live_call._put(base, p, tool="research", text=" ".join(f"line{i}" for i in range(20)))                  # 1 s
            await _heard(p, "line19")
            await _type(p, "Hello there")                                    # its last words are still playing
            await _heard(p, "Hello.")
            await p.hang_up()
            return p
    p = asyncio.run(go())
    assert len(fake.sessions) == 1 and _cleared(p) == 1


def test_a_new_voice_is_there_while_the_brain_still_works_and_says_so_when_it_takes_long(mcp_url, monkeypatch):
    """The caller is not met with silence: the voice that was cut off is replaced at once, not when there is an answer to say,
    and it tells them it is on it. Then the answer, once."""
    monkeypatch.setattr(live_mod, "ANSWER_WAIT_S", 1.5)
    fake, brain = FakeLive([], word_s=0.05), FakeBrain(think_s=3.0)

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p, loop = await live_call._placed(base), asyncio.get_running_loop()
            await live_call._put(base, p, tool="research", text=" ".join(f"line{i}" for i in range(400)))
            await _heard(p, "line3")
            at = loop.time()
            await _type(p, "Hello there")
            await p.until("realtime.session.provider_reconnected")
            swapped = loop.time() - at
            await _heard(p, "are on it")
            told = loop.time() - at
            await _heard(p, "Hello.")
            await p.answers(1)
            await asyncio.sleep(0.5)
            return p, swapped, told, await p.hang_up()
    p, swapped, told, rec = asyncio.run(go())
    assert swapped < 1.5 <= told < 3.0 and len(fake.sessions) == 2 and len(brain.requests) == 1
    said = _said(p)
    assert said.index("are on it") < said.index("Hello.") and (said.count("are on it"), said.count("Hello.")) == (1, 1)
    assert [t["status"] for t in rec["responses"]] == ["cancelled", "completed"]


def test_the_voice_there_is_goes_on_when_no_other_can_be_had(mcp_url):
    """A server caps how many credentials a call gets. The new voice's is asked for before the old one is let go: refused, the
    call goes on, and the old voice says the answer when it is through."""
    fake, brain = FakeLive([], word_s=0.05), FakeBrain()

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p = await live_call._placed(base)
            connect = creds.connect

            async def capped(model):
                raise CredentialError("429: this call has had all its credentials")
            creds.connect = capped
            await live_call._put(base, p, tool="research", text=" ".join(f"line{i}" for i in range(60)))                  # 3 s
            await _heard(p, "line3")
            await _type(p, "What is the weather in Tokyo?")
            await _heard(p, "in Tokyo")
            await p.answers(1)
            creds.connect = connect
            return p, creds, await p.hang_up()
    p, creds, rec = asyncio.run(go())
    assert len(fake.sessions) == 1 and p.events[-1]["reason"] == "hangup"
    assert not [e for e in p.events if e["type"] == "realtime.session.provider_reconnected"]
    assert creds.released == [1]
    told = [e["content"] for e in fake.sessions[0]["sent"] if e["type"] == "session.instructions.append"]
    assert [c == live_mod.CUT_OFF for c in told].index(True) == len(told) - 2 and "Tokyo" in told[-1]     # then the answer, and no more


def test_data_the_old_voice_had_not_taken_in_goes_to_the_new_one_and_is_not_called_refused(mcp_url):
    fake, brain = FakeLive([], word_s=0.05, unfinished="forecast page"), FakeBrain()

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p = await live_call._placed(base)
            await live_call._put(base, p, tool="research", text=" ".join(f"line{i}" for i in range(400)))
            await _heard(p, "line3")
            await live_call._put(base, p, tool="screen", text="The caller opened the forecast page.", respond=False)
            await _type(p, "What is the weather in Tokyo?")
            await _heard(p, "in Tokyo")
            await p.answers(1)
            await p.hang_up()
            return p
    p = asyncio.run(go())
    assert len(fake.sessions) == 2
    (kept,) = [e for e in fake.sessions[1]["sent"] if e["type"] == "session.thinking.append"]
    assert kept["content"].endswith("The caller opened the forecast page.") and "forecast page" not in _said(p)
    assert not [e for e in p.events if e["type"].endswith(".refused") or e["type"] == "error"]


def test_a_voice_that_goes_without_a_word_as_it_is_replaced_is_replaced_once(mcp_url):
    """Its connection ends while its last count is waited for: the harness's own doing, and no drop to make up for."""
    fake, brain = FakeLive([], word_s=0.05, silent_close=True), FakeBrain()

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p = await live_call._placed(base)
            await live_call._put(base, p, tool="research", text=" ".join(f"line{i}" for i in range(400)))
            await _heard(p, "line3")
            await _type(p, "What is the weather in Tokyo?")
            await _heard(p, "in Tokyo")
            await p.answers(1)
            await asyncio.sleep(0.5)
            await p.hang_up()
            return p
    p = asyncio.run(go())
    assert len(fake.sessions) == 2
    assert len([e for e in p.events if e["type"] == "realtime.session.provider_reconnected"]) == 1


def test_words_typed_while_the_voice_says_nothing_cut_nothing_off(mcp_url):
    fake, brain = FakeLive([], word_s=0.05), FakeBrain()

    async def go():
        async with live_call.serving(mcp_url, fake, brain) as (base, server, creds):
            p = await live_call._placed(base)
            await _type(p, "What is the weather in Paris?")
            await _heard(p, "in Paris")
            await p.answers(1)
            await _quiet(server, p)
            await _type(p, "What is the weather in Tokyo?")
            await _heard(p, "in Tokyo")
            await p.answers(2)
            await p.hang_up()
            return p
    p = asyncio.run(go())
    assert len(fake.sessions) == 1 and _cleared(p) == 0
