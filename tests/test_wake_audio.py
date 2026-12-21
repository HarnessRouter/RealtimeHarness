"""A call placed to wake a conversation keeps the audio that woke it.

A page that rests a call places a new one when the person speaks, and its device starts sending as soon as it is on the
call, while the call is still opening its tool servers and its provider session is not ready yet. Everything the device
sends in that time waits on the call's own socket; then it is read all at once. The device's mute and unmute went into
effect as they were read, ahead of the audio read with them, so a hold-to-talk sentence that was let go of before the
call was ready (unmute, the sentence, mute) reached the model as nothing: the mute that followed it had already closed
the gate it went through. Now the device's mute and unmute take effect where they came in its audio, and the audio
waits, in order, for the provider's session, and goes into it before anything said after.

A page that holds what the person says until the call is live sends it then, all at once: up to a minute of audio, before
the provider's session is ready. It all reaches the provider, in order: the mute that ends it takes effect after it, and
the bound holds two minutes and cuts the oldest to the sample.

A page that joins with its microphone off says so as its socket opens (realtime.input.mute), and unmutes when the
person talks, both before the call runs. The mute's own step (the silence after it) ran after the unmute that followed
it, and shut the gate again: the whole call was muted, and nothing the person said reached the model (2026-12-21: the
page's frames from 06:46:10Z to 06:46:26Z, and no realtime.input_transcript.done). Now the latest of the device's mute
and unmute is the one in force, on the WebSocket device and over WebRTC.

What waits is bounded (call.HELD_AUDIO_MAX_S): past it the oldest goes, and the record counts it as audio the model
never had (undelivered.audio_ms), as it counts what is still held when a call ends.
"""
import array
import asyncio
import json
import random

import httpx
import pytest
import websockets

from fake_gemini import FakeGemini
from fake_provider import FakeRealtime
from realtime_harness import call as call_mod
from realtime_harness import tools as tools_mod
from test_call_e2e import H, SPEECH, Phone

RATE = 24000
FRAME_S = 0.1
# the sentence said while the call wakes, 1.5 s of it, and what is said once it is live: each 100 ms frame a level of its
# own, so what the provider heard says which frames it had, in which order, and how many times
SENTENCE = [5000 + 100 * i for i in range(15)]
LATER = [12000 + 100 * i for i in range(5)]
OPENING_S = 2.0         # the call's tool servers take this long to open: the sentence is over before the call runs
READY_S = 1.0           # and the provider's session is ready this long after the call asks for it


# the woken call of 2026-12-21: on the call at 06:46:08.83Z, the call ran at 06:46:10.54Z, its provider was ready at
# 06:46:11.39Z, and the page sent the person's frames from about 06:46:10Z: before the call ran, while its provider got
# ready, and after
JOINED_OPENING_S = 1.7
JOINED_READY_S = 0.85
JOINED_SPEAKS_AFTER_S = 1.1
SPOKEN = [3000 + 100 * i for i in range(30)]
MUTED_AFTER = [9000, 9100]          # sent after the person let go: never heard


# a page that holds the person's words until the call is live sends them then, unmute first, all at once: up to a minute
# of audio, as fast as its socket takes it. Each 100 ms frame is noise of its own, so a frame lost, cut or out of place
# shows in what the provider heard
BURST_S = 60.0
BURST_READY_S = 0.64        # the provider is ready this long after the call is live (06:46:10.75Z to 06:46:11.39Z)


def _burst() -> list[bytes]:
    rnd = random.Random(1221)
    return [rnd.randbytes(int(RATE * FRAME_S) * 2) for _ in range(round(BURST_S / FRAME_S))]


async def _live_then_burst(p: Phone, frames: list[bytes], one_message: bool) -> None:
    """The page: muted as it joins, then, once the call says it is live, the unmute and the whole of what it held, as
    one message or frame by frame with no pause, and the mute as the person had let go already."""
    await p.ws.send(json.dumps({"type": "realtime.input.mute"}))
    await _until(lambda: any(e.get("type") == "realtime.session.live" for e in p.page), timeout=15)
    await p.ws.send(json.dumps({"type": "realtime.input.unmute"}))
    for m in ([b"".join(frames)] if one_message else frames):
        await p.ws.send(m)
    await p.ws.send(json.dumps({"type": "realtime.input.mute"}))


def _all_of_it_in_order(pcm: bytes, frames: list[bytes]) -> None:
    sent = b"".join(frames)
    assert len(pcm) >= len(sent), (len(pcm), len(sent))
    if pcm[:len(sent)] != sent:
        at = next(i for i in range(0, len(sent), len(frames[0])) if pcm[i:i + len(frames[0])] != sent[i:i + len(frames[0])])
        raise AssertionError(f"what the provider heard differs from what was sent from frame {at // len(frames[0])} "
                             f"of {len(frames)} on (heard {len(pcm)} bytes, sent {len(sent)})")
    assert not any(pcm[len(sent):]), "after it, only the silence that follows the mute"


BURSTS = pytest.mark.parametrize("one_message", [False, True], ids=["frame-by-frame", "one-message"])


def _frame(level: int) -> bytes:
    return int(level).to_bytes(2, "little", signed=True) * int(RATE * FRAME_S)


def _open_after(monkeypatch, seconds: float) -> None:
    """Tool servers that take `seconds` to open, as remote ones do: the call runs that long after its device is on it."""
    opened = tools_mod.ToolExecutor.open

    async def slow(self):
        await asyncio.sleep(seconds)
        return await opened(self)
    monkeypatch.setattr(tools_mod.ToolExecutor, "open", slow)


@pytest.fixture
def slow_opening(monkeypatch):
    _open_after(monkeypatch, OPENING_S)


async def _wake(base: str) -> Phone:
    """A page placing a call to wake its conversation: on the call as soon as it has it, without waiting to hear that
    the call is live."""
    p = Phone(base)
    async with httpx.AsyncClient() as c:
        s = (await c.post(f"{base}/v1/realtime/sessions", headers=H, json={})).json()
    p.id, p.url = s["id"], s["connect"]["url"]
    p._follow = asyncio.create_task(p._stream())
    p.ws = await websockets.connect(f"{p.url}?token={s['connect']['token']}")
    p.token = json.loads(await p.ws.recv())["token"]
    p._read = asyncio.create_task(p._drain(p.ws))
    return p


async def _hold_to_talk(ws, levels: list[int]) -> None:
    """Hold to talk, say it in real time, let go: the page's unmute, its microphone's frames, its mute."""
    await ws.send(json.dumps({"type": "realtime.input.unmute"}))
    for level in levels:
        await ws.send(_frame(level))
        await asyncio.sleep(FRAME_S)
    await ws.send(json.dumps({"type": "realtime.input.mute"}))


def _heard(pcm: bytes, rate: int) -> list[tuple[int, float]]:
    """What a provider heard, as (level, seconds) per stretch of one level, silence and the few samples where a
    resampler moves from one level to the next left out."""
    samples = array.array("h")
    samples.frombytes(bytes(pcm[:len(pcm) // 2 * 2]))
    runs: list[list[int]] = []
    for v in samples:
        level = round(v / 100) * 100
        if runs and runs[-1][0] == level:
            runs[-1][1] += 1
        else:
            runs.append([level, 1])
    return [(level, n / rate) for level, n in runs if level and n >= rate * 0.02]


def _whole_and_in_order(heard: list[tuple[int, float]], levels: list[int] | None = None) -> None:
    assert [level for level, _ in heard] == (SENTENCE + LATER if levels is None else levels), heard
    assert all(abs(s - FRAME_S) < 0.01 for _, s in heard), heard


async def _joins_and_speaks(p: Phone, ready, muted_at_open: bool) -> list[bool]:
    """The page's own join: its microphone off as its socket opens (realtime.input.mute, `muted_at_open`), the unmute
    right after the resume token, and a moment later the person's frames, in real time; then they let go (mute), and the
    page sends two more frames. Says, per frame, whether the provider's session was ready when it went."""
    if muted_at_open:
        await p.ws.send(json.dumps({"type": "realtime.input.mute"}))
    await p.ws.send(json.dumps({"type": "realtime.input.unmute"}))
    await asyncio.sleep(JOINED_SPEAKS_AFTER_S)
    when = []
    for level in SPOKEN:
        when.append(ready())
        await p.ws.send(_frame(level))
        await asyncio.sleep(FRAME_S)
    await p.ws.send(json.dumps({"type": "realtime.input.mute"}))
    for level in MUTED_AFTER:
        await p.ws.send(_frame(level))
    return when


async def _until(check, timeout: float = 15.0) -> None:
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.02)


async def _awhile(check, timeout: float) -> None:
    """Until `check`, or `timeout` at most: what was heard is asserted after, and says what went wrong."""
    try:
        await _until(check, timeout)
    except TimeoutError:
        pass


JOINS = pytest.mark.parametrize("muted_at_open", [True, False], ids=["muted-at-open-then-unmuted", "unmuted-only"])


def test_the_sentence_that_wakes_a_call_reaches_its_new_session_whole_and_before_what_is_said_after(mcp_url, slow_opening):
    from test_call_e2e import serving

    async def go():
        fake = FakeRealtime(["Are you there?", "Hello again."], session_delays=[READY_S])
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            await p.ws.send(json.dumps({"type": "realtime.input.mute"}))     # the page joins with its microphone off
            await _hold_to_talk(p.ws, SENTENCE)
            # the whole sentence was said before the call was live and before its provider session was ready
            assert not any(e["type"] == "realtime.session.live" for e in p.events)
            assert not any(s["ready"] for s in fake.sessions)
            await _until(lambda: fake.sessions and fake.sessions[0]["ready"])
            await _hold_to_talk(p.ws, LATER)
            await _until(lambda: LATER[-1] in [lv for lv, _ in _heard(fake.sessions[0]["pcm"], RATE)])
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert len(fake.sessions) == 1
    _whole_and_in_order(_heard(fake.sessions[0]["pcm"], RATE))
    assert rec["undelivered"]["audio_ms"] == 0


def test_on_gemini_the_sentence_that_wakes_a_call_reaches_its_new_session_whole_and_before_what_is_said_after(
        mcp_url, slow_opening, monkeypatch):
    pytest.importorskip("google.genai")
    from test_gemini_call import loopback, serving
    loopback.__wrapped__(monkeypatch)                                     # the scripted provider on plain ws:// loopback

    async def go():
        fake = FakeGemini(["Are you there?", "Hello again."], setup_delay=READY_S)
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            await p.ws.send(json.dumps({"type": "realtime.input.mute"}))
            await _hold_to_talk(p.ws, SENTENCE)
            assert not any(e["type"] == "realtime.session.live" for e in p.events)
            assert not any(c["ready"] for c in fake.connections)
            await _until(lambda: fake.connections and fake.connections[0]["ready"])
            await _hold_to_talk(p.ws, LATER)
            await _until(lambda: fake.connections[0]["rate"] and LATER[-1] in [
                lv for lv, _ in _heard(fake.connections[0]["pcm"], fake.connections[0]["rate"])])
            rec = await p.hang_up()
        return fake, rec
    fake, rec = asyncio.run(go())
    assert len(fake.connections) == 1
    conn = fake.connections[0]
    _whole_and_in_order(_heard(conn["pcm"], conn["rate"]))
    assert rec["undelivered"]["audio_ms"] == 0


def test_a_mute_still_closes_the_gate_for_what_comes_after_it_and_an_unmute_opens_it(mcp_url, slow_opening):
    """What the device sends while muted never reaches the model, wherever it falls in what waits for the call."""
    from test_call_e2e import serving

    async def go():
        fake = FakeRealtime(["Are you there?"], session_delays=[READY_S])
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            await p.ws.send(json.dumps({"type": "realtime.input.mute"}))
            for level in (20000, 20100):                                # sent while muted: never heard
                await p.ws.send(_frame(level))
            await _hold_to_talk(p.ws, SENTENCE)
            for level in (20200, 20300):                                # after the mute: never heard
                await p.ws.send(_frame(level))
            await _until(lambda: fake.sessions and fake.sessions[0]["ready"])
            await _hold_to_talk(p.ws, LATER)
            await _until(lambda: LATER[-1] in [lv for lv, _ in _heard(fake.sessions[0]["pcm"], RATE)])
            await p.hang_up()
        return fake
    fake = asyncio.run(go())
    _whole_and_in_order(_heard(fake.sessions[0]["pcm"], RATE))


@JOINS
def test_a_page_that_unmutes_as_it_joins_is_heard_before_and_after_the_provider_is_ready(mcp_url, monkeypatch, muted_at_open):
    """2026-12-21, the woken call: the page muted as its socket opened and unmuted right after the resume token, before
    the call ran; its frames went from before the call ran to well after its provider was ready, and the model heard
    none of them. The device's last word (unmuted) is the one in force: every frame reaches the provider, in order, the
    caller's words come back as realtime.input_transcript.done, and the mute at the end still closes the gate."""
    from test_call_e2e import serving
    _open_after(monkeypatch, JOINED_OPENING_S)

    async def go():
        fake = FakeRealtime(["Are you still there?"], session_delays=[JOINED_READY_S])
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            when = await _joins_and_speaks(p, lambda: bool(fake.sessions and fake.sessions[0]["ready"]), muted_at_open)
            await _awhile(lambda: any(e["type"] == "realtime.input_transcript.done" for e in p.events), 6)
            await p.hang_up()
        return fake, p, when
    fake, p, when = asyncio.run(go())
    assert not all(when) and any(when)                  # spoken while the provider was not ready, and after it was
    assert len(fake.sessions) == 1
    _whole_and_in_order(_heard(fake.sessions[0]["pcm"], RATE), SPOKEN)
    done = [e for e in p.events if e["type"] == "realtime.input_transcript.done"]
    assert [e["transcript"] for e in done] == ["Are you still there?"]


@JOINS
def test_on_gemini_a_page_that_unmutes_as_it_joins_is_heard_before_and_after_the_provider_is_ready(mcp_url, monkeypatch, muted_at_open):
    pytest.importorskip("google.genai")
    from test_gemini_call import loopback, serving
    loopback.__wrapped__(monkeypatch)
    _open_after(monkeypatch, JOINED_OPENING_S)

    async def go():
        fake = FakeGemini(["Are you still there?"], setup_delay=JOINED_READY_S)
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            when = await _joins_and_speaks(p, lambda: bool(fake.connections and fake.connections[0]["ready"]), muted_at_open)
            await _awhile(lambda: any(e["type"] == "realtime.input_transcript.done" for e in p.events), 6)
            await p.hang_up()
        return fake, p, when
    fake, p, when = asyncio.run(go())
    assert not all(when) and any(when)
    assert len(fake.connections) == 1
    conn = fake.connections[0]
    _whole_and_in_order(_heard(conn["pcm"], conn["rate"]), SPOKEN)
    assert any("Are you still there?" in e["transcript"] for e in p.events if e["type"] == "realtime.input_transcript.done")


def test_an_unmute_that_comes_right_after_a_mute_leaves_the_gate_open():
    """Over WebRTC the device's mute and unmute come on the data channel and take effect as they come (run_call's
    on_device_event: the gate shuts at once, and the mute's silence follows in a step of its own). A mute and the unmute
    right after it, read in one go, must leave the gate open, as the device left it."""
    async def go():
        gate = call_mod._gate_class()()
        loop = asyncio.get_running_loop()
        gate.muted = True                                   # as run_call's on_device_event takes a mute
        mute = loop.create_task(gate.mute())
        gate.unmute()                                       # and the unmute read with it
        await mute
        opened = not gate.muted
        gate.muted = True                                   # a mute on its own still shuts it
        await gate.mute()
        return opened, gate.muted
    assert asyncio.run(go()) == (True, True)


@BURSTS
def test_a_minute_of_audio_sent_at_once_after_live_reaches_the_provider_whole_and_in_order(mcp_url, one_message):
    from test_call_e2e import serving

    async def go():
        fake = FakeRealtime(["Are you still there?"], session_delays=[BURST_READY_S])
        frames = _burst()
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            await _live_then_burst(p, frames, one_message)
            await _awhile(lambda: bool(fake.sessions) and len(fake.sessions[0]["pcm"]) >= len(frames) * len(frames[0]) + RATE * 2,
                          30)
            rec = await p.hang_up()
        return fake, rec, frames
    fake, rec, frames = asyncio.run(go())
    assert len(fake.sessions) == 1
    _all_of_it_in_order(bytes(fake.sessions[0]["pcm"]), frames)
    assert fake.sessions[0]["largest_append"] <= RATE * 2 * call_mod.AUDIO_PIECE_S      # a minute in one goes as pieces
    assert rec["undelivered"]["audio_ms"] == 0


@BURSTS
def test_on_gemini_a_minute_of_audio_sent_at_once_after_live_reaches_the_provider_whole_and_in_order(
        mcp_url, monkeypatch, one_message):
    pytest.importorskip("google.genai")
    from test_gemini_call import loopback, serving
    loopback.__wrapped__(monkeypatch)

    async def go():
        fake = FakeGemini(["Are you still there?"], setup_delay=BURST_READY_S)
        frames = _burst()
        async with serving(mcp_url, fake) as (base, _, _):
            p = await _wake(base)
            await _live_then_burst(p, frames, one_message)
            await _awhile(lambda: bool(fake.connections) and len(fake.connections[0]["pcm"]) >= len(frames) * len(frames[0]) + RATE * 2,
                          30)
            rec = await p.hang_up()
        return fake, rec, frames
    fake, rec, frames = asyncio.run(go())
    assert len(fake.connections) == 1 and fake.connections[0]["rate"] == RATE
    _all_of_it_in_order(bytes(fake.connections[0]["pcm"]), frames)
    assert fake.connections[0]["largest_input"] <= RATE * 2 * call_mod.AUDIO_PIECE_S
    assert rec["undelivered"]["audio_ms"] == 0


def test_the_audio_held_for_a_session_is_bounded_and_the_latest_of_it_is_kept():
    from pipecat.frames.frames import InputAudioRawFrame
    over = 100                                                              # ten seconds more than it holds
    frames = [InputAudioRawFrame(audio=bytes([i % 256]) * 4800, sample_rate=RATE, num_channels=1)
              for i in range(round(call_mod.HELD_AUDIO_MAX_S / FRAME_S) + over)]
    held, sent = call_mod.HeldAudio(), []
    for f in frames:
        held.hold(f)
    assert round(held.ms) == call_mod.HELD_AUDIO_MAX_S * 1000
    assert round(held.dropped_ms) == over * FRAME_S * 1000

    async def send(f):
        sent.append(f)
        await asyncio.sleep(0)
    asyncio.run(held.flush(send))
    assert sent == frames[over:]                                            # the latest, whole and in order
    assert held.ms == 0 and not held.busy() and round(held.dropped_ms) == over * FRAME_S * 1000


def test_what_does_not_fit_goes_from_the_oldest_to_the_sample_and_a_long_message_is_cut_not_dropped(monkeypatch):
    """One device message can hold a minute: making room for a tenth of a second must not drop all of it."""
    from pipecat.frames.frames import InputAudioRawFrame
    monkeypatch.setattr(call_mod, "HELD_AUDIO_MAX_S", 1.0)
    rnd = random.Random(7)

    def frame(seconds: float):
        return InputAudioRawFrame(audio=rnd.randbytes(int(RATE * seconds) * 2), sample_rate=RATE, num_channels=1)
    said = [frame(0.8), frame(0.5), frame(0.25)]           # 1.55 s: the oldest 0.55 s goes, from inside the first
    held, sent = call_mod.HeldAudio(), []
    for f in said:
        held.hold(f)
    assert round(held.ms) == 1000 and round(held.dropped_ms) == 550

    async def send(f):
        sent.append(f.audio)
    asyncio.run(held.flush(send))
    assert b"".join(sent) == b"".join(f.audio for f in said)[-RATE * 2:]      # the latest second, to the byte

    long = frame(3.0)                                       # one message longer than all that is held
    held.hold(long)
    sent.clear()
    asyncio.run(held.flush(send))
    assert sent == [long.audio[-RATE * 2:]] and round(held.dropped_ms) == 2550


def test_audio_that_did_not_fit_is_counted_as_audio_the_model_never_had(mcp_url, monkeypatch):
    from test_call_e2e import serving
    monkeypatch.setattr(call_mod, "HELD_AUDIO_MAX_S", 0.5)

    async def go():
        fake = FakeRealtime([], session_delays=[60.0])                     # never ready
        async with serving(mcp_url, fake) as (base, _, _):
            p = await Phone(base).call()
            await p.say()                                                   # 1.32 s: more than the 0.5 s held
            await asyncio.sleep(0.5)
            return await p.hang_up()
    rec = asyncio.run(go())
    said_ms = (len(SPEECH) + 8 * 4800) / 48
    assert rec["undelivered"]["audio_ms"] == pytest.approx(said_ms, abs=1)
