"""Nothing waiting for the provider is dropped on a timer. Words the caller types, a task's result and the caller's audio
wait for the provider's session for as long as the call lasts, and go in when it is ready, however long that takes. When
the call ends first, the record, the end event and the `call.ended` log line count what never reached the model."""
import asyncio
import json
import sys

import pytest
from loguru import logger

from fake_live import FakeBrain, FakeLive
from fake_provider import FakeRealtime
from realtime_harness import call as call_mod
from realtime_harness import logs
from test_call_e2e import SPEECH, Phone

# past every wait there was: 10 s for typed words and a result on the OpenAI wire, and on Gemini, and for a result to find
# the call's device; 5 s for GPT-Live
LATE_S = 11.0
NONE = {"typed": 0, "results": 0, "audio_ms": 0}


@pytest.fixture
def log_lines():
    out: list[str] = []
    logs.setup(None, sink=lambda m: out.append(str(m)))
    yield out
    logger.remove()
    logger.add(sys.stderr)


def test_typed_words_and_a_result_wait_for_an_openai_session_that_is_slow_to_be_ready(mcp_url):
    from test_operator_items import RESULT, _put, serving

    async def go():
        fake = FakeRealtime([], session_delays=[LATE_S])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello there"}))
            r = await _put(c, p.id, tool="research", text=RESULT)
            await p.answers(1)
            return fake, r, await p.hang_up()
    fake, r, rec = asyncio.run(go())
    assert r.status_code == 200, r.text
    items = [m["item"] for m in fake.sessions[0]["sent"] if m["type"] == "conversation.item.create"]
    assert [i["content"][0]["text"] for i in items if i.get("role") == "user"] == ["Hello there"]
    assert [i["output"] for i in items if i["type"] == "function_call_output"] == [RESULT]
    assert rec["undelivered"] == NONE


def test_what_the_call_ends_on_before_the_provider_is_ready_is_counted_in_the_record_the_event_and_the_log(mcp_url, log_lines):
    from test_call_e2e import serving

    async def go():
        fake = FakeRealtime([], session_delays=[60.0])           # never ready
        async with serving(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Are you there?"}))
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "Hello?"}))
            await p.say()                                         # a second of speech and the pause after it
            await asyncio.sleep(0.5)
            return p, await p.hang_up()
    p, rec = asyncio.run(go())
    u = rec["undelivered"]
    assert u["typed"] == 2 and u["results"] == 0 and u["audio_ms"] >= len(SPEECH) / 48
    assert p.events[-1]["type"] == "realtime.session.ended" and p.events[-1]["undelivered"] == u
    ended = next(o for o in log_lines if "call.ended" in o)
    assert f"undelivered_typed=2 undelivered_results=0 dropped_audio_ms={u['audio_ms']}" in ended
    assert "Are you there" not in "".join(log_lines)


def test_audio_held_for_a_session_is_kept_whole_and_sent_in_order():
    from pipecat.frames.frames import InputAudioRawFrame
    held, sent = call_mod.HeldAudio(), []
    frames = [InputAudioRawFrame(audio=bytes([i % 256]) * 4800, sample_rate=24000, num_channels=1) for i in range(300)]
    for f in frames:                                              # 30 s of audio: Gemini kept the last 5 s of it
        held.hold(f)
    assert round(held.ms) == 30_000 and held.busy()

    async def send(f):
        sent.append(f)
        await asyncio.sleep(0)
    asyncio.run(held.flush(send))
    assert sent == frames and held.ms == 0 and not held.busy()


def test_gpt_live_what_the_caller_says_and_types_before_the_session_starts_reaches_it(mcp_url):
    """Pipecat dropped the caller's audio until the session started, and typed words waited 5 s for it, then were
    dropped. Both now wait for it."""
    from test_live_call import MODEL, serving as serving_live
    fake, brain = FakeLive(["What is the weather in Paris?"], start_delay=6.0), FakeBrain()

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "What is the weather in Tokyo?"}))
            await p.say()
            async with asyncio.timeout(25):
                while not ("Tokyo" in json.dumps(brain.requests) and "Paris" in json.dumps(brain.requests)):
                    await asyncio.sleep(0.05)
            return await p.hang_up()
    rec = asyncio.run(go())
    assert rec["undelivered"] == NONE
