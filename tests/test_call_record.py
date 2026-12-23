"""A call's record and its event stream, without a provider (design §6): one turn holds what the person said,
what the model said, every tool call and its result; the stream is gapless; a barge-in cancels the turn."""
import asyncio
import json

from realtime_harness.call import TURN_END_GRACE_S, CallRecord, openai_image_usage, with_images
from realtime_harness.device import DeviceSerializer


def _record():
    events = []
    rec = CallRecord("hsess_x", "chrn_h", "gpt-realtime-2.1", lambda e: events.append({**e, "sequence_number": len(events)}))
    return rec, events


def test_one_turn_holds_the_words_the_call_its_result_and_the_answer():
    async def go():
        rec, events = _record()
        for d in ("Let me ", "check."):
            rec.model_said(d)
        rec.response_ended()                       # the provider's first response ends before the call starts
        rec.call_started("call_1", "weather", {"city": "Paris"})
        rec.call_finished("call_1", {"status": "done", "output": "clear, 18"})
        rec.call_started("call_1", "weather", {"city": "Paris"})          # a broadcast frame seen twice
        rec.user_said("What is the weather in Paris?")                   # transcribed after the answer began
        rec.model_said("It is clear.")
        rec.usage(type("U", (), {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cache_read_input_tokens": 2,
                                 "input_audio_tokens": 3, "output_audio_tokens": 4})())
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        assert len(rec.turns) == 1
        t = rec.turns[0]
        assert t.status == "completed"
        assert [i["type"] for i in t.output] == ["message", "function_call", "function_call_output", "message"]
        assert t.output[0]["content"][0]["text"] == "Let me check." and t.output[3]["content"][0]["text"] == "It is clear."
        assert t.output[1]["call_id"] == t.output[2]["call_id"] == "call_1"
        assert json.loads(t.output[1]["arguments"]) == {"city": "Paris"}
        assert t.input[0]["content"][0]["text"] == "What is the weather in Paris?"
        assert t.usage == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cache_read_tokens": 2,
                           "input_audio_tokens": 3, "output_audio_tokens": 4}
        types = [e["type"] for e in events]
        assert types[0] == "response.created" and types[-1] == "response.completed"
        assert [e["sequence_number"] for e in events] == list(range(len(events)))
        assert types.count("realtime.output_transcript.done") == 2
        fc = types.index("response.function_call_arguments.done")              # between the call's added and done
        assert types[fc - 1] == "response.output_item.added" and types[fc + 1] == "response.output_item.done"
    asyncio.run(go())


def test_a_turn_waits_for_its_pending_call():
    async def go():
        rec, _ = _record()
        rec.model_said("One moment.")
        rec.call_started("call_9", "order_status", "{}")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        assert rec.current is not None and rec.turns[0].status == "in_progress"      # the call is not answered yet
        rec.call_finished("call_9", "shipped")
        rec.model_said("It shipped.")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        assert rec.turns[0].status == "completed" and rec.current is None
    asyncio.run(go())


def test_a_barge_in_cancels_the_turn_and_the_next_words_open_another():
    async def go():
        rec, events = _record()
        rec.model_said("A long story begins")
        rec.speech_started()
        rec.end_turn("cancelled")
        rec.user_said("Stop, please.")
        rec.model_said("Of course.")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        assert [t.status for t in rec.turns] == ["cancelled", "completed"]
        assert rec.turns[0].output[0]["status"] == "incomplete"
        assert rec.turns[1].input[0]["content"][0]["text"] == "Stop, please."
        assert rec.turns[1].previous_response_id == rec.turns[0].id
        failed = [e for e in events if e["type"] == "response.failed"]
        assert failed and failed[0]["response"]["status"] == "cancelled"      # never reported as failed
    asyncio.run(go())


def test_the_device_narrows_a_call_and_never_widens_it():
    async def go():
        from realtime_harness.call import _gate_class
        from realtime_harness.device import in_stream_mute
        seen = []
        s = DeviceSerializer(seen.append)
        frames = await s.deserialize(b"\x01\x00" * 2400)
        assert len(frames) == 1                                           # Pipecat 1.19: always a list
        frame = frames[0]
        assert frame.sample_rate == 24000 and frame.num_channels == 1
        assert await s.deserialize(b"") == []
        # the mute goes with the audio, to the gate (device.in_stream_mute); the rest is an event, and no frame
        mark = await s.deserialize(json.dumps({"type": "realtime.input.mute"}))
        assert [type(m) for m in mark] == [in_stream_mute()] and mark[0].muted
        assert await s.deserialize(json.dumps({"type": "session.update", "session": {"instructions": "x"}})) == []
        await s.deserialize("not json")
        assert [e.get("type") for e in seen] == ["session.update", None]
        gate = _gate_class()()
        assert gate.passes(frame)
        gate.muted = True
        assert not gate.passes(frame)                                     # muted: no audio reaches the model
    asyncio.run(go())


def test_a_turn_with_results_in_waits_for_the_answer_to_them():
    async def go():
        rec, _ = _record()
        rec.model_said("Checking.")
        rec.call_started("call_2", "weather", "{}")
        rec.call_finished("call_2", "clear")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.4)            # the model is still thinking about the result
        assert rec.current is not None and len(rec.turns) == 1
        rec.model_said("It is clear.")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        assert len(rec.turns) == 1 and rec.turns[0].status == "completed"
        assert rec.turns[0].output[-1]["content"][0]["text"] == "It is clear."
    asyncio.run(go())


def test_a_result_that_outlives_its_turn_is_recorded_where_the_model_takes_it():
    async def go():
        rec, events = _record()
        rec.model_said("Checking the order.")
        rec.call_started("call_o", "order_status", {"order": "4417"})
        rec.speech_started()
        rec.end_turn("cancelled")                    # the caller spoke while the call ran
        rec.user_said("And the weather in Paris?")
        rec.model_said("It is clear in Paris.")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        rec.call_finished("call_o", "Order 4417 has shipped.")
        rec.model_said("Your order has shipped.")
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        first, second, third = rec.turns
        assert first.status == "cancelled" and [i["type"] for i in first.output] == ["message", "function_call"]
        assert second.status == "completed"
        assert [i["type"] for i in third.output] == ["function_call_output", "message"] and third.status == "completed"
        assert third.output[0]["call_id"] == "call_o"
        # nothing about a response after its terminal event
        ended = set()
        for e in events:
            rid = e.get("response_id") or (e.get("response") or {}).get("id")
            assert rid not in ended, e["type"]
            if e["type"] in ("response.completed", "response.failed", "response.incomplete"):
                ended.add(rid)
    asyncio.run(go())


def test_a_provider_drop_fails_a_turn_it_cut_off_and_keeps_one_it_had_answered():
    async def go():
        rec, _ = _record()
        rec.model_said("It is clear.")
        rec.response_ended()                       # answered; only the end-of-turn grace is left
        rec.provider_lost()
        rec.model_said("Let me check")             # the next turn, cut off mid-sentence
        rec.provider_lost()
        assert [t.status for t in rec.turns] == ["completed", "failed"]
        assert rec.turns[1].output[0]["status"] == "incomplete"
    asyncio.run(go())


def test_a_call_with_tools_is_told_how_to_speak_of_its_work():
    from realtime_harness.call import WHILE_YOU_WORK, call_instructions
    assert call_instructions("Be brief.", True) == "Be brief.\n\n" + WHILE_YOU_WORK
    assert call_instructions("Be brief.", False) == "Be brief."
    assert call_instructions("", True) == WHILE_YOU_WORK and call_instructions("", False) is None


def test_each_provider_response_is_its_own_message():
    async def go():
        rec, _ = _record()
        rec.model_said("Checking both.")
        rec.call_started("c1", "weather", "{}")
        rec.call_finished("c1", "clear")
        rec.model_said("Paris is clear.")
        rec.response_ended()
        rec.model_said("Your order has shipped.")             # the provider's next response, same turn
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.2)
        texts = [i["content"][0]["text"] for i in rec.turns[0].output if i["type"] == "message"]
        assert texts == ["Checking both.", "Paris is clear.", "Your order has shipped."]
    asyncio.run(go())


# A response.done's usage on the OpenAI realtime wire with an image in the input, part of it cached (GA shape).
IMAGE_USAGE = {"total_tokens": 1330, "input_tokens": 1300, "output_tokens": 30,
               "input_token_details": {"text_tokens": 200, "audio_tokens": 100, "image_tokens": 1000, "cached_tokens": 640,
                                       "cached_tokens_details": {"text_tokens": 128, "audio_tokens": 0, "image_tokens": 512}},
               "output_token_details": {"text_tokens": 10, "audio_tokens": 20}}


def test_the_openai_usage_names_its_image_tokens_and_the_cached_ones():
    assert openai_image_usage(IMAGE_USAGE) == {"input_image_tokens": 1000, "cache_read_image_tokens": 512}
    # an image none of which was cached: one key; no image, or no details at all: no key, never a made-up zero
    assert openai_image_usage({"input_token_details": {"image_tokens": 85, "cached_tokens": 0}}) == {"input_image_tokens": 85}
    assert openai_image_usage({"input_token_details": {"text_tokens": 80, "audio_tokens": 20, "cached_tokens": 0}}) == {}
    assert openai_image_usage({"input_tokens": 100}) == {} and openai_image_usage(None) == {}


def test_image_tokens_reach_the_turn_and_the_call_and_are_summed_like_the_audio_ones():
    from pipecat.metrics.metrics import LLMTokenUsage
    rec, _ = _record()

    def pipecat_usage(u: dict):
        """What Pipecat 1.14.0's realtime service makes of a response.done usage: no image counts."""
        d = u["input_token_details"]
        return LLMTokenUsage(prompt_tokens=u["input_tokens"], completion_tokens=u["output_tokens"],
                             total_tokens=u["total_tokens"], cache_read_input_tokens=d["cached_tokens"],
                             input_audio_tokens=d["audio_tokens"], output_audio_tokens=u["output_token_details"]["audio_tokens"])
    rec.open_turn()
    rec.usage(with_images(pipecat_usage(IMAGE_USAGE), openai_image_usage(IMAGE_USAGE)))
    first = rec.turns[0].usage
    assert first["input_image_tokens"] == 1000 and first["cache_read_image_tokens"] == 512
    assert first["input_tokens"] == 1300 and first["cache_read_tokens"] == 640 and first["input_audio_tokens"] == 100
    # a response with no image: no key on its own, and the sum keeps the earlier ones
    plain = {"total_tokens": 130, "input_tokens": 100, "output_tokens": 30, "output_token_details": {"audio_tokens": 20},
             "input_token_details": {"text_tokens": 80, "audio_tokens": 20, "cached_tokens": 0}}
    assert with_images(pipecat_usage(plain), openai_image_usage(plain)).__class__ is LLMTokenUsage
    rec.usage(with_images(pipecat_usage(plain), openai_image_usage(plain)))
    assert rec.turns[0].usage["input_image_tokens"] == 1000 and rec.turns[0].usage["input_tokens"] == 1400
    rec.end_turn()
    rec.open_turn()
    rec.usage(with_images(pipecat_usage(plain), openai_image_usage(plain)))
    assert not set(rec.turns[1].usage) & {"input_image_tokens", "cache_read_image_tokens"}
    rec.usage(with_images(pipecat_usage(IMAGE_USAGE), openai_image_usage(IMAGE_USAGE)))
    assert rec.turns[1].usage["input_image_tokens"] == 1000 and rec.turns[1].usage["cache_read_image_tokens"] == 512
    assert rec.call_usage["input_image_tokens"] == 2000 and rec.call_usage["cache_read_image_tokens"] == 1024
    assert rec.call_usage["input_tokens"] == 2800 and rec.call_usage["cache_read_tokens"] == 1280


# ── the caller's words while they speak (design §6.2 item 4: realtime.input_transcript.delta / .done) ──────────────
def test_the_callers_words_stream_as_deltas_on_the_message_the_final_words_are():
    rec, events = _record()
    for d in (" Hello,", " build a", " hello world.py file."):
        rec.user_saying(d)
    rec.user_said("Hello, build a hello world.py file.")
    deltas = [e for e in events if e["type"] == "realtime.input_transcript.delta"]
    done = [e for e in events if e["type"] == "realtime.input_transcript.done"]
    assert [d["delta"] for d in deltas] == ["Hello,", " build a", " hello world.py file."]   # the first piece's leading space dropped
    assert len(done) == 1 and {d["item_id"] for d in deltas} == {done[0]["item_id"]}
    assert done[0]["transcript"] == "Hello, build a hello world.py file."
    # the deltas come before the final words, and the recorded message is the one the deltas named
    assert events.index(deltas[-1]) < events.index(done[0])
    assert rec.pending_input[0]["id"] == done[0]["item_id"]
    # the next utterance is a new message
    rec.user_saying("And run it.")
    rec.user_said("And run it.")
    nxt = [e for e in events if e["type"] == "realtime.input_transcript.done"][1]
    assert nxt["item_id"] != done[0]["item_id"]
    assert [e["item_id"] for e in events if e["type"] == "realtime.input_transcript.delta"][-1] == nxt["item_id"]


def test_two_utterances_the_provider_names_apart_keep_their_own_messages():
    rec, events = _record()
    rec.user_saying("First", "item_a")
    rec.user_saying("Second", "item_b")          # OpenAI: the next utterance's pieces before the first's final words
    rec.user_said("First thing.", "item_a")
    rec.user_said("Second thing.", "item_b")
    d = {e["delta"]: e["item_id"] for e in events if e["type"] == "realtime.input_transcript.delta"}
    f = {e["transcript"]: e["item_id"] for e in events if e["type"] == "realtime.input_transcript.done"}
    assert d["First"] == f["First thing."] and d["Second"] == f["Second thing."] and f["First thing."] != f["Second thing."]


def test_a_final_transcript_with_no_pieces_before_it_is_as_before_and_empty_pieces_say_nothing():
    rec, events = _record()
    rec.user_saying("")
    rec.user_saying("   ")
    rec.user_said("Just this.")
    assert [e["type"] for e in events] == ["realtime.input_transcript.done"]
    assert rec.pending_input[0]["content"][0]["text"] == "Just this."


def test_a_provider_that_sends_the_utterance_so_far_streams_each_word_once():
    rec, events = _record()
    for so_far in (" 好,", " 好,你", " 好,你现在", " 好,你现在", " 好,你现在知道 吗"):
        rec.user_saying_whole(so_far)
    rec.user_said("好,你现在知道吗")
    deltas = [e["delta"] for e in events if e["type"] == "realtime.input_transcript.delta"]
    assert deltas == ["好,", "你", "现在", "知道 吗"]
    rec.user_saying_whole("好")                    # the next utterance starts over
    assert [e["delta"] for e in events if e["type"] == "realtime.input_transcript.delta"][-1] == "好"


def test_an_answer_that_ran_into_the_sentence_before_it_ends_its_turn_soon(monkeypatch):
    """The result came while the voice was still saying that it is looking, and it went on into the answer: one message, begun
    before the result. The turn does not wait the whole time a model may take to begin an answer."""
    from realtime_harness import call
    monkeypatch.setattr(call, "SPOKE_ON_WAIT_S", 0.2)

    async def go(on: str):
        rec, events = _record()
        rec.call_started("call_1", "weather", {"city": "Tokyo"})
        rec.model_said("One moment")
        rec.call_finished("call_1", "clear, 18")
        if on:
            rec.model_said(on)
        rec.response_ended()
        await asyncio.sleep(TURN_END_GRACE_S + 0.5)
        return [e["type"] for e in events if e["type"] == "response.completed"], rec.turns[0].output[1]
    done, said = asyncio.run(go(", please. It is clear."))
    assert done == ["response.completed"] and said["content"][0]["text"] == "One moment, please. It is clear."
    assert asyncio.run(go(""))[0] == []                         # nothing said since: the answer is still to come
