"""A provider that goes silent in the middle of a response ends the turn, and usage with no turn to take it
is still counted on the call.

The text turn polls for a cancel every quarter second while it follows a response; that poll used to restart
the silence timer each time, so a provider that stopped mid-response held the turn until the caller's own
limit. And usage the provider reported while no turn was open (a caller who cuts off every answer before its
first word) was dropped, so a server billing the call's record saw none.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import websockets

import realtime_harness.textturn as tt
from realtime_harness.call import CallRecord
from realtime_harness.config import HarnessConfig
from realtime_harness.credentials import Connection
from realtime_harness.textturn import Listener, run_text_turn
from realtime_harness.tools import ToolExecutor


async def _silent_mid_response(ws):
    await ws.send(json.dumps({"type": "session.created", "session": {"model": "m"}}))
    async for raw in ws:
        ev = json.loads(raw)
        if ev.get("type") == "session.update":
            await ws.send(json.dumps({"type": "session.updated", "session": {}}))
        elif ev.get("type") == "response.create":
            await ws.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
            await asyncio.sleep(30)              # and then nothing: the provider went silent mid-response


def test_a_provider_silent_mid_response_ends_the_turn_at_the_event_timeout(monkeypatch):
    monkeypatch.setattr(tt, "EVENT_TIMEOUT_S", 1.0)

    async def go():
        server = await websockets.serve(_silent_mid_response, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        executor = ToolExecutor(HarnessConfig(id="h", name="h"))
        await executor.open()
        t0 = time.monotonic()
        try:
            res = await asyncio.wait_for(run_text_turn(
                Connection(url=f"ws://127.0.0.1:{port}", headers={}, model="m", ref={}), instructions="x",
                executor=executor, history=[], text="hi", listener=Listener(), cancelled=asyncio.Event()), 10)
        finally:
            await executor.close()
            server.close()
        return res, time.monotonic() - t0

    res, took = asyncio.run(go())
    assert res.status == "failed" and res.error["code"] == "provider_error"
    assert took < 5, f"the turn waited {took:.1f}s; the silence limit is 1s"


def test_usage_with_no_turn_open_is_counted_on_the_call():
    rec = CallRecord("s", "h", "m", lambda ev: None)
    u = SimpleNamespace(prompt_tokens=40, completion_tokens=0, total_tokens=40, cache_read_input_tokens=0,
                        input_audio_tokens=40, output_audio_tokens=None)
    rec.usage(u)                                  # no turn has opened: the caller cut the answer off first
    assert rec.turns == []
    assert rec.call_usage["input_tokens"] == 40 and rec.call_usage["input_audio_tokens"] == 40
    rec.open_turn()
    rec.usage(SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, cache_read_input_tokens=2,
                              input_audio_tokens=None, output_audio_tokens=5))
    assert rec.turns[0].usage["input_tokens"] == 10 and rec.turns[0].usage["output_audio_tokens"] == 5
    assert rec.call_usage["input_tokens"] == 50 and rec.call_usage["output_tokens"] == 5
    assert rec.call_usage["cache_read_tokens"] == 2 and rec.call_usage["output_audio_tokens"] == 5
