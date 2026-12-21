"""The device's side of a call, as one socket that outlives any one connection (design §9, item 2; check R-11).

Pipecat's WebSocket transport reads and writes a `DeviceLink` as it would the device's own socket. The call
(the pipeline and the provider's connection) lives as long as the link, not as long as one connection:

- A device that closes its socket with code 1000 hangs up.
- Any other drop pauses the call. The provider connection is held, so the conversation is intact. What the
  model says meanwhile is recorded and not heard. The device comes back with its resume token, within the
  grace window, to the same call. A device that does not come back ends the call with reason `device_lost`.
- A device may come back before the server has noticed the drop (a half-open connection): the new connection
  replaces the old one.

Each connection is read by its own task into one queue, so an old connection that never finishes closing
cannot hold up the next.

The device's audio and its events come on one connection, in one order, and the device's mute and unmute take effect
where they came in it (`in_stream_mute`): what it sent before a mute is heard, what it sent after is not. Everything the
device sends before the call runs (its tool servers and the provider still opening, as when a call is placed to wake a
conversation and the person speaks at once) waits in the queue and is read all at once; a mute read with it then closes
the gate only for the audio after it, never for the sentence it ended.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Callable

from starlette.websockets import WebSocketState

SAMPLE_RATE = 24000
NORMAL_CLOSURE = 1000
_DISCONNECT = {"type": "websocket.disconnect", "code": NORMAL_CLOSURE}


class DeviceLink:
    def __init__(self, websocket, grace_s: float, on_lost: Callable[[], None], on_back: Callable[[], None],
                 on_heard: Callable[[], None] | None = None):
        self.grace_s = grace_s
        self.on_lost = on_lost
        self.on_back = on_back
        self.on_heard = on_heard                    # the first message of each connection: the device is on it
        self._unheard = None
        self.headers: dict = {}
        self.end_reason: str | None = None          # hangup | device_lost, once the device has gone for good
        self._q: asyncio.Queue = asyncio.Queue()
        self._ws = None
        self._lost_at: float | None = None
        self._closed = False
        self._readers: dict = {}
        self._done: dict = {}
        self.attach(websocket)

    # ── what Pipecat's transport uses ────────────────────────────────────────────────────────
    @property
    def client_state(self) -> WebSocketState:
        return WebSocketState.DISCONNECTED if self._closed else WebSocketState.CONNECTED

    @property
    def application_state(self) -> WebSocketState:
        return self.client_state

    @property
    def paused(self) -> bool:
        return self._ws is None and not self._closed

    async def receive(self) -> dict:
        while True:
            if self._closed:
                return _DISCONNECT
            if self._ws is None:
                left = (self._lost_at or 0) + self.grace_s - time.monotonic()
                if left <= 0:
                    self.end_reason = self.end_reason or "device_lost"
                    self._closed = True
                    return _DISCONNECT
                try:
                    ws, msg = await asyncio.wait_for(self._q.get(), left)
                except asyncio.TimeoutError:
                    continue
            else:
                ws, msg = await self._q.get()
            if ws is None or ws is not self._ws:
                continue                               # a replaced connection's late messages, or a wake-up
            if msg.get("type") == "websocket.disconnect":
                if msg.get("code") == NORMAL_CLOSURE:
                    self.end_reason = "hangup"
                    self._release(ws)
                    self._ws = None
                    self._closed = True
                    return _DISCONNECT
                self._lose(ws)
                continue
            if self._unheard is ws:
                self._unheard = None
                if self.on_heard is not None:
                    self.on_heard()
            return msg

    async def send_bytes(self, data: bytes) -> None:
        await self._send(data)

    async def send_text(self, data: str) -> None:
        await self._send(data)

    async def close(self, code: int = NORMAL_CLOSURE) -> None:
        self._closed = True
        ws, self._ws = self._ws, None
        self._q.put_nowait((None, None))
        if ws is not None:
            self._release(ws)
            await _quiet_close(ws, code)
        for done in self._done.values():
            done.set()

    def transport(self, on_device_event: Callable[[dict], None], finish: Callable[[str], None]):
        """Pipecat's WebSocket transport on this link, with the device protocol's serializer."""
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
        t = FastAPIWebsocketTransport(self, FastAPIWebsocketParams(
            audio_in_enabled=True, audio_out_enabled=True, audio_in_sample_rate=SAMPLE_RATE,
            audio_out_sample_rate=SAMPLE_RATE, add_wav_header=False, serializer=_serializer_class()(on_device_event)))

        @t.event_handler("on_client_disconnected")
        async def _gone(_t, _c):
            finish(self.end_reason or "hangup")    # a drop pauses inside the link; this is the device gone for good
        return t

    # ── what the server uses ─────────────────────────────────────────────────────────────────
    def attach(self, websocket) -> asyncio.Event:
        """Make this connection the device's. Returns an event set when it is no longer the device's (it
        dropped, was replaced, or the call ended), for the route that accepted it to return on."""
        done = asyncio.Event()
        if self._closed:
            done.set()
            return done
        old, was_paused = self._ws, self._ws is None and self._lost_at is not None
        self._ws, self._lost_at = websocket, None
        self._unheard = websocket
        self._done[websocket] = done
        self._readers[websocket] = asyncio.get_running_loop().create_task(self._read(websocket))
        if old is not None:
            self._release(old)
            asyncio.get_running_loop().create_task(_quiet_close(old, 4000))
        if was_paused:
            self.on_back()
        return done

    # ── inside ───────────────────────────────────────────────────────────────────────────────
    async def _read(self, ws) -> None:
        try:
            while True:
                msg = await ws.receive()
                await self._q.put((ws, msg))
                if msg.get("type") == "websocket.disconnect":
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001  # a connection that fails to read has dropped
            await self._q.put((ws, {"type": "websocket.disconnect", "code": 1006}))

    async def _send(self, data) -> None:
        ws = self._ws
        if ws is None or self._closed:
            return                                     # paused: what the model says is recorded, not heard
        try:
            if isinstance(data, (bytes, bytearray)):
                await ws.send_bytes(bytes(data))
            else:
                await ws.send_text(data)
        except Exception:  # noqa: BLE001  # the connection is ending: its reader says how (a hang-up or a drop)
            pass

    def _lose(self, ws) -> None:
        if ws is not self._ws or self._closed:
            return
        self._ws, self._lost_at = None, time.monotonic()
        self._release(ws)
        self.on_lost()

    def _release(self, ws) -> None:
        reader = self._readers.pop(ws, None)
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
        done = self._done.pop(ws, None)
        if done is not None:
            done.set()


class DeviceSerializer:
    """The device protocol over Pipecat's FastAPI WebSocket transport: PCM16 audio as binary, events as JSON."""

    def __init__(self, on_device_event: Callable[[dict], None]):
        from pipecat.serializers.base_serializer import FrameSerializer  # noqa: F401  # the interface implemented
        self.on_device_event = on_device_event

    async def setup(self, setup) -> None:
        return None

    def should_ignore_frame(self, frame) -> bool:
        return False

    # Pipecat 1.19's contract: each returns a list, empty when there is nothing to send or push. Its shim for
    # the older single-value form wraps only a FrameSerializer subclass's OWN methods, and these come from this
    # mixin, so a bare value or None would reach the transport and break the call.
    async def serialize(self, frame) -> list:
        from pipecat.frames.frames import (AudioRawFrame, InterruptionFrame, OutputTransportMessageFrame,
                                           OutputTransportMessageUrgentFrame)
        if isinstance(frame, AudioRawFrame):
            return [frame.audio]
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return [json.dumps(frame.message, ensure_ascii=False)]
        if isinstance(frame, InterruptionFrame):
            # the model was cut off: the device drops the audio it has queued and not yet played
            return [json.dumps({"type": "realtime.output_audio.cleared"})]
        return []

    async def deserialize(self, data) -> list:
        from pipecat.frames.frames import InputAudioRawFrame
        if isinstance(data, (bytes, bytearray)):
            if not data:
                return []
            return [InputAudioRawFrame(audio=bytes(data), sample_rate=SAMPLE_RATE, num_channels=1)]
        try:
            ev = json.loads(data)
        except (ValueError, TypeError):
            ev = {}
        ev = ev if isinstance(ev, dict) else {}
        if ev.get("type") in MUTE_EVENTS:
            # among the audio, in the order it came: the transport reads ahead of the audio it hands on, and a mute acted
            # on as it is read closed the gate for audio the device sent before it (call.py's MicGate takes it there)
            return [in_stream_mute()(audio=_MARK_AUDIO, sample_rate=SAMPLE_RATE, num_channels=1,
                                     muted=ev["type"] == "realtime.input.mute")]
        self.on_device_event(ev)
        return []


MUTE_EVENTS = ("realtime.input.mute", "realtime.input.unmute")
# what a mark carries as audio: one silent sample, as the transport hands on no frame with none, and the gate takes it in
_MARK_AUDIO = b"\x00\x00"
_mark = None


def in_stream_mute():
    """The device's mute or unmute (`muted`) as a frame that goes with its audio, through the transport's audio queue, to
    the call's gate (call.py MicGate), which takes it there and passes none of it on. Built lazily, so importing this
    module does not import Pipecat."""
    global _mark
    if _mark is None:
        from dataclasses import dataclass

        from pipecat.frames.frames import InputAudioRawFrame

        @dataclass
        class InStreamMute(InputAudioRawFrame):
            muted: bool = False
        _mark = InStreamMute
    return _mark


def _serializer_class():
    """DeviceSerializer as a Pipecat FrameSerializer subclass (built lazily, so importing this module does not
    import Pipecat)."""
    from pipecat.serializers.base_serializer import FrameSerializer

    class _DeviceFrameSerializer(DeviceSerializer, FrameSerializer):
        def __init__(self, on_device_event):
            FrameSerializer.__init__(self)
            DeviceSerializer.__init__(self, on_device_event)
    return _DeviceFrameSerializer


async def _quiet_close(ws, code: int) -> None:
    try:
        await asyncio.wait_for(ws.close(code=code), 2)
    except Exception:  # noqa: BLE001  # a dead connection may not close cleanly; it is gone either way
        pass
