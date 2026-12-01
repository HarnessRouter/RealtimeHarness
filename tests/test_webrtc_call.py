"""A whole call over WebRTC with no provider key: the server, a device on aiortc (a silent audio track and a data
channel named `uhp`, as tests/live/call_checks.py's), and the scripted provider on the OpenAI wire
(tests/fake_provider.py). A device that drops comes back by POSTing a new offer with its resume token (R-11)."""
import asyncio
import json

import httpx
import pytest

from fake_provider import FakeRealtime
from test_call_e2e import H, serving

pytest.importorskip("aiortc")


class Peer:
    """One try of the device's: a peer connection, its offer POSTed with a token, and what came back on the data
    channel. The answer is applied only when the test says the device received it."""

    def __init__(self):
        from aiortc import RTCPeerConnection
        from aiortc.mediastreams import AudioStreamTrack
        self.pc = RTCPeerConnection()
        self.dc = self.pc.createDataChannel("uhp")
        self.messages: list[dict] = []
        self.pc.addTrack(AudioStreamTrack())            # silence, paced like a microphone

        @self.dc.on("message")
        def _m(m):
            if isinstance(m, str) and m.startswith("{"):
                self.messages.append(json.loads(m))

    async def offer(self, url: str, token: str) -> httpx.Response:
        await self.pc.setLocalDescription(await self.pc.createOffer())
        async with httpx.AsyncClient(timeout=30) as c:
            return await c.post(f"{url}?token={token}", content=self.pc.localDescription.sdp,
                                headers={"Content-Type": "application/sdp"})

    async def answered(self, r: httpx.Response) -> "Peer":
        from aiortc import RTCSessionDescription
        assert r.status_code == 201, r.text
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=r.text, type="answer"))
        return self

    async def token(self) -> str:
        async def wait():
            while not any(m.get("type") == "realtime.session.resume_token" for m in self.messages):
                await asyncio.sleep(0.02)
        await asyncio.wait_for(wait(), 15)
        return [m["token"] for m in self.messages if m.get("type") == "realtime.session.resume_token"][-1]


class Events:
    def __init__(self, base: str, sid: str):
        self.items: list[dict] = []
        self._task = asyncio.create_task(self._follow(base, sid))

    async def _follow(self, base: str, sid: str) -> None:
        async with httpx.AsyncClient(timeout=None) as c:
            async with c.stream("GET", f"{base}/v1/sessions/{sid}/events", headers=H) as r:
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        self.items.append(json.loads(line[6:]))

    async def until(self, kind: str, n: int = 1, timeout: float = 15) -> None:
        async def wait():
            while sum(1 for e in self.items if e["type"] == kind) < n:
                await asyncio.sleep(0.02)
        await asyncio.wait_for(wait(), timeout)

    def kinds(self) -> list[str]:
        return [e["type"] for e in self.items if e["type"].startswith("realtime.session.")]

    def close(self) -> None:
        self._task.cancel()


def test_a_webrtc_reconnection_whose_answer_never_arrived_does_not_cost_the_call(mcp_url):
    peers: list[Peer] = []

    def peer() -> Peer:
        peers.append(Peer())
        return peers[-1]

    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, creds):
            async with httpx.AsyncClient() as c:
                s = (await c.post(f"{base}/v1/realtime/sessions", headers=H, json={"transport": "webrtc"})).json()
            url, events = s["connect"]["url"], Events(base, s["id"])
            try:
                first = peer()
                r = await first.offer(url, s["connect"]["token"])
                await first.answered(r)
                await events.until("realtime.session.live")
                held = await first.token()
                assert held == r.headers["UHP-Resume-Token"]
                await first.pc.close()                                      # the network goes
                await events.until("realtime.session.paused")
                # the device POSTs a new offer with the token it holds, and the answer is lost on the way back: the
                # new peer connection never connects, and the new token it would have carried never arrives
                lost = peer()
                assert (await lost.offer(url, held)).status_code == 201
                await lost.pc.close()
                back = peer()
                r = await back.offer(url, held)                              # it tries again with what it holds
                assert r.status_code == 201, "the device's token was spent by a reconnection that never connected"
                await back.answered(r)
                await events.until("realtime.session.resumed")
                new = await back.token()
                assert new == r.headers["UHP-Resume-Token"] and new != held  # with the answer, and on the data channel
                refused = await peer().offer(url, held)                     # connected: the old token is spent
                assert refused.status_code == 401
                async with httpx.AsyncClient(timeout=30) as c:
                    await c.post(f"{base}/v1/sessions/{s['id']}/cancel", headers=H)
                await events.until("realtime.session.ended")
            finally:
                # whatever happened, the call is hung up and every peer connection closed, so a failure fails here
                # and does not wait on the server's shutdown
                try:
                    async with httpx.AsyncClient(timeout=10) as c:
                        await c.post(f"{base}/v1/sessions/{s['id']}/cancel", headers=H)
                except httpx.HTTPError:
                    pass
                for p in peers:
                    await p.pc.close()
                events.close()
        return events, fake
    events, fake = asyncio.run(go())
    assert fake.connections == 1                                             # one provider conversation throughout
    assert events.kinds() == ["realtime.session.live", "realtime.session.paused", "realtime.session.resumed",
                              "realtime.session.ended"]


def test_a_webrtc_offer_on_a_live_call_that_never_connects_pauses_it_and_the_grace_ends_it(mcp_url, monkeypatch):
    """A device may offer again before the server noticed its peer connection was dead. The old peer connection
    is replaced at once, so the call waits for the new one as it would after any drop: paused, and ended as
    device_lost when the grace runs out, not left live with no device until its budget."""
    from realtime_harness import uhp
    monkeypatch.setattr(uhp, "RESUME_GRACE_S", 1.5)
    peers: list[Peer] = []

    def peer() -> Peer:
        peers.append(Peer())
        return peers[-1]

    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, creds):
            async with httpx.AsyncClient() as c:
                s = (await c.post(f"{base}/v1/realtime/sessions", headers=H, json={"transport": "webrtc"})).json()
            url, events = s["connect"]["url"], Events(base, s["id"])
            try:
                first = peer()
                await first.answered(await first.offer(url, s["connect"]["token"]))
                await events.until("realtime.session.live")
                held = await first.token()
                gone = peer()                                               # the device offers again while live,
                assert (await gone.offer(url, held)).status_code == 201     # and never connects
                await events.until("realtime.session.paused", timeout=5)
                await events.until("realtime.session.ended", timeout=10)
            finally:
                try:
                    async with httpx.AsyncClient(timeout=10) as c:
                        await c.post(f"{base}/v1/sessions/{s['id']}/cancel", headers=H)
                except httpx.HTTPError:
                    pass
                for p in peers:
                    await p.pc.close()
                events.close()
        return events
    events = asyncio.run(go())
    assert events.items[-1]["type"] == "realtime.session.ended" and events.items[-1]["reason"] == "device_lost"
