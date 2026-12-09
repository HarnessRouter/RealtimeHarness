"""The Realtime chapter's API without a provider (design §6.2, checks R-01, R-02, R-03, R-08): discovery says
realtime, a call is created with a one-time connect token, the token is refused a second time and after it
expires, and hanging up a call that never connected ends it with a readable record."""
import time

from fastapi.testclient import TestClient

from realtime_harness.config import HarnessConfig
from realtime_harness.credentials import Connection, Credentials
from realtime_harness.uhp import Server, UhpError, create_app, key_id

KEY = "test-key"
H = {"Authorization": f"Bearer {KEY}"}


class NoProvider(Credentials):
    async def connect(self, model: str) -> Connection:
        raise AssertionError("no provider in these tests")


def _app():
    server = Server([HarnessConfig(id="desk", name="Desk")], NoProvider(), {KEY})
    return server, TestClient(create_app(server))


def test_discovery_advertises_realtime_and_its_transport():
    _, c = _app()
    d = c.get("/v1/uhp").json()
    assert d["capabilities"]["realtime"] is True and d["realtime_transports"][0] == "websocket"
    assert d["capabilities"]["environments"] is False and d["capabilities"]["memories"] is False   # false, not omitted


def test_a_call_gets_a_connect_block_and_an_unknown_harness_does_not():
    _, c = _app()
    r = c.post("/v1/realtime/sessions", headers=H, json={"transport": "websocket"})
    assert r.status_code == 201
    s = r.json()
    assert s["id"].startswith("hsess_") and s["kind"] == "realtime" and s["status"] == "connecting"
    assert s["connect"]["transport"] == "websocket" and s["connect"]["url"].endswith("/v1/realtime/connect")
    assert s["connect"]["token"] and s["connect"]["expires_at"].endswith("Z")
    r = c.post("/v1/realtime/sessions", headers=H, json={"metadata": {"harness_id": "chrn_nope"}})
    assert r.status_code == 404 and r.json()["error"]["code"] == "harness_not_found"
    assert c.post("/v1/realtime/sessions", json={}).status_code == 401


def test_a_connect_token_works_once_and_not_after_it_expires():
    server, c = _app()
    s = c.post("/v1/realtime/sessions", headers=H, json={}).json()
    tok = s["connect"]["token"]
    call = server.claim(tok)
    assert call.session.id == s["id"]
    try:
        server.claim(tok)
        raise AssertionError("a token was accepted twice")
    except UhpError as e:
        assert e.status == 401
    s2 = c.post("/v1/realtime/sessions", headers=H, json={}).json()
    server.calls[s2["id"]].token_expires = time.time() - 1
    try:
        server.claim(s2["connect"]["token"])
        raise AssertionError("an expired token was accepted")
    except UhpError as e:
        assert e.status == 401


def test_hanging_up_ends_the_call_and_the_record_stays_readable():
    _, c = _app()
    s = c.post("/v1/realtime/sessions", headers=H, json={}).json()
    r = c.post(f"/v1/sessions/{s['id']}/cancel", headers=H)
    assert r.status_code == 200 and r.json()["status"] == "ended" and r.json()["ended_reason"] == "hangup"
    got = c.get(f"/v1/sessions/{s['id']}", headers=H).json()
    assert got["status"] == "ended" and got["responses"] == []
    with c.stream("GET", f"/v1/sessions/{s['id']}/events", headers=H) as ev:
        lines = [ln for ln in ev.iter_lines() if ln.startswith("data: ")]
    assert len(lines) == 1 and '"realtime.session.ended"' in lines[0] and '"sequence_number": 0' in lines[0]


def test_a_call_and_the_text_around_it_are_one_session():
    server, c = _app()
    s = c.post("/v1/realtime/sessions", headers=H, json={}).json()
    call = server.calls[s["id"]]
    call.record.user_said("What is the weather in Paris?")
    call.record.model_said("It is clear.")
    call.record.end_turn("completed")
    turn_id = call.record.turns[0].id
    # while the call is open the session is busy for a text turn
    r = c.post("/v1/responses", headers=H, json={"input": "And tomorrow?", "previous_response_id": turn_id})
    assert r.status_code == 409 and r.json()["error"]["code"] == "session_busy"
    # hung up: a text turn continues the call's session, and the call's turn is readable as a response
    c.post(f"/v1/sessions/{s['id']}/cancel", headers=H)
    assert server.continued(turn_id, {}, key_id(KEY)) is call.session
    assert [i["type"] for i in call.session.items] == ["message", "message"]          # the call joined the history
    assert c.get(f"/v1/responses/{turn_id}", headers=H).json()["output"][0]["content"][0]["text"] == "It is clear."
    # a new call can start from the same turn, in the same session
    s2 = c.post("/v1/realtime/sessions", headers=H, json={"previous_response_id": turn_id}).json()
    assert s2["id"] == s["id"] and "ignored_fields" not in (s2.get("metadata") or {})


def test_a_call_starts_with_what_each_side_said_before():
    from realtime_harness.call import context_messages
    history = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
               {"type": "function_call", "call_id": "c", "name": "weather", "arguments": "{}"},
               {"type": "function_call_output", "call_id": "c", "output": "{}"},
               {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "It is clear."}]}]
    assert context_messages(history) == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "It is clear."}]


class _Dead:
    """A device connection that says nothing."""
    async def receive(self):
        import asyncio
        await asyncio.Event().wait()


def _live_call():
    """A call with a device on it, and the resume token that device holds."""
    from realtime_harness.device import DeviceLink
    server, c = _app()
    s = c.post("/v1/realtime/sessions", headers=H, json={}).json()
    call = server.claim(s["connect"]["token"])
    call.device = DeviceLink(_Dead(), 20, on_lost=lambda: None, on_back=lambda: None)
    call.status = "live"
    return server, call, server._issue_resume_token(call)


def _refused(server, token) -> bool:
    try:
        server.claim(token)
        return False
    except UhpError as e:
        return e.status == 401


def test_a_resume_token_is_spent_once_the_device_is_heard_from_and_reaches_only_a_call_that_is_still_on():
    import asyncio

    async def go():
        server, call, tok = _live_call()
        assert server.claim(tok) is call                       # live: the device noticed the drop first
        tok2 = server._issue_resume_token(call)                # the first thing the new connection is sent
        server._device_heard(call)                             # the device speaks on it
        assert [t for t, sid in server.tokens.items() if sid == call.session.id] == [tok2]   # the old one is not kept
        assert _refused(server, tok), "a resume token was accepted after the device was heard from"
        assert _refused(server, tok), "and a refused token stays refused"
        call.device.end_reason = "device_lost"
        assert _refused(server, tok2), "a resume token reached a call that is over"
        assert call.session.id not in server.tokens.values()   # nothing of the call's is left to try
        await call.device.close()
    asyncio.run(go())


def test_a_reconnection_that_dies_before_the_device_has_its_new_token_leaves_the_one_it_holds_good():
    import asyncio

    class GoneBeforeItsFirstMessage(_Dead):
        async def send_text(self, data):
            raise RuntimeError("connection lost")

    async def go():
        server, call, held = _live_call()
        try:
            await server.serve_call(GoneBeforeItsFirstMessage(), server.claim(held))   # the route, after its accept
            raise AssertionError("the dead connection took the token")
        except RuntimeError:
            pass
        assert server.claim(held) is call                      # the device tries again with what it holds
        await call.device.close()
    asyncio.run(go())


def test_a_device_may_come_back_with_either_token_until_it_is_heard_from_and_only_two_are_ever_good():
    import asyncio

    async def go():
        server, call, t1 = _live_call()
        mine = lambda: sorted(t for t, sid in server.tokens.items() if sid == call.session.id)  # noqa: E731
        # it came back with t1, was sent t2, and was never heard from: it may hold either
        server.claim(t1)
        t2 = server._issue_resume_token(call)
        assert mine() == sorted([t1, t2])
        # it holds t1 still (t2 never arrived): t2 is replaced, t1 stays
        server.claim(t1)
        t3 = server._issue_resume_token(call)
        assert mine() == sorted([t1, t3]) and _refused(server, t2)
        # it holds t3 (the newer arrived, then that connection dropped): t1 is done
        server.claim(t3)
        t4 = server._issue_resume_token(call)
        assert mine() == sorted([t3, t4]) and _refused(server, t1)
        # the call ends with both still good: nothing is left
        server._close_call(call, "hangup")
        assert mine() == [] and _refused(server, t3) and _refused(server, t4)
        await call.device.close()
    asyncio.run(go())


def test_over_webrtc_a_resume_token_is_spent_when_the_new_peer_connection_connects_not_by_its_offer():
    import asyncio

    class Peer:
        """A WebRTC device already on the call: it takes a new offer and is sent events. `connects` is what
        WebRTCDevice does when the new peer connection connects (tests/test_webrtc_call.py runs the real one)."""
        end_reason = None

        def __init__(self, on_heard):
            self.sent, self.connects = [], on_heard

        async def resume(self, sdp):
            return "answer"

        def send(self, event):
            self.sent.append(event)

        async def close(self):
            pass

    async def go():
        server, call, held = _live_call()
        await call.device.close()
        call.device = Peer(lambda: server._device_heard(call))
        answer, new = await server.serve_webrtc("v=0", server.claim(held))
        assert answer == "answer" and new == call.device.sent[-1]["token"]   # with the answer, and on the data channel
        # the answer is lost, or the peer connection never connects: the device offers again with what it holds
        answer, newer = await server.serve_webrtc("v=0", server.claim(held))
        assert _refused(server, new)                           # replaced by the offer that came after it
        call.device.connects()
        assert _refused(server, held)                          # connected: the token it came back with is spent
        assert server.claim(newer) is call
    asyncio.run(go())


def test_a_call_that_is_ending_takes_no_device_back_and_keeps_no_token():
    import asyncio

    async def go():
        for ending in ("hangup", "budget"):                    # the client's cancel, the harness's limit
            server, call, held = _live_call()
            server.claim(held)
            new = server._issue_resume_token(call)             # both are good while the device is unheard
            call.end_reason.append(ending)                     # set before the call has wound down
            assert _refused(server, held) and _refused(server, new)
            assert call.session.id not in server.tokens.values()
            await call.device.close()
    asyncio.run(go())


def test_an_empty_token_is_no_resume_token():
    import asyncio

    async def go():
        server, call, _ = _live_call()
        server._device_heard(call)                             # nothing held: resume_held is ""
        assert call.resume_held == "" and _refused(server, "")
        await call.device.close()
    asyncio.run(go())


def test_each_transport_connects_at_its_own_kind_of_url_and_only_there():
    from realtime_harness import webrtc
    _, c = _app()
    ws = c.post("/v1/realtime/sessions", headers=H, json={}).json()
    assert ws["connect"]["url"].startswith("ws://")
    if not webrtc.available():
        r = c.post("/v1/realtime/sessions", headers=H, json={"transport": "webrtc"})
        assert r.status_code == 400 and r.json()["error"]["param"] == "transport"
        return
    rtc = c.post("/v1/realtime/sessions", headers=H, json={"transport": "webrtc"}).json()
    assert rtc["connect"]["transport"] == "webrtc" and rtc["connect"]["url"].startswith("http://")
    # a WebSocket call's token does not answer an offer, and an offer must be SDP
    r = c.post(f"/v1/realtime/connect?token={ws['connect']['token']}", content="v=0\r\n",
               headers={"Content-Type": "application/sdp"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "transport"
    r = c.post(f"/v1/realtime/connect?token={rtc['connect']['token']}", content="hello",
               headers={"Content-Type": "application/sdp"})
    assert r.status_code == 400
    r = c.post("/v1/realtime/connect?token=nope", content="v=0\r\n", headers={"Content-Type": "application/sdp"})
    assert r.status_code == 401
    # and a WebRTC call's token does not open a WebSocket
    rtc2 = c.post("/v1/realtime/sessions", headers=H, json={"transport": "webrtc"}).json()
    from starlette.websockets import WebSocketDisconnect
    try:
        with c.websocket_connect(f"/v1/realtime/connect?token={rtc2['connect']['token']}") as s:
            s.receive_text()
        raise AssertionError("a WebRTC call opened a WebSocket")
    except WebSocketDisconnect as e:
        assert e.code == 4400


def test_a_closed_peer_connections_pending_writes_are_settled():
    import asyncio
    from collections import deque

    from realtime_harness.webrtc import _settle

    async def go():
        loop = asyncio.get_running_loop()
        done, pending = loop.create_future(), loop.create_future()
        done.set_result(True)
        track = type("T", (), {})()
        track._chunk_queue = deque([(b"a", None), (b"b", done), (b"c", pending)])
        _settle(track)
        assert pending.done() and not track._chunk_queue
        _settle(None)                                   # nothing connected yet
    asyncio.run(go())
