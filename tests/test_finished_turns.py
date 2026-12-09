"""What an operator hands for one text turn or one call is held only while it runs: when it ends, however it ends,
the upstream's token and the handed harness's MCP headers are dropped. A session an operator's text turn placed is
then kept for a while, so its responses can still be read, and dropped by age or by count, the oldest first; a
session with a running task or a call is never dropped, and a dropped response reads as one never had."""
import asyncio
import contextlib

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import free_port
from fake_provider import FakeRealtime
from realtime_harness import uhp
from realtime_harness.config import HarnessConfig
from realtime_harness.credentials import Connection, CredentialError, Credentials, ServerCall
from realtime_harness.uhp import Server, create_app

KEY, OP = "caller-key", "operator-key"
H, HOP = {"Authorization": f"Bearer {KEY}"}, {"Authorization": f"Bearer {OP}"}
UPSTREAM = {"url": "https://operator.example/upstream/turn-1", "token": "call-token"}
MODEL = "gpt-realtime-2.1"
CHAIN = "What is the weather in Paris, Lisbon and Tokyo?"
TTL = uhp.FINISHED_TTL_S


def neo(mcp_url: str = "https://tools.example/mcp") -> dict:
    return {"id": "chrn_neo", "name": "Neo", "instructions": "Be brief.",
            "mcp_servers": [{"name": "fx", "url": mcp_url, "headers": {"Authorization": "Bearer hrs_turn"}}]}


def op(text: str = "Hello", **more) -> dict:
    return {"input": text, "model": MODEL, "harness": neo(), "upstream": UPSTREAM, **more}


class Minted(ServerCall):
    """The real ServerCall, pointed at the scripted provider, so what it forgets is what a real one forgets. A token
    "refuse" is refused, as an upstream refuses a call it does not know."""
    made: list["Minted"] = []
    provider = ""

    def __init__(self, url: str, token: str):
        super().__init__(url, token)
        Minted.made.append(self)

    async def connect(self, model: str) -> Connection:
        if self._token == "refuse":
            raise CredentialError("the server did not mint a credential (HTTP 403)")
        return Connection(url=f"{Minted.provider}?model={model}", headers={}, model=model, ref={})


class Own(Credentials):
    """The server's own way to the provider, pointed at the scripted provider."""

    async def connect(self, model: str) -> Connection:
        return Connection(url=f"{Minted.provider}?model={model}", headers={}, model=model, ref={})


@contextlib.asynccontextmanager
async def serving(fake: FakeRealtime, monkeypatch, harnesses=()):
    Minted.provider, Minted.made = await fake.start(), []
    monkeypatch.setattr(uhp, "ServerCall", Minted)
    server = Server(list(harnesses), Own() if harnesses else None, {KEY}, operator_keys={OP})
    now = [1000.0]
    server.clock = lambda: now[0]
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=60) as c:
            yield c, server, now
    finally:
        uv.should_exit = True
        await task
        await fake.stop()


def _held(server: Server) -> str:
    """Everything the server holds for its sessions, turns and calls, as text."""
    return repr(server.sessions) + repr(server.tasks) + repr(server.calls)


# ── what an operator handed goes when the turn or the call ends ────────────────────────────────
@pytest.mark.parametrize("how", ["completed", "incomplete", "failed", "cancelled"])
def test_what_an_operator_handed_for_a_turn_is_dropped_as_soon_as_it_ends(mcp_url, monkeypatch, how):
    async def go():
        fake = FakeRealtime([], say_delay=0.5 if how == "cancelled" else 0.0)
        async with serving(fake, monkeypatch) as (c, server, _):
            body = op(CHAIN if how == "incomplete" else "Hello", harness=neo(mcp_url),
                      **({"max_step": 1} if how == "incomplete" else {}),
                      **({"upstream": {**UPSTREAM, "token": "refuse"}} if how == "failed" else {}))
            if how != "cancelled":
                return server, (await c.post("/v1/responses", headers=HOP, json=body)).json(), None
            t = (await c.post("/v1/responses", headers=HOP, json={**body, "background": True})).json()
            while not fake.speaking:
                await asyncio.sleep(0.01)
            running = _held(server)
            return server, (await c.post(f"/v1/responses/{t['id']}/cancel", headers=HOP)).json(), running
    server, t, running = asyncio.run(go())
    assert t["status"] == how, t
    if running is not None:
        assert "hrs_turn" in running                                  # held while the turn ran
    (minted,) = Minted.made
    assert minted._token == ""                                        # the upstream's token is gone
    h = server.sessions[t["metadata"]["session_id"]].harness
    assert h.mcp_servers[0].headers == {} and h.mcp_servers[0].url == mcp_url
    assert "hrs_turn" not in _held(server) and "call-token" not in _held(server)


def test_the_servers_own_harness_keeps_its_headers_when_an_operator_brings_only_the_upstream(mcp_url, monkeypatch):
    own = HarnessConfig.from_dict({"id": "desk", "name": "Desk", "mcp_servers": [
        {"name": "fx", "url": mcp_url, "headers": {"Authorization": "Bearer own-file-token"}}]})

    async def go():
        async with serving(FakeRealtime([]), monkeypatch, harnesses=[own]) as (c, server, _):
            return server, (await c.post("/v1/responses", headers=HOP,
                                         json={"input": "Hello", "model": MODEL, "upstream": UPSTREAM})).json()
    server, t = asyncio.run(go())
    assert t["status"] == "completed" and Minted.made[0]._token == ""
    assert server.harnesses["chrn_desk"].mcp_servers[0].headers == {"Authorization": "Bearer own-file-token"}


def test_what_an_operator_handed_for_a_call_is_dropped_when_it_ends_and_the_record_stays():
    server = Server([], None, {KEY}, operator_keys={OP})
    c = TestClient(create_app(server))
    s = c.post("/v1/realtime/sessions", headers=HOP, json={"harness": neo(), "upstream": UPSTREAM}).json()
    call = server.calls[s["id"]]
    assert call.credentials._token == "call-token" and "hrs_turn" in _held(server)       # held while the call is on
    assert c.post(f"/v1/sessions/{s['id']}/cancel", headers=HOP).json()["status"] == "ended"
    assert call.credentials._token == "" and call.session.harness.mcp_servers[0].headers == {}
    assert "hrs_turn" not in _held(server) and "call-token" not in _held(server)
    got = c.get(f"/v1/sessions/{s['id']}", headers=HOP)                                  # the call keeps the rest
    assert got.status_code == 200 and got.json()["ended_reason"] == "hangup" and got.json()["harness_id"] == "chrn_neo"


# ── finished operator sessions are not kept ────────────────────────────────────────────────────
def test_finished_operator_turns_are_dropped_by_count_the_oldest_first_and_by_age(monkeypatch):
    async def go():
        async with serving(FakeRealtime([]), monkeypatch, harnesses=[HarnessConfig(id="desk", name="Desk")]) as (c, server, now):
            server.finished_max = 2
            ids = [(await c.post("/v1/responses", headers=HOP, json=op())).json()["id"] for _ in range(3)]
            mine = (await c.post("/v1/responses", headers=H, json={"input": "Hello"})).json()["id"]   # not an operator's

            async def read(rids, headers=HOP):                    # each read with the key that made it
                return [(await c.get(f"/v1/responses/{r}", headers=headers)).status_code for r in rids]
            by_count = await read(ids)
            now[0] += TTL - 1
            young = await read(ids[1:])
            now[0] += 1
            old = await read(ids[1:])
            return server, by_count, young, old, await read([mine], H)
    server, by_count, young, old, mine = asyncio.run(go())
    assert by_count == [404, 200, 200]                   # a third finished session: the oldest goes
    assert young == [200, 200] and old == [404, 404]     # the rest go FINISHED_TTL_S after their turn ended
    assert mine == [200]                                 # a turn on the server's own harness is kept, as before
    assert [s.harness.id for s in server.sessions.values()] == ["desk"] and not server.finished


def test_a_session_with_a_running_turn_or_a_call_is_never_dropped(monkeypatch):
    async def go():
        fake = FakeRealtime([], say_delay=0.5)
        async with serving(fake, monkeypatch) as (c, server, now):
            first = (await c.post("/v1/responses", headers=HOP, json=op())).json()
            again = (await c.post("/v1/responses", headers=HOP, json={
                "input": "Hello again", "model": MODEL, "upstream": UPSTREAM, "previous_response_id": first["id"],
                "background": True})).json()
            while not fake.speaking:
                await asyncio.sleep(0.01)
            now[0] += 10 * TTL
            server.finished_max = 0                          # past every bound
            while_running = [(await c.get(f"/v1/responses/{r['id']}", headers=HOP)).status_code for r in (first, again)]
            while True:
                r = await c.get(f"/v1/responses/{again['id']}", headers=HOP)
                if r.status_code != 200 or r.json()["status"] != "in_progress":
                    break
                await asyncio.sleep(0.05)
            once_over = (await c.get(f"/v1/responses/{again['id']}", headers=HOP)).status_code

            server.finished_max = uhp.FINISHED_MAX
            third = (await c.post("/v1/responses", headers=HOP, json=op())).json()
            call = await c.post("/v1/realtime/sessions", headers=HOP,
                                json={"previous_response_id": third["id"], "upstream": UPSTREAM})
            now[0] += 10 * TTL
            server.finished_max = 0
            with_a_call = (await c.get(f"/v1/responses/{third['id']}", headers=HOP)).status_code
            await c.post(f"/v1/sessions/{call.json()['id']}/cancel", headers=HOP)
            now[0] += 10 * TTL
            after_the_call = (await c.get(f"/v1/responses/{third['id']}", headers=HOP)).status_code
            return while_running, once_over, call.status_code, with_a_call, after_the_call
    while_running, once_over, created, with_a_call, after_the_call = asyncio.run(go())
    assert while_running == [200, 200]                   # past every bound, and running: kept
    assert once_over == 404                              # over: it goes
    assert created == 201 and with_a_call == 200 and after_the_call == 200   # a call keeps its session, as before


def test_a_dropped_response_reads_as_one_this_server_never_had(monkeypatch):
    async def go():
        async with serving(FakeRealtime([]), monkeypatch) as (c, server, now):
            t = (await c.post("/v1/responses", headers=HOP, json=op())).json()
            sid = t["metadata"]["session_id"]
            kept = (await c.get(f"/v1/responses/{t['id']}", headers=HOP)).status_code
            now[0] += TTL
            unknown_rid, unknown_sid = "resp_" + "0" * 32, "hsess_" + "0" * 32
            pairs = []
            for path in ("/v1/responses/{}", "/v1/sessions/{}"):
                ids = (t["id"], unknown_rid) if "responses" in path else (sid, unknown_sid)
                pairs.append([await c.get(path.format(i), headers=HOP) for i in ids])
            pairs.append([await c.post("/v1/responses", headers=HOP, json={
                "input": "Hello", "model": MODEL, "upstream": UPSTREAM, "previous_response_id": i}) for i in (t["id"], unknown_rid)])
            return kept, pairs
    kept, pairs = asyncio.run(go())
    assert kept == 200
    for dropped, unknown in pairs:
        assert dropped.status_code == unknown.status_code == 404
        assert dropped.json() == unknown.json()
