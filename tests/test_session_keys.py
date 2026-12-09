"""A key is checked in constant time, and a session answers only the key that made it. A bearer token is compared
with every configured key by hmac.compare_digest, as bytes, with no early exit; the key it matched is named on the
session it makes by its id (`k_` and 12 hex digits of its SHA-256), never by the key. To any other key, an operator
key included, the session and its responses answer as an id the server never had: read, continued, cancelled,
deleted, followed or called from, the same 404 with the same body, and no upstream reaches it."""
import asyncio
import contextlib
import hashlib
import re
import hmac
import logging

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import free_port
from fake_provider import FakeRealtime
from realtime_harness import uhp
from realtime_harness.config import HarnessConfig
from realtime_harness.credentials import Connection, Credentials
from realtime_harness.uhp import Server, create_app, key_id

A, B = "api-key-a-5f1c", "api-key-b-90de"
OP, OP2 = "operator-key-1-7a3b", "operator-key-2-c4e8"
KEYS = (A, B, OP, OP2)
UPSTREAM = {"url": "https://operator.example/upstream/turn-1", "token": "call-token"}
MODEL = "gpt-realtime-2.1"
UNKNOWN_RID, UNKNOWN_SID = "resp_" + "0" * 32, "hsess_" + "0" * 32


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def neo() -> dict:
    return {"id": "chrn_neo", "name": "Neo", "instructions": "Be brief."}


class Upstream(Credentials):
    """What ServerCall is to a real server, pointed at the scripted provider: it records each token it is handed."""
    tokens: list[str] = []
    provider = ""

    def __init__(self, url: str, token: str):
        Upstream.tokens.append(token)

    async def connect(self, model: str) -> Connection:
        return Connection(url=f"{Upstream.provider}?model={model}", headers={}, model=model, ref={})


class Own(Credentials):
    """The server's own way to the provider, pointed at the scripted provider."""

    async def connect(self, model: str) -> Connection:
        return Connection(url=f"{Upstream.provider}?model={model}", headers={}, model=model, ref={})


class NoProvider(Credentials):
    async def connect(self, model: str) -> Connection:
        raise AssertionError("no provider in this test")


@contextlib.asynccontextmanager
async def serving(fake: FakeRealtime, monkeypatch, *, own: bool):
    """A server with two API keys and two operator keys: with a harness and a provider of its own (`own`), or, like
    the one behind an operator, with neither. Its log is on, so a test can read everything it writes."""
    Upstream.provider, Upstream.tokens = await fake.start(), []
    monkeypatch.setattr(uhp, "ServerCall", Upstream)
    harnesses = [HarnessConfig(id="desk", name="Desk")] if own else []
    server = Server(harnesses, Own() if own else None, {A, B}, operator_keys={OP, OP2})
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="debug"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=60) as c:
            yield c, server
    finally:
        uv.should_exit = True
        await task
        await fake.stop()


async def _foreign_and_unknown(c, key: str, rid: str, sid: str, **more) -> dict[str, list]:
    """Every way a key reaches a session by an id, each tried on `rid` or `sid` and then on an id the server never had."""
    async def pair(method: str, path: str) -> list:
        ids = (rid, UNKNOWN_RID) if path.startswith("/v1/responses") else (sid, UNKNOWN_SID)
        return [await c.request(method, path.format(i), headers=bearer(key)) for i in ids]

    async def continued(path: str, body: dict) -> list:
        return [await c.post(path, headers=bearer(key), json={**body, "previous_response_id": i})
                for i in (rid, UNKNOWN_RID)]
    return {
        "read": await pair("GET", "/v1/responses/{}"),
        "cancel": await pair("POST", "/v1/responses/{}/cancel"),
        "delete": await pair("DELETE", "/v1/responses/{}"),
        "session": await pair("GET", "/v1/sessions/{}"),
        "hang up": await pair("POST", "/v1/sessions/{}/cancel"),
        "continue": await continued("/v1/responses", {"input": "Which city did I ask about?", **more}),
        "call from": await continued("/v1/realtime/sessions", more),
        "events": await pair("GET", "/v1/sessions/{}/events"),
    }


def _as_never_had(tried: dict[str, list]) -> None:
    for how, (foreign, unknown) in tried.items():
        assert foreign.status_code == unknown.status_code == 404, (how, foreign.text)
        assert foreign.content == unknown.content, how                  # the same body, byte for byte
        code = foreign.json()["error"]["code"]
        assert code == ("session_not_found" if how in ("session", "events", "hang up") else "response_not_found"), how


def _nowhere(written: str, answers: list[httpx.Response]) -> None:
    """No key and no key id in what the server wrote or answered."""
    bodies = "".join(r.text + str(r.headers) for r in answers)
    for k in KEYS:
        for secret in (k, key_id(k)):
            assert secret not in written and secret not in bodies, secret


# ── the key check ───────────────────────────────────────────────────────────────────────────────
def _keyed():
    server = Server([HarnessConfig(id="desk", name="Desk")], NoProvider(), {A, B}, operator_keys={OP})
    return server, TestClient(create_app(server))


def test_each_configured_key_is_accepted_and_a_near_miss_or_an_empty_token_is_not():
    _, c = _keyed()
    for k in (A, B, OP):
        assert c.get("/v1/models", headers=bearer(k)).status_code == 200, k
        assert c.get("/v1/models", headers=bearer(f"  {k} ")).status_code == 200, k        # spaces around it, as before
        for i in (0, len(k) // 2, len(k) - 1):                                              # one character different
            near = k[:i] + ("x" if k[i] != "x" else "y") + k[i + 1:]
            assert len(near) == len(k) and near != k
            r = c.get("/v1/models", headers=bearer(near))
            assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_credential", near
    for header in ("Bearer ", "Bearer", "Bearer    ", f"Basic {A}"):
        r = c.get("/v1/models", headers={"Authorization": header})
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_credential", header
    r = c.get("/v1/models")
    assert r.status_code == 401 and r.json()["error"]["code"] == "missing_credential"


def test_a_token_is_compared_with_every_key_as_bytes_in_constant_time(monkeypatch):
    real, seen = hmac.compare_digest, []

    def counted(a, b):
        seen.append((type(a), type(b)))
        return real(a, b)
    monkeypatch.setattr(hmac, "compare_digest", counted)
    server, c = _keyed()
    every = len(server.api_keys)                                        # A, B and the operator key
    for token in (A, B, OP, A[:-1] + "x", "nope"):
        seen.clear()
        c.get("/v1/models", headers=bearer(token))
        assert len(seen) == every, token                                # every key, whichever one matched: no early exit
        assert set(seen) == {(bytes, bytes)}
    # an operator key is told apart the same way: the request's key against every operator key as well
    seen.clear()
    assert c.post("/v1/responses", headers=bearer(OP), json={"no": "input"}).status_code == 400
    assert len(seen) == every + len(server.operator_keys) and set(seen) == {(bytes, bytes)}


def test_a_key_id_is_k_and_12_hex_digits_of_the_keys_sha256_and_never_the_key():
    assert re.fullmatch(r"k_[0-9a-f]{12}", key_id(A)) and key_id(A) == key_id(A)           # the same for a key, always
    assert key_id(A) != "k_" + hashlib.sha256(A.encode()).hexdigest()[:12]                # not made from the key
    assert len(key_id(A)) == 14 and key_id(A) != key_id(B) and A not in key_id(A)


# ── a text turn's session ───────────────────────────────────────────────────────────────────────
def test_a_text_session_answers_only_the_key_that_made_it(monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)

    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch, own=True) as (c, server):
            first = await c.post("/v1/responses", headers=bearer(A), json={"input": "Tell me about Tokyo."})
            rid, sid = first.json()["id"], first.json()["metadata"]["session_id"]
            tried = {k: await _foreign_and_unknown(c, k, rid, sid) for k in (B, OP)}
            # a running turn: another key cannot cancel it, or hang up its session
            fake.say_delay = 0.5
            running = await c.post("/v1/responses", headers=bearer(A), json={
                "input": "Hello", "previous_response_id": rid, "background": True})
            assert running.status_code == 200, running.text
            while not fake.speaking:
                await asyncio.sleep(0.01)
            run = running.json()["id"]
            cancels = {"cancel": [await c.post(f"/v1/responses/{i}/cancel", headers=bearer(B)) for i in (run, UNKNOWN_RID)],
                       "hang up": [await c.post(f"/v1/sessions/{i}/cancel", headers=bearer(B)) for i in (sid, UNKNOWN_SID)]}
            still = (await c.get(f"/v1/responses/{run}", headers=bearer(A))).json()["status"]
            cancelled = await c.post(f"/v1/responses/{run}/cancel", headers=bearer(A))
            fake.say_delay = 0.0
            # the key that made it: everything works
            mine = {"read": await c.get(f"/v1/responses/{rid}", headers=bearer(A)),
                    "continue": await c.post("/v1/responses", headers=bearer(A), json={
                        "input": "Which city did I ask about?", "previous_response_id": rid}),
                    "session": await c.get(f"/v1/sessions/{sid}", headers=bearer(A)),
                    "cancel": await c.post(f"/v1/responses/{rid}/cancel", headers=bearer(A)),
                    "hang up": await c.post(f"/v1/sessions/{sid}/cancel", headers=bearer(A)),
                    "delete": await c.delete(f"/v1/responses/{rid}", headers=bearer(A))}
            answers = [first, running, cancelled, *mine.values()] + [r for t in tried.values() for p in t.values() for r in p] \
                + [r for p in cancels.values() for r in p]
            return fake, server, sid, tried, cancels, still, cancelled.json(), mine, answers
    fake, server, sid, tried, cancels, still, cancelled, mine, answers = asyncio.run(go())
    for t in tried.values():                                    # another API key, and an operator key
        _as_never_had(t)
    _as_never_had(cancels)
    assert still == "in_progress" and cancelled["status"] == "cancelled"     # another key's cancel changed nothing
    assert fake.connections == 3                                # none of another key's turns reached the provider
    assert all(r.status_code == 200 for r in mine.values()), {k: r.text for k, r in mine.items()}
    assert mine["continue"].json()["output"][-1]["content"][0]["text"] == "You asked about Tokyo."
    assert mine["continue"].json()["metadata"]["session_id"] == sid
    assert mine["delete"].json()["deleted"] is True
    assert server.sessions[sid].key_id == key_id(A) and A not in repr(server.sessions)
    out = capfd.readouterr()
    written = caplog.text + out.out + out.err
    assert 'HTTP/1.1" 404' in written                           # the server's own request log was read
    _nowhere(written, answers)


# ── an operator's text turn's session ───────────────────────────────────────────────────────────
def test_an_operators_text_session_answers_only_its_key_and_takes_an_upstream_from_no_other(monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    second = {**UPSTREAM, "token": "second-token"}

    async def go():
        fake = FakeRealtime([])
        async with serving(fake, monkeypatch, own=False) as (c, server):
            first = await c.post("/v1/responses", headers=bearer(OP), json={
                "input": "Tell me about Tokyo.", "model": MODEL, "harness": neo(), "upstream": UPSTREAM})
            rid, sid = first.json()["id"], first.json()["metadata"]["session_id"]
            # another operator key brings an upstream to continue it, or to call from it; an API key tries too
            tried = {k: await _foreign_and_unknown(c, k, rid, sid, model=MODEL, upstream=second) for k in (OP2, A)}
            handed_before = list(Upstream.tokens)
            again = await c.post("/v1/responses", headers=bearer(OP), json={
                "input": "Which city did I ask about?", "model": MODEL, "previous_response_id": rid, "upstream": second})
            read = await c.get(f"/v1/responses/{again.json()['id']}", headers=bearer(OP))
            answers = [first, again, read] + [r for t in tried.values() for p in t.values() for r in p]
            return fake, server, sid, tried, handed_before, again.json(), read, answers
    fake, server, sid, tried, handed_before, again, read, answers = asyncio.run(go())
    for t in tried.values():
        _as_never_had(t)
    assert handed_before == ["call-token"]                      # no other key's upstream was even read
    assert again["status"] == "completed" and again["output"][-1]["content"][0]["text"] == "You asked about Tokyo."
    assert again["metadata"]["session_id"] == sid and Upstream.tokens == ["call-token", "second-token"]
    assert read.status_code == 200 and fake.connections == 2
    assert server.sessions[sid].key_id == key_id(OP)
    out = capfd.readouterr()
    written = caplog.text + out.out + out.err
    assert 'HTTP/1.1" 404' in written
    _nowhere(written, answers)


# ── a call's session ────────────────────────────────────────────────────────────────────────────
def test_a_calls_session_and_its_turns_answer_only_the_key_that_made_it(caplog):
    caplog.set_level(logging.DEBUG)
    server, c = _keyed()
    made = c.post("/v1/realtime/sessions", headers=bearer(A), json={})
    sid = made.json()["id"]
    call = server.calls[sid]
    call.record.user_said("What is the weather in Paris?")
    call.record.model_said("It is clear.")
    call.record.end_turn("completed")
    turn = call.record.turns[0].id
    answers = [made]
    for k in (B, OP):
        ways = {
            "read": lambda i: c.get(f"/v1/responses/{i}", headers=bearer(k)),
            "cancel": lambda i: c.post(f"/v1/responses/{i}/cancel", headers=bearer(k)),
            "delete": lambda i: c.delete(f"/v1/responses/{i}", headers=bearer(k)),
            "session": lambda i: c.get(f"/v1/sessions/{i}", headers=bearer(k)),
            "hang up": lambda i: c.post(f"/v1/sessions/{i}/cancel", headers=bearer(k)),
            # the call is on: its own key would be told the session is busy; any other key, that there is no such id
            "continue": lambda i: c.post("/v1/responses", headers=bearer(k),
                                         json={"input": "And tomorrow?", "previous_response_id": i}),
            "call from": lambda i: c.post("/v1/realtime/sessions", headers=bearer(k), json={"previous_response_id": i}),
            # last, as a live call's events would stream until it ends
            "events": lambda i: c.get(f"/v1/sessions/{i}/events", headers=bearer(k)),
        }
        for how, way in ways.items():
            tried = [way(i) for i in ((sid, UNKNOWN_SID) if how in ("session", "hang up", "events") else (turn, UNKNOWN_RID))]
            _as_never_had({how: tried})                         # each as it is tried
            answers += tried
    assert call.status == "connecting" and not call.end_reason          # no other key hung it up
    busy = c.post("/v1/responses", headers=bearer(A), json={"input": "And tomorrow?", "previous_response_id": turn})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "session_busy"
    mine = {"session": c.get(f"/v1/sessions/{sid}", headers=bearer(A)),
            "read": c.get(f"/v1/responses/{turn}", headers=bearer(A)),
            "hang up": c.post(f"/v1/sessions/{sid}/cancel", headers=bearer(A))}
    with c.stream("GET", f"/v1/sessions/{sid}/events", headers=bearer(A)) as ev:
        assert ev.status_code == 200 and any("realtime.session.ended" in ln for ln in ev.iter_lines())
    mine["call from"] = c.post("/v1/realtime/sessions", headers=bearer(A), json={"previous_response_id": turn})
    assert [r.status_code for r in mine.values()] == [200, 200, 200, 201]
    assert mine["read"].json()["output"][0]["content"][0]["text"] == "It is clear."
    assert mine["hang up"].json()["status"] == "ended" and mine["call from"].json()["id"] == sid
    assert server.sessions[sid].key_id == key_id(A) and A not in repr(server.sessions)
    assert f"/v1/sessions/{sid}" in caplog.text                   # the requests' log was read
    _nowhere(caplog.text, answers + list(mine.values()))


@pytest.mark.parametrize("kid", ["", key_id(B)])
def test_a_session_is_found_only_by_its_own_key_id(kid):
    server, c = _keyed()
    sid = c.post("/v1/realtime/sessions", headers=bearer(A), json={}).json()["id"]
    assert server.own(server.sessions[sid], key_id(A)) is server.sessions[sid]
    assert server.own(server.sessions[sid], kid) is None
    with pytest.raises(uhp.UhpError) as e:
        server.session(sid, kid)
    assert e.value.status == 404 and e.value.code == "session_not_found"
