"""A task's result that the server this harness works for puts into a live call (POST /v1/sessions/{id}/items): the
operator's alone; on the OpenAI realtime wire a function call and its output, never a system message or the caller's
words; answered once, when the model is free to answer; kept in the record as a tool result. The route's refusals:
403 for any other key, 404 for a session the key does not have, 409 for a session with no live call, 422 for a
result that cannot be used, 503 when the call is not back in time. None is refused for its number or its pace: it waits."""
import asyncio
import contextlib
import json

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import free_port
from fake_provider import FakeRealtime
from realtime_harness import call as call_mod
from realtime_harness import uhp as uhp_mod
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.credentials import Connection, Credentials
from realtime_harness.uhp import Server, create_app
from test_call_e2e import KEY, FakeCredentials, Phone

OP = {"Authorization": f"Bearer {KEY}"}              # the Phone places its calls with KEY: here the operator's key
API_KEY, OTHER_OP = "plain-api-key", "another-operator-key"
API = {"Authorization": f"Bearer {API_KEY}"}
RESULT = "Lisbon: sunny, 24 degrees. Three flights tomorrow morning."
NEO = {"id": "chrn_neo", "name": "Neo", "instructions": "Be brief."}
UPSTREAM = {"url": "https://operator.example/upstream/call-1", "token": "call-token"}
CREATES = ("conversation.item.create", "response.create")


@contextlib.asynccontextmanager
async def serving(mcp_url: str, fake: FakeRealtime):
    creds = FakeCredentials(await fake.start())
    server = Server([HarnessConfig(id="desk", name="Desk", instructions="Answer in English.",
                                   mcp_servers=[McpServer("fx", mcp_url)])], creds, {API_KEY}, operator_keys={KEY})
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    base = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(base_url=base, timeout=60) as c:
            yield base, server, c
    finally:
        uv.should_exit = True
        await task
        await fake.stop()


def _put(c, sid: str, headers=OP, **body):
    return c.post(f"/v1/sessions/{sid}/items", headers=headers, json=body)


class NoDevice(Credentials):
    """The server's own way to the provider, for calls whose device never connects."""

    async def connect(self, model: str) -> Connection:
        raise AssertionError("no call here reaches the provider")


def _app():
    """A server whose calls never get a device, for what is refused before a running call would be reached."""
    server = Server([HarnessConfig(id="desk", name="Desk")], NoDevice(), {API_KEY}, operator_keys={KEY, OTHER_OP})
    return server, TestClient(create_app(server))


def _connecting_call(c: TestClient, headers=OP) -> str:
    r = c.post("/v1/realtime/sessions", headers=headers, json={"harness": NEO, "upstream": UPSTREAM})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _creates(fake: FakeRealtime, n: int = 0) -> list[dict]:
    return [m for m in fake.sessions[n]["sent"] if m["type"] in CREATES]


# ── the result reaches the model as a tool's data ──────────────────────────────────────────────────
def test_a_tool_result_goes_into_the_live_call_as_a_function_call_and_its_output_then_one_answer(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            # a device cannot put one in: an item of its own is ignored and counted
            await p.ws.send(json.dumps({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": "x", "output": "from the device"}}))
            r = await _put(c, p.id, tool="research", text=RESULT, arguments='{"topic": "lisbon"}')
            await p.answers(1)
            await asyncio.sleep(1.0)                             # no second answer follows
            rec = await p.hang_up()
        return fake, p, r, rec
    fake, p, r, rec = asyncio.run(go())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["delivered"] is True and body["truncated"] is False and body["call_id"].startswith("rth_res_")
    cid = body["call_id"]
    # exactly: the function call, its output under the same call_id, then one response create
    sent = _creates(fake)
    assert [m["type"] for m in sent] == ["conversation.item.create", "conversation.item.create", "response.create"]
    fc, fco = sent[0]["item"], sent[1]["item"]
    assert (fc["type"], fc["call_id"], fc["name"], fc["arguments"]) == ("function_call", cid, "research", '{"topic": "lisbon"}')
    assert (fco["type"], fco["call_id"], fco["output"]) == ("function_call_output", cid, RESULT)
    # and nothing as a message: no system item, no user item, anywhere on the connection
    assert not any(m.get("item", {}).get("type") == "message" for m in fake.sessions[0]["sent"])
    assert not any(m.get("item", {}).get("role") == "system" for m in fake.sessions[0]["sent"])
    assert "from the device" not in json.dumps(fake.sessions[0]["sent"])
    assert fake.sessions[0]["creates"] == 1 and fake.sessions[0]["answers"] == 1
    # the record keeps it as a tool result, with its length and not its text, never as the caller's words
    (kept,) = rec["tool_results"]
    assert {k: kept[k] for k in ("type", "call_id", "name", "chars")} == {
        "type": "tool_result", "call_id": cid, "name": "research", "chars": len(RESULT)}
    (answer,) = rec["responses"]
    assert answer["input"] == [] and [i["type"] for i in answer["output"]] == ["message"]
    assert rec["unanswered_input"] == [] and RESULT not in json.dumps(rec)
    assert not any(e["type"].startswith("realtime.input_transcript") for e in p.events)
    (ev,) = [e for e in p.events if e["type"] == "realtime.tool_result.delivered"]
    assert (ev["call_id"], ev["name"], ev["chars"]) == (cid, "research", len(RESULT)) and RESULT not in json.dumps(p.events)
    assert p.events[-1]["ignored_device_events"] == 1


def test_a_result_that_names_its_task_says_so_on_the_stream_and_in_the_record(mcp_url):
    async def go():
        async with serving(mcp_url, FakeRealtime([])) as (base, server, c):
            p = await Phone(base).call()
            r = await _put(c, p.id, tool="research", text=RESULT, task={"id": "resp_fx1", "status": "completed"})
            await p.answers(1)
            return p, r, await p.hang_up()
    p, r, rec = asyncio.run(go())
    assert r.status_code == 200, r.text
    (ev,) = [e for e in p.events if e["type"] == "realtime.tool_result.delivered"]
    assert (ev["name"], ev["task_id"], ev["status"]) == ("research", "resp_fx1", "completed")
    assert (rec["tool_results"][0]["task_id"], rec["tool_results"][0]["status"]) == ("resp_fx1", "completed")
    assert RESULT not in json.dumps(p.events)


def test_data_that_asks_for_no_answer_is_given_to_the_model_and_nothing_is_said(mcp_url):
    """`respond` false: the model is given it as a tool's data and no answer is asked for; a result after it still is answered,
    and its pace is its own, so a result straight after it is not held back."""
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            quiet = await _put(c, p.id, tool="screen", text="The founder moved a card.", respond=False)
            await asyncio.sleep(1.0)                             # time for an answer nobody asked for
            before = (fake.sessions[0].get("creates", 0), [m["type"] for m in _creates(fake)])
            result = await _put(c, p.id, tool="research", text=RESULT)
            await p.answers(1)
            return fake, p, quiet, before, result, await p.hang_up()
    fake, p, quiet, before, result, rec = asyncio.run(go())
    assert quiet.status_code == 200 and quiet.json()["delivered"] is True, quiet.text
    assert before == (0, ["conversation.item.create", "conversation.item.create"])
    assert _creates(fake)[1]["item"]["output"] == "The founder moved a card."
    assert result.status_code == 200, result.text
    assert fake.sessions[0]["creates"] == 1
    first, second = [e for e in p.events if e["type"] == "realtime.tool_result.delivered"]
    assert (first["name"], first["respond"]) == ("screen", False) and "respond" not in second
    assert [r.get("respond") for r in rec["tool_results"]] == [False, None]


async def _in_order(c, sid: str, items: list[dict]) -> list[tuple[int, float]]:
    """The items sent without waiting for one another, in this order; each one's status and when its answer came."""
    loop = asyncio.get_running_loop()

    async def one(item):
        r = await _put(c, sid, **item)
        return r.status_code, loop.time()
    sent = []
    for item in items:
        sent.append(asyncio.create_task(one(item)))
        await asyncio.sleep(0.02)                            # the order they come in is the order they are sent in
    return await asyncio.gather(*sent)


def test_items_go_in_one_after_another_in_the_order_they_came_and_none_is_refused_for_its_number(mcp_url, monkeypatch):
    monkeypatch.setattr(uhp_mod, "ITEM_INTERVAL_S", 0.4)
    monkeypatch.setattr(uhp_mod, "NOTE_INTERVAL_S", 0.1)
    items = [{"tool": "research", "text": f"result {i}"} for i in range(8)]             # more than a call once took
    items[2:2] = [{"tool": "screen", "text": f"fact {i}", "respond": False} for i in range(3)]

    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            answers = await _in_order(c, p.id, items)
            rec = await p.hang_up()
        return fake, answers, rec
    fake, answers, rec = asyncio.run(go())
    assert [s for s, _ in answers] == [200] * len(items)
    outputs = [m["item"]["output"] for m in _creates(fake) if m.get("item", {}).get("type") == "function_call_output"]
    assert outputs == [i["text"] for i in items] and len(rec["tool_results"]) == len(items)
    at = [t for _, t in answers]
    assert at == sorted(at)                                                              # each answered when it is in
    for kind, gap in (("research", 0.4), ("screen", 0.1)):                               # and each kind keeps its pace
        mine = [t for i, t in zip(items, at) if i["tool"] == kind]
        assert min(b - a for a, b in zip(mine, mine[1:])) >= gap * 0.9


def test_data_the_model_is_only_to_know_has_no_count(mcp_url, monkeypatch):
    monkeypatch.setattr(uhp_mod, "NOTE_INTERVAL_S", 0.0)

    async def go():
        async with serving(mcp_url, FakeRealtime([])) as (base, server, c):
            p = await Phone(base).call()
            said = [(await _put(c, p.id, tool="screen", text="x", respond=False)).status_code for _ in range(70)]
            await p.hang_up()
            return said
    assert asyncio.run(go()) == [200] * 70


def test_items_still_waiting_when_the_call_ends_are_answered_409(mcp_url, monkeypatch):
    monkeypatch.setattr(uhp_mod, "ITEM_INTERVAL_S", 60.0)

    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            first = await _put(c, p.id, tool="research", text="in")
            waiting = [asyncio.create_task(_put(c, p.id, tool="research", text="came after the end")) for _ in range(3)]
            await asyncio.sleep(0.3)
            assert not any(w.done() for w in waiting)
            rec = await p.hang_up()
            late = await asyncio.wait_for(asyncio.gather(*waiting), 10)
        return fake, first, late, rec
    fake, first, late, rec = asyncio.run(go())
    assert first.status_code == 200
    assert [(r.status_code, r.json()["error"]["code"]) for r in late] == [(409, "call_ended")] * 3
    assert "came after the end" not in json.dumps(fake.sessions[0]["sent"]) and len(rec["tool_results"]) == 1


@pytest.mark.parametrize("body", [{"respond": "no"}, {"respond": None}, {"respond": 0},
                                  {"respond": False, "task": {"id": "resp_1", "status": "completed"}}],
                         ids=["a-word", "null", "zero", "a-task's-result"])
def test_respond_is_true_or_false_and_a_tasks_result_is_always_answered(body):
    server, c = _app()
    sid = _connecting_call(c)
    r = c.post(f"/v1/sessions/{sid}/items", headers=OP, json={"tool": "screen", "text": "x", **body})
    assert r.status_code == 422 and r.json()["error"]["param"] == "respond"


def test_a_task_started_in_a_call_is_one_event_with_ids_only():
    said = []
    rec = call_mod.CallRecord.__new__(call_mod.CallRecord)
    rec.tasks, rec._publish = [], said.append
    rec.task_started("work", "resp_1", "call_1")
    rec.task_started("work", "resp_1", "call_1")
    assert said == [{"type": "realtime.task.started", "task_id": "resp_1", "name": "work", "call_id": "call_1"}]


def test_a_result_that_comes_while_the_model_is_answering_is_answered_once_when_that_answer_ends(mcp_url):
    """Pipecat holds a response create while a response is being given, and at its end makes it only for a result of
    the model's own calls: without the harness the result would never be answered. It is answered, once."""
    async def go():
        fake = FakeRealtime(["Hello there."], say_delay=0.8)
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await p.say()
            for _ in range(200):                           # the model has begun answering the speech, and is still at it
                if fake.speaking:
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.2)
            r = await _put(c, p.id, tool="research", text=RESULT)
            answering = fake.speaking                      # the route answered while the model was still speaking
            await p.answers(2)
            await asyncio.sleep(1.5)                       # no third answer follows
            rec = await p.hang_up()
        return fake, p, r, answering, rec
    fake, p, r, answering, rec = asyncio.run(go())
    assert r.status_code == 200 and answering
    cid = r.json()["call_id"]
    sent = _creates(fake)
    assert [m["type"] for m in sent] == ["conversation.item.create", "conversation.item.create", "response.create"]
    assert sent[0]["item"]["call_id"] == sent[1]["item"]["call_id"] == cid and sent[0]["item"]["arguments"] == "{}"
    assert fake.sessions[0]["creates"] == 1                # one create: the result's (the speech's came by itself)
    answered = [e for e in p.events if e["type"] == "response.completed" and e["response"]["output"][-1]["type"] == "message"]
    assert len(answered) == 2 and fake.sessions[0]["answers"] == 2
    assert [t["name"] for t in rec["tool_results"]] == ["research"]


def test_a_result_longer_than_4000_characters_is_cut_and_the_answer_says_so(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            r = await _put(c, p.id, tool="research", text="x" * 4100)
            await p.answers(1)
            rec = await p.hang_up()
        return fake, r, rec
    fake, r, rec = asyncio.run(go())
    assert r.status_code == 200 and r.json()["truncated"] is True
    (fco,) = [m["item"] for m in _creates(fake) if m.get("item", {}).get("type") == "function_call_output"]
    assert fco["output"] == "x" * call_mod.TOOL_RESULT_MAX == "x" * 4000
    assert rec["tool_results"][0]["chars"] == 4000


# ── who may put one in ─────────────────────────────────────────────────────────────────────────────
def test_only_the_operator_may_put_a_result_into_a_call():
    server, c = _app()
    sid = _connecting_call(c)
    token = c.post("/v1/realtime/sessions", headers=OP, json={"harness": NEO, "upstream": UPSTREAM}).json()["connect"]["token"]
    own = _connecting_call(c, headers=API)                           # an API key's own call
    for headers, status, code in [
        (API, 403, "operator_only"),                                 # an API key, on a session it cannot see
        ({}, 401, "missing_credential"),
        ({"Authorization": "Bearer nope"}, 401, "invalid_credential"),
        ({"Authorization": f"Bearer {token}"}, 401, "invalid_credential"),   # a device's connect token is no key
    ]:
        r = _put(c, sid, headers=headers, tool="research", text=RESULT)
        assert (r.status_code, r.json()["error"]["code"]) == (status, code), headers
    r = _put(c, own, headers=API, tool="research", text=RESULT)      # an API key, on its own call
    assert r.status_code == 403 and r.json()["error"] == {
        "type": "permission_error", "code": "operator_only",
        "message": "Only the server this harness works for puts items into a call.", "param": None, "detail": None}
    assert all(not call.went_in and not call.record.tool_results for call in server.calls.values())


def test_an_unknown_session_or_another_keys_answers_404_as_one_never_had():
    _, c = _app()
    sid = _connecting_call(c)
    other = {"Authorization": f"Bearer {OTHER_OP}"}
    theirs = _put(c, sid, headers=other, tool="research", text=RESULT)
    unknown = _put(c, "hsess_" + "0" * 32, tool="research", text=RESULT)
    assert theirs.status_code == unknown.status_code == 404
    assert theirs.json() == unknown.json() and unknown.json()["error"]["code"] == "session_not_found"


def test_a_session_with_no_live_call_answers_409_call_ended():
    server, c = _app()
    sid = _connecting_call(c)
    r = _put(c, sid, tool="research", text=RESULT)                   # its device never connected: no call runs
    assert r.status_code == 409 and r.json()["error"]["code"] == "call_ended"
    assert c.post(f"/v1/sessions/{sid}/cancel", headers=OP).json()["status"] == "ended"
    r = _put(c, sid, tool="research", text=RESULT)                   # ended
    assert r.status_code == 409 and r.json()["error"] == {
        "type": "invalid_request_error", "code": "call_ended", "message": "This session has no live call.",
        "param": None, "detail": None}
    assert server.calls[sid].record.tool_results == [] and server.calls[sid].went_in == {}


@pytest.mark.parametrize("body, param", [
    ({"text": RESULT}, "tool"),
    ({"tool": "Research", "text": RESULT}, "tool"),
    ({"tool": "1research", "text": RESULT}, "tool"),
    ({"tool": "web-search", "text": RESULT}, "tool"),
    ({"tool": "r" * 33, "text": RESULT}, "tool"),
    ({"tool": "research\n", "text": RESULT}, "tool"),
    ({"tool": 7, "text": RESULT}, "tool"),
    ({"tool": "research"}, "text"),
    ({"tool": "research", "text": "   "}, "text"),
    ({"tool": "research", "text": {"answer": RESULT}}, "text"),
    ({"tool": "research", "text": RESULT, "arguments": "not json"}, "arguments"),
    ({"tool": "research", "text": RESULT, "arguments": "[1, 2]"}, "arguments"),
    ({"tool": "research", "text": RESULT, "arguments": '"a string"'}, "arguments"),
    ({"tool": "research", "text": RESULT, "arguments": {"topic": "lisbon"}}, "arguments"),
    ({"tool": "research", "text": RESULT, "arguments": json.dumps({"q": "x" * 504})}, "arguments"),
    ({"tool": "research", "text": RESULT, "task": "resp_1"}, "task"),
    ({"tool": "research", "text": RESULT, "task": {"id": "../x", "status": "completed"}}, "task"),
    ({"tool": "research", "text": RESULT, "task": {"id": "resp_1", "status": "started"}}, "task"),
], ids=["no-tool", "upper", "digit-first", "dash", "33-chars", "newline", "not-a-string", "no-text", "blank-text",
        "text-object", "args-not-json", "args-list", "args-string", "args-object", "args-513-chars",
        "task-string", "task-id", "task-not-ended"])
def test_a_result_that_cannot_be_used_is_refused_with_422_by_name(body, param):
    server, c = _app()
    sid = _connecting_call(c)
    r = _put(c, sid, **body)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "invalid_input" and r.json()["error"]["param"] == param
    assert server.calls[sid].went_in == {}


def test_the_longest_tool_name_and_arguments_are_taken():
    _, c = _app()
    sid = _connecting_call(c)
    args = json.dumps({"q": "x" * 503})
    assert len(args) == 512
    r = _put(c, sid, tool="r" + "_9" * 15 + "z", text=RESULT, arguments=args)
    assert r.status_code == 409                                      # past every check of the body: only no call is left


# ── when the call is not ready ────────────────────────────────────────────
def test_a_result_waits_for_a_provider_connection_being_replaced_and_goes_on_the_new_one(mcp_url):
    async def go():
        fake = FakeRealtime(["Hello there."], drop_after=1, session_delays=[0.0, 1.0])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            for _ in range(500):                               # the new connection is open, and not ready yet
                if fake.connections == 2:
                    break
                await asyncio.sleep(0.01)
            r = await _put(c, p.id, tool="research", text=RESULT)
            await p.answers(2)
            rec = await p.hang_up()
        return fake, p, r, rec
    fake, p, r, rec = asyncio.run(go())
    assert r.status_code == 200, r.text
    assert not any(m.get("item", {}).get("type", "").startswith("function_call") for m in fake.sessions[0]["sent"])
    sent = _creates(fake, 1)
    assert [m["item"]["type"] for m in sent if m["type"] == "conversation.item.create"][-2:] == ["function_call", "function_call_output"]
    assert sent[-1]["type"] == "response.create" and fake.sessions[1]["answers"] == 1
    assert any(e["type"] == "realtime.session.provider_reconnected" for e in p.events)
    assert [t["call_id"] for t in rec["tool_results"]] == [r.json()["call_id"]]


def test_a_result_is_not_delivered_when_the_provider_is_not_ready_in_time(mcp_url, monkeypatch):
    monkeypatch.setattr(call_mod, "RESULT_READY_WAIT_S", 0.5)

    async def go():
        fake = FakeRealtime([], session_delays=[60.0])           # the provider's session is never ready
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            first = await _put(c, p.id, tool="research", text=RESULT)
            again = await _put(c, p.id, tool="research", text=RESULT)   # at once: nothing went in, so it waits for no pace
            rec = await p.hang_up()
        return fake, first, again, rec
    fake, first, again, rec = asyncio.run(go())
    for r in (first, again):
        assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"
        assert r.json()["error"]["type"] == "server_error"
    assert not any(m.get("item") for m in fake.sessions[0]["sent"]) and fake.sessions[0].get("creates", 0) == 0
    assert rec["tool_results"] == []


def test_a_result_waits_for_a_device_that_dropped_to_come_back(mcp_url):
    async def go():
        fake = FakeRealtime([])
        async with serving(mcp_url, fake) as (base, server, c):
            p = await Phone(base).call()
            p.ws.transport.abort()                                   # the network goes
            await p.until("realtime.session.paused")
            put = asyncio.create_task(_put(c, p.id, tool="research", text=RESULT))
            await asyncio.sleep(0.5)
            waiting = not put.done() and not fake.sessions[0].get("creates")
            await p.connect(p.token)                                 # back: the result goes in now
            r = await put
            await p.answers(1)
            rec = await p.hang_up()
        return fake, p, r, waiting, rec
    fake, p, r, waiting, rec = asyncio.run(go())
    assert waiting and r.status_code == 200
    kinds = [e["type"] for e in p.events if e["type"] in ("realtime.session.resumed", "realtime.tool_result.delivered")]
    assert kinds == ["realtime.session.resumed", "realtime.tool_result.delivered"]
    assert fake.sessions[0]["creates"] == 1 and len(rec["tool_results"]) == 1

