"""A provider's or a tool's reason reaches whoever is told it whole: the model, the caller's stream, the operator's answer
and the record. Nothing cuts it. (The log is another matter: it holds codes and sizes only, never a reason's text.)"""
import asyncio
import json

import httpx
import pytest

import fake_live
import fake_provider
from fake_live import FakeBrain, FakeLive
from fake_provider import TOO_LARGE, FakeRealtime
from mcp.shared.exceptions import MCPError
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.tools import ServerState, Tool, ToolExecutor
from test_call_e2e import Phone, serving
from test_live_call import MODEL, OPH, _placed, serving as serving_live
from test_operator_items import _put, serving as serving_items

WHY = "The provider's reason, " + "every word of it " * 120 + "END"         # about 2,000 characters


def test_a_tool_servers_own_error_reaches_the_model_whole():
    class Failing:
        async def call_tool(self, name, arguments, meta=None):
            raise MCPError(-32602, WHY)
    ex = ToolExecutor(HarnessConfig(id="h", name="H", mcp_servers=[McpServer("fx", "https://tools.example/mcp")]))
    ex.servers["fx"] = ServerState(ex.harness.mcp_servers[0], session=Failing())
    ex.tools["lookup"] = Tool("lookup", "fx", "lookup", "Looks it up.", {"type": "object", "properties": {}})
    out = asyncio.run(ex.call("lookup", {}))
    assert out == {"error": "tool_error", "detail": f"MCPError: {WHY}"}


def test_an_answer_the_provider_failed_keeps_its_whole_reason_in_the_record(mcp_url):
    said = f"{TOO_LARGE} {WHY}"            # "too large": not a wait for room, an answer that failed

    async def go():
        async with serving(mcp_url, FakeRealtime(["Hello there."], no_room=1, no_room_says=said)) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.until("response.failed")
            return await p.hang_up()
    rec = asyncio.run(go())
    assert rec["responses"][0]["error"]["message"] == said


def test_a_refused_set_up_keeps_the_providers_whole_reason(mcp_url, monkeypatch):
    monkeypatch.setattr(fake_provider, "SETUP_TOO_LONG", WHY)

    async def go():
        async with serving(mcp_url, FakeRealtime([], refuse_setup=True)) as (base, server, creds):
            p = await Phone(base).call()
            await p.until("realtime.session.ended")
            await p.hang_up()
            return p
    p = asyncio.run(go())
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "session_refused" and err["message"].endswith(WHY)


def test_a_result_the_provider_will_not_take_is_refused_to_the_operator_with_its_whole_reason(mcp_url, monkeypatch):
    monkeypatch.setattr(fake_provider, "TOO_LONG", WHY)

    async def go():
        async with serving_items(mcp_url, FakeRealtime([], refuse_over=5000)) as (base, server, c):
            p = await Phone(base).call()
            r = await _put(c, p.id, tool="research", text="x" * 6000)
            await p.hang_up()
            return r
    r = asyncio.run(go())
    assert r.status_code == 422 and r.json()["error"]["message"] == f"The model's provider did not take this text: {WHY}"


def test_gpt_live_a_text_the_brains_provider_will_not_take_is_told_with_its_whole_reason(mcp_url, monkeypatch):
    monkeypatch.setattr(fake_live, "TOO_LONG", WHY)
    fake, brain = FakeLive([]), FakeBrain(refuse_over=30000)

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            await p.ws.send(json.dumps({"type": "realtime.input.text", "text": "z" * 40000}))
            await p.until("realtime.input_text.refused")
            await p.hang_up()
            return p
    p = asyncio.run(go())
    (typed,) = [e for e in p.events if e["type"] == "realtime.input_text.refused"]
    assert typed["message"] == f"The model's provider did not take this text: {WHY}"


def test_gpt_live_a_piece_the_voice_will_not_take_is_told_with_its_whole_reason(mcp_url, monkeypatch):
    monkeypatch.setattr(fake_live, "PIECE_TOO_LONG", WHY)
    fake, brain = FakeLive([], refuse="research"), FakeBrain()

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            p = await _placed(base)
            async with httpx.AsyncClient() as c:
                r = await c.post(f"{base}/v1/sessions/{p.id}/items", headers=OPH, json={"tool": "research", "text": "Lisbon."})
            await p.until("realtime.tool_result.refused")
            await p.hang_up()
            return p, r
    p, r = asyncio.run(go())
    (e,) = [e for e in p.events if e["type"] == "realtime.tool_result.refused"]
    assert r.status_code == 200 and e["message"] == f"The model's provider did not take this text: {WHY}"


def test_gpt_live_a_refused_session_start_keeps_the_providers_whole_reason(mcp_url, monkeypatch):
    monkeypatch.setattr(fake_live, "SETUP_TOO_LONG", WHY)
    fake, brain = FakeLive([], refuse_setup=True), FakeBrain()

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.until("realtime.session.ended")
            await p.hang_up()
            return p
    p = asyncio.run(go())
    err = next(e["error"] for e in p.events if e["type"] == "error")
    assert err["code"] == "session_refused" and err["message"].endswith(WHY)


def test_a_typed_turn_the_provider_fails_ends_with_its_whole_reason(monkeypatch):
    from test_textturn import _turn
    monkeypatch.setattr(fake_provider, "OVER_WINDOW", WHY)
    over = asyncio.run(_turn(FakeRealtime([], window=10_000), "x" * 20_000))
    assert over.status == "failed" and over.error["message"].endswith(WHY)


@pytest.mark.parametrize("in_stream", [False, True], ids=["at-once", "in-the-answer"])
def test_a_typed_turn_on_the_brain_ends_with_the_brains_whole_reason(mcp_url, monkeypatch, in_stream):
    monkeypatch.setattr(fake_live, "TOO_LONG", WHY)
    fake, brain = FakeLive([]), FakeBrain(refuse_over=30000, refuse_in_stream=in_stream)

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            async with httpx.AsyncClient(timeout=30) as c:
                return (await c.post(f"{base}/v1/responses", headers=OPH,
                                     json={"model": MODEL, "input": "z" * 40000})).json()
    t = asyncio.run(go())
    assert t["status"] == "failed" and WHY in t["error"]["message"] and t["error"]["message"].count("END") == 1


def test_a_language_code_that_is_not_one_is_named_whole():
    from realtime_harness.config import ConfigError, languages_of
    bad = "en-" + "x" * 60
    with pytest.raises(ConfigError, match=bad):
        languages_of([bad])
