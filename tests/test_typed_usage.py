"""A gateway can read a typed turn's running cost before its next tool round."""
import asyncio
import json

import httpx
import pytest

import test_gemini as gemini
import test_text_turn_from_a_server as text
import test_typed_brain_turn as brain
from realtime_harness import brainturn, textturn, uhp
from realtime_harness.uhp import Task


async def streamed(kind, mcp_url, monkeypatch):
    prompt = "What is the weather in Paris?"
    if kind in ("brain", "chat"):
        provider = brain.FakeBrain()
        async with brain.serving(provider) as (client, _, url):
            body = brain.body(url, mcp_url=mcp_url, input=prompt, stream=True)
            if kind == "chat":
                body["brain"]["api"] = "chat"
            result = await client.post("/v1/responses", headers=brain.HOP, json=body)
            assert result.status_code == 200
            return [json.loads(s[6:]) for s in result.text.splitlines() if s.startswith("data: ")], len(provider.auth)
    if kind == "gemini":
        fake = gemini.FakeGemini()
        model = "gemini-3.8-live-extended-thinking"
        async with gemini.serving(mcp_url, fake, models=(model,)) as (base, _, _):
            async with httpx.AsyncClient() as client:
                result = await client.post(f"{base}/v1/responses", headers=gemini.H,
                                           json={"input": prompt, "model": model, "stream": True})
                assert result.status_code == 200
                return [json.loads(s[6:]) for s in result.text.splitlines() if s.startswith("data: ")], None
    fake = text.FakeRealtime([])
    async with text.serving(fake, monkeypatch) as (base, _):
        events = await text._stream(base, {"input": "What is the weather in Paris, Lisbon and Tokyo?",
                                           "model": text.MODEL, "harness": text.neo(mcp_url),
                                           "upstream": text.UPSTREAM, "max_step": 2})
        return events, fake.sessions[0]["creates"]


@pytest.mark.parametrize("kind", ["realtime", "brain", "chat", "gemini"])
@pytest.mark.parametrize("cancel", [False, True])
def test_usage_precedes_next_round_and_survives_cancel(kind, cancel, mcp_url, monkeypatch):
    if cancel:
        publish = Task.publish

        def stop_at_usage(task, event):
            publish(task, event)
            if event and event["type"] == "response.usage":
                task.cancelled.set()

        monkeypatch.setattr(Task, "publish", stop_at_usage)

    events, requests = asyncio.run(streamed(kind, mcp_url, monkeypatch))
    final = events[-1]["response"]
    usage = [e for e in events if e["type"] == "response.usage"]
    tools = [e for e in events if e["type"] == "response.output_item.added"
             and e["item"]["type"] == "function_call_output"]
    count = 1 if cancel else (3 if kind == "realtime" else 2)
    assert final["status"] == ("cancelled" if cancel else "incomplete" if kind == "realtime" else "completed")
    assert len(usage) == count and len(tools) == count - 1
    if requests is not None:
        assert requests == count
    assert all(e["response_id"] == final["id"] for e in usage)
    assert usage[-1]["usage"] == final["usage"]
    for first, tool, last in zip(usage, tools, usage[1:]):
        assert first["sequence_number"] < tool["sequence_number"] < last["sequence_number"]
        assert first["usage"]["total_tokens"] < last["usage"]["total_tokens"]


@pytest.mark.parametrize("ending", ["missing", "late", "cancel"])
def test_gemini_speaks_after_call_but_the_first_usage_does_not_arrive_on_time(mcp_url, monkeypatch, ending):
    cancel = ending == "cancel"

    class MissingEnd(gemini.FakeGemini):
        async def _respond(self, conn, send, after_tool=False):
            if after_tool and ending == "late":
                await send(self.delayed)
            await super()._respond(conn, send, after_tool)

        async def _call(self, conn, send, decl, args):
            async def drop_end(event):
                content = event.get("serverContent", {})
                if content.get("generationComplete"):
                    await send({"serverContent": {"outputTranscription": {"text": "Let me check."}}})
                if not content.get("turnComplete"):
                    await send(event)
                else:
                    self.delayed = event
                    ready.set()
            await super()._call(conn, drop_end, decl, args)

    ready = asyncio.Event()
    monkeypatch.setattr(gemini.gemini, "USAGE_WAIT_S", .5 if cancel else .15)
    monkeypatch.setattr(gemini.gemini, "CANCEL_WAIT_S", .25)

    async def go():
        fake = MissingEnd()
        model = "gemini-3.8-live-extended-thinking"
        async with gemini.serving(mcp_url, fake, models=(model,)) as (base, _, _):
            first = await gemini._ask(base, {"input": "What is the weather in Lisbon?", "model": model,
                                             "background": cancel})
            if cancel:
                await asyncio.wait_for(ready.wait(), timeout=3)
                async with httpx.AsyncClient() as client:
                    first = (await client.post(f"{base}/v1/responses/{first['id']}/cancel", headers=gemini.H)).json()
                resumed = await gemini._ask(base, {"input": "Hello", "previous_response_id": first["id"]})
                assert resumed["status"] == "completed"
                assert "functionCall" not in json.dumps(fake.connections[1]["turns"])
            return first, fake.connections[0]["pending_call"]

    result, pending = asyncio.run(go())
    assert result["status"] == ("cancelled" if cancel else "completed")
    assert bool(pending) == cancel
    assert sum(i["type"] == "function_call_output" for i in result["output"]) == int(not cancel)
    if not cancel:
        assert [i["content"][0]["text"] for i in result["output"] if i["type"] == "message"] == [
            "Let me check.", "Lisbon is clear and 18 degrees."]
        assert result["usage"]["output_tokens"] == (30 + 37) + ((10 + 37) if ending == "late" else 0)


def test_resume_after_max_step_replays_only_answered_calls(mcp_url):
    async def go():
        fake = gemini.FakeGemini()
        async with gemini.serving(mcp_url, fake) as (base, _, _):
            first = await gemini._ask(base, {"input": "What is the weather in Paris, Lisbon and Tokyo?", "max_step": 1})
            second = await gemini._ask(base, {"input": "Hello", "previous_response_id": first["id"]})
        return first, second, fake.connections[1]["turns"]

    first, second, turns = asyncio.run(go())
    assert first["status"] == "incomplete"
    assert sum(i["type"] == "function_call" for i in first["output"]) == 2
    assert second["status"] == "completed"
    parts = [p for turn in turns for p in turn["parts"]]
    assert [p["functionCall"]["id"] for p in parts if "functionCall" in p] == [
        i["call_id"] for i in first["output"] if i["type"] == "function_call_output"]


@pytest.mark.parametrize("cid", ["", "first"])
def test_replay_after_step_limit_keeps_completed_pairs_across_providers(cid):
    call = {"type": "function_call", "call_id": cid, "name": "answered", "arguments": "{}"}
    answer = {"type": "function_call_output", "call_id": cid, "output": "ok"}
    skipped = {**call, "call_id": "second" if cid else "", "name": "skipped"}
    history = uhp._replayable([call, answer, skipped])
    assert history == [call, answer]
    for encode in (textturn.history_events, brainturn._history, gemini.gemini.history_contents):
        replay = json.dumps(encode(history))
        assert "answered" in replay and "skipped" not in replay
