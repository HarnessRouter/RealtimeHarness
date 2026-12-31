"""A gateway can read a typed turn's running cost before its next tool round."""
import asyncio
import json

import httpx
import pytest

import test_gemini as gemini
import test_text_turn_from_a_server as text
import test_typed_brain_turn as brain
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
