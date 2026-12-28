"""A typed run has an end of its own: the server's longest time, whatever the request asks for, and for a streamed run an
operator placed, a time without anybody reading it. What it had made and used until then is in its record."""
import asyncio
import contextlib
import json

import httpx
import pytest

from fake_live import FakeBrain
from realtime_harness import uhp
from realtime_harness.tools import ToolExecutor
from realtime_harness.uhp import typed_run_from_env
from test_typed_brain_turn import H, HOP, NoVoice, body, serving, until
from realtime_harness.config import HarnessConfig


def only(server):
    return next(iter(server.tasks.values()))


@pytest.mark.parametrize("asked", [None, 3600, float("inf")], ids=["none", "longer", "without-end"])
def test_a_typed_run_ends_at_the_servers_longest_time(asked):
    brain = FakeBrain(think_s=5)

    async def go():
        async with serving(brain) as (c, server, url):
            server.typed_run_max_s = 0.5
            more = {} if asked is None else {"timeout_seconds": asked}
            return (await asyncio.wait_for(c.post("/v1/responses", headers={**HOP, "content-type": "application/json"},
                                                  content=json.dumps(body(url, **more))), 5)).json()
    t = asyncio.run(go())
    assert t["status"] == "incomplete" and t["incomplete_details"] == {"reason": "timeout_seconds"}, t


def test_a_shorter_time_a_request_asks_for_holds():
    brain = FakeBrain(think_s=5)

    async def go():
        async with serving(brain) as (c, _, url):
            return (await asyncio.wait_for(c.post("/v1/responses", headers=HOP, json=body(url, timeout_seconds=0.4)), 5)).json()
    assert asyncio.run(go())["incomplete_details"] == {"reason": "timeout_seconds"}


def test_opening_the_tools_is_in_the_time(monkeypatch):
    async def never(self):
        await asyncio.sleep(60)
    monkeypatch.setattr(ToolExecutor, "open", never)
    brain = FakeBrain()

    async def go():
        async with serving(brain) as (c, server, url):
            server.typed_run_max_s = 0.4
            return (await asyncio.wait_for(c.post("/v1/responses", headers=HOP, json=body(url)), 5)).json()
    t = asyncio.run(go())
    assert t["status"] == "incomplete" and not brain.requests, t


def test_a_run_cut_short_says_what_it_used_and_made(monkeypatch, mcp_url):
    async def never(self, *a, **k):
        await asyncio.sleep(60)
    monkeypatch.setattr(ToolExecutor, "call", never)
    brain = FakeBrain()

    async def go():
        async with serving(brain) as (c, server, url):
            server.typed_run_max_s = 1.5
            return (await asyncio.wait_for(c.post("/v1/responses", headers=HOP,
                                                  json=body(url, mcp_url=mcp_url, input="What is the weather in Paris?")), 9)).json()
    t = asyncio.run(go())
    assert t["status"] == "incomplete" and [i["type"] for i in t["output"]] == ["function_call"], t
    assert t["usage"]["input_tokens"] == 40 and t["usage"]["brain_model"] == "gpt-6.1-sol", t["usage"]
    assert all(i["status"] != "in_progress" for i in t["output"])


def test_a_wait_inside_the_run_that_gives_up_is_a_failure_not_the_runs_time(monkeypatch):
    async def gives_up(*a, **k):
        raise TimeoutError
    monkeypatch.setattr(uhp, "run_brain_turn", gives_up)

    async def go():
        async with serving(FakeBrain()) as (c, _, url):
            return (await c.post("/v1/responses", headers=HOP, json=body(url))).json()
    t = asyncio.run(go())
    assert t["status"] == "failed" and t["incomplete_details"] is None, t


async def leaves(c, url, headers=HOP, **more):
    """Starts a streamed run and goes away after its first event."""
    with contextlib.suppress(httpx.HTTPError):
        async with c.stream("POST", "/v1/responses", headers=headers, json=body(url, stream=True, **more)) as r:
            async for _ in r.aiter_lines():
                return r.status_code


def test_a_streamed_run_of_an_operator_that_nobody_reads_ends(monkeypatch):
    monkeypatch.setattr(uhp, "UNREAD_S", 0.6)
    monkeypatch.setattr(uhp, "KEEPALIVE_S", 0.05)
    brain = FakeBrain(think_s=5)

    async def go():
        async with serving(brain) as (c, server, url):
            await leaves(c, url)
            await until(lambda: only(server).status != "in_progress")
            return only(server)
    t = asyncio.run(go())
    assert t.status == "cancelled" and t.readers == 0


def test_a_read_of_the_response_keeps_it_running(monkeypatch):
    monkeypatch.setattr(uhp, "UNREAD_S", 0.6)
    monkeypatch.setattr(uhp, "KEEPALIVE_S", 0.05)
    brain = FakeBrain(think_s=5)

    async def go():
        async with serving(brain) as (c, server, url):
            await leaves(c, url)
            for _ in range(8):
                await asyncio.sleep(0.2)
                assert (await c.get(f"/v1/responses/{only(server).id}", headers=HOP)).json()["status"] == "in_progress"
            await until(lambda: only(server).status != "in_progress")
            return only(server).status
    assert asyncio.run(go()) == "cancelled"


def test_a_stream_that_is_read_runs_on_however_long_it_says_nothing(monkeypatch):
    monkeypatch.setattr(uhp, "UNREAD_S", 0.3)
    brain = FakeBrain(think_s=1.5)

    async def go():
        async with serving(brain) as (c, _, url):
            async with c.stream("POST", "/v1/responses", headers=HOP, json=body(url, stream=True)) as r:
                return [json.loads(x[6:]) async for x in r.aiter_lines() if x.startswith("data: ")]
    assert asyncio.run(go())[-1]["type"] == "response.completed"


@pytest.mark.parametrize("how", ["waited-for", "background"])
def test_only_a_streamed_run_of_an_operator_is_watched(monkeypatch, how):
    monkeypatch.setattr(uhp, "UNREAD_S", 0.2)
    monkeypatch.setattr(uhp, "KEEPALIVE_S", 0.05)
    brain = FakeBrain(think_s=1.0)

    async def go():
        async with serving(brain) as (c, server, url):
            if how == "background":
                await leaves(c, url, background=True)
            else:
                await c.post("/v1/responses", headers=HOP, json=body(url))
            await until(lambda: only(server).status != "in_progress")
            return only(server).status
    assert asyncio.run(go()) == "completed"


def test_a_callers_own_run_goes_on_when_they_leave(monkeypatch):
    """The protocol: a client that goes away does not stop the task."""
    monkeypatch.setattr(uhp, "UNREAD_S", 0.2)
    monkeypatch.setattr(uhp, "KEEPALIVE_S", 0.05)

    async def answers(*a, **k):
        await asyncio.sleep(1)
        return uhp.TurnResult()
    monkeypatch.setattr(uhp, "run_brain_turn", answers)
    monkeypatch.setattr(NoVoice, "brain", lambda self, model: uhp.HandedBrain, raising=False)

    async def go():
        creds = NoVoice()
        async with serving(FakeBrain(), creds, [HarnessConfig(id="desk", name="Desk", default_model="gpt-live-1.2", brain_model="gpt-6.1-sol")]) as (c, server, _):
            server.models = ["gpt-live-1.2"]
            with contextlib.suppress(httpx.HTTPError):
                async with c.stream("POST", "/v1/responses", headers=H, json={"input": "Hello", "stream": True}) as r:
                    assert r.status_code == 200, await r.aread()
                    async for _ in r.aiter_lines():
                        break
            await until(lambda: only(server).status != "in_progress")
            return only(server)
    t = asyncio.run(go())
    assert not t.cancelled.is_set()


def test_the_longest_time_is_the_servers_to_set(monkeypatch):
    monkeypatch.delenv("RTH_TYPED_RUN_MAX_S", raising=False)
    assert typed_run_from_env() == uhp.TYPED_RUN_MAX_S == 1800
    monkeypatch.setenv("RTH_TYPED_RUN_MAX_S", "600")
    assert typed_run_from_env() == 600
    for bad in ("0", "-1", "soon", "inf", "nan"):
        monkeypatch.setenv("RTH_TYPED_RUN_MAX_S", bad)
        with pytest.raises(ValueError, match="RTH_TYPED_RUN_MAX_S"):
            typed_run_from_env()
