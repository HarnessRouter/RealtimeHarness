"""Gemini Live, with no provider key: the wire's pieces (usage, tool declarations, history, credentials), and typed
turns through the UHP server against a scripted Gemini Live provider (tests/fake_gemini.py), which answers only
from what its session holds. Whole calls on Gemini are tests/test_gemini_call.py."""
import asyncio
import contextlib
import json
import urllib.parse

import httpx
import pytest
import uvicorn

from conftest import free_port
from fake_gemini import FakeGemini
from realtime_harness import credentials as creds_mod
from realtime_harness import gemini
from realtime_harness.config import HarnessConfig, McpServer
from realtime_harness.credentials import ByModel, Connection, CredentialError, Credentials, GeminiKey, ServerCall
from realtime_harness.uhp import Server, create_app

KEY = "gem-key"
H = {"Authorization": f"Bearer {KEY}"}
MODEL = "gemini-3.8-live"


# ── the wire's pieces ───────────────────────────────────────────────────────────────────────────
def test_usage_is_the_turns_tokens_in_the_harness_names_with_thinking_and_tool_prompts_counted():
    # a turnComplete's usageMetadata as gemini-3.8-live sent it (2026-11-30), with a tool-use prompt added
    um = {"promptTokenCount": 1328, "responseTokenCount": 133, "totalTokenCount": 1461, "toolUsePromptTokenCount": 20,
          "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 757}, {"modality": "AUDIO", "tokenCount": 444}],
          "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 123}], "thoughtsTokenCount": 101}
    assert gemini.usage_of(um) == {"input_tokens": 1348, "output_tokens": 234, "total_tokens": 1582,
                                   "cache_read_tokens": 0, "input_audio_tokens": 444, "output_audio_tokens": 123,
                                   "reasoning_tokens": 101}
    assert gemini.usage_of(None) is None and gemini.usage_of({}) is None              # never a made-up zero
    two = gemini.add_usage(gemini.usage_of(um), gemini.usage_of({"promptTokenCount": 10, "responseTokenCount": 2}))
    assert two["input_tokens"] == 1358 and two["output_tokens"] == 236 and two["input_audio_tokens"] == 444
    assert not set(two) & {"input_image_tokens", "cache_read_image_tokens"}             # no image reported, no key


def test_usage_counts_image_and_video_input_as_image_tokens_with_the_cached_ones_apart():
    # a camera's frames (VIDEO) and a still (IMAGE) in the prompt, an image in a tool result, part of it cached
    um = {"promptTokenCount": 2000, "responseTokenCount": 50, "toolUsePromptTokenCount": 300,
          "cachedContentTokenCount": 800,
          "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 400}, {"modality": "AUDIO", "tokenCount": 300},
                                  {"modality": "IMAGE", "tokenCount": 258}, {"modality": "VIDEO", "tokenCount": 1042}],
          "toolUsePromptTokensDetails": [{"modality": "TEXT", "tokenCount": 42}, {"modality": "IMAGE", "tokenCount": 258}],
          "cacheTokensDetails": [{"modality": "TEXT", "tokenCount": 300}, {"modality": "IMAGE", "tokenCount": 258},
                                 {"modality": "VIDEO", "tokenCount": 242}],
          "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 50}]}
    u = gemini.usage_of(um)
    assert u["input_tokens"] == 2300 and u["cache_read_tokens"] == 800
    assert u["input_image_tokens"] == 258 + 1042 + 258              # IMAGE and VIDEO, the prompt's and the tool's
    assert u["cache_read_image_tokens"] == 258 + 242
    assert u["cache_read_image_tokens"] <= u["cache_read_tokens"] and u["input_image_tokens"] <= u["input_tokens"]
    assert gemini.image_usage(um) == {"input_image_tokens": 1558, "cache_read_image_tokens": 500}
    # only images, none cached: one key; nothing but text: none
    assert gemini.image_usage({"promptTokensDetails": [{"modality": "IMAGE", "tokenCount": 258}]}) == {"input_image_tokens": 258}
    assert gemini.image_usage({"promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}]}) == {}
    assert gemini.image_usage(None) == {}
    # summed over a turn's generations like the audio counts
    two = gemini.add_usage(gemini.add_usage(None, u), gemini.usage_of(
        {"promptTokenCount": 300, "responseTokenCount": 5,
         "promptTokensDetails": [{"modality": "VIDEO", "tokenCount": 100}, {"modality": "TEXT", "tokenCount": 200}]}))
    assert two["input_image_tokens"] == 1658 and two["cache_read_image_tokens"] == 500 and two["input_tokens"] == 2600


def test_a_tool_is_declared_blocking_where_the_model_takes_it_and_in_the_schema_gemini_accepts():
    f = {"type": "function", "name": "weather", "description": "w", "parameters": {
        "$schema": "x", "type": "object", "additionalProperties": False, "required": ["city"],
        "properties": {"city": {"type": ["string", "null"], "x-mcp-header": "h"}, "n": {"enum": [1, 2]},
                       "kind": {"type": "string", "enum": ["a", "b"]}}}}
    (d,) = gemini.declarations([f], "gemini-3.8-live")
    assert d["behavior"] == "BLOCKING" and d["name"] == "weather"
    assert d["parameters"] == {"type": "object", "required": ["city"], "properties": {
        "city": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "n": {}, "kind": {"type": "string", "enum": ["a", "b"]}}}
    assert "behavior" not in gemini.declarations([f], "gemini-3.8-live-extended-thinking")[0]   # NON_BLOCKING only
    assert "behavior" not in gemini.declarations([f], "gemini-3.1-flash-live-preview")[0]       # blocking already
    assert gemini.thinks_in_background("gemini-3.8-live-extended-thinking") and not gemini.thinks_in_background(MODEL)


def test_history_replays_what_was_said_and_each_tool_call_with_its_result():
    items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather in Lisbon?"}]},
             {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": '{"city": "Lisbon"}'},
             {"type": "function_call_output", "call_id": "c1", "output": '{"status": "done", "output": "21"}'},
             {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "21 degrees."}]}]
    assert gemini.history_contents(items) == [
        {"role": "user", "parts": [{"text": "Weather in Lisbon?"}]},
        {"role": "model", "parts": [{"functionCall": {"id": "c1", "name": "weather", "args": {"city": "Lisbon"}}}]},
        {"role": "user", "parts": [{"functionResponse": {"id": "c1", "name": "weather",
                                                         "response": {"status": "done", "output": "21"}}}]},
        {"role": "model", "parts": [{"text": "21 degrees."}]}]


def test_a_voice_is_passed_only_when_it_is_not_an_openai_one():
    assert gemini.voice_of("marin") is None and gemini.voice_of("") is None and gemini.voice_of("Kore") == "Kore"


# ── where a Gemini connection comes from ───────────────────────────────────────────────────────
def _upstream(monkeypatch, handler):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)
    real = httpx.AsyncClient
    monkeypatch.setattr(creds_mod.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(wrapped), **kw))
    return seen


def test_a_servers_gemini_credential_opens_the_constrained_method_with_the_token_and_nothing_else(monkeypatch):
    seen = _upstream(monkeypatch, lambda r: httpx.Response(200, json={
        "provider": "gemini", "client_secret": "auth_tokens/once", "model": MODEL,
        "url": "wss://generativelanguage.googleapis.com/ws/elsewhere?key=nope"}))
    conn = asyncio.run(ServerCall("https://gw.example/v1/realtime/upstream", "call-token").connect(MODEL))
    assert json.loads(seen[0].content) == {"model": MODEL}
    assert conn.provider == "gemini" and conn.model == MODEL
    # the path is the Live API's own, never the answer's; the token goes in the header the API documents
    assert conn.url == ("wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta."
                        "GenerativeService.BidiGenerateContentConstrained")
    assert conn.headers == {"Authorization": "Token auth_tokens/once"} and gemini.secret_of(conn.headers) == "auth_tokens/once"


@pytest.mark.parametrize("answer", [{"provider": "gemini", "client_secret": "AIza-a-key", "model": MODEL},
                                    {"provider": "gemini", "client_secret": "auth_tokens/x"},
                                    {"provider": "gemini", "model": MODEL}], ids=["a-key-not-a-token", "no-model", "no-secret"])
def test_a_gemini_answer_without_an_ephemeral_token_and_a_model_is_refused(monkeypatch, answer):
    _upstream(monkeypatch, lambda r: httpx.Response(200, json=answer))
    with pytest.raises(CredentialError) as e:
        asyncio.run(ServerCall("https://gw.example/u", "call-token").connect(MODEL))
    assert "usable credential" in str(e.value) and "AIza" not in str(e.value)


def test_standalone_a_sessions_model_picks_its_provider(monkeypatch):
    for k in ("RTH_SERVER_URL", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    creds = creds_mod.from_env()
    conn = asyncio.run(creds.connect(MODEL))
    assert conn.provider == "gemini" and conn.headers == {"x-goog-api-key": "g-key"}
    u = urllib.parse.urlsplit(conn.url)
    assert (u.scheme, u.hostname) == ("wss", "generativelanguage.googleapis.com")
    assert u.path == "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    with pytest.raises(CredentialError) as e:
        asyncio.run(creds.connect("gpt-realtime-2.1"))
    assert "only a Gemini credential" in str(e.value)
    monkeypatch.setenv("OPENAI_API_KEY", "o-key")
    both = creds_mod.from_env()
    assert asyncio.run(both.connect("gpt-realtime-2.1")).provider == "openai"
    assert asyncio.run(both.connect("models/gemini-3.8-live")).provider == "gemini"
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(CredentialError):
        asyncio.run(creds_mod.from_env().connect(MODEL))


# ── typed turns on the scripted wire ───────────────────────────────────────────────────────────
class LocalGemini(Credentials):
    """What a server's mint is to a real deployment, pointed at the scripted provider: one token per connection."""

    def __init__(self, base: str):
        self.base, self.minted = base, 0

    async def connect(self, model: str) -> Connection:
        self.minted += 1
        return Connection(url=gemini.live_url(True, self.base.split("://", 1)[1], scheme="ws"),
                          headers={"Authorization": f"Token auth_tokens/t{self.minted}"}, model=model, ref={},
                          provider="gemini")


@contextlib.asynccontextmanager
async def serving(mcp_url: str, fake: FakeGemini, models=(MODEL,), harness: HarnessConfig | None = None):
    creds = LocalGemini(await fake.start())
    h = harness or HarnessConfig(id="desk", name="Desk", instructions="Answer briefly.", default_model=models[0],
                                 mcp_servers=[McpServer("fx", mcp_url)])
    server = Server([h], creds, {KEY}, models=list(models))
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", server, creds
    finally:
        uv.should_exit = True
        await task
        await fake.stop()


async def _ask(base: str, body: dict) -> dict:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{base}/v1/responses", headers=H, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_a_typed_turn_runs_the_tool_and_answers_from_its_result_and_a_follow_up_remembers(mcp_url):
    async def go():
        fake = FakeGemini()
        async with serving(mcp_url, fake) as (base, server, creds):
            first = await _ask(base, {"input": "What is the weather in Paris?"})
            second = await _ask(base, {"input": "Which city did I just ask about?", "previous_response_id": first["id"]})
        return fake, first, second, creds
    fake, first, second, creds = asyncio.run(go())
    assert first["status"] == "completed", first
    assert [i["type"] for i in first["output"]] == ["function_call", "function_call_output", "message"]
    call, out, msg = first["output"]
    assert call["name"] == "weather" and json.loads(call["arguments"]) == {"city": "Paris"} and out["call_id"] == call["call_id"]
    assert msg["content"][0]["text"] == "Paris is clear and 18 degrees."
    # the turn's usage, mapped: thinking counted as output, audio from the modality lists
    assert first["usage"]["output_tokens"] == 30 + 37 and first["usage"]["input_tokens"] == 546
    assert first["usage"]["output_audio_tokens"] == 30 and first["usage"]["input_audio_tokens"] == 222
    assert second["output"][-1]["content"][0]["text"] == "You asked about Paris."     # from the replayed history
    # what the provider was told: the token on the constrained method, the model, the tool BLOCKING, the
    # instructions, audio out with its transcript (the only modality these models answer in)
    c = fake.connections[0]
    assert c["path"].endswith("GenerativeService.BidiGenerateContentConstrained")
    assert c["headers"]["authorization"] == "Token auth_tokens/t1" and creds.minted == 2
    s = c["setup"]
    assert s["model"] == "models/gemini-3.8-live" and s["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert s["outputAudioTranscription"] == {} and s["systemInstruction"]["parts"][0]["text"] == "Answer briefly."
    assert [(d["name"], d["behavior"]) for t in s["tools"] for d in t["functionDeclarations"]][0] == ("weather", "BLOCKING")
    # the follow-up's connection was handed the call and its result as parts of the earlier turns
    replay = fake.connections[1]["turns"]
    assert any(p.get("functionCall", {}).get("name") == "weather" for t in replay for p in t["parts"])
    assert any("functionResponse" in p for t in replay for p in t["parts"])


def test_a_non_blocking_model_answers_the_result_in_a_generation_of_its_own_and_the_turn_waits_for_it(mcp_url):
    async def go():
        fake = FakeGemini()
        model = "gemini-3.8-live-extended-thinking"
        async with serving(mcp_url, fake, models=(model,)) as (base, server, creds):
            return fake, await _ask(base, {"input": "What is the weather in Lisbon?", "model": model})
    fake, r = asyncio.run(go())
    assert "behavior" not in fake.connections[0]["setup"]["tools"][0]["functionDeclarations"][0]
    assert r["status"] == "completed" and r["output"][-1]["content"][0]["text"] == "Lisbon is clear and 18 degrees."
    assert r["usage"]["output_tokens"] == (10 + 37) + (30 + 37)          # both generations' usage


def test_a_step_budget_ends_the_turn_when_the_model_asks_for_one_more_round(mcp_url):
    async def go():
        fake = FakeGemini()
        async with serving(mcp_url, fake) as (base, server, creds):
            return await _ask(base, {"input": "What is the weather in Paris, Lisbon and Tokyo?", "max_step": 2})
    r = asyncio.run(go())
    assert r["status"] == "incomplete" and r["incomplete_details"] == {"reason": "max_step"}
    assert [i["type"] for i in r["output"]].count("function_call_output") == 2


def test_a_cancelled_typed_turn_interrupts_the_generation_and_ends_cancelled(mcp_url, monkeypatch):
    async def go():
        fake = FakeGemini()
        async with serving(mcp_url, fake) as (base, server, creds):
            async with httpx.AsyncClient(timeout=60) as c:
                r = (await c.post(f"{base}/v1/responses", headers=H, json={"input": "Say something long.", "background": True})).json()
                for _ in range(200):
                    if fake.connections and fake.connections[0].get("generating"):
                        break
                    await asyncio.sleep(0.005)
                done = (await c.post(f"{base}/v1/responses/{r['id']}/cancel", headers=H)).json()
        return fake, done
    fake, done = asyncio.run(go())
    assert done["status"] == "cancelled" and fake.cancels == 1


def test_a_provider_that_refuses_the_setup_fails_the_turn_with_its_reason(mcp_url):
    import websockets

    async def go():
        async def refuse(ws):
            await ws.recv()
            await ws.close(1008, "models/x is not found for API version v1beta")
        srv = await websockets.serve(refuse, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        conn = Connection(url=f"ws://127.0.0.1:{port}/ws", headers={"x-goog-api-key": "k"}, model="x", ref={}, provider="gemini")
        from realtime_harness.textturn import Listener, run_text_turn
        from realtime_harness.tools import ToolExecutor
        ex = ToolExecutor(HarnessConfig(id="t", name="t"))
        r = await run_text_turn(conn, instructions="", executor=ex, history=[], text="hi", listener=Listener(),
                                cancelled=asyncio.Event())
        srv.close()
        return r
    r = asyncio.run(go())
    assert r.status == "failed" and r.error["code"] == "provider_error" and "1008" in r.error["message"]
    assert "not found" in r.error["message"]
