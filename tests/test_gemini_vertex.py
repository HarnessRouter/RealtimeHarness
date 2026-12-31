"""Gemini Live on Google Cloud (Vertex AI) with no Google account: how a connection is named and signed in, a server's
answer for one, the usage as Google Cloud names it, and a typed turn and whole calls against the scripted provider,
which speaks Google Cloud's names here."""
import asyncio

import pytest

from fake_gemini import FakeGemini
from realtime_harness import credentials as creds_mod
from realtime_harness import gemini
from realtime_harness.credentials import ByModel, Connection, CredentialError, Credentials, GeminiVertex
from test_call_e2e import Phone

MODEL = "gemini-3.8-live"
NAME = "projects/my-project/locations/eu/publishers/google/models/gemini-3.8-live"


class VertexUsage(FakeGemini):
    """The scripted provider with the answer's tokens named as Google Cloud names them (measured 2026-12-22)."""

    def _usage(self, out_audio: int) -> dict:
        u = super()._usage(out_audio)
        u["candidatesTokenCount"], u["candidatesTokensDetails"] = u.pop("responseTokenCount"), u.pop("responseTokensDetails")
        return u


class Relayed(Credentials):
    """A server's relay: each connection has a bearer of its own, good for that one."""

    def __init__(self, base: str):
        self.url, self.given, self.released = base + gemini.VERTEX_PATH, 0, []

    async def connect(self, model: str) -> Connection:
        self.given += 1
        return gemini.handed_vertex({"url": self.url, "token": f"one-use-{self.given}", "model": NAME}, {"n": self.given})

    async def release(self, conn: Connection) -> None:
        self.released.append(conn.ref["n"])


def test_a_location_has_its_own_address_and_eu_is_the_european_union_one():
    path = "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    assert gemini.vertex_url("eu") == "wss://aiplatform.eu.rep.googleapis.com" + path
    assert gemini.vertex_url("US") == "wss://aiplatform.us.rep.googleapis.com" + path
    assert gemini.vertex_url("us-central1") == "wss://us-central1-aiplatform.googleapis.com" + path
    assert gemini.vertex_url("global") == "wss://aiplatform.googleapis.com" + path
    for bad in ("", "eu.evil.example/", "eu/..", "a b", "eu@evil"):
        with pytest.raises(ValueError):
            gemini.vertex_url(bad)


def test_a_model_is_named_by_its_project_and_location_and_read_by_its_own_part_only():
    assert gemini.vertex_model("my-project", "eu", MODEL) == NAME == gemini.model_name(NAME)
    assert gemini.on_vertex(NAME) and not gemini.on_vertex(MODEL) and not gemini.on_vertex("models/" + MODEL)
    for p, l, m in (("", "eu", MODEL), ("p/../x", "eu", MODEL), ("p", "", MODEL), ("p", "eu", ""), ("p", "eu", "a/b")):
        with pytest.raises(ValueError):
            gemini.vertex_model(p, l, m)
    assert gemini.call_behavior(NAME) == "BLOCKING"
    # a project may be called anything: only the model's own part says what it is
    odd = "projects/my-gemini-2-thinking/locations/eu/publishers/google/models/gemini-3.8-live"
    assert gemini.call_behavior(odd) == "BLOCKING" and not gemini.thinks_in_background(odd)


def test_the_answers_tokens_are_counted_under_google_clouds_names_too():
    # the usageMetadata the eu multi-region sent for one spoken answer after a tool (2026-12-22)
    um = {"promptTokenCount": 87, "candidatesTokenCount": 107, "totalTokenCount": 250, "thoughtsTokenCount": 56,
          "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 87}],
          "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 85}, {"modality": "TEXT", "tokenCount": 22}]}
    assert gemini.usage_of(um) == {"input_tokens": 87, "output_tokens": 163, "total_tokens": 250, "cache_read_tokens": 0,
                                   "output_audio_tokens": 85, "reasoning_tokens": 56}


def test_standalone_google_cloud_is_chosen_by_googles_own_names(monkeypatch):
    for k in ("RTH_SERVER_URL", "AZURE_OPENAI_ENDPOINT", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
    monkeypatch.setenv("GEMINI_API_KEY", "a-key-that-must-not-be-used")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    with pytest.raises(CredentialError, match="GOOGLE_CLOUD_LOCATION"):       # no place is ever guessed
        creds_mod.from_env()
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "eu")
    c = creds_mod.from_env()
    assert isinstance(c, ByModel) and isinstance(c.gemini, GeminiVertex)
    c.gemini._token = lambda: "ya29.test"
    conn = asyncio.run(c.connect(MODEL))
    assert conn.url == gemini.vertex_url("eu") and conn.model == NAME and conn.provider == "gemini"
    assert conn.headers == {"Authorization": "Bearer ya29.test"}


@pytest.mark.parametrize("answer", [
    {"url": "wss://h/x", "token": "", "model": NAME}, {"url": "ws://example.com/x", "token": "t", "model": NAME},
    {"url": "https://h/x", "token": "t", "model": NAME}, {"url": "wss://h/x", "token": "t", "model": MODEL}, {}])
def test_a_servers_answer_without_a_socket_a_bearer_and_a_named_model_is_refused(answer):
    with pytest.raises(CredentialError):
        creds_mod._minted({"provider": "gemini-vertex", **answer}, {})


def test_a_typed_turn_on_google_cloud_runs_the_tool_and_counts_what_was_said(mcp_url):
    async def go():
        fake = VertexUsage()
        creds = Relayed(await fake.start())
        try:
            conn = await creds.connect(MODEL)

            class Tools:
                def functions(self):
                    return [{"name": "weather", "description": "w", "parameters": {"type": "object", "properties": {}}}]

                def round(self, calls, held, text):
                    assert calls == 1 and text()

                async def call(self, name, args, call_id):
                    return {"output": "18 degrees"}

            class Listener:
                def __getattr__(self, _):
                    async def nothing(*a, **kw):
                        return None
                    return nothing
            r = await gemini.run_text_turn(conn, instructions="Be brief.", executor=Tools(), history=[],
                                           text="What is the weather in Paris?", listener=Listener(), cancelled=asyncio.Event())
        finally:
            await fake.stop()
        return fake, r
    fake, r = asyncio.run(go())
    assert r.status == "completed", r.error
    assert fake.connections[0]["path"] == gemini.VERTEX_PATH and fake.connections[0]["setup"]["model"] == NAME
    assert r.usage["output_audio_tokens"] > 0 and r.usage["output_tokens"] >= r.usage["output_audio_tokens"]


def _call(mcp_url, fake, script):
    pytest.importorskip("google.genai")
    from test_gemini_call import serving_with

    async def go():
        creds = Relayed(await fake.start())
        async with serving_with(mcp_url, fake, creds) as base:
            p = await Phone(base).call()
            await script(p)
            return p, await p.hang_up(), creds
    return asyncio.run(go())


def test_a_call_on_google_cloud_runs_the_tool_and_records_and_counts_it(mcp_url):
    fake = VertexUsage(["What is the weather in Paris?"])

    async def script(p):
        await p.say()
        await p.answers(1)
    p, rec, creds = _call(mcp_url, fake, script)
    t = rec["responses"][0]
    assert [i["type"] for i in t["output"]] == ["function_call", "function_call_output", "message"] and "18" in p.said(t)
    assert t["usage"]["output_audio_tokens"] == 30 and t["usage"]["output_tokens"] > 0
    c = fake.connections[0]
    assert c["path"] == gemini.VERTEX_PATH and c["setup"]["model"] == NAME
    assert c["headers"]["authorization"] == "Bearer one-use-1" and "x-goog-api-key" not in c["headers"]


def test_a_call_on_google_cloud_that_drops_is_resumed_on_a_bearer_of_its_own(mcp_url):
    fake = VertexUsage(["What is the weather in Tokyo?", "Which city did I just ask about?"], drop_after=1)

    async def script(p):
        await p.say()
        await p.answers(1)
        await p.until("realtime.session.provider_reconnected")
        await p.say()
        await p.answers(2)
    p, rec, creds = _call(mcp_url, fake, script)
    assert fake.connections[1].get("resumed") and p.said(rec["responses"][-1]) == "You asked about Tokyo."
    assert [c["headers"]["authorization"] for c in fake.connections] == ["Bearer one-use-1", "Bearer one-use-2"]
    assert sorted(creds.released) == [1, 2]              # every connection given is given back
