"""Gemini Live: the second wire family (design §1.1), beside the OpenAI realtime wire.

`BidiGenerateContent` over one WebSocket: the client's `setup` first (the model, the instructions, the tools,
the transcription it wants), then `clientContent` (turns of text), `realtimeInput` (audio) and `toolResponse`;
the server answers `setupComplete`, then `serverContent` (the model's audio, the transcripts of both sides,
`generationComplete`, `turnComplete`, `interrupted`), `toolCall` and `usageMetadata`. Measured on
gemini-3.8-live on 2026-11-30 (design §1.8), which is what this module relies on:

- The native audio models answer in audio only: `responseModalities: ["TEXT"]` is refused (close 1007). So a
  typed turn is spoken by the model, and its text is the provider's transcript of what it said
  (`outputAudioTranscription`). The audio is billed as audio output tokens and dropped.
- A function declared `BLOCKING` keeps one model turn: the call, its result, the spoken answer, then one
  `turnComplete`. The 3.8 Live models run calls `NON_BLOCKING` unless told otherwise, and then the turn closes
  right after the call and the answer comes as a later generation of its own. The extended-thinking model
  takes only NON_BLOCKING.
- `usageMetadata` comes with `turnComplete`, for that turn: `promptTokenCount` (the whole context the turn
  read), `responseTokenCount`, `thoughtsTokenCount` (left out of `totalTokenCount`), and per-modality details.
- `turnComplete` comes after the audio would have finished playing (about 4 s after `generationComplete` for
  one sentence); the transcript is complete at `generationComplete`.
- Tool calls and their results replay as `functionCall` and `functionResponse` parts of earlier turns.

Credentials (design §1.3): a Gemini API key (`x-goog-api-key`) opens `BidiGenerateContent`; an ephemeral token
(`auth_tokens/…`, minted with the key at `POST /v1beta/auth_tokens`) opens `BidiGenerateContentConstrained`, as
`Authorization: Token …` or `?access_token=`. A token minted with `uses: 1` opens one session, and that session
can be resumed on it (`sessionResumption`); a token whose `fieldMask` is `model` holds the session to its model
whatever the setup names.

On Google Cloud (Vertex AI, or Agent Platform) the same messages go over a different address, with a Google Cloud
access token as the bearer and the model named by its project and location (`projects/…/locations/…/publishers/google/
models/…`). Measured on gemini-3.8-live at the `eu` and `us` multi-regions on 2026-12-22: the setup, the BLOCKING call
with its id, the transcript and the turn's end are the same; the usage names the answer's tokens `candidatesTokenCount`
and `candidatesTokensDetails`. It mints no ephemeral token.
"""
from __future__ import annotations

import asyncio
import json
import re
import urllib.parse

HOST = "generativelanguage.googleapis.com"
API_VERSION = "v1beta"
_SERVICE = f"/ws/google.ai.generativelanguage.{API_VERSION}.GenerativeService"
KEY_METHOD = "BidiGenerateContent"                       # opened with a Gemini API key
TOKEN_METHOD = "BidiGenerateContentConstrained"          # opened with an ephemeral token
TOKEN_PREFIX = "auth_tokens/"
DEFAULT_MODEL = "gemini-3.8-live"
VERTEX_PATH = "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
_VERTEX_MODEL = re.compile(r"^projects/[a-z0-9:.-]+/locations/[a-z0-9-]+/publishers/google/models/[A-Za-z0-9._-]+$")
OUTPUT_RATE = 24000             # the model's audio, PCM16 mono: the rate the harness runs every path at
OPEN_TIMEOUT_S = 15
EVENT_TIMEOUT_S = 120           # no message from the provider for this long ends a typed turn as failed
USAGE_WAIT_S = 20.0             # after the answer is complete, how long a typed turn waits for its usage
CANCEL_WAIT_S = 5.0             # how long a cancelled typed turn waits for the provider's account of it
# The OpenAI voices a harness may name; Gemini has voices of its own, and a session given one of these gets the
# model's default voice instead (a Gemini voice name is passed as written).
OPENAI_VOICES = frozenset({"alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar"})


def is_gemini(model: str) -> bool:
    """Whether a model id names a Gemini Live model (`gemini-…`, or the API's own `models/gemini-…`)."""
    m = str(model or "").strip().lower()
    return m.startswith("gemini-") or m.startswith("models/gemini-")


def vertex_url(location: str) -> str:
    """The Live API's WebSocket address on Google Cloud, for a location: a multi-region (`eu`, `us`), whose processing
    stays inside it, `global`, or a region."""
    loc = str(location or "").strip().lower()
    if not re.fullmatch(r"[a-z]+(-[a-z]+[0-9]+)?", loc):
        raise ValueError("not a Google Cloud location")
    host = (f"aiplatform.{loc}.rep.googleapis.com" if loc in ("eu", "us") else
            "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com")
    return f"wss://{host}{VERTEX_PATH}"


def vertex_model(project: str, location: str, model: str) -> str:
    """A model as Google Cloud's Live API names it."""
    name = (f"projects/{str(project or '').strip()}/locations/{str(location or '').strip().lower()}"
            f"/publishers/google/models/{str(model or '').strip().removeprefix('models/')}")
    if not _VERTEX_MODEL.match(name):
        raise ValueError("not a Google Cloud project, location and model")
    return name


def on_vertex(model: str) -> bool:
    """Whether a connection's model is named the way Google Cloud names it (vertex_model)."""
    return bool(_VERTEX_MODEL.match(str(model or "")))


def model_name(model: str) -> str:
    """The model as the setup names it: `models/<id>`, or Google Cloud's own name as it is."""
    m = str(model or "").strip()
    return m if m.startswith("models/") or on_vertex(m) else f"models/{m}"


def live_url(token: bool, host: str = HOST, scheme: str = "wss") -> str:
    """The Live API's WebSocket address: the constrained method for an ephemeral token, the plain one for a key."""
    return f"{scheme}://{host}{_SERVICE}.{TOKEN_METHOD if token else KEY_METHOD}"


def secret_of(headers: dict[str, str]) -> str:
    """The key or the ephemeral token a connection's headers carry (what Google's client library takes as its
    `api_key`: it opens the constrained method itself for an `auth_tokens/` value)."""
    for k, v in (headers or {}).items():
        if k.lower() == "x-goog-api-key":
            return str(v)
        if k.lower() == "authorization" and str(v).startswith("Token "):
            return str(v)[len("Token "):]
    return ""


def voice_of(voice: str) -> str | None:
    """The Gemini voice to ask for: the harness's voice when it is not an OpenAI one, else None (the model's own)."""
    v = str(voice or "").strip()
    return None if not v or v.lower() in OPENAI_VOICES else v


def _version(model: str) -> tuple[int, int] | None:
    # the model's own part: a Google Cloud name starts with a project, which may be called anything
    m = re.search(r"gemini(?:-[a-z]+)*-(\d+)(?:\.(\d+))?", str(model or "").rsplit("/", 1)[-1])
    return (int(m.group(1)), int(m.group(2) or 0)) if m else None


def thinks_in_background(model: str) -> bool:
    """A Live thinking model (3.8 extended thinking on): it takes NON_BLOCKING calls only."""
    v = _version(model)
    return "thinking" in str(model or "").rsplit("/", 1)[-1] and v is not None and v >= (3, 8)


def call_behavior(model: str) -> str | None:
    """How a function is declared for this model: BLOCKING where the model would otherwise run it NON_BLOCKING
    and takes BLOCKING (3.8 Live), so a call, its result and the answer are one turn; None where the model's own
    default is the only choice (the thinking models, NON_BLOCKING; the models before 3.8, BLOCKING)."""
    v = _version(model)
    if v is None or v < (3, 8) or thinks_in_background(model):
        return None
    return "BLOCKING"


def _schema(s):
    """A tool's JSON Schema in the subset Gemini's function declarations accept (the rules Pipecat's Gemini
    adapter applies, so a call and a typed turn offer a tool the same way): keys it has no field for are dropped
    (`additionalProperties`, `$schema`, `x-…` extensions), a union `type` becomes `anyOf`, and an `enum` of
    anything but strings is dropped."""
    if isinstance(s, list):
        return [_schema(x) for x in s]
    if not isinstance(s, dict):
        return s
    out: dict = {}
    for k, v in s.items():
        if k in ("additionalProperties", "$schema") or k.startswith("x-"):
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {name: _schema(p) for name, p in v.items()}
        elif k == "type" and isinstance(v, list):
            out["anyOf"] = [{"type": t} for t in v]
        elif k == "enum" and isinstance(v, list) and not all(isinstance(x, str) for x in v):
            continue
        else:
            out[k] = _schema(v)
    return out


def declarations(functions: list[dict], model: str) -> list[dict]:
    """The harness's tools (tools.Tool.function: name, description, parameters) as `functionDeclarations`."""
    behavior = call_behavior(model)
    out = []
    for f in functions or []:
        d = {"name": f["name"], "description": f.get("description") or f["name"],
             "parameters": _schema(f.get("parameters") or {"type": "object", "properties": {}})}
        if behavior:
            d["behavior"] = behavior
        out.append(d)
    return out


def _modality(details, kind: str) -> int:
    for d in details or []:
        if isinstance(d, dict) and str(d.get("modality") or "").upper() == kind:
            try:
                return max(int(d.get("tokenCount") or 0), 0)
            except (TypeError, ValueError):
                return 0
    return 0


def _n(v) -> int:
    try:
        return max(int(v or 0), 0)
    except (TypeError, ValueError):
        return 0


def _image(details) -> int:
    return _modality(details, "IMAGE") + _modality(details, "VIDEO")


def image_usage(um) -> dict:
    """The image tokens of one `usageMetadata`, in the harness's names: `input_image_tokens` (inside
    `input_tokens`, cached ones included) and `cache_read_image_tokens` (inside `cache_read_tokens` and
    `input_image_tokens`). A video's frames are images to Google, billed at the one rate, so IMAGE and VIDEO are
    counted together, in the prompt and in a tool result fed back to it as audio is. A count the provider did
    not report is no key: never a made-up zero."""
    if not isinstance(um, dict):
        return {}
    u = {}
    image_in = _image(um.get("promptTokensDetails")) + _image(um.get("toolUsePromptTokensDetails"))
    image_cached = _image(um.get("cacheTokensDetails"))
    if image_in:
        u["input_image_tokens"] = image_in
    if image_cached:
        u["cache_read_image_tokens"] = image_cached
    return u


def usage_of(um) -> dict | None:
    """One turn's `usageMetadata` in the harness's names (the same ones the OpenAI path records). None when the
    provider reported none: a zero would read as a free turn.

    Gemini counts a tool result fed back to the model apart from the prompt (`toolUsePromptTokenCount`), and the
    thinking apart from the response (`thoughtsTokenCount`), and both are input and output it charges for; its
    `totalTokenCount` leaves the thinking out (measured), so the total here is the sum. Audio is the AUDIO entry
    of each modality list, and images are `image_usage`. Google Cloud names the answer's tokens `candidates…` where the
    Gemini API names them `response…`."""
    if not isinstance(um, dict) or not um:
        return None
    said = "candidates" if um.get("responseTokenCount") is None and um.get("candidatesTokenCount") is not None else "response"
    inp = _n(um.get("promptTokenCount")) + _n(um.get("toolUsePromptTokenCount"))
    out = _n(um.get(f"{said}TokenCount")) + _n(um.get("thoughtsTokenCount"))
    u = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
         "cache_read_tokens": _n(um.get("cachedContentTokenCount"))}
    audio_in = _modality(um.get("promptTokensDetails"), "AUDIO") + _modality(um.get("toolUsePromptTokensDetails"), "AUDIO")
    audio_out = _modality(um.get(f"{said}TokensDetails"), "AUDIO")
    if audio_in:
        u["input_audio_tokens"] = audio_in
    if audio_out:
        u["output_audio_tokens"] = audio_out
    u.update(image_usage(um))
    if _n(um.get("thoughtsTokenCount")):
        u["reasoning_tokens"] = _n(um.get("thoughtsTokenCount"))
    return u


def add_usage(total: dict | None, u: dict | None) -> dict | None:
    if not u:
        return total
    total = dict(total or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cache_read_tokens": 0})
    for k, v in u.items():
        total[k] = total.get(k, 0) + int(v or 0)
    return total


def history_contents(items: list[dict]) -> list[dict]:
    """A session's earlier items as the turns that restore it on a new connection: what each side said, and each
    tool call with its result (as `functionCall` and `functionResponse` parts)."""
    out: list[dict] = []
    names: dict[str, str] = {}
    for it in items or []:
        t = it.get("type")
        if t == "message":
            text = "".join(str(p.get("text") or "") for p in it.get("content") or [] if isinstance(p, dict))
            if text:
                out.append({"role": "model" if it.get("role") == "assistant" else "user", "parts": [{"text": text}]})
        elif t == "function_call":
            cid, name = str(it.get("call_id") or ""), str(it.get("name") or "")
            try:
                args = json.loads(it.get("arguments") or "{}")
            except ValueError:
                args = {}
            names[cid] = name
            out.append({"role": "model", "parts": [{"functionCall": {"id": cid, "name": name,
                                                                     "args": args if isinstance(args, dict) else {}}}]})
        elif t == "function_call_output":
            cid = str(it.get("call_id") or "")
            out.append({"role": "user", "parts": [{"functionResponse": {
                "id": cid, "name": names.get(cid, ""), "response": response_of(it.get("output"))}}]})
    return out


def response_of(output) -> dict:
    """A tool's output as a `functionResponse.response`, which must be an object."""
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            v = json.loads(output)
        except ValueError:
            return {"output": output}
        return v if isinstance(v, dict) else {"output": v}
    return {"output": output}


def setup_message(model: str, instructions: str, functions: list[dict], *, voice: str | None = None,
                  transcribe_input: bool = False) -> dict:
    """A typed turn's setup: audio out (the only modality these models answer in) with its transcript, which is
    the turn's text."""
    setup: dict = {"model": model_name(model), "generationConfig": {"responseModalities": ["AUDIO"]},
                   "outputAudioTranscription": {}}
    if voice:
        setup["generationConfig"]["speechConfig"] = {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}
    if instructions:
        setup["systemInstruction"] = {"parts": [{"text": instructions}]}
    decls = declarations(functions, model)
    if decls:
        setup["tools"] = [{"functionDeclarations": decls}]
    if transcribe_input:
        setup["inputAudioTranscription"] = {}
    return setup


class ProviderClosed(Exception):
    """The provider closed the connection; the message is its own close reason, which names the request, never
    our credential. `code` is its close code."""

    def __init__(self, message: str, code: int = 1006):
        super().__init__(message)
        self.code = code


# The close codes of a connection that ended on the provider's side, not for what the request asked: the connection was
# lost (1006), the server failed (1011), restarted (1012), was too busy (1013) or its gateway failed (1014). A typed turn
# that ended so before anything reached the caller is asked once more on a new connection (uhp.Server._run)
SERVER_CLOSES = frozenset({1006, 1011, 1012, 1013, 1014})


def _new_item(kind: str) -> dict:
    import secrets
    if kind == "message":
        return {"id": f"msg_{secrets.token_hex(12)}", "type": "message", "role": "assistant", "status": "in_progress",
                "content": [{"type": "output_text", "text": "", "annotations": []}]}
    prefix = {"function_call": "fc", "function_call_output": "fco"}[kind]
    return {"id": f"{prefix}_{secrets.token_hex(12)}", "type": kind}


async def run_text_turn(conn, *, instructions: str, executor, history: list[dict], text: str, listener, cancelled,
                        max_step: int | None = None):
    """One typed turn on a Gemini Live model, the same contract as textturn.run_text_turn on the OpenAI wire: the
    setup (instructions, tools), the session's earlier items, the ask; every function call run by the executor
    and answered; the turn ends when the model has answered without a call still open."""
    import websockets

    from .call import context_full
    from .textturn import TurnResult, failure
    executor.grows = False              # the Live API takes a session's tools once, in its setup
    # the served model is left unsaid: the Live API's setupComplete names none (a token minted for the model holds
    # the session to it, but that is the mint's promise, not the provider's report)
    result = TurnResult()
    # A model that runs calls NON_BLOCKING closes its turn right after the call, and answers the result in a
    # generation of its own: the typed turn waits for that one. Every other model answers in the same turn.
    nonblocking = thinks_in_background(conn.model)
    try:
        ws = await websockets.connect(conn.url, additional_headers=conn.headers, max_size=None, open_timeout=OPEN_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001  # the provider could not be reached; the message names no secret
        await listener.connected("provider_unavailable")
        return TurnResult(status="failed", error=failure("provider_unavailable",
                                                         f"The model could not be reached ({type(e).__name__}).", True))
    await listener.connected(None)
    loop = asyncio.get_running_loop()

    async def send(m: dict) -> None:
        await ws.send(json.dumps(m))

    async def recv(timeout: float) -> dict:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout)
        except websockets.ConnectionClosed as e:
            why = (e.rcvd.reason if e.rcvd else "") or ""
            raise ProviderClosed(f"{e.rcvd.code if e.rcvd else 1006}{': ' + why if why else ''}",
                                 e.rcvd.code if e.rcvd else 1006) from None
        try:
            m = json.loads(raw)
        except ValueError:
            return {}
        return m if isinstance(m, dict) else {}

    message: list[dict | None] = [None]                  # the model's words since its last call, as one item

    async def close_message(status: str = "completed") -> None:
        m = message[0]
        if m is not None:
            message[0] = None
            m["status"] = status
            # the transcript comes in pieces, each with its own spacing: the message is what they say together
            m["content"][0]["text"] = m["content"][0]["text"].strip()
            await listener.item_done(m)

    try:
        await send({"setup": setup_message(conn.model, instructions, executor.functions())})
        while "setupComplete" not in await recv(OPEN_TIMEOUT_S):
            pass
        await send({"clientContent": {"turns": history_contents(history) + [
            {"role": "user", "parts": [{"text": text}]}], "turnComplete": True}})
        steps = 0
        pending_calls: list[dict] = []
        late_end_possible = False
        started = loop.time()
        answered_at: float | None = None    # when the model's answer was complete (generationComplete)
        cancel_sent: float | None = None
        last = loop.time()
        while True:
            if cancelled.is_set() and cancel_sent is None:
                # Gemini Live has no cancel of its own: a client turn marked complete interrupts the generation
                await send({"clientContent": {"turnComplete": True}})
                cancel_sent = loop.time()
            now = loop.time()
            if cancel_sent is not None and now - cancel_sent >= CANCEL_WAIT_S:
                await close_message("incomplete")
                result.status = "cancelled"
                return result
            missing_end = cancel_sent is None and answered_at is not None and now - answered_at >= USAGE_WAIT_S
            if missing_end:
                if not pending_calls:
                    return result                # the answer is whole and no tools are waiting
                # A spoken preamble can end before the tool runs. Continue without a usage
                # report for this generation, never count the preamble as the final answer.
                m = {}
            else:
                try:
                    m = await recv(0.25)
                except asyncio.TimeoutError:
                    if now - last >= EVENT_TIMEOUT_S:
                        raise
                    continue
            last = loop.time()
            sc = m.get("serverContent") if isinstance(m.get("serverContent"), dict) else {}
            said = (sc.get("outputTranscription") or {}).get("text") if isinstance(sc.get("outputTranscription"), dict) else None
            if said or m.get("toolCall"):
                late_end_possible = False
            if said:
                if message[0] is None:
                    message[0] = _new_item("message")
                    result.output.append(message[0])
                    await listener.item_added(message[0])
                message[0]["content"][0]["text"] += said
                await listener.text_delta(message[0], said)
                answered_at = None
            if sc.get("generationComplete") and (message[0] is not None or pending_calls):
                await close_message()
                answered_at = loop.time()
            if isinstance(m.get("toolCall"), dict) and cancel_sent is None:
                await close_message()
                for fc in m["toolCall"].get("functionCalls") or []:
                    if not isinstance(fc, dict):
                        continue
                    item = _new_item("function_call")
                    item.update(call_id=str(fc.get("id") or ""), name=str(fc.get("name") or ""),
                                arguments=json.dumps(fc.get("args") or {}, ensure_ascii=False), status="completed")
                    result.output.append(item)
                    await listener.item_added(item)
                    await listener.item_done(item)
                    pending_calls.append(item)
            # Non-blocking tools get a separate generation. Wait for its account before running
            # them. A blocking tool is inside a single response and must answer to finish it.
            complete = missing_end or sc.get("turnComplete")
            if complete:
                usage = usage_of(m.get("usageMetadata"))
                result.usage = add_usage(result.usage, usage)
                await result.asked(listener, usage, len(executor.functions()), started)
                if cancel_sent is not None or cancelled.is_set():
                    await close_message("incomplete")
                    result.status = "cancelled"
                    return result
                if late_end_possible:
                    # The previous generation ended after we sent the tool result. We have
                    # counted its usage, but the model still owes the caller an answer.
                    late_end_possible = False
                    continue
            if pending_calls and (complete or not nonblocking) and cancel_sent is None:
                calls, pending_calls = pending_calls, []
                if cancelled.is_set():
                    result.status = "cancelled"
                    return result
                steps += 1
                await listener.stepped(steps, len(calls))
                if max_step is not None and steps > max_step:
                    result.status = "incomplete"            # the step budget ended the turn (Tasks §1.4)
                    return result
                executor.round(len(calls), None, lambda: instructions + json.dumps(
                    [executor.functions(), history, text, result.output], default=str))
                outs = await asyncio.gather(*(executor.call(c["name"], c["arguments"], c["call_id"] or None)
                                              for c in calls))
                responses = []
                for c, out in zip(calls, outs):
                    item = _new_item("function_call_output")
                    item.update(call_id=c["call_id"], output=json.dumps(out, ensure_ascii=False))
                    result.output.append(item)
                    await listener.item_added(item)
                    await listener.item_done(item)
                    responses.append({"id": c["call_id"], "name": c["name"], "response": response_of(out)})
                if cancelled.is_set():
                    result.status = "cancelled"
                    return result
                await send({"toolResponse": {"functionResponses": responses}})
                late_end_possible = missing_end
                if complete:
                    started = loop.time()
                answered_at = None
                # the provider's silence counts from when it has the results: the tools' own time is bounded by the
                # harness's tool_timeout_seconds alone, and a call longer than EVENT_TIMEOUT_S failed the turn here
                # as soon as it answered
                last = loop.time()
                continue
            if complete:
                await close_message()
                return result
            elif sc.get("interrupted") and cancel_sent is not None:
                await close_message("incomplete")
    except ProviderClosed as e:
        # closed on the provider's side (SERVER_CLOSES), and not for a conversation longer than the model reads: a new
        # connection may not meet it. Its close code is the provider's code
        again = e.code in SERVER_CLOSES and not context_full({"message": str(e)})
        return TurnResult(status="failed", output=result.output, usage=result.usage, model=result.model,
                          error=failure("provider_error", f"The model's connection was closed ({e}).", again,
                                        {"code": e.code}))
    except asyncio.TimeoutError as e:
        return TurnResult(status="failed", output=result.output, usage=result.usage, model=result.model,
                          error=failure("provider_error", f"The model's connection ended ({type(e).__name__}).", False))
    except OSError as e:
        return TurnResult(status="failed", output=result.output, usage=result.usage, model=result.model,
                          error=failure("provider_error", f"The model's connection ended ({type(e).__name__}).", True))
    finally:
        await ws.close()


def minted_connection(d: dict, ref: dict):
    """A server's answer for a Gemini connection (`provider: "gemini"`): the ephemeral token and the model, and the
    Live API's host. Only the host is taken from the answer; the path is the Live API's own."""
    from .credentials import Connection, CredentialError
    secret = str(d.get("client_secret") or "")
    model = str(d.get("model") or d.get("deployment") or "")
    host = urllib.parse.urlsplit(str(d.get("url") or f"wss://{HOST}")).hostname or ""
    if not (secret.startswith(TOKEN_PREFIX) and model and host):
        raise CredentialError("the server's mint answered without a usable credential")
    return Connection(url=live_url(True, host), headers={"Authorization": f"Token {secret}"}, model=model, ref=ref,
                      provider="gemini")


def handed_vertex(d: dict, ref: dict):
    """A server's answer for a Gemini connection on Google Cloud (`provider: "gemini-vertex"`): the socket to open (the
    server's own relay, or Google's), a bearer good for this connection, and the model as Google Cloud names it. Google
    Cloud mints no token narrower than its account's own, so a server that keeps its account to itself relays."""
    from .credentials import Connection, CredentialError, _loopback
    u = urllib.parse.urlsplit(str(d.get("url") or ""))
    token, model = str(d.get("token") or ""), str(d.get("model") or "")
    if not (u.scheme == "wss" or (u.scheme == "ws" and _loopback(u.hostname))) or not u.hostname or not token \
            or not on_vertex(model):
        raise CredentialError("the server's mint answered without a usable Gemini credential")
    return Connection(url=u.geturl(), headers={"Authorization": f"Bearer {token}"}, model=model, ref=ref, provider="gemini")
