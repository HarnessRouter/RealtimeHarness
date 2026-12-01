<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/realtime-harness-logo-dark.png">
    <img src=".github/images/realtime-harness-logo.png" alt="Realtime Harness" width="160">
  </picture>
  <br>
  Realtime Harness
  <br>
  <sub>The harness for realtime voice models: one call, the model you choose, your tools.</sub>
</h1>

<p align="center">
  <a href="https://github.com/HarnessRouter/RealtimeHarness" title="Star Realtime Harness on GitHub"><img src="https://img.shields.io/github/stars/HarnessRouter/RealtimeHarness?style=flat&amp;logo=github&amp;logoColor=white&amp;label=Stars&amp;labelColor=444c56&amp;color=285aff" alt="GitHub stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-285AFF?style=flat&amp;labelColor=444c56" alt="License: Apache 2.0"></a>
  <a href="https://github.com/HarnessRouter/RealtimeHarness/releases/latest"><img src="https://img.shields.io/github/v/release/HarnessRouter/RealtimeHarness?style=flat&amp;label=Release&amp;labelColor=444c56&amp;color=285aff" alt="Latest release"></a>
  <a href="https://github.com/HarnessRouter/RealtimeHarness/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/HarnessRouter/RealtimeHarness/test.yml?branch=main&amp;style=flat&amp;label=CI&amp;labelColor=444c56" alt="CI status"></a>
  <a href="docs/reports/uhp-conformance-core-2026-10-27.json"><img src="https://img.shields.io/badge/UHP-Core%2040%2F40-16824B?style=flat&amp;labelColor=444c56" alt="UHP conformance: Core, 40 of 40"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-285AFF?style=flat&amp;labelColor=444c56" alt="Python 3.11 or newer"></a>
</p>

**Put a realtime voice model behind your product, with your tools and a record of every call.** Realtime
Harness carries one voice call between a person's device and a realtime speech model: Azure OpenAI
`gpt-realtime-2.1` or Gemini Live `gemini-3.8-live`, chosen per call. It runs the model's tool calls on your MCP
servers, keeps the configuration yours, and writes each turn of the call as it happens. The device connects over
WebSocket or WebRTC; your backend makes and follows the call over the
[Unified Harness Protocol](https://unifiedharnessprotocol.org) (UHP), the same API as every other harness.

A realtime model already runs its own conversation: it listens, decides when to speak, and calls functions. What
it cannot do is decide who configures it, run your tools, keep a record, or hold the credential and the meter.
That is the harness.

> [!TIP]
> **Start here:** [Run it](#quickstart) · [How a call works](#how-it-works) · [What is measured](#measured-not-implied) · [The API](#the-api) · [Read the design](docs/design.md)

## Quickstart

You need Python 3.11 or newer and a provider key. These steps use Gemini Live, with a key from
[Google AI Studio](https://aistudio.google.com/apikey); [Configuration](#configuration) has the other providers.

**1. Install** the release wheel, with WebRTC and Gemini Live:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "realtime-harness[webrtc,gemini] @ https://github.com/HarnessRouter/RealtimeHarness/releases/download/v0.2.1/realtime_harness-0.2.1-py3-none-any.whl"
```

**2. Describe the harness.** A harness file says what every call runs with:

```yaml
# harness.yaml
id: desk
name: Front desk
instructions: You are a friendly front desk. Keep your answers short.
```

**3. Serve it.** `RTH_API_KEYS` holds the keys your backend calls with:

```bash
export RTH_API_KEYS=$(python3 -c "import secrets; print(secrets.token_hex(16))")
export GEMINI_API_KEY=...
rth serve --config harness.yaml --model gemini-3.8-live &
```

**4. Ask it something.** A typed turn runs on the same realtime model, through the same API a call uses:

```bash
curl -s http://127.0.0.1:8790/v1/responses \
  -H "Authorization: Bearer $RTH_API_KEYS" -H "Content-Type: application/json" \
  -d '{"input": "Say hello in five words."}'
```

The answer is a UHP response: its `status`, the model's words as a `message` in `output`, and the provider's
`usage`. On Gemini Live the words are the transcript of the model's spoken answer.

**5. Make a call.** The repository has a device that plays a recorded question, a test MCP server with a weather
tool, and a harness that uses it:

```bash
kill %1                                          # the server from step 3
git clone https://github.com/HarnessRouter/RealtimeHarness.git && cd RealtimeHarness
python tests/fixture_mcp.py 18933 &              # the test MCP server, with a weather tool
rth serve --config examples/weather-desk.yaml --model gemini-3.8-live &
sleep 5 && RTH_URL=http://127.0.0.1:8790 RTH_KEY=$RTH_API_KEYS python examples/device_ws.py
```

The device asks "What is the weather in Paris? Use the weather tool." in recorded speech, hangs up after the
answer, and prints the call's events and its record: each turn with what was said, the `weather` call and its
result, the answer and the provider's usage.

## What it provides

| | |
|---|---|
| **One call, any realtime model** | A session's model picks its provider: `gemini-…` runs on Gemini Live, any other model on the OpenAI realtime wire (Azure OpenAI or OpenAI). The record and the events are the same either way. |
| **Your configuration, not the caller's** | Instructions, voice and tools are the harness owner's, set when the call opens. The person on the call can mute, cut the model off and hang up. Nothing they send can add a tool or change the instructions. |
| **Your tools, run here** | The model's function calls run on the harness's MCP servers (Streamable HTTP or SSE), each within the harness's timeout. A disabled server is never contacted, a disabled tool never offered. Speaking over the model does not cancel a running tool. |
| **A record of every turn** | Each model turn is a UHP response, written while the call happens: what the person said (transcribed), what the model said, each tool call and its result, and the provider's usage. |
| **Calls that survive the network** | A device that drops comes back to the same call within 20 seconds, with the conversation intact. A provider connection that ends is resumed (Gemini) or replaced from what was said (the OpenAI wire). |
| **Relayed calls** | Behind a server that places the calls, the harness holds no provider key: each connection uses a short-lived credential the server mints for one call and meters. |
| **WebSocket and WebRTC** | PCM16 audio and JSON events on a WebSocket, or Opus audio and a data channel over WebRTC (the WHIP pattern). |

## How it works

```text
                  audio + events                                        UHP: HTTP + SSE
 ┌──────────┐  WebSocket or WebRTC   ┌───────────────────────────────┐ ◀────────────────── ┌──────────────┐
 │  device  │ ◀────────────────────▶ │        Realtime Harness       │                     │ your backend │
 │ (phone,  │  one-time token,       │                               │ ──────────────────▶ │  (client)    │
 │ browser) │  then resume tokens    │  transport ─ call ─ provider ─┼──▶ realtime model   └──────────────┘
 └──────────┘                        │              │  │             │    Azure OpenAI or
                                     │   tool executor  record       │    Gemini Live
                                     └──────┬────────────────────────┘
                                            │ MCP
                                            ▼
                                       your tools
```

1. **Your backend makes the call.** `POST /v1/realtime/sessions` with its API key returns the session and a
   one-time `connect` token. The backend hands the token to the device, and follows the call on
   `GET /v1/sessions/{id}/events`.
2. **The device connects.** It opens the connect URL with the token (a WebSocket, or a WebRTC offer). Its first
   event is a resume token, its way back if the connection drops.
3. **The harness opens the provider.** With the harness's instructions, voice and tools, on the provider the
   model names. The device's audio goes to the model and the model's audio comes back.
4. **Tools run in the harness.** Each function call goes to the harness's MCP server, and the result goes back
   to the model. The model is told to say what it is checking first, because the caller waits in silence.
5. **The record is written as the call happens.** Each model turn is a UHP response in the call's session: its
   input transcript, its function calls and their results, its answer and its usage. Events stream to the
   backend and to the device with one gapless `sequence_number`.
6. **The call ends** when the device hangs up, the backend cancels, the call reaches `max_call_minutes`, the
   device does not come back within 20 seconds, or the provider cannot be reconnected. The terminal event says
   which. The session stays readable, and a text turn can continue from it.

The design of record, with the measurements it rests on, is [docs/design.md](docs/design.md).

## Providers

A session's model picks its provider. One server with both credentials serves both.

| Provider | Models | Credential | Measured |
|---|---|---|---|
| Azure OpenAI | `gpt-realtime-2.1` (a deployment), on the OpenAI realtime wire | `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`, or a server's short-lived credential | **R-01 to R-11, 11/11**, over WebSocket and WebRTC, through a server's short-lived credential, 2026-10-27 ([report](docs/reports/realtime-checks-2026-10-27.json)) |
| Gemini Live | `gemini-3.8-live`, on Google's Live API (Gemini API, `v1beta`) | `GEMINI_API_KEY`, or an ephemeral token per connection from a server | **R-01 to R-11, 11/11**, over WebSocket and WebRTC, with a key ([report](docs/reports/realtime-checks-gemini-3.8-live-2026-11-30.json)) and with an ephemeral token per connection ([report](docs/reports/realtime-checks-gemini-3.8-live-token-2026-11-30.json)), 2026-11-30 |
| OpenAI | the OpenAI realtime wire | `OPENAI_API_KEY` | Not measured. It uses the same wire as Azure OpenAI. |

Not supported yet: Vertex AI for Gemini, Nova Sonic, Grok Voice and the other providers in
[design §10](docs/design.md), each until it is measured. A Gemini Live model answers in audio only, so a typed
turn on it is spoken, its text is the provider's transcript, and it is billed as audio output.

## Measured, not implied

The realtime checks are design §11's: one short call each against a running server and a real provider, with
recorded synthetic speech ([tests/fixtures](tests/fixtures)) and the fixture MCP server
([tests/fixture_mcp.py](tests/fixture_mcp.py)). [tests/live/call_checks.py](tests/live/call_checks.py) runs them
and writes the report.

| Check | What it asks |
|---|---|
| R-01 | Discovery says `realtime`, and which transports. |
| R-02 | A call gets a `connect` block; an unknown harness gets `404 harness_not_found`. |
| R-03 | The connect token connects once, then is refused, and is refused after it expires. |
| R-04 | The spoken question is the turn's input, and the answer is a `message` in its output. |
| R-05 | The weather question makes a `function_call` and a `function_call_output` with the same `call_id`, and the answer uses the tool's value. |
| R-06 | A tool on a disabled MCP server is never offered, and that server is never contacted. |
| R-07 | A device event that tries to add a tool or change the instructions has no effect. |
| R-08 | The backend's cancel ends the call with `realtime.session.ended`, and the record stays readable. |
| R-09 | `sequence_number` is gapless from first event to last, and one terminal event ends the stream. |
| R-10 | `usage` on each turn is the provider's numbers or `null`, never zero for a turn that produced audio. |
| R-11 | A device that drops and comes back within the grace continues the same conversation. |

| Run | Harness | Date | Result |
|---|---|---|---|
| Azure OpenAI `gpt-realtime-2.1`, a server's short-lived credential, WebSocket and WebRTC | 0.1.0.dev0 | 2026-10-27 | **11/11** ([report](docs/reports/realtime-checks-2026-10-27.json)) |
| Gemini Live `gemini-3.8-live`, a Gemini API key, WebSocket and WebRTC | the 0.2.0 branch | 2026-11-30 | **11/11** ([report](docs/reports/realtime-checks-gemini-3.8-live-2026-11-30.json)) |
| Gemini Live `gemini-3.8-live`, an ephemeral token per connection, WebSocket and WebRTC | the 0.2.0 branch | 2026-11-30 | **11/11** ([report](docs/reports/realtime-checks-gemini-3.8-live-token-2026-11-30.json)) |
| Gemini Live `gemini-3.8-live`, a Gemini API key, WebSocket and WebRTC | 0.2.1 | 2026-11-30 | **11/11** ([report](docs/reports/realtime-checks-gemini-3.8-live-0.2.1-2026-11-30.json)) |
| UHP `2026-10-04` conformance suite, class `core`, on text turns (Azure OpenAI `gpt-realtime-2.1`) | 0.1.0.dev0 | 2026-10-27 | **40/40** ([report](docs/reports/uhp-conformance-core-2026-10-27.json)) |

Azure OpenAI has not been measured again since 0.1.0.dev0.

Also measured, by hand and in small samples ([design §1.7, §1.8](docs/design.md)):

- **Tool round trip, Azure OpenAI:** 330 to 470 ms from a tool's result to the model's first audio. The default
  tool timeout, 10 s, was set from these numbers.
- **Tool round trip, Gemini Live:** the first audio of the answer 0.74 s after the result, with `BLOCKING`
  declarations.
- **A call longer than one Gemini connection:** Gemini closed the connection at 10 minutes, the harness resumed
  the session on the same token 1.1 s later, and the model answered the second question from the first.

What is not measured: OpenAI direct, the usage the providers report against their own bills, what a provider
sends at its session cap, and any provider not in the table above. The Realtime chapter of UHP is implemented
as proposed in design §6, and is not yet part of a published UHP version.

## Configuration

### The harness file

One harness, or a list of them, in YAML. Everything here holds for every call on the harness.

```yaml
id: support                     # required
name: Store support
instructions: You answer questions about the store. Keep your answers short.
voice: marin                    # an OpenAI voice; on Gemini Live, a Gemini voice name, or the model's own
default_model: gpt-realtime-2.1 # a call that names no model runs this one; the server must run it (--model)
tool_timeout_seconds: 10        # default 10
max_call_minutes: 20            # default 30; the call ends with reason "budget"
transcription_model: ""         # the provider's model that transcribes the caller; empty: the provider's default
disabled_tools: [delete_account]
mcp_servers:
  - name: orders
    url: https://orders.example/mcp
    transport: http             # http (Streamable HTTP) or sse
    headers: {Authorization: "Bearer ${ORDERS_TOKEN}"}   # ${NAME} is read from the environment at load
    disabled_tools: [refund]
  - name: archive
    url: https://archive.example/mcp
    enabled: false              # never contacted
```

### The server

`rth serve [--config harness.yaml] [--host 127.0.0.1] [--port 8790] [--model <id> ...]`. `--model` names a model
this server runs (repeat it); the first is the default, `gpt-realtime-2.1` when none is named.

| Variable | What it is |
|---|---|
| `RTH_API_KEYS` or `RTH_API_KEYS_FILE` | The keys your backend calls with (comma separated, or one per line in the file). Required, unless the server has an operator key. |
| `RTH_OPERATOR_KEYS` or `RTH_OPERATOR_KEYS_FILE` | The key of a server that places calls on this harness ([below](#as-the-realtime-service-of-another-server)). Such a server needs no harness file and no provider credential. |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | Azure OpenAI. `RTH_AZURE_DEPLOYMENT` names the deployment when it is not the model id. |
| `OPENAI_API_KEY` | OpenAI (used when there is no Azure endpoint). |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | Gemini Live. |
| `RTH_SERVER_URL`, `RTH_SERVER_HARNESS`, `RTH_SERVER_TOKEN` or `RTH_SERVER_TOKEN_FILE` | A HarnessRouter server's mint, in place of any provider key ([below](#behind-a-harnessrouter-server)). |
| `RTH_ICE_SERVERS` | STUN servers for WebRTC, comma separated, for a server behind a NAT. |

### Behind a HarnessRouter server

The harness holds no provider key. For each connection it asks the server's realtime mint for a short-lived
credential, scoped to one call and billed to the caller's organization. For Gemini Live the answer is an
ephemeral token for one session of that model, which the harness opens on the Live API's constrained method and
resumes on when Gemini closes the connection.

```bash
export RTH_SERVER_URL=https://<your-server>/api/harness RTH_SERVER_HARNESS=<the server's harness id>
export RTH_SERVER_TOKEN_FILE=<a file holding the server's API token>
rth serve --config harness.yaml
```

### As the realtime service of another server

The other way round: a server places each call, and this harness carries it. The server's key is an
**operator key**, and with it the request that creates a call brings what the call runs with:

```bash
export RTH_OPERATOR_KEYS_FILE=<a file holding the key the server calls with>
rth serve --host 0.0.0.0 --port 8790        # no harness file, no provider key
```

```text
POST /v1/realtime/sessions        Authorization: Bearer <operator key>
{"transport": "websocket",
 "harness":  {"id": "chrn_…", "instructions": "…", "voice": "marin", "max_call_minutes": 10,
              "mcp_servers": [{"name": "tools", "url": "https://<server>/…", "headers": {"Authorization": "Bearer …"}}]},
 "upstream": {"url": "https://<server>/…", "token": "<good for this call alone>"}}
```

- `harness` is a harness file's fields, for this call only. A header's value is taken as written: `${NAME}` is
  read from the environment in a harness **file**, never in a request.
- `upstream` is where this call gets its provider connection. Each connection the call opens POSTs there with
  the token and gets a short-lived credential back, so the provider key stays on the server.
- From any caller without an operator key, both fields are ignored and named in `metadata.ignored_fields`.

## The API

Everything a UHP Core server serves: `/v1/uhp`, `/v1/harnesses`, `/v1/models`, `/v1/responses` in blocking,
streaming and background modes, sessions by `previous_response_id`, and cancellation. A text turn runs on the
same realtime model, with the same tools. A call adds these endpoints (design §6.2):

| Endpoint | What it does |
|---|---|
| `POST /v1/realtime/sessions` | Makes a call. Body: `model`, `transport` (`websocket` or `webrtc`), `metadata.harness_id`, and `previous_response_id` to start from an earlier session. Returns the session and `connect: {transport, url, token, expires_at}`. The token connects once, within a minute. |
| `WS /v1/realtime/connect?token=…` | A WebSocket call's device. Binary messages are PCM16 mono audio at 24 kHz, both ways. Text messages are JSON events; the first is `realtime.session.resume_token`. |
| `POST /v1/realtime/connect?token=…` | A WebRTC call's device, the WHIP pattern: the SDP offer in (`application/sdp`), the answer out (`201`, with the device's resume token in `UHP-Resume-Token`). Audio is Opus; the device opens a data channel named `uhp`, which carries the same events both ways. The token may also come as `Authorization: Bearer`. |
| `GET /v1/sessions/{id}/events` | The call's events (SSE), with one `sequence_number` from 0 across the whole call, ending with `realtime.session.ended`. |
| `GET /v1/sessions/{id}` | The session: its status, its turns as UHP responses, the call's whole `usage` and `ended_reason`. |
| `POST /v1/sessions/{id}/cancel` | Hangs up. The session and its turns stay readable. |

**Events**, to the backend and to the device: `realtime.session.live`, `realtime.session.paused` and `.resumed`,
`realtime.session.provider_reconnected`, `realtime.speech_started`, `realtime.input_transcript.done`,
`realtime.output_transcript.delta` and `.done`, per turn `response.created`, `response.output_item.added` and
`.done`, `response.completed` (or `response.failed` with status `cancelled` after a barge-in), and
`realtime.session.ended` with its `reason`: `hangup`, `budget`, `device_lost`, `provider_closed` or `error`. The
device also gets `realtime.output_audio.cleared` when the model is cut off, so it drops the audio it has not
played.

**From the device**, four events are honoured: `realtime.input.mute`, `realtime.input.unmute`,
`realtime.response.cancel` and `realtime.session.end`. Any other event is ignored and counted in the record.

**A dropped device comes back to the same call.** Over WebSocket, closing the socket with code 1000 hangs up,
and any other drop pauses the call. Over WebRTC, a hang-up is `realtime.session.end` (or the backend's cancel),
and a closed peer connection pauses the call. A paused call waits 20 seconds with the provider connection held,
so the conversation is intact. The device comes back at the same URL with its newest resume token in place of
the connect token (over WebRTC, with a new offer), and gets a new token. What the model said meanwhile is in the
record, between `realtime.session.paused` and `realtime.session.resumed`.

**A provider that drops is resumed or replaced.** Gemini Live closes a connection about every ten minutes; the
harness resumes the session on the same credential, with nothing replayed. On the OpenAI wire, the harness
releases the dropped connection at once, opens a new one from what was said so far, and records the seam as
`realtime.session.provider_reconnected`. After two replacements the call ends with `provider_closed`.

**A call and the text around it are one session.** A text turn can continue from a call's turn, and a call can
start from any turn, with what each side said as the model's context.

## Security model

- **Two kinds of key.** An API key (`RTH_API_KEYS`) makes and follows calls and runs text turns. An operator key
  (`RTH_OPERATOR_KEYS`) is an API key that may also hand a call its configuration and its way to the provider.
  Give an operator key only to the server that places calls: whoever holds it decides what a call's model is told
  and which tool servers it reaches.
- **The device holds no key.** It connects with a one-time connect token, good for one connection within a
  minute, then with resume tokens. A device can narrow a call (mute, cancel the answer, hang up) and nothing
  else.
- **Resume tokens.** Each return gets a new token. The token a device came back with is spent once the device is
  on the new connection, not by the reconnection itself, so a reconnection lost before its new token arrived does
  not cost the call. Over WebSocket that is the device's first message, so a device reads the first message on a
  connection, its new token, before it sends anything. Over WebRTC it is the new peer connection connecting, and
  the `201` carries the new token in `UHP-Resume-Token`. At most two tokens are good at once, and none once the
  call is ending.
- **Tokens are bearer credentials in a URL.** A browser's WebSocket cannot send headers, so the connect URL
  carries the token. `rth serve` does not log request URLs; a proxy in front of it should not log query strings
  either.
- **The provider key stays on the server.** Standalone, it is read from the environment. Behind a HarnessRouter
  server, the harness holds none: each connection uses a short-lived credential minted for one call.
- **The configuration is the owner's.** It comes from the harness file, or from an operator's request. A device
  event that tries to change the instructions or the tools is ignored and counted (R-07).

## Test

```bash
git clone https://github.com/HarnessRouter/RealtimeHarness.git && cd RealtimeHarness
python3.12 -m venv .venv && .venv/bin/pip install -e ".[test,webrtc,gemini]"
.venv/bin/python -m pytest -q
```

The tests need no provider key. Tools run against a real MCP server ([tests/fixture_mcp.py](tests/fixture_mcp.py)).
Whole calls run through the real server and Pipecat pipeline against scripted providers on the OpenAI realtime
wire ([tests/fake_provider.py](tests/fake_provider.py)) and on Gemini Live ([tests/fake_gemini.py](tests/fake_gemini.py)),
which answer only from what their conversation holds, with WebSocket devices and a WebRTC device on aiortc. CI runs
the suite on every push and pull request, then again without Pipecat's two LGPL packages.

## Built on

[Pipecat](https://github.com/pipecat-ai/pipecat) for the transports and the providers' realtime services, and the
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) for tools.

## License

Apache-2.0. See [LICENSE](LICENSE).

### An install without LGPL packages

Pipecat is BSD-2-Clause, and its core install requires two LGPL packages: `soxr` (LGPL-2.1-or-later) and
`num2words` (LGPL), which brings `docopt` with it. The harness uses neither, and runs without them:

```bash
.venv/bin/pip uninstall -y soxr num2words docopt
```

- `num2words` is used only by Pipecat's text transforms for speech synthesis, which the harness never imports.
- `soxr` changes a sample rate. The harness runs every path at 24 kHz, the rate the model speaks, so it is never
  called. Pipecat still imports it by name, so where it is absent the harness puts a stand-in of that name in its
  place ([realtime_harness/standins.py](realtime_harness/standins.py)). A call to the stand-in raises and says why.

pip installs both again whenever it resolves Pipecat's requirements, so the uninstall follows every install or
upgrade. An install from a hashed lock with `--no-deps` leaves them out of the lock instead. CI runs the whole
suite both ways.

Not covered by this: the `webrtc` extra. It installs aiortc, which requires PyAV. PyAV's own code is
BSD-3-Clause, and its wheels bundle FFmpeg (LGPL at its most permissive) built with `libx264` and `libx265`, which
are GPL (read from the 19.0.2 wheels for Linux x86-64 and arm64, 2026-11-27). An install that must hold no GPL or
LGPL code leaves the extra out and takes calls over WebSocket.
