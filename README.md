<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/realtime-harness-logo-dark.png">
    <img src=".github/images/realtime-harness-logo.png" alt="Realtime Harness" width="160">
  </picture>
  <br>
  Realtime Harness
  <br>
  <sub>A realtime voice harness: one call on the realtime model you choose, with your tools and skills.</sub>
</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-285AFF?style=flat&amp;labelColor=444c56" alt="License: Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Version-0.2.0-285AFF?style=flat&amp;labelColor=444c56" alt="Version 0.2.0"></a>
  <a href="docs/reports/uhp-conformance-core-2026-10-27.json"><img src="https://img.shields.io/badge/UHP%202026--10--04-Core-16824B?style=flat&amp;labelColor=444c56" alt="UHP 2026-10-04 conformance: Core"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-285AFF?style=flat&amp;labelColor=444c56" alt="Python 3.11 or newer"></a>
</p>

**Put a realtime speech model behind your product, with your tools and a full record of every call.**
A realtime model already runs its own conversation: it listens, decides when to speak, and calls functions.
What it cannot do is decide who configures it, run your tools, keep a record, or hold the credential and the
meter. Realtime Harness does those four things, and serves the result over the
[Unified Harness Protocol](https://unifiedharnessprotocol.org) (UHP), the same API as every other harness.

- **The configuration is yours, not the caller's.** Instructions, voice and tools are set by the harness's
  owner when the call opens. The person on the call can mute, cut the model off and hang up. Nothing they
  send can add a tool or change the instructions.
- **Every tool call runs here.** The model's function calls are run on the harness's MCP servers and answered,
  each within the harness's timeout. A disabled server is never contacted and a disabled tool is never run.
  The caller waits on a tool in silence, so the model is told to say what it is checking before it calls one.
- **Every call is a record.** Each model turn is a UHP response, written while the call happens: what the person
  said (transcribed), what the model said, each tool call and its result, and the provider's usage.
- **The key stays on the server.** Standalone, the harness reads a provider key from its environment. Behind a
  HarnessRouter server, it holds no provider key: each connection uses a short-lived credential the server mints
  for one call and meters.

The design, with the measurements it rests on, is [docs/design.md](docs/design.md).

## Status

This is the first slice, not a release.

| | |
|---|---|
| Providers | Azure OpenAI (`gpt-realtime-2.1`), on the OpenAI realtime wire. Gemini Live (`gemini-3.8-live`), on Google's Live API, with a Gemini API key or an ephemeral token per connection. A session's model picks its provider. OpenAI direct uses the OpenAI wire and has not been measured yet; Nova Sonic and Grok Voice follow, each when it is measured (design §10). |
| Transport | WebSocket (PCM16 audio and JSON events), and WebRTC (Opus audio, events on a data channel) with the `webrtc` extra. |
| UHP | **Core, 40/40** on text turns ([report](docs/reports/uhp-conformance-core-2026-10-27.json)). The Realtime chapter is implemented as proposed in design §6 and is not yet part of a published UHP version. |
| Realtime checks | **R-01 to R-11, 11/11** on Azure OpenAI `gpt-realtime-2.1`, over WebSocket and WebRTC ([report](docs/reports/realtime-checks-2026-10-27.json)). **11/11** on Gemini Live `gemini-3.8-live`, over WebSocket and WebRTC, with a Gemini API key ([report](docs/reports/realtime-checks-gemini-3.8-live-2026-11-30.json)) and with an ephemeral token per connection ([report](docs/reports/realtime-checks-gemini-3.8-live-token-2026-11-30.json)). From [tests/live/call_checks.py](tests/live/call_checks.py); the checks are design §11. |
| Tools | MCP servers over Streamable HTTP or SSE. |

## Quickstart

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[test,webrtc,gemini]"   # webrtc: calls over WebRTC; gemini: calls on Gemini Live
```

A harness file says what every call runs with:

```yaml
# harness.yaml
id: weather-desk
name: Weather desk
instructions: You are a helpful assistant. Use the weather tool for weather questions. Keep your answers short.
voice: marin
tool_timeout_seconds: 10
max_call_minutes: 20
mcp_servers:
  - name: weather
    url: http://127.0.0.1:18933/mcp
```

Serve it, with a provider key from the environment (or a HarnessRouter server's mint, below):

```bash
export RTH_API_KEYS=$(python3 -c "import secrets; print(secrets.token_hex(16))")   # the keys your clients use
export AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com AZURE_OPENAI_API_KEY=...
python tests/fixture_mcp.py 18933 &               # a test MCP server with a weather tool
rth serve --config harness.yaml --port 8790
```

On Gemini Live, with a Gemini API key from Google AI Studio and the `gemini` extra:

```bash
export GEMINI_API_KEY=...
rth serve --config harness.yaml --port 8790 --model gemini-3.8-live   # a harness's voice is used when it is a Gemini voice
```

A session whose model is `gemini-…` runs on Gemini Live and any other on the OpenAI realtime wire, so one server
with both keys and both `--model`s serves both. A Gemini Live model answers in audio only: a typed turn on it is
spoken, its text is the provider's transcript, and it is billed as audio output.

Then make a call with the example device, which plays a recorded question and prints the call's record:

```bash
RTH_URL=http://127.0.0.1:8790 RTH_KEY=$RTH_API_KEYS python examples/device_ws.py
```

```
turn resp_… completed: input='What is the weather in Paris? Use the weather tool.'
  output=[message 'Let me check the current conditions for Paris.', function_call weather,
          function_call_output {"city": "Paris", "sky": "clear", "celsius": 18},
          message 'Paris is clear and about 18 degrees Celsius.']
```

### Behind a HarnessRouter server

The harness holds no provider key. For each connection it asks the server's realtime mint for a short-lived
credential, scoped to one call and billed to the caller's organization. For Gemini Live the server answers
`{"provider": "gemini", "client_secret": "auth_tokens/…", "model": "gemini-3.8-live", "url": "wss://generativelanguage.googleapis.com"}`:
an ephemeral token for one session of that model, which the harness opens on the Live API's constrained method
and resumes on when Gemini closes the connection (design §1.8):

```bash
export RTH_SERVER_URL=https://<your-server>/api/harness RTH_SERVER_HARNESS=<the server's harness id>
export RTH_SERVER_TOKEN_FILE=<a file holding the server's API token>
```

### As the realtime service of a HarnessRouter server

The other way round: the server places each call, and this harness carries it. The server's key is an
**operator key**, and with it the request that creates a call brings what the call runs with:

```bash
export RTH_OPERATOR_KEYS_FILE=<a file holding the key the server calls with>
rth serve --host 0.0.0.0 --port 8790        # no harness file, no provider key
```

```
POST /v1/realtime/sessions        Authorization: Bearer <operator key>
{"transport": "websocket",
 "harness":  {"id": "chrn_…", "instructions": "…", "voice": "marin", "max_call_minutes": 10,
              "mcp_servers": [{"name": "plugs", "url": "https://<server>/…", "headers": {"Authorization": "Bearer …"}}]},
 "upstream": {"url": "https://<server>/…", "token": "<good for this call alone>"}}
```

- `harness` is a harness file's fields, for this call only. A header's value is taken as written: `${NAME}`
  is read from the environment in a harness **file**, never in a request.
- `upstream` is where this call gets its provider connection. Each connection the call opens POSTs there with
  the token and gets a short-lived credential back, so the provider key stays on the server.
- From any caller without an operator key, both fields are ignored and named in `metadata.ignored_fields`,
  like any field the server does not act on. A call's configuration stays its owner's.

An operator key is also an API key. Give it to the server only: whoever holds it decides what a call's model
is told and which tool servers it reaches.

## The API

Everything a UHP Core server serves (`/v1/uhp`, `/v1/harnesses`, `/v1/models`, `/v1/responses` in blocking,
streaming and background modes, sessions by `previous_response_id`, cancellation). A text turn runs on the same
realtime model, with the same tools.

A call adds four endpoints (design §6.2):

| | |
|---|---|
| `POST /v1/realtime/sessions` | Makes a call. Returns the session and `connect: {transport, url, token, expires_at}`. The token connects once, within a minute. With `previous_response_id`, the call continues that session and starts from what was said in it. |
| `WS /v1/realtime/connect?token=…` | A WebSocket call's device. Binary messages are PCM16 mono audio at 24 kHz, both ways. Text messages are JSON events; the first is `realtime.session.resume_token`. |
| `POST /v1/realtime/connect?token=…` | A WebRTC call's device (`"transport": "webrtc"` when the call is made), the WHIP pattern: the SDP offer in (`application/sdp`), the answer out (201, with the device's resume token in `UHP-Resume-Token`). Audio is Opus; the device opens a data channel named `uhp`, which carries the same events, both ways. |
| `GET /v1/sessions/{id}/events` | The call's events (SSE), with one `sequence_number` from 0 across the whole call, ending with `realtime.session.ended`. |
| `POST /v1/sessions/{id}/cancel` | Hangs up. The session and its turns stay readable (`GET /v1/sessions/{id}`, `GET /v1/responses/{id}`). |

Events, to the client and to the device: `realtime.session.live`, `realtime.session.paused` and `.resumed`,
`realtime.session.provider_reconnected`, `realtime.speech_started`,
`realtime.input_transcript.done`, `realtime.output_transcript.delta` and `.done`, per turn `response.created`,
`response.output_item.added` and `.done`, `response.completed` (or `response.failed` with status `cancelled`
after a barge-in), and `realtime.session.ended` with its `reason`: `hangup`, `budget`, `device_lost`,
`provider_closed` or `error`. The device additionally gets `realtime.output_audio.cleared` when the model is cut off, so it drops
the audio it has not played.

From the device, four events are honoured: `realtime.input.mute`, `realtime.input.unmute`,
`realtime.response.cancel` and `realtime.session.end`. Any other event is ignored and counted in the record.

**A dropped device comes back to the same call.** Over WebSocket, closing the socket with code 1000 hangs up,
and any other drop pauses the call. Over WebRTC, a hang-up is `realtime.session.end` (or the client's cancel),
and a closed peer connection pauses the call. A paused call waits 20 seconds with the provider connection
held, so the conversation is intact. The device comes back at the same URL with its resume token in place of
the connect token (over WebRTC, with a new offer), and gets a new token. What the model said meanwhile is in
the record, between `realtime.session.paused` and `realtime.session.resumed`. A device that does not come
back ends the call with reason `device_lost`.

A device keeps the newest token it has received and comes back with that one. The token it came back with is
spent once the device is on the new connection, not by the reconnection itself, so a reconnection lost before
its new token arrived costs nothing: the token the device still holds gets it back.

- Over WebSocket, the new token is the first message on the connection, and the old one is spent when the
  device first sends something there (audio or an event). So a device reads that first message before it
  sends anything. A device that sends nothing after it reconnects leaves the old token good until it does.
- Over WebRTC, the old token is spent when the new peer connection connects. The `201` that carries the answer
  carries the new token too, in the `UHP-Resume-Token` header, and the data channel carries it again once open.
  A new offer replaces the old peer connection at once, so the call is paused until the new one connects, and
  ends as `device_lost` if it never does.

At most two tokens are good at once, and none once the call is ending (hung up, out of budget or ended).

Behind a NAT, give the server STUN servers for WebRTC in `RTH_ICE_SERVERS` (comma separated).

**A provider that drops is replaced.** If the provider's connection ends mid-call, the harness releases it at
once (its meter stops), opens a new one that starts from what was said so far, and records the seam as
`realtime.session.provider_reconnected`. A turn the drop cut off fails; after two replacements the call ends
with reason `provider_closed`.

**A call and the text around it are one session.** A text turn can continue from a call's turn, and a call
can start from any turn, with what each side said as the model's context.

**Speaking over the model does not cancel a tool.** The model answers the caller while the tool runs, and the
tool's result is recorded in the turn where the model takes it.

## Measured, not implied

[Design §1.7](docs/design.md) holds the measurements this slice is built on, taken on a live Azure OpenAI
realtime deployment through a server's short-lived credential: the tool round trip (330 to 470 ms from a tool's
result to the model's first audio), barge-in, what a client can change after the credential is minted (the
tools and the instructions, which is why the harness keeps the provider connection itself), the credential's
lifetime, the session cap (60 minutes) and the usage the provider reports. The default tool timeout, 10 s,
was set from them.

## Test

```bash
.venv/bin/python -m pytest -q
```

The tests need no provider key. The tool executor runs against a real MCP server
([tests/fixture_mcp.py](tests/fixture_mcp.py)). Whole calls run against a scripted provider on the OpenAI
realtime wire ([tests/fake_provider.py](tests/fake_provider.py)), which answers only from what its
conversation holds: a call's record, a device that cannot change the configuration, a device that drops and
comes back, and a provider that drops and is replaced, each in about two seconds.

[tests/live/call_checks.py](tests/live/call_checks.py) checks a running server with a provider, serving
[tests/live/realtime-checks.yaml](tests/live/realtime-checks.yaml): design §11's checks R-01 to R-11, one short
call each, over WebSocket and WebRTC, and writes a report with `--report <file>`. The questions are recorded
speech in [tests/fixtures](tests/fixtures).

## Built on

[Pipecat](https://github.com/pipecat-ai/pipecat) for the transport and the provider's realtime service, and the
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
- `soxr` changes a sample rate. The harness runs every path at 24 kHz, the rate the model speaks, so it is
  never called. Pipecat still imports it by name, so where it is absent the harness puts a stand-in of that
  name in its place ([realtime_harness/standins.py](realtime_harness/standins.py)). A call to the stand-in
  raises and says why.

pip installs both again whenever it resolves Pipecat's requirements, so the uninstall follows every install
or upgrade. An install from a hashed lock with `--no-deps` leaves them out of the lock instead. CI runs the
whole suite both ways.

Not covered by this: the `webrtc` extra. It installs aiortc, which requires PyAV. PyAV's own code is
BSD-3-Clause, and its wheels bundle FFmpeg (LGPL at its most permissive) built with `libx264` and `libx265`,
which are GPL (read from the 19.0.2 wheels for Linux x86-64 and arm64, 2026-11-27). An install that must hold
no GPL or LGPL code leaves the extra out and takes calls over WebSocket.
