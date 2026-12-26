"""Where a connection to the provider comes from (design §7).

- Standalone: the harness reads the provider key from its environment ("your keys, your infrastructure").
- Behind a HarnessRouter server: the harness never holds a provider key. For each connection it asks the
  server for a short-lived credential scoped to one call; the server holds the key and meters the call.

Either way the result is the same thing: a WebSocket URL and the headers to open it with, on the wire the
connection speaks (`provider`): the OpenAI realtime wire (OpenAI, Azure OpenAI), or Gemini Live. Measured on
Azure OpenAI (design §1.7): a client secret minted by the server opens the WebSocket as a bearer token, not only
WebRTC. Measured on Gemini (design §1.8): an ephemeral token minted with the key opens the Live API's
constrained method, and a session it opened can be resumed on it.

Which wire a session speaks follows its model: a `gemini-…` model is Gemini Live, a `gpt-live-…` model the GPT-Live
wire (live.py), any other the OpenAI realtime wire (`ByModel`). Behind a server, the server's answer says which
(`provider: "gemini"`).

A GPT-Live model only speaks: it hands what the caller asks to a brain model, which holds the tools (live.py). The
brain is any model an OpenAI-compatible endpoint serves (`brain()`): the same Azure OpenAI resource or OpenAI
account by default, or RTH_BRAIN_BASE_URL with RTH_BRAIN_API_KEY.
"""
from __future__ import annotations

import asyncio
import dataclasses
import ipaddress

import os
import urllib.parse
from dataclasses import dataclass

import httpx

from . import gemini, live


class CredentialError(RuntimeError):
    """The provider connection could not be prepared. The message names the cause, never a secret."""


@dataclass
class Connection:
    url: str
    headers: dict[str, str]
    model: str                      # what the provider runs (a deployment name on Azure)
    ref: dict                       # ids the server gave the connection (for ending it), never a secret
    provider: str = "openai"        # the wire: "openai" (OpenAI, Azure OpenAI), "openai-live" (GPT-Live) or "gemini"


@dataclass
class Brain:
    """Where a GPT-Live call's brain model runs: an OpenAI-compatible API (`base_url` ends in /v1), the key it takes,
    and the model. `headers` are sent besides the key (Azure OpenAI's own `api-key`). Never logged."""
    base_url: str
    api_key: str
    model: str
    headers: dict[str, str]
    # set by an operator's per-call `brain` (uhp.Server._handed_brain): how it is asked and how much it reasons, over
    # the harness's own brain_api and brain_reasoning_effort. Empty / None: the harness's
    api: str = ""
    reasoning_effort: str | None = None
    # whether it takes tools added to a conversation as an item of its input (tools.tools_item). None: as its address says
    appends_tools: bool | None = None


def brain_from_env(model: str) -> Brain | None:
    """The brain endpoint this process was given on its own: RTH_BRAIN_BASE_URL and RTH_BRAIN_API_KEY, any
    OpenAI-compatible API. None when RTH_BRAIN_BASE_URL is not set."""
    base = (os.environ.get("RTH_BRAIN_BASE_URL") or "").strip().rstrip("/")
    if not base:
        return None
    u = urllib.parse.urlsplit(base)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise CredentialError("RTH_BRAIN_BASE_URL is not an http(s) URL")
    key = (os.environ.get("RTH_BRAIN_API_KEY") or "").strip()
    if not key:
        raise CredentialError("RTH_BRAIN_BASE_URL needs RTH_BRAIN_API_KEY")
    return Brain(base_url=base, api_key=key, model=model, headers={})


class Credentials:
    async def connect(self, model: str) -> Connection:  # pragma: no cover - interface
        raise NotImplementedError

    def brain(self, model: str) -> Brain:
        """Where `model` runs as a GPT-Live call's brain. Refused unless the credentials say."""
        raise CredentialError("this server has no brain model endpoint for a GPT-Live call")

    async def release(self, conn: Connection) -> None:
        """Tell the server a connection is over (it stops the meter). Nothing to do standalone."""
        return None

    def forget(self) -> None:
        """The call or turn these were handed for is over: drop what was handed for it alone. A server's own
        credentials keep theirs."""
        return None

    def again(self) -> None:
        """A typed turn is asked once more, on a new connection (uhp.Server._run): the next `connect` is that one. Most
        credentials open a new one each time as it is; an operator's two upstreams move on to the second
        (HandedUpstreams)."""
        return None


class AzureKey(Credentials):
    """Azure OpenAI, the resource key from the environment: AZURE_OPENAI_ENDPOINT (https://<resource>.openai.azure.com)
    and AZURE_OPENAI_API_KEY. The model id names the deployment unless RTH_AZURE_DEPLOYMENT maps it."""

    def __init__(self, endpoint: str | None = None, key: str | None = None):
        self.endpoint = (endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        self._key = key or os.environ.get("AZURE_OPENAI_API_KEY") or ""
        if not self.endpoint or not self._key:
            raise CredentialError("Azure OpenAI needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY")
        host = urllib.parse.urlsplit(self.endpoint).hostname or ""
        if not host:
            raise CredentialError("AZURE_OPENAI_ENDPOINT is not a URL")
        self.host = host

    async def connect(self, model: str) -> Connection:
        if live.is_live(model):
            # GPT-Live: the session names its deployment in session.start, not in the URL. The deployment is named as
            # the model (RTH_AZURE_DEPLOYMENT names the realtime model's, and a server may run both)
            return Connection(url=f"wss://{self.host}/openai/v1/live/sessions", headers={"api-key": self._key},
                              model=model, ref={}, provider="openai-live")
        deployment = os.environ.get("RTH_AZURE_DEPLOYMENT") or model
        url = f"wss://{self.host}/openai/v1/realtime?model={urllib.parse.quote(deployment)}"
        return Connection(url=url, headers={"api-key": self._key}, model=deployment, ref={})

    def brain(self, model: str) -> Brain:
        """The resource's own OpenAI-compatible API (/openai/v1), the brain model naming a deployment on it."""
        return brain_from_env(model) or Brain(base_url=f"https://{self.host}/openai/v1", api_key=self._key,
                                              model=model, headers={"api-key": self._key})


class OpenAIKey(Credentials):
    """OpenAI, OPENAI_API_KEY from the environment."""

    def __init__(self, key: str | None = None):
        self._key = key or os.environ.get("OPENAI_API_KEY") or ""
        if not self._key:
            raise CredentialError("OpenAI needs OPENAI_API_KEY")

    async def connect(self, model: str) -> Connection:
        if live.is_live(model):
            return Connection(url="wss://api.openai.com/v1/live/sessions",
                              headers={"Authorization": f"Bearer {self._key}"}, model=model, ref={},
                              provider="openai-live")
        url = f"wss://api.openai.com/v1/realtime?model={urllib.parse.quote(model)}"
        return Connection(url=url, headers={"Authorization": f"Bearer {self._key}"}, model=model, ref={})

    def brain(self, model: str) -> Brain:
        return brain_from_env(model) or Brain(base_url="https://api.openai.com/v1", api_key=self._key, model=model,
                                              headers={})


class GeminiKey(Credentials):
    """Gemini Live with a Gemini API key from the environment: GEMINI_API_KEY (or GOOGLE_API_KEY). The key opens
    the Live API's WebSocket in the `x-goog-api-key` header, to Google's host only."""

    def __init__(self, key: str | None = None):
        self._key = (key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not self._key:
            raise CredentialError("Gemini Live needs GEMINI_API_KEY")

    async def connect(self, model: str) -> Connection:
        return Connection(url=gemini.live_url(False), headers={"x-goog-api-key": self._key}, model=model, ref={},
                          provider="gemini")


class GeminiVertex(Credentials):
    """Gemini Live on Google Cloud (Vertex AI), signed in as this machine's Google Cloud identity: Application Default
    Credentials (a service account's file, a workload identity, or `gcloud auth application-default login`). Named the
    way Google's own client library names it: GOOGLE_GENAI_USE_VERTEXAI=true, GOOGLE_CLOUD_PROJECT and
    GOOGLE_CLOUD_LOCATION. At the location `eu` Google processes the call inside the European Union."""

    def __init__(self, project: str | None = None, location: str | None = None, token=None):
        self.project = (project or os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
        self.location = (location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "").strip().lower()
        if not self.project or not self.location:
            raise CredentialError("Gemini Live on Vertex AI needs GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION")
        try:
            self.url = gemini.vertex_url(self.location)
            gemini.vertex_model(self.project, self.location, gemini.DEFAULT_MODEL)
        except ValueError:
            raise CredentialError("GOOGLE_CLOUD_PROJECT or GOOGLE_CLOUD_LOCATION is not one Google Cloud has") from None
        self._token = token or self._adc
        self._creds = None

    def _adc(self) -> str:
        """A Google Cloud access token, kept by the library until it is close to its end."""
        try:
            import google.auth
            import google.auth.transport.requests
        except ImportError:
            raise CredentialError("Gemini Live on Vertex AI needs the harness's gemini extra "
                                  "(pip install 'realtime-harness[gemini]')") from None
        try:
            if self._creds is None:
                self._creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            if not self._creds.valid:
                self._creds.refresh(google.auth.transport.requests.Request())
        except Exception as e:  # noqa: BLE001  # the type only: the library's words can name a file or an account
            raise CredentialError(f"this machine has no Google Cloud sign-in that works ({type(e).__name__})") from None
        return str(self._creds.token or "")

    async def connect(self, model: str) -> Connection:
        try:
            name = gemini.vertex_model(self.project, self.location, model)
        except ValueError:
            raise CredentialError(f"{model} is not a model Vertex AI can name") from None
        token = await asyncio.to_thread(self._token)
        if not token:
            raise CredentialError("Google Cloud answered without an access token")
        return Connection(url=self.url, headers={"Authorization": f"Bearer {token}"}, model=name, ref={}, provider="gemini")


class ByModel(Credentials):
    """The credentials a session's model needs: Gemini Live for a `gemini-…` model, the OpenAI realtime wire
    (Azure OpenAI or OpenAI) for any other. Either may be absent, and a model whose side has none is refused."""

    def __init__(self, openai: Credentials | None = None, gemini_: Credentials | None = None):
        if openai is None and gemini_ is None:
            raise CredentialError("no provider credentials")
        self.openai, self.gemini = openai, gemini_

    def _for(self, model: str) -> Credentials:
        if gemini.is_gemini(model):
            if self.gemini is None:
                raise CredentialError(f"{model} is a Gemini Live model, and this server has no Gemini credential (GEMINI_API_KEY, or "
                                      "GOOGLE_GENAI_USE_VERTEXAI for Vertex AI)")
            return self.gemini
        if self.openai is None:
            raise CredentialError(f"{model} is not a Gemini Live model, and this server has only a Gemini credential")
        return self.openai

    async def connect(self, model: str) -> Connection:
        return await self._for(model).connect(model)

    def brain(self, model: str) -> Brain:
        own = brain_from_env(model)
        if own is not None:
            return own
        if self.openai is None:
            raise CredentialError("a GPT-Live call's brain needs AZURE_OPENAI_ENDPOINT, OPENAI_API_KEY or RTH_BRAIN_BASE_URL")
        return self.openai.brain(model)

    async def release(self, conn: Connection) -> None:
        side = self.gemini if conn.provider == "gemini" else self.openai
        if side is not None:
            await side.release(conn)


class HarnessRouterMint(Credentials):
    """A HarnessRouter server's realtime mint: POST {base}/v1/harnesses/{harness}/realtime/sessions with the
    server's own token returns a client secret for one call on the server's provider connection, billed to
    the caller's organization. The secret is used once, to open this connection, and never stored or logged.

    RTH_SERVER_URL (the server's API base, e.g. https://app.example/api/harness), RTH_SERVER_HARNESS (the
    server's harness the calls run under) and RTH_SERVER_TOKEN (or RTH_SERVER_TOKEN_FILE)."""

    def __init__(self, base: str | None = None, harness: str | None = None, token: str | None = None,
                 max_minutes: int = 30):
        self.base = (base or os.environ.get("RTH_SERVER_URL") or "").rstrip("/")
        self.harness = harness or os.environ.get("RTH_SERVER_HARNESS") or ""
        tok = token or os.environ.get("RTH_SERVER_TOKEN") or ""
        if not tok and os.environ.get("RTH_SERVER_TOKEN_FILE"):
            with open(os.environ["RTH_SERVER_TOKEN_FILE"], encoding="utf-8") as f:
                tok = f.read().strip()
        if not (self.base and self.harness and tok):
            raise CredentialError("a HarnessRouter server's mint needs RTH_SERVER_URL, RTH_SERVER_HARNESS and a token")
        self._token = tok
        self.max_minutes = max_minutes

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}

    async def connect(self, model: str) -> Connection:
        if live.is_live(model):
            raise CredentialError("a HarnessRouter server's mint does not hand over GPT-Live yet")
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(f"{self.base}/v1/harnesses/{urllib.parse.quote(self.harness)}/realtime/sessions",
                             headers=self._headers(), json={"max_minutes": self.max_minutes})
        if r.status_code != 201:
            try:
                err = (r.json() or {}).get("error") or {}
                why = f"{err.get('code') or ''} {err.get('message') or ''}".strip()
            except ValueError:
                why = ""
            raise CredentialError(f"the server did not mint a credential (HTTP {r.status_code}{', ' + why if why else ''})")
        d = r.json()
        return _minted(d, {"server_session": str(d.get("session_id") or "")})

    async def release(self, conn: Connection) -> None:
        sid = conn.ref.get("server_session")
        if not sid:
            return
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                await c.post(f"{self.base}/v1/realtime/sessions/{urllib.parse.quote(sid)}/end", headers=self._headers())
        except httpx.HTTPError:
            pass        # the server's sweep meters a call nobody ended to its max_minutes


def _loopback(host: str | None) -> bool:
    """A host on this machine: a server beside the harness may relay GPT-Live over plain ws:// to a loopback address,
    where the bearer never crosses a network. Any other host takes wss:// only."""
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _minted(d, ref: dict) -> Connection:
    """A server's mint answer as a connection: the provider's host, the deployment, and the client secret as
    the bearer that opens the socket. An answer with `provider: "gemini"` is a Gemini Live ephemeral token
    (gemini.minted_connection), and one with `provider: "gemini-vertex"` a Gemini Live connection on Google Cloud
    (gemini.handed_vertex)."""
    d = d if isinstance(d, dict) else {}
    if str(d.get("provider") or "").lower() == "gemini":
        return gemini.minted_connection(d, ref)
    if str(d.get("provider") or "").lower() == "gemini-vertex":
        return gemini.handed_vertex(d, ref)
    if str(d.get("provider") or "").lower() == "openai-live":
        # GPT-Live: the server hands the live endpoint (the provider's, or its own relay of it) and a bearer good for this
        # connection; the session names the voice deployment in session.start (live.py), not in the URL
        u = urllib.parse.urlsplit(str(d.get("url") or ""))
        token, deployment = str(d.get("token") or ""), str(d.get("deployment") or "")
        if not (u.scheme == "wss" or (u.scheme == "ws" and _loopback(u.hostname))) or not u.hostname \
                or not token or not deployment or len(deployment) > 200:
            raise CredentialError("the server's mint answered without a usable GPT-Live credential")
        return Connection(url=u.geturl(), headers={"Authorization": f"Bearer {token}"}, model=deployment, ref=ref,
                          provider="openai-live")
    host = urllib.parse.urlsplit(str(d.get("webrtc_url") or "")).hostname or ""
    secret = str(d.get("client_secret") or "")
    deployment = str(d.get("deployment") or "")
    if not (host and secret and deployment):
        raise CredentialError("the server's mint answered without a usable credential")
    # OpenAI's own API has its realtime socket at /v1, an Azure OpenAI resource at /openai/v1
    path = "/v1/realtime" if host == "api.openai.com" else "/openai/v1/realtime"
    url = f"wss://{host}{path}?model={urllib.parse.quote(deployment)}"
    return Connection(url=url, headers={"Authorization": f"Bearer {secret}"}, model=deployment, ref=ref)


class ServerCall(Credentials):
    """One call's own way to the provider, handed over by the server that placed the call (design §7): a URL
    on that server and a token good for this call alone. Each connection the call opens (the first, and one
    after the provider drops) POSTs there and gets a fresh short-lived provider credential, in the shape of
    the server's mint answer. The server holds the provider key and the meter; ending the call is the
    server's own doing, so there is nothing to release.

    The URL and the token arrive in the request that creates the call, from a caller this harness trusts
    with its configuration (uhp.Server's operator keys). Neither is stored beyond the call or logged. A text turn
    an operator creates gets its connection the same way, for that turn alone."""

    def __init__(self, url: str, token: str):
        u = urllib.parse.urlsplit(str(url or ""))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise CredentialError("a call's upstream needs an http(s) url")
        if not str(token or "").strip():
            raise CredentialError("a call's upstream needs a token")
        self.url = str(url)
        self._token = str(token).strip()

    def forget(self) -> None:
        self._token = ""

    async def connect(self, model: str) -> Connection:
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r = await c.post(self.url, json={"model": model},
                                 headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"})
        except httpx.HTTPError as e:
            raise CredentialError(f"the server's upstream could not be reached ({type(e).__name__})") from None
        if r.status_code not in (200, 201):
            try:
                err = (r.json() or {}).get("error") or {}
                why = f"{err.get('code') or ''} {err.get('message') or ''}".strip()
            except ValueError:
                why = ""
            raise CredentialError(f"the server did not mint a credential (HTTP {r.status_code}{', ' + why if why else ''})")
        try:
            d = r.json()
        except ValueError:
            d = {}
        return _minted(d, {})


def from_env() -> Credentials:
    """The credentials this process was given: a server's mint; else Azure or OpenAI for the OpenAI realtime
    wire, and for Gemini Live GEMINI_API_KEY, or Google Cloud where GOOGLE_GENAI_USE_VERTEXAI says so, each session
    taking the one its model needs (ByModel)."""
    if os.environ.get("RTH_SERVER_URL"):
        return HarnessRouterMint()
    openai: Credentials | None = None
    if os.environ.get("AZURE_OPENAI_ENDPOINT"):
        openai = AzureKey()
    elif os.environ.get("OPENAI_API_KEY"):
        openai = OpenAIKey()
    if (os.environ.get("GOOGLE_GENAI_USE_VERTEXAI") or "").strip().lower() in ("true", "1"):
        gem: Credentials | None = GeminiVertex()
    else:
        gem = GeminiKey() if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) else None
    if openai is None and gem is None:
        raise CredentialError("no provider credentials: set RTH_SERVER_URL (a HarnessRouter server), "
                              "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, or "
                              "GOOGLE_GENAI_USE_VERTEXAI with GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION")
    return ByModel(openai, gem)


class HandedBrain(Credentials):
    """A call's credentials with the brain the operator handed it (uhp.Server._handed_brain): the way to the voice is
    the inner credentials', and the brain is this one whatever model the harness names. The key is for this call
    alone, never logged, and forgotten with the call."""

    def __init__(self, inner: Credentials | None, brain: Brain):
        self.inner, self.handed_brain = inner, brain        # inner None: this server has no way to a voice, only the brain

    async def connect(self, model: str) -> Connection:
        if self.inner is None:
            raise CredentialError("this server has no model connection configured")
        return await self.inner.connect(model)

    def brain(self, model: str) -> Brain:
        return self.handed_brain

    async def release(self, conn: Connection) -> None:
        if self.inner is not None:
            await self.inner.release(conn)

    def forget(self) -> None:
        self.handed_brain = dataclasses.replace(self.handed_brain, api_key="", headers={})
        if self.inner is not None:
            self.inner.forget()

    def again(self) -> None:
        if self.inner is not None:
            self.inner.again()


class HandedUpstreams(Credentials):
    """A typed turn's ways to the provider as an operator handed them: one or two upstreams (ServerCall). The turn's
    first attempt connects on the first; its one retry (uhp.Server._run) on the second when there is one, else on the
    first again, on a new connection. All of them are this turn's alone, and forgotten together when it ends."""

    def __init__(self, upstreams: list[Credentials]):
        if not 1 <= len(upstreams) <= 2:
            raise CredentialError("a turn's upstream is one or two {url, token} objects")
        self.upstreams, self.at = list(upstreams), 0

    @property
    def current(self) -> Credentials:
        return self.upstreams[self.at]

    async def connect(self, model: str) -> Connection:
        return await self.current.connect(model)

    def brain(self, model: str) -> Brain:
        return self.current.brain(model)

    async def release(self, conn: Connection) -> None:
        await self.current.release(conn)

    def again(self) -> None:
        self.at = min(self.at + 1, len(self.upstreams) - 1)

    def forget(self) -> None:
        for u in self.upstreams:
            u.forget()
