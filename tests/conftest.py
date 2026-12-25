"""What the tests share: a free port, and the fixture MCP server (tests/fixture_mcp.py) over Streamable HTTP, and over
SSE (mcp_sse_url)."""
import os
import pathlib
import socket
import subprocess
import sys
import time

import pytest

FIXTURE = pathlib.Path(__file__).with_name("fixture_mcp.py")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fixture_server(*args: str, port: int | None = None, env: dict | None = None):
    """The fixture MCP server in a process of its own, on `port` (a free one by default): its port and process."""
    port = port or free_port()
    proc = subprocess.Popen([sys.executable, str(FIXTURE), str(port), *args], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env={**os.environ, **(env or {})})
    deadline = time.time() + 15
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    return port, proc


@pytest.fixture(autouse=True)
def the_fake_voice_answers_at_once(monkeypatch):
    """tests/fake_live.py's voice begins on what it is given with no delay, sooner than any real one (live.FIRST_WORD_S)."""
    from realtime_harness import live
    monkeypatch.setattr(live, "FIRST_WORD_S", 0.0)


@pytest.fixture(scope="session")
def mcp_url():
    port, proc = _fixture_server()
    yield f"http://127.0.0.1:{port}/mcp"
    proc.terminate()
    proc.wait(timeout=5)


@pytest.fixture(scope="session")
def mcp_sse_url():
    port, proc = _fixture_server("sse")
    yield f"http://127.0.0.1:{port}/sse"
    proc.terminate()
    proc.wait(timeout=5)
