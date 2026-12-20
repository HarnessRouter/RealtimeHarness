"""The server's log (realtime_harness/logs.py): one line per step of a call, with sizes, counts, codes and reasons, and
never what was said, the instructions or a provider's message, at any level. Other libraries' lines keep where they
came from and lose their text."""
import asyncio
import logging
import sys

import pytest
from loguru import logger

from fake_live import FakeBrain, FakeLive
from fake_provider import FakeRealtime
from realtime_harness import logs
from test_call_e2e import Phone
from test_call_e2e import serving as serving_openai
from test_live_call import MODEL
from test_live_call import serving as serving_live

PLANTED = "the caller said the harbour opens at 4242"


@pytest.fixture
def lines():
    out: list[str] = []
    yield lambda level=None: (logs.setup(level, sink=lambda m: out.append(str(m))), out)[1]
    logger.remove()
    logger.add(sys.stderr)
    logging.root.handlers.clear()


def _from(name: str):
    return logger.patch(lambda r: r.update(name=name))


def test_another_librarys_line_keeps_where_it_came_from_and_loses_its_text(lines):
    out = lines()
    _from("pipecat.services.openai.realtime.llm").warning(PLANTED)
    _from("pipecat.services.openai.realtime.llm").info(PLANTED)
    _from("pipecat.services.openai.realtime.llm").debug(PLANTED)
    assert len(out) == 1, out
    assert "pipecat.services.openai.realtime.llm" in out[0] and f"message withheld ({len(PLANTED)} chars)" in out[0]
    assert "4242" not in "".join(out)


def test_no_level_writes_another_librarys_text_and_debug_is_only_the_harnesss_own(lines):
    out = lines("DEBUG")
    _from("pipecat.processors.aggregators.llm_response_universal").debug(PLANTED)
    _from("pipecat.services.openai.realtime.llm").error(PLANTED)
    logs.line("DEBUG", "call.debug sid=s1 n=1")
    assert len(out) == 2, out
    assert "message withheld" in out[0] and "call.debug sid=s1 n=1" in out[1]
    assert "4242" not in "".join(out)


def test_an_exception_is_written_as_its_type_and_never_its_text_or_traceback(lines):
    out = lines()
    try:
        raise ValueError(PLANTED)
    except ValueError:
        _from("pipecat.workers.runner").exception("failed")
    assert len(out) == 1 and "[ValueError]" in out[0]
    assert "4242" not in out[0] and "Traceback" not in out[0] and out[0].count("\n") == 1


def test_the_standard_librarys_records_come_in_the_same_way(lines):
    out = lines()
    logging.getLogger("some_library.server").error("Exception in application: %s", PLANTED)
    logging.getLogger("some_library.client").info("Request: %s", PLANTED)
    assert len(out) == 1 and "some_library.server" in out[0] and "message withheld" in out[0]
    assert "4242" not in "".join(out)


def test_serve_leaves_the_http_servers_logging_to_the_same_log(monkeypatch):
    """uvicorn's own logging config gives its loggers their own handler; `rth serve` asks for none (log_config=None), so
    the HTTP server's records reach the root logger, which logs.setup sends into the same log."""
    import uvicorn

    from realtime_harness import cli
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    monkeypatch.setattr(logs, "setup", lambda *a, **k: "INFO")
    monkeypatch.setenv("RTH_API_KEYS", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "test-value-not-a-key")
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = pathlib.Path(d) / "h.yaml"
        f.write_text("id: desk\nname: Desk\ninstructions: Hi.\n")
        assert cli.main(["serve", "--config", str(f)]) == 0
    assert "log_config" in seen and seen["log_config"] is None


def test_a_harness_module_that_logs_without_logs_line_is_withheld_too(lines):
    out = lines()
    _from("realtime_harness.gemini_call").warning(PLANTED)
    assert len(out) == 1 and "message withheld" in out[0] and "4242" not in out[0]


def _call_lines(out: list[str]) -> list[str]:
    return [o for o in out if " - call." in o]


def test_a_call_on_the_openai_wire_logs_its_set_up_what_went_the_answer_and_the_end(lines, mcp_url):
    out = lines()

    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"])
        async with serving_openai(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return p
    p = asyncio.run(go())
    got = _call_lines(out)
    sid = p.id
    setup = next(o for o in got if "call.setup" in o)
    assert f"sid={sid}" in setup and "model=gpt-realtime-2.1" in setup and "tools=" in setup
    assert "instructions_chars=" in setup and "instructions_chars=0 " not in setup
    sent = next(o for o in got if "call.sent" in o and "event=session.update" in o)
    assert f"sid={sid}" in sent and "instructions_tokens_est=" in sent
    assert any("call.accepted" in o and "event=session.updated" in o for o in got)
    ended = next(o for o in got if "call.ended" in o)
    assert f"sid={sid}" in ended and "reason=hangup" in ended and "turns=1" in ended and "output_tokens=" in ended
    text = "".join(out)
    # nothing anyone said and none of the instructions, in any line
    assert "Paris" not in text and "Answer in English" not in text and "18 degrees" not in text


def test_a_refused_set_up_is_logged_with_the_providers_code_and_field(lines, mcp_url):
    out = lines()

    async def go():
        fake = FakeRealtime(["What is the weather in Paris?"], refuse_setup=True)
        async with serving_openai(mcp_url, fake) as (base, server, creds):
            p = await Phone(base).call()
            await p.until("realtime.session.ended")
            await p.hang_up()
    asyncio.run(go())
    got = _call_lines(out)
    refused = next(o for o in got if "call.refused" in o)
    assert "param=session.instructions" in refused and "WARNING" in refused
    assert "string too long" not in "".join(out), "the provider's message is never written"
    assert any("call.ended" in o and "reason=session_refused" in o for o in got)


def test_a_gpt_live_call_logs_its_session_start_with_the_conversation_it_starts_from(lines, mcp_url):
    out = lines()
    fake, brain = FakeLive(["What is the weather in Paris?"]), FakeBrain()

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.say()
            await p.answers(1)
            await p.hang_up()
        return p
    p = asyncio.run(go())
    got = _call_lines(out)
    sent = next(o for o in got if "event=session.start" in o)
    assert f"sid={p.id}" in sent and "input_items=" in sent and "delegation=client" in sent
    assert "instructions_chars=" in sent and "instructions_chars=0 " not in sent
    assert any("call.accepted" in o and "event=session.started" in o for o in got)
    ended = next(o for o in got if "call.ended" in o)
    assert "reason=hangup" in ended and ("voice_seconds=" in ended or "input_tokens=" in ended)
    text = "".join(out)
    assert "Paris" not in text and "Answer in English" not in text and "Let me check" not in text


def test_a_gpt_live_set_up_the_provider_refuses_is_logged_with_its_code(lines, mcp_url):
    out = lines()
    fake, brain = FakeLive(["What is the weather in Paris?"], refuse_setup=True), FakeBrain()

    async def go():
        async with serving_live(mcp_url, fake, brain) as (base, server, creds):
            p = await Phone(base).call({"model": MODEL})
            await p.until("realtime.session.ended")
            await p.hang_up()
    asyncio.run(go())
    got = _call_lines(out)
    assert any("call.refused" in o and "param=session.instructions" in o for o in got)
    assert any("call.ended" in o and "reason=session_refused" in o for o in got)
    assert "string too long" not in "".join(out)


def test_a_code_or_field_that_is_not_a_short_token_is_not_written():
    assert logs.code("session.instructions") == "session.instructions"
    assert logs.code("string_above_max_length") == "string_above_max_length"
    assert logs.code("has spaces in it") == "-" and logs.code(None) == "-" and logs.code("x" * 81) == "-"
    assert logs.size("", "input") == "input_chars=0 input_tokens_est=0" and logs.size(None, "x") == "x_chars=0 x_tokens_est=0"
    assert logs.size("Hello there", "instructions") == f"instructions_chars=11 instructions_tokens_est={logs.tokens_est('Hello there')}"
