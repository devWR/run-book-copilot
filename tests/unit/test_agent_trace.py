import io
import json
import logging
import os
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import agent.__main__ as cli
import agent.run as run_mod
from adapters.azure.llm_client import LlmClient, ModelOutputError
from agent.loop import FINAL_REQUEST, load_agent_prompt, prompt_version
from agent.mcp_client import McpConnectError
from agent.models import AgentResult
from agent.run import run_question
from agent.tools import ToolOutcome
from core import tracing
from core.settings import McpServerSettings, load_settings
from fakes import FakeLlm, answer_reply, tool_reply
from rag.citations import refusal
from rag.models import Citation, ModelAnswer

ROOT = Path(__file__).resolve().parents[2]
QUESTION = "orders returns 503"
METRIC = "orders p95 latency rose from 0.2 s to 3.4 s"
RUNBOOK = "chunk_id: r.md#0\nheading_path: Orders\nRestart the pod."
REFUSED = ModelAnswer(answerable=False, answer="No evidence.", citations=[])
CITED = ModelAnswer(
    answerable=True,
    answer="Latency is up.",
    citations=[Citation(chunk_id="query_metrics#1", quote="rose from 0.2 s")],
)
ENDPOINT = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"


@pytest.fixture
def settings(full_env):
    return load_settings(ROOT / "config" / "settings.toml", full_env)


class Box:
    servers = {"query_metrics": "telemetry", "search_runbooks": "runbook_search"}
    specs = [{"type": "function", "function": {"name": n}} for n in servers]

    def __init__(self, **outcomes):
        self.outcomes = outcomes

    def server_of(self, tool):
        return self.servers.get(tool)

    async def call(self, name, arguments):
        with tracing.span(f"MCP send tools/call {name}", "span"):
            text = RUNBOOK if name == "search_runbooks" else METRIC
            return self.outcomes.get(name, ToolOutcome(text, False))


def use_box(monkeypatch, box, events=None, spans=None):
    @asynccontextmanager
    async def fake_open(servers, env, timeout, tool_timeout):
        with tracing.span("MCP send initialize", "span"):
            pass
        try:
            yield box
        finally:
            if events is not None:
                events.append([s.name for s in spans.get_finished_spans()])

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)


def ask(settings, llm, **kwargs):
    async def main():
        with anyio.fail_after(60):
            return await run_question(QUESTION, settings, llm=llm, **kwargs)

    return anyio.run(main)


def metric(i=1):
    return (f"c{i}", "query_metrics", {"query": f"q{i}"})


def runbook(i=1):
    return (f"r{i}", "search_runbooks", {"query": f"q{i}"})


def raw_call(arguments):
    reply = tool_reply(metric())
    call = SimpleNamespace(id="c1", name="query_metrics", arguments=arguments)
    reply.message["tool_calls"][0]["function"]["arguments"] = arguments
    return SimpleNamespace(tool_calls=(call,), parsed=None, total_tokens=100, message=reply.message)


def named(spans, name):
    return [s for s in spans.get_finished_spans() if s.name == name]


def root_of(spans):
    [root] = named(spans, "invoke_agent")
    return root


def tree(spans):
    finished = spans.get_finished_spans()
    names = {s.context.span_id: s.name for s in finished}
    ordered = sorted(finished, key=lambda s: s.start_time)
    return [(s.name, names[s.parent.span_id] if s.parent else None) for s in ordered]


class Sdk:
    """Stands in for the openai client. Replies are ToolReply objects; each costs 100 + 5 tokens."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_):
        reply = self.replies.pop(0)
        calls = [
            SimpleNamespace(id=c.id, function=SimpleNamespace(name=c.name, arguments=c.arguments))
            for c in reply.tool_calls
        ]
        message = SimpleNamespace(content=reply.message["content"], tool_calls=calls or None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=5,
                total_tokens=105,
                prompt_tokens_details=None,
            ),
            model="gpt",
        )


def real_llm(*replies):
    return LlmClient(Sdk(replies), "chat-dep", "emb-dep", 3, max_calls=8)


# --- the tree and the root


def test_agent_run_makes_the_designed_span_tree(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    ask(settings, real_llm(tool_reply(metric()), answer_reply(CITED)))
    assert tree(spans) == [
        ("invoke_agent", None),
        ("MCP send initialize", "invoke_agent"),
        ("chat chat-dep", "invoke_agent"),
        ("execute_tool query_metrics", "invoke_agent"),
        ("MCP send tools/call query_metrics", "execute_tool query_metrics"),
        ("chat chat-dep", "invoke_agent"),
        ("check_citations", "invoke_agent"),
    ]
    assert len({s.context.trace_id for s in spans.get_finished_spans()}) == 1
    assert len({s.attributes["session.id"] for s in spans.get_finished_spans()}) == 1


def test_root_describes_the_run(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    result = ask(settings, real_llm(tool_reply(metric()), answer_reply(CITED)))
    root = root_of(spans).attributes
    assert root["langfuse.observation.type"] == "agent"
    assert root["gen_ai.operation.name"] == "invoke_agent"
    assert root["copilot.stop_reason"] == "answered"
    assert root["copilot.model_calls"] == 2
    assert root["copilot.prompt_version"] == prompt_version(load_agent_prompt(Box.servers))
    assert root["copilot.wall_seconds"] == result.wall_seconds > 0
    assert QUESTION in root["gen_ai.input.messages"]
    assert "Latency is up." in root["gen_ai.output.messages"]
    estimates = {k: v for k, v in root.items() if k.startswith("copilot.prompt_tokens_est.")}
    assert sum(estimates.values()) == 200
    assert estimates["copilot.prompt_tokens_est.telemetry"] > 0


def test_refusal_is_the_output_of_the_root(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    result = ask(settings, FakeLlm(8, [answer_reply(CITED)]))
    assert result.answer.refusal_reason == "no_valid_citation"
    assert "no valid citation" in root_of(spans).attributes["gen_ai.output.messages"]
    [check] = named(spans, "check_citations")
    assert check.attributes["copilot.refusal_reason"] == "no_valid_citation"


@pytest.mark.parametrize(
    ("limits", "replies", "stop"),
    [
        ({"max_model_calls": 2}, [tool_reply(metric())], "max_calls"),
        ({"token_budget": 1}, [tool_reply(metric())], "token_budget"),
        ({}, [tool_reply(metric())] * 3, "repeat"),
    ],
)
def test_limit_stop_is_on_the_root(settings, monkeypatch, spans, limits, replies, stop):
    use_box(monkeypatch, Box())
    limited = settings.model_copy(update={"agent": settings.agent.model_copy(update=limits)})
    ask(limited, FakeLlm(8, [*replies, answer_reply(REFUSED)]))
    root = root_of(spans).attributes
    assert root["copilot.stop_reason"] == stop
    assert root["copilot.model_calls"] == len(replies) + 1
    assert len(named(spans, "check_citations")) == 1


def test_invalid_model_output_makes_no_citation_span(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    ask(settings, FakeLlm(8, [ModelOutputError("bad")]))
    assert root_of(spans).attributes["copilot.stop_reason"] == "model_error"
    assert "invalid response" in root_of(spans).attributes["gen_ai.output.messages"]
    assert named(spans, "check_citations") == []


@pytest.mark.parametrize("max_calls", [8, 2], ids=["with tools", "final answer"])
def test_root_counts_a_call_with_invalid_output_and_the_result_does_not(
    settings, monkeypatch, spans, max_calls
):
    use_box(monkeypatch, Box())
    agent = settings.agent.model_copy(update={"max_model_calls": max_calls})
    llm = FakeLlm(8, [tool_reply(metric()), ModelOutputError("bad")])
    result = ask(settings.model_copy(update={"agent": agent}), llm)
    assert result.answer.refusal_reason == "invalid_model_output"
    assert result.model_calls == 1
    assert root_of(spans).attributes["copilot.model_calls"] == 2


def test_root_ends_before_the_servers_close(settings, monkeypatch, spans):
    events = []
    use_box(monkeypatch, Box(), events, spans)
    ask(settings, FakeLlm(8, [answer_reply(REFUSED)]))
    [finished_at_close] = events
    assert "invoke_agent" in finished_at_close


def test_result_is_handed_over_after_the_root_ends_and_before_the_servers_close(
    settings, monkeypatch, spans
):
    events = []
    use_box(monkeypatch, Box(), events, spans)

    def on_result(result):
        events.append((result, root_of(spans).name, result.trace_id))

    returned = ask(settings, FakeLlm(8, [answer_reply(REFUSED)]), on_result=on_result)
    [handed_over, at_close] = events
    assert handed_over == (returned, "invoke_agent", returned.trace_id)
    assert "invoke_agent" in at_close


def test_error_in_the_result_callback_still_closes_the_servers(settings, monkeypatch, spans):
    events = []
    use_box(monkeypatch, Box(), events, spans)

    def on_result(result):
        raise OSError("stdout is gone")

    with pytest.raises(OSError, match="stdout is gone"):
        ask(settings, FakeLlm(8, [answer_reply(REFUSED)]), on_result=on_result)
    assert len(events) == 1
    assert root_of(spans).status.status_code is not StatusCode.ERROR


def test_result_has_the_trace_id(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    result = ask(settings, FakeLlm(8, [answer_reply(REFUSED)]))
    assert result.trace_id == f"{root_of(spans).context.trace_id:032x}"


def test_result_has_no_trace_id_when_tracing_is_off(settings, monkeypatch, fresh_tracing):
    use_box(monkeypatch, Box())
    assert ask(settings, FakeLlm(8, [answer_reply(REFUSED)])).trace_id is None


def test_rejected_arguments_make_no_span(settings, spans):
    with pytest.raises(ValueError):
        ask(settings, FakeLlm(8), servers=["nope"])
    assert spans.get_finished_spans() == ()


# --- tool spans


def test_tool_span_describes_the_call(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    ask(settings, FakeLlm(8, [tool_reply(metric(), runbook()), answer_reply(REFUSED)]))
    [span] = named(spans, "execute_tool query_metrics")
    ours = {k: v for k, v in span.attributes.items() if k.startswith(("gen_ai.", "copilot."))}
    assert ours == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "query_metrics",
        "gen_ai.tool.call.id": "c1",
        "gen_ai.tool.call.arguments": '{"query": "q1"}',
        "gen_ai.tool.call.result": METRIC,
        "copilot.tool.server": "telemetry",
        "copilot.tool.result_chars": len(METRIC),
        "copilot.tool.truncated": False,
        "copilot.tool.cite": "query_metrics#1",
    }
    assert span.attributes["langfuse.observation.type"] == "tool"
    assert span.status.status_code is not StatusCode.ERROR
    [search] = named(spans, "execute_tool search_runbooks")
    assert "copilot.tool.cite" not in search.attributes


def test_cut_result_is_flagged_and_recorded_as_the_model_sees_it(settings, monkeypatch, spans):
    cap = settings.agent.max_tool_result_chars
    use_box(monkeypatch, Box(query_metrics=ToolOutcome("y" * (cap + 1), False)))
    ask(settings, FakeLlm(8, [tool_reply(metric()), answer_reply(REFUSED)]))
    [span] = named(spans, "execute_tool query_metrics")
    assert span.attributes["copilot.tool.truncated"] is True
    assert "characters left out" in span.attributes["gen_ai.tool.call.result"]
    size = len(span.attributes["gen_ai.tool.call.result"])
    assert span.attributes["copilot.tool.result_chars"] == size <= cap


def test_tool_error_marks_the_span_and_not_the_run(settings, monkeypatch, spans):
    use_box(monkeypatch, Box(query_metrics=ToolOutcome("bad promql", True)))
    ask(settings, FakeLlm(8, [tool_reply(metric()), answer_reply(REFUSED)]))
    [span] = named(spans, "execute_tool query_metrics")
    assert span.attributes["error.type"] == "tool_error"
    assert span.status.status_code is StatusCode.ERROR
    assert "copilot.tool.cite" not in span.attributes
    assert root_of(spans).status.status_code is not StatusCode.ERROR


def test_unknown_tool_has_no_server(settings, monkeypatch, spans):
    use_box(monkeypatch, Box(drop_tables=ToolOutcome("unknown tool", True)))
    ask(settings, FakeLlm(8, [tool_reply(("c1", "drop_tables", {})), answer_reply(REFUSED)]))
    [span] = named(spans, "execute_tool drop_tables")
    assert "copilot.tool.server" not in span.attributes


def test_repeated_calls_and_calls_after_the_end_get_a_skipped_span(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    replies = [tool_reply(metric()), tool_reply(metric()), tool_reply(metric(), runbook())]
    result = ask(settings, FakeLlm(8, [*replies, answer_reply(REFUSED)]))
    calls = named(spans, "execute_tool query_metrics")
    assert [s.attributes.get("copilot.tool.skipped") for s in calls] == [None, True, True]
    assert "identical call" in calls[1].attributes["gen_ai.tool.call.result"]
    assert len(named(spans, "MCP send tools/call query_metrics")) == 1
    [after_end] = named(spans, "execute_tool search_runbooks")
    text = "not executed: the run ended"
    ours = {k: v for k, v in after_end.attributes.items() if k.startswith(("gen_ai.", "copilot."))}
    assert ours == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "search_runbooks",
        "gen_ai.tool.call.id": "r1",
        "gen_ai.tool.call.arguments": '{"query": "q1"}',
        "gen_ai.tool.call.result": text,
        "copilot.tool.server": "runbook_search",
        "copilot.tool.result_chars": len(text),
        "copilot.tool.truncated": False,
        "copilot.tool.skipped": True,
    }
    assert after_end.attributes.keys() == calls[2].attributes.keys()
    assert after_end.status.status_code is not StatusCode.ERROR
    assert named(spans, "MCP send tools/call search_runbooks") == []
    assert [s.tool for s in result.steps] == ["query_metrics"] * 3


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]"])
def test_malformed_call_gets_a_flagged_span(settings, monkeypatch, spans, arguments):
    use_box(monkeypatch, Box())
    ask(settings, FakeLlm(8, [raw_call(arguments), answer_reply(REFUSED)]))
    [span] = named(spans, "execute_tool query_metrics")
    assert span.attributes["copilot.tool.malformed"] is True
    assert span.attributes["gen_ai.tool.call.arguments"] == arguments
    assert "JSON object" in span.attributes["gen_ai.tool.call.result"]
    assert span.status.status_code is StatusCode.ERROR


# --- prompt characters


class RecordingLlm(FakeLlm):
    def __init__(self, *args):
        super().__init__(*args)
        self.chars = []

    def chat_with_tools(self, messages, tools, response_model, prompt_chars=None):
        self.chars.append(prompt_chars)
        return super().chat_with_tools(messages, tools, response_model, prompt_chars)


def message_chars(message):
    calls = message.get("tool_calls") or []
    return len(message["content"] or "") + sum(
        len(c["function"]["name"]) + len(c["function"]["arguments"]) for c in calls
    )


def test_prompt_chars_count_every_message_once(settings, monkeypatch):
    use_box(monkeypatch, Box())
    llm = RecordingLlm(
        8,
        [
            tool_reply(runbook(), metric()),
            raw_call("{not json"),
            tool_reply(metric()),
            tool_reply(metric(), runbook(2)),
            answer_reply(REFUSED),
        ],
    )
    assert ask(settings, llm).stop_reason == "repeat"
    assert len(llm.chars) == 5
    for (messages, _), chars in zip(llm.tool_calls_seen, llm.chars, strict=True):
        assert sum(chars.values()) == sum(message_chars(m) for m in messages)
    assert set(llm.chars[0]) == {"system", "question"}

    messages, chars = llm.tool_calls_seen[-1][0], llm.chars[-1]
    runbook_ids = {"r1", "r2"}
    tools = [m for m in messages if m["role"] == "tool"]
    assert chars == {
        "system": len(messages[0]["content"]),
        "question": len(QUESTION) + len(FINAL_REQUEST),
        "assistant": sum(message_chars(m) for m in messages if m["role"] == "assistant"),
        "runbook": sum(message_chars(m) for m in tools if m["tool_call_id"] in runbook_ids),
        "telemetry": sum(message_chars(m) for m in tools if m["tool_call_id"] not in runbook_ids),
    }


# --- the step log


def test_step_log_does_not_depend_on_tracing(settings, monkeypatch, fresh_tracing, caplog):
    use_box(monkeypatch, Box())
    replies = [tool_reply(metric()), answer_reply(REFUSED)]
    with caplog.at_level(logging.INFO, logger="agent.steps"):
        ask(settings, FakeLlm(8, replies))
        assert [r.name for r in caplog.records].count("agent.steps") == 2
        caplog.clear()
        assert tracing.configure_tracing("t", {}, exporter=InMemorySpanExporter())
        ask(settings, FakeLlm(8, replies))
        assert [r.name for r in caplog.records].count("agent.steps") == 2


# --- failures, through the real MCP client


def ghost(settings):
    server = McpServerSettings(name="ghost", transport="stdio", command="definitely-not-a-command")
    return settings.model_copy(update={"mcp_servers": (server,)})


def test_failed_connection_is_an_error_on_the_root(settings, spans):
    with pytest.raises(McpConnectError, match="ghost"):
        ask(ghost(settings), FakeLlm(8), env={})
    root = root_of(spans)
    assert root.status.status_code is StatusCode.ERROR
    assert root.attributes["error.type"] == root.status.description == "McpConnectError"


def test_cli_message_for_a_failed_connection_is_the_same_with_tracing(
    settings, monkeypatch, fresh_tracing, capsys
):
    monkeypatch.setattr(cli, "load_settings", lambda env: ghost(settings))
    assert cli.main([QUESTION], env={}) == 1
    untraced = capsys.readouterr()
    exporter = InMemorySpanExporter()
    assert tracing.configure_tracing("t", {}, exporter=exporter)
    assert cli.main([QUESTION], env={}) == 1
    assert capsys.readouterr() == untraced
    assert "ghost" in untraced.err
    assert root_of(exporter).status.status_code is StatusCode.ERROR


def test_failure_during_a_run_reaches_the_caller_unwrapped(settings, spans):
    server = McpServerSettings(
        name="stub",
        transport="stdio",
        command=sys.executable,
        args=(str(ROOT / "tests" / "unit" / "stub_runbook_server.py"),),
        forward_env=("PYTHONPATH",),
    )
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests" / "unit")]),
    }
    stubbed = settings.model_copy(update={"mcp_servers": (server,)})
    with pytest.raises(RuntimeError, match="secret detail"):
        ask(stubbed, FakeLlm(8, [RuntimeError("secret detail")]), env=env)
    root = root_of(spans)
    assert root.attributes["error.type"] == root.status.description == "RuntimeError"
    assert "secret detail" not in str(root.attributes)
    parents = {s.name: s.parent.span_id for s in spans.get_finished_spans() if s.parent}
    assert parents["MCP send initialize"] == root.context.span_id


# --- the CLI


def result(trace_id=None):
    return AgentResult(
        answer=refusal("no_valid_citation"), stop_reason="answered", trace_id=trace_id
    )


@pytest.mark.parametrize("trace_id", [None, "ab" * 16])
def test_cli_prints_the_trace_id_last_and_only_when_there_is_one(
    monkeypatch, capsys, full_env, trace_id
):
    async def fake(*a, on_result, **k):
        on_result(result(trace_id))
        return result(trace_id)

    monkeypatch.setattr(cli, "run_question", fake)
    assert cli.main(["q"], env=full_env) == 0
    out = capsys.readouterr().out
    if trace_id:
        assert out.splitlines()[-1] == f"trace: {trace_id}"
    else:
        assert "trace:" not in out and out.splitlines()[-1].startswith("stop: answered")


def buffered_stdout(monkeypatch, encoding="utf-8"):
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding=encoding))
    return written


def test_cli_answer_is_out_before_the_servers_close(monkeypatch, fresh_tracing, full_env):
    written = buffered_stdout(monkeypatch)
    at_close = []

    @asynccontextmanager
    async def fake_open(*_):
        yield Box()
        at_close.append(written.getvalue().decode())

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)
    monkeypatch.setattr(run_mod, "build_agent_llm", lambda s: real_llm(answer_reply(REFUSED)))
    assert cli.main([QUESTION], env=full_env) == 0
    sys.stdout.flush()
    assert "No evidence." in at_close[0] and "stop: answered" in at_close[0]
    assert at_close == [written.getvalue().decode()]


def test_cli_output_error_is_not_reported_as_a_bad_argument(monkeypatch, fresh_tracing, full_env):
    # UnicodeEncodeError is a ValueError, and a ValueError from the run means exit code 2.
    buffered_stdout(monkeypatch, "ascii")
    use_box(monkeypatch, Box())
    reply = answer_reply(REFUSED.model_copy(update={"answer": "caf\u00e9"}))
    monkeypatch.setattr(run_mod, "build_agent_llm", lambda s: real_llm(reply))
    with pytest.raises(UnicodeEncodeError):
        cli.main([QUESTION], env=full_env)


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        (result(), 0),
        (ValueError("unknown MCP server"), 2),
        (McpConnectError("could not connect"), 1),
        (RuntimeError("x"), 1),
        (KeyboardInterrupt(), None),
    ],
)
def test_cli_configures_tracing_then_flushes_on_every_way_out(monkeypatch, full_env, outcome, code):
    events = []

    async def fake(*a, **k):
        events.append("run")
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(cli, "configure_tracing", lambda name, env: events.append((name, env)))
    monkeypatch.setattr(cli, "flush_tracing", lambda timeout: events.append(timeout))
    monkeypatch.setattr(cli, "run_question", fake)
    if code is None:
        with pytest.raises(KeyboardInterrupt):
            cli.main(["q"], env=full_env)
    else:
        assert cli.main(["q"], env=full_env) == code
    assert events == [("runbook-copilot-agent", full_env), "run", 5.0]


@pytest.fixture
def interrupts():
    # A shell starts background jobs with SIGINT ignored, and then Python installs no handler.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def test_ctrl_c_during_a_run_still_sends_the_finished_spans(
    monkeypatch, fresh_tracing, full_env, interrupts
):
    class InterruptedBox(Box):
        async def call(self, name, arguments):
            signal.raise_signal(signal.SIGINT)
            with anyio.fail_after(10):
                await anyio.sleep_forever()

    exporter = InMemorySpanExporter()
    monkeypatch.setattr(tracing, "_otlp_exporter", lambda endpoint, headers: exporter)
    # Only the flush can send within this test.
    monkeypatch.setattr(tracing, "_BATCH_DELAY_MS", 600_000)
    use_box(monkeypatch, InterruptedBox())
    monkeypatch.setattr(run_mod, "build_agent_llm", lambda s: real_llm(tool_reply(metric())))
    env = {**full_env, ENDPOINT: "http://127.0.0.1:9/v1/traces", "SERVICE_VERSION": "t"}
    with pytest.raises(KeyboardInterrupt):
        cli.main([QUESTION], env=env)
    assert {s.name for s in exporter.get_finished_spans()} == {
        "invoke_agent",
        "MCP send initialize",
        "chat chat-dep",
        "execute_tool query_metrics",
    }
    assert root_of(exporter).attributes["error.type"] == "CancelledError"


def test_arguments_on_the_span_are_the_raw_text_of_the_model(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    raw = '{"query":   "q1"}'
    ask(settings, FakeLlm(8, [raw_call(raw), answer_reply(REFUSED)]))
    [span] = named(spans, "execute_tool query_metrics")
    assert span.attributes["gen_ai.tool.call.arguments"] == raw
    assert json.loads(raw) and "copilot.tool.malformed" not in span.attributes


def test_answered_root_has_the_checked_citations_and_no_refusal_reason(
    settings, monkeypatch, spans
):
    use_box(monkeypatch, Box())
    ask(settings, real_llm(tool_reply(metric()), answer_reply(CITED)))
    root = root_of(spans).attributes
    assert json.loads(root["copilot.citations"]) == [
        {"chunk_id": "query_metrics#1", "quote": "rose from 0.2 s"}
    ]
    assert "copilot.refusal_reason" not in root


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (answer_reply(REFUSED), "model_refused"),
        (answer_reply(CITED), "no_valid_citation"),
        (ModelOutputError("bad"), "invalid_model_output"),
    ],
)
def test_refused_root_has_the_reason_and_no_citations(settings, monkeypatch, spans, reply, reason):
    use_box(monkeypatch, Box())
    ask(settings, FakeLlm(8, [reply]))
    root = root_of(spans).attributes
    assert root["copilot.refusal_reason"] == reason
    assert root["copilot.citations"] == "[]"


def test_rejected_citation_is_not_on_the_agent_root(settings, monkeypatch, spans):
    use_box(monkeypatch, Box())
    mixed = ModelAnswer(
        answerable=True,
        answer="Latency is up.",
        citations=[
            Citation(chunk_id="query_metrics#1", quote="rose from 0.2 s"),
            Citation(chunk_id="query_metrics#1", quote="never said"),
        ],
    )
    ask(settings, real_llm(tool_reply(metric()), answer_reply(mixed)))
    cited = json.loads(root_of(spans).attributes["copilot.citations"])
    assert cited == [{"chunk_id": "query_metrics#1", "quote": "rose from 0.2 s"}]
