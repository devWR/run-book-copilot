import asyncio
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import anyio
import pytest
from opentelemetry import baggage, trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from otlp_collector import Collector

from core import tracing
from core.tracing import (
    ExperimentItem,
    TracingConfigError,
    add_run_tokens,
    configure_tracing,
    current_trace_id,
    estimate_tokens,
    experiment_item,
    export_failed,
    flush_tracing,
    messages_json,
    otlp_target,
    question_span,
    service_version,
    set_output,
    span,
    tracing_enabled,
    untraced,
)

ENDPOINT = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
HEADERS = "OTEL_EXPORTER_OTLP_TRACES_HEADERS"
SECRET = "sk-lf-very-secret"
CLOSED_PORT = {ENDPOINT: "http://127.0.0.1:9/v1/traces", "SERVICE_VERSION": "v1"}


def finished(exporter: InMemorySpanExporter) -> dict:
    return {s.name: s for s in exporter.get_finished_spans()}


def exporter_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("OtelBatch")]


# Turning tracing on


def test_no_endpoint_leaves_tracing_off(fresh_tracing: None) -> None:
    before = exporter_threads()

    assert configure_tracing("svc", {}) is False

    assert tracing_enabled() is False
    assert exporter_threads() == before
    with question_span("q", "agent", "why?") as root, span("child", "tool") as child:
        set_output(root, "answer")
        add_run_tokens({"system": 1})
        assert not root.is_recording()
        assert not child.is_recording()
        assert current_trace_id() is None
        assert not baggage.get_all()
    assert flush_tracing(0.1) is True


def test_endpoint_turns_tracing_on_with_one_exporter_thread(fresh_tracing: None) -> None:
    before = len(exporter_threads())
    assert configure_tracing("svc", CLOSED_PORT) is True
    assert tracing_enabled() is True
    assert len(exporter_threads()) == before + 1


@pytest.mark.parametrize("value", ["true", " TRUE "])
@pytest.mark.parametrize("only_in_process", [False, True])
def test_disabled_sdk_leaves_tracing_off(
    fresh_tracing: None, monkeypatch: pytest.MonkeyPatch, value: str, only_in_process: bool
) -> None:
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    env = dict(CLOSED_PORT)
    if only_in_process:
        monkeypatch.setenv("OTEL_SDK_DISABLED", value)
    else:
        env["OTEL_SDK_DISABLED"] = value
    assert configure_tracing("svc", env) is False
    assert tracing_enabled() is False


def test_second_configure_call_keeps_the_first_setup(spans: InMemorySpanExporter) -> None:
    before = exporter_threads()
    assert configure_tracing("other", CLOSED_PORT) is True
    assert exporter_threads() == before
    with span("s", "span"):
        pass
    assert finished(spans)["s"].resource.attributes["service.name"] == "test-service"


@pytest.mark.parametrize(
    "value",
    [
        SECRET,
        f"Authorization {SECRET}",
        f"=Bearer {SECRET}",
        f"x-ok=1,{SECRET}",
        f"bad name={SECRET}",
        f"Authorization=Bearer {SECRET}%0A",
        f"Authorization=Bearer {SECRET}%C5%82",
    ],
)
def test_malformed_headers_turn_tracing_off_without_showing_the_value(
    fresh_tracing: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    value: str,
) -> None:
    monkeypatch.setenv(HEADERS, value)
    assert configure_tracing("svc", {**CLOSED_PORT, HEADERS: value}) is False
    assert tracing_enabled() is False
    assert HEADERS in caplog.text
    assert SECRET not in caplog.text


def test_template_placeholder_in_a_header_leaves_tracing_off(
    fresh_tracing: None, caplog: pytest.LogCaptureFixture
) -> None:
    headers = "Authorization=Bearer%20<secret-key>,langfuse-project-id=<project-id>"

    assert configure_tracing("svc", {**CLOSED_PORT, HEADERS: headers}) is False

    assert HEADERS in caplog.text
    assert "placeholder" in caplog.text


def test_failed_export_does_not_log_the_url(
    fresh_tracing: None, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    env = {**CLOSED_PORT, ENDPOINT: f"{CLOSED_PORT[ENDPOINT]}?key={SECRET}"}
    assert configure_tracing("svc", env) is True
    with span("child", "tool"):
        pass

    flush_tracing(0.5)

    logged = [r for r in caplog.records if r.name.startswith("opentelemetry.exporter")]
    assert any("ConnectionError" in r.getMessage() for r in logged)
    assert SECRET not in caplog.text


@pytest.mark.parametrize("authorization", ["Bearer%20key", "Bearer key"])
def test_header_value_may_be_percent_encoded(
    fresh_tracing: None, collector: Collector, authorization: str
) -> None:
    headers = f"Authorization={authorization}, langfuse-project-id=p1,x-pad=YQ=="
    env = {ENDPOINT: collector.url, HEADERS: headers, "SERVICE_VERSION": "v1"}
    assert configure_tracing("svc", env) is True
    with span("s", "span"):
        pass
    assert flush_tracing(5) is True

    [(path, sent, _)] = collector.requests
    assert path == "/v1/traces"
    assert sent["authorization"] == "Bearer key"
    assert sent["langfuse-project-id"] == "p1"
    assert sent["x-pad"] == "YQ=="


def test_header_that_only_opentelemetry_rejects_is_not_logged(
    fresh_tracing: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The exporter also reads the variable itself, and logs entries with a semicolon in full.
    value = f"Authorization=Bearer {SECRET};x"
    monkeypatch.setenv(HEADERS, value)
    assert configure_tracing("svc", {**CLOSED_PORT, HEADERS: value}) is True
    assert SECRET not in caplog.text
    logging.getLogger("opentelemetry.util.re").warning("still works")
    assert "still works" in caplog.text


@pytest.mark.parametrize("own_headers", ["", "x-own=1"])
@pytest.mark.parametrize(
    "generic", [f"authorization=Bearer%20{SECRET}", f"authorization=Bearer%20{SECRET}%0Ax"]
)
def test_generic_otlp_headers_are_not_used(
    fresh_tracing: None,
    collector: Collector,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    own_headers: str,
    generic: str,
) -> None:
    # That variable belongs to the demo system, which may share the shell.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", generic)
    monkeypatch.setenv(HEADERS, own_headers)
    env = {ENDPOINT: collector.url, HEADERS: own_headers, "SERVICE_VERSION": "v1"}
    assert configure_tracing("svc", env) is True
    with span("s", "span"):
        pass
    assert flush_tracing(5) is True

    [(_, sent, _)] = collector.requests
    assert "authorization" not in sent
    assert sent.get("x-own") == ("1" if own_headers else None)
    assert SECRET not in caplog.text
    assert os.environ["OTEL_EXPORTER_OTLP_HEADERS"] == generic
    assert os.environ[HEADERS] == own_headers


@pytest.mark.parametrize("value", ["Prod!", "Prod", "a" * 41, "dev\n"])
def test_invalid_environment_turns_tracing_off(
    fresh_tracing: None, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    assert configure_tracing("svc", {**CLOSED_PORT, "DEPLOYMENT_ENVIRONMENT": value}) is False
    assert "DEPLOYMENT_ENVIRONMENT" in caplog.text
    assert value not in caplog.text


@pytest.mark.parametrize(
    "value",
    [
        "cloud.example.com/v1/traces",
        "ftp://host/x",
        "http://",
        "http://[",
        f"http://127.0.0.1:99999/v1/{SECRET}",
        f"http://user:{SECRET}@host:notaport/v1",
        f"http://ho st/v1/{SECRET}",
        f"http://ho\tst/v1/{SECRET}",
        f"http://ho\\st/v1/{SECRET}",
        f"http://user:{SECRET}\\@host/v1",
        f"http://a..b/v1/{SECRET}",
        f"http://{'a' * 64}.example.com/v1/{SECRET}",
        f"http://[v1.x]/v1/{SECRET}",
        f"http://[::1]x/v1/{SECRET}",
    ],
)
def test_invalid_endpoint_turns_tracing_off(
    fresh_tracing: None, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    assert configure_tracing("svc", {ENDPOINT: value}) is False
    assert ENDPOINT in caplog.text
    assert value not in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize(
    "value",
    ["http://localhost:3000/x", "https://my_host.example.com./x", "http://[::1]:4318/x"],
)
def test_valid_endpoint_forms_are_accepted(fresh_tracing: None, value: str) -> None:
    assert configure_tracing("svc", {ENDPOINT: value, "SERVICE_VERSION": "v1"}) is True


def test_invalid_sdk_setting_does_not_stop_the_app(
    fresh_tracing: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "wrong-value")
    assert configure_tracing("svc", CLOSED_PORT) is False
    assert tracing_enabled() is False
    assert "ValueError" in caplog.text
    assert "wrong-value" not in caplog.text


# Version


def fake_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    git = tmp_path / "git"
    git.write_text(f"#!/bin/sh\n{script}\n")
    git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def exported_version(exporter: InMemorySpanExporter, env: dict[str, str]) -> object:
    assert configure_tracing("svc", env, exporter=exporter)
    with span("s", "span"):
        pass
    exported = finished(exporter)["s"]
    assert (
        exported.resource.attributes["service.version"] == exported.attributes["langfuse.version"]
    )
    return exported.attributes["langfuse.version"]


def test_version_comes_from_the_environment_first(fresh_tracing: None) -> None:
    assert exported_version(InMemorySpanExporter(), {"SERVICE_VERSION": "1.2.3"}) == "1.2.3"


def test_version_defaults_to_the_git_commit(
    fresh_tracing: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    commit = subprocess.run(
        ["git", "-C", str(Path(tracing.__file__).parent), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    version = exported_version(InMemorySpanExporter(), {})
    assert re.fullmatch(rf"{commit}(-dirty)?", str(version))


def test_version_marks_uncommitted_changes(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        no_signing = ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
        subprocess.run(
            ["git", "-C", str(tmp_path), *identity, *no_signing, *args],
            check=True,
            capture_output=True,
        )

    git("init")
    (tmp_path / "f").write_text("1")
    git("add", "f")
    git("commit", "-m", "x")
    git("-c", "tag.gpgsign=false", "tag", "-a", "v9", "-m", "x")
    clean = tracing._git_version(tmp_path)
    (tmp_path / "f").write_text("2")

    assert re.fullmatch("[0-9a-f]{7,}", clean)
    assert tracing._git_version(tmp_path) == f"{clean}-dirty"


def test_version_is_unknown_without_git(
    fresh_tracing: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert exported_version(InMemorySpanExporter(), {}) == "unknown"


def test_version_is_unknown_when_git_fails(
    fresh_tracing: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_git(tmp_path, monkeypatch, "exit 128")
    assert exported_version(InMemorySpanExporter(), {}) == "unknown"


def test_git_gets_only_path_and_home(
    fresh_tracing: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Names only these variables, so a failure cannot print the developer's real environment.
    leaks = "".join(f"${{{name}:+ {name}}}" for name in ("AZURE_OPENAI_API_KEY", HEADERS, "OTHER"))
    fake_git(tmp_path, monkeypatch, f'echo "home=${{HOME-unset}}{leaks}"')
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", SECRET)
    monkeypatch.setenv(HEADERS, f"Authorization=Bearer {SECRET}")
    monkeypatch.setenv("OTHER", "x")
    assert tracing._git_version(tmp_path) == f"home={tmp_path}"

    monkeypatch.delenv("HOME")
    assert tracing._git_version(tmp_path) == "home=unset"


def test_slow_git_does_not_hang_startup(
    fresh_tracing: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_git(tmp_path, monkeypatch, "exec sleep 5")
    monkeypatch.setattr(tracing, "_GIT_TIMEOUT_S", 0.1)
    start = time.monotonic()
    assert exported_version(InMemorySpanExporter(), {}) == "unknown"
    assert time.monotonic() - start < 2


# Attributes


def test_every_span_has_session_version_and_environment(spans: InMemorySpanExporter) -> None:
    with question_span("root", "agent", "why?"), span("child", "tool"):
        with trace.get_tracer("mcp-python-sdk").start_as_current_span("plain"):
            pass

    exported = finished(spans)
    assert exported.keys() == {"root", "child", "plain"}
    session = exported["root"].attributes["session.id"]
    assert session
    for s in exported.values():
        assert s.attributes["session.id"] == session
        assert s.attributes["langfuse.version"] == "test-version"
        assert s.attributes["deployment.environment.name"] == "test"
        assert s.context.trace_id == exported["root"].context.trace_id
    assert exported["root"].attributes["langfuse.observation.type"] == "agent"
    assert exported["child"].attributes["langfuse.observation.type"] == "tool"


def test_session_is_copied_from_a_parent_that_got_it_from_baggage(
    spans: InMemorySpanExporter,
) -> None:
    # The mcp package starts its server span this way: the baggage never becomes current.
    incoming = baggage.set_baggage("session.id", "s-1", Context())
    with trace.get_tracer("mcp-python-sdk").start_as_current_span("server", context=incoming):
        assert baggage.get_baggage("session.id") is None
        with span("child", "retriever"), span("grandchild", "embedding"):
            pass

    assert {s.attributes["session.id"] for s in spans.get_finished_spans()} == {"s-1"}
    assert len(spans.get_finished_spans()) == 3


# Entry point and experiment on every span

ITEM = ExperimentItem("exp-1", "gate run", "ds-1", "item-1")
EXPERIMENT_NAMES = (
    "langfuse.experiment.id",
    "langfuse.experiment.name",
    "langfuse.experiment.dataset.id",
    "langfuse.experiment.item.id",
)


def test_every_span_has_the_entry_point_name(spans: InMemorySpanExporter) -> None:
    with question_span("chat_request", "agent", "why?"), span("child", "tool"):
        pass
    assert {s.attributes["langfuse.trace.name"] for s in spans.get_finished_spans()} == {
        "chat_request"
    }
    assert len(spans.get_finished_spans()) == 2


def test_experiment_values_are_on_every_span(spans: InMemorySpanExporter) -> None:
    with experiment_item(ITEM), question_span("root", "agent", "why?"), span("child", "tool"):
        pass

    exported = finished(spans)
    root_id = f"{exported['root'].context.span_id:016x}"
    for s in exported.values():
        assert [s.attributes[n] for n in EXPERIMENT_NAMES] == [
            "exp-1",
            "gate run",
            "ds-1",
            "item-1",
        ]
        assert s.attributes["langfuse.experiment.item.root_observation_id"] == root_id


def test_expected_output_and_metadata_are_only_on_the_root(spans: InMemorySpanExporter) -> None:
    item = ExperimentItem("e", "n", "d", "i", expected_output='a "b"', metadata={"fault": "3"})
    with experiment_item(item), question_span("root", "agent", "why?"), span("child", "tool"):
        pass
    bare = ExperimentItem("e", "n", "d", "i")
    with experiment_item(bare), question_span("bare", "agent", "why?"):
        pass

    exported = finished(spans)
    assert exported["root"].attributes["langfuse.experiment.item.expected_output"] == json.dumps(
        'a "b"'
    )
    assert exported["root"].attributes["langfuse.experiment.item.metadata.fault"] == "3"
    assert not [
        k for k in exported["child"].attributes if "expected_output" in k or "metadata" in k
    ]
    assert not [k for k in exported["bare"].attributes if "expected_output" in k or "metadata" in k]


def test_item_gets_the_trace_id_even_when_the_question_fails(spans: InMemorySpanExporter) -> None:
    item = ExperimentItem("e", "n", "d", "i")
    with pytest.raises(ValueError), experiment_item(item), question_span("root", "agent", "q"):
        raise ValueError(SECRET)
    assert item.trace_id == f"{finished(spans)['root'].context.trace_id:032x}"
    assert item.observation_id == f"{finished(spans)['root'].context.span_id:016x}"


def test_item_reaches_a_question_inside_anyio_run(spans: InMemorySpanExporter) -> None:
    async def scenario() -> None:
        with question_span("root", "agent", "why?"):
            pass

    # Not the shared ITEM, which keeps the ids that other tests gave it.
    item = ExperimentItem("exp-1", "gate run", "ds-1", "item-1")
    with experiment_item(item):
        anyio.run(scenario)
    root = finished(spans)["root"]
    assert root.attributes["langfuse.experiment.item.id"] == "item-1"
    assert item.trace_id == f"{root.context.trace_id:032x}"


def test_question_after_the_item_has_no_experiment_values(spans: InMemorySpanExporter) -> None:
    with experiment_item(ITEM):
        pass
    with question_span("root", "agent", "why?"):
        pass
    assert not [k for k in finished(spans)["root"].attributes if k.startswith("langfuse.exper")]


def test_unknown_baggage_is_not_copied(spans: InMemorySpanExporter) -> None:
    incoming = baggage.set_baggage("evil", "1", Context())
    with trace.get_tracer("mcp-python-sdk").start_as_current_span("server", context=incoming):
        with span("child", "tool"):
            pass
    assert all("evil" not in s.attributes for s in spans.get_finished_spans())


def test_copied_values_survive_a_parent_that_got_them_from_baggage(
    spans: InMemorySpanExporter,
) -> None:
    incoming = baggage.set_baggage("langfuse.experiment.id", "e-1", Context())
    with trace.get_tracer("mcp-python-sdk").start_as_current_span("server", context=incoming):
        with span("child", "tool"):
            pass
    assert {s.attributes["langfuse.experiment.id"] for s in spans.get_finished_spans()} == {"e-1"}


def test_untraced_hides_spans_also_in_a_worker_thread(spans: InMemorySpanExporter) -> None:
    def open_span() -> None:
        with span("in thread", "tool"):
            pass

    async def in_thread() -> None:
        await asyncio.to_thread(open_span)

    with untraced():
        with span("direct", "tool") as direct:
            assert not direct.is_recording()
            with span("nested", "tool"):
                pass
        asyncio.run(in_thread())
    assert spans.get_finished_spans() == ()
    with span("after", "tool"):
        pass
    assert list(finished(spans)) == ["after"]


def test_untraced_and_experiment_item_do_nothing_when_tracing_is_off(fresh_tracing: None) -> None:
    item = ExperimentItem("e", "n", "d", "i")
    with untraced(), experiment_item(item) as same, question_span("q", "agent", "why?"):
        assert same is item
        assert trace.get_current_span() is trace.INVALID_SPAN
        assert not baggage.get_all()
    assert item.trace_id is None


def test_spans_of_the_mcp_package_are_captured(spans: InMemorySpanExporter) -> None:
    from mcp.shared._otel import send_span

    with question_span("root", "agent", "why?"):
        with send_span("tools/call", {"name": "t"}) as sent:
            assert "session.id=" in sent.trace_context()["baggage"]
    assert "MCP send tools/call t" in finished(spans)


def test_error_text_of_other_packages_is_not_exported(spans: InMemorySpanExporter) -> None:
    tracer = trace.get_tracer("mcp-python-sdk")
    with pytest.raises(RuntimeError), tracer.start_as_current_span("raised"):
        raise RuntimeError(SECRET)
    with tracer.start_as_current_span("returned") as current:
        current.set_attribute("error.type", "-32603")
        current.set_status(StatusCode.ERROR, SECRET)

    raised, returned = finished(spans)["raised"], finished(spans)["returned"]
    assert raised.status.status_code is returned.status.status_code is StatusCode.ERROR
    assert raised.status.description == "RuntimeError"
    assert returned.status.description == "-32603"
    assert raised.events[0].attributes["exception.type"] == "RuntimeError"
    assert SECRET not in raised.to_json() + returned.to_json()


def test_span_keeps_the_given_attributes(spans: InMemorySpanExporter) -> None:
    with span("s", "tool", {"gen_ai.tool.name": "query_logs"}) as s:
        s.set_attribute("copilot.size", 3)
    attributes = finished(spans)["s"].attributes
    assert attributes["gen_ai.tool.name"] == "query_logs"
    assert attributes["copilot.size"] == 3


def test_question_span_is_a_new_root_with_its_own_session(spans: InMemorySpanExporter) -> None:
    with question_span("outer", "agent", "a"), question_span("inner", "agent", "b"):
        pass
    outer, inner = finished(spans)["outer"], finished(spans)["inner"]
    assert inner.parent is None
    assert inner.context.trace_id != outer.context.trace_id
    assert inner.attributes["session.id"] != outer.attributes["session.id"]


def test_root_has_question_and_answer_as_messages(spans: InMemorySpanExporter) -> None:
    with question_span("root", "chain", "why?") as root:
        set_output(root, "because")
    attributes = finished(spans)["root"].attributes
    assert json.loads(attributes["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": "why?"}]}
    ]
    assert json.loads(attributes["gen_ai.output.messages"]) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "because"}]}
    ]


def test_current_trace_id(spans: InMemorySpanExporter) -> None:
    assert current_trace_id() is None
    with question_span("root", "agent", "why?"):
        trace_id = current_trace_id()
    assert trace_id == f"{finished(spans)['root'].context.trace_id:032x}"


# Errors


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, asyncio.CancelledError])
def test_exception_records_only_its_type(
    spans: InMemorySpanExporter, error: type[BaseException]
) -> None:
    with pytest.raises(error, match=SECRET):
        with question_span("root", "agent", "why?"), span("child", "tool"):
            add_run_tokens({"system": 2})
            raise error(SECRET)

    exported = finished(spans)
    assert exported.keys() == {"root", "child"}
    for s in exported.values():
        assert s.status.status_code is StatusCode.ERROR
        assert s.attributes["error.type"] == error.__name__
        assert not s.events
        assert SECRET not in s.to_json()
    assert exported["root"].attributes["copilot.prompt_tokens_est.system"] == 2


# Servers


def test_without_roots_only_spans_with_a_sampled_parent_are_recorded(fresh_tracing: None) -> None:
    exporter = InMemorySpanExporter()
    env = {"SERVICE_VERSION": "v1"}
    assert configure_tracing("server", env, trace_roots=False, exporter=exporter)

    def call(flags: int) -> None:
        parent = trace.SpanContext(1, 2, is_remote=True, trace_flags=trace.TraceFlags(flags))
        context = trace.set_span_in_context(trace.NonRecordingSpan(parent), Context())
        tracer = trace.get_tracer("mcp-python-sdk")
        with tracer.start_as_current_span("server", context=context), span("child", "tool"):
            pass

    with span("stray", "tool"):
        pass
    call(flags=0)
    assert exporter.get_finished_spans() == ()

    call(flags=1)
    assert finished(exporter).keys() == {"server", "child"}


# Token estimate


def test_estimate_splits_tokens_by_characters() -> None:
    assert estimate_tokens({"system": 100, "runbook": 300}, 40) == {"system": 10, "runbook": 30}


@pytest.mark.parametrize("tokens", [0, 1, 2, 100, 12345])
def test_estimate_adds_up_to_the_input(tokens: int) -> None:
    estimate = estimate_tokens({"a": 1, "b": 1, "c": 1, "d": 0, "e": 97}, tokens)
    assert sum(estimate.values()) == tokens
    assert estimate["d"] == 0


@pytest.mark.parametrize("chars", [{}, {"a": 0, "b": 0}])
def test_estimate_without_characters_is_zero(chars: dict[str, int]) -> None:
    assert estimate_tokens(chars, 40) == dict.fromkeys(chars, 0)


def test_concurrent_questions_keep_separate_totals(spans: InMemorySpanExporter) -> None:
    async def ask(name: str, tokens: int, barrier: asyncio.Barrier) -> None:
        with question_span(name, "agent", "why?"):
            for _ in range(2):
                await barrier.wait()
                # Work in a child task still belongs to the question that started it.
                await asyncio.create_task(asyncio.to_thread(add_run_tokens, {"system": tokens}))
            add_run_tokens({name: 1})

    async def main() -> None:
        barrier = asyncio.Barrier(2)
        await asyncio.gather(ask("a", 1, barrier), ask("b", 10, barrier))

    asyncio.run(main())

    def totals(name: str) -> dict[str, object]:
        prefix = "copilot.prompt_tokens_est."
        attributes = finished(spans)[name].attributes
        return {k.removeprefix(prefix): v for k, v in attributes.items() if k.startswith(prefix)}

    assert totals("a") == {"system": 2, "a": 1}
    assert totals("b") == {"system": 20, "b": 1}


def test_tokens_outside_a_question_are_ignored(spans: InMemorySpanExporter) -> None:
    add_run_tokens({"system": 5})
    with question_span("root", "agent", "why?"):
        pass
    add_run_tokens({"system": 5})
    assert "copilot.prompt_tokens_est.system" not in finished(spans)["root"].attributes


# Messages


def test_messages_follow_the_genai_format() -> None:
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "query_logs", "arguments": '{"service": "orders"}'},
    }
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "zażółć"}]},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "assistant", "content": "looking", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "3 lines"},
    ]
    call_part = {
        "type": "tool_call",
        "id": "c1",
        "name": "query_logs",
        "arguments": '{"service": "orders"}',
    }
    text = messages_json(messages)
    assert json.loads(text) == [
        {"role": "system", "parts": [{"type": "text", "content": "be brief"}]},
        {"role": "user", "parts": [{"type": "text", "content": "zażółć"}]},
        {"role": "assistant", "parts": [call_part]},
        {"role": "assistant", "parts": [{"type": "text", "content": "looking"}, call_part]},
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "c1", "response": "3 lines"}],
        },
    ]
    assert "zażółć" in text


# Export


def test_text_with_a_lone_surrogate_exports(
    fresh_tracing: None, collector: Collector, caplog: pytest.LogCaptureFixture
) -> None:
    bad = "a\ud800b"
    assert configure_tracing("svc", {ENDPOINT: collector.url, "SERVICE_VERSION": "v1"})
    with question_span("root", "agent", bad) as root:
        set_output(root, bad)
        with span(f"tool {bad}", "tool", {"text": bad, "list": [bad, "ok"]}) as s:
            s.set_attribute("later", bad)
            s.add_event("event", {"text": bad})
            s.set_attribute("error.type", bad)
            s.set_status(StatusCode.ERROR)
    assert flush_tracing(5) is True

    [(_, _, message)] = collector.requests
    [tool, sent_root] = message.resource_spans[0].scope_spans[0].spans
    attributes = {a.key: a.value for a in tool.attributes}
    assert tool.name == "tool a?b"
    assert attributes["text"].string_value == "a?b"
    assert [v.string_value for v in attributes["list"].array_value.values] == ["a?b", "ok"]
    assert attributes["later"].string_value == "a?b"
    assert tool.events[0].attributes[0].value.string_value == "a?b"
    assert tool.status.message == "a?b"
    root_attributes = {a.key: a.value.string_value for a in sent_root.attributes}
    assert "a?b" in root_attributes["gen_ai.input.messages"]
    assert "a?b" in root_attributes["gen_ai.output.messages"]
    assert not caplog.records


def test_flush_gives_up_on_a_server_that_never_replies(
    fresh_tracing: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    # Lets the exporter thread stop soon after the test.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "1")
    # Connections wait in the backlog, because nothing accepts them.
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}/v1/traces"
        assert configure_tracing("svc", {ENDPOINT: url, "SERVICE_VERSION": "v1"})
        with span("s", "span"):
            pass
        start = time.monotonic()
        assert flush_tracing(0.5) is False
        assert time.monotonic() - start < 1


# Setup helpers


def test_otlp_target_gives_the_endpoint_and_headers() -> None:
    env = {ENDPOINT: "http://127.0.0.1:4318/v1/traces", HEADERS: "x-key=a%20b"}
    assert otlp_target(env) == ("http://127.0.0.1:4318/v1/traces", {"x-key": "a b"})


def test_otlp_target_without_an_endpoint_names_the_variable() -> None:
    with pytest.raises(TracingConfigError, match=ENDPOINT):
        otlp_target({HEADERS: f"x={SECRET}"})


def test_service_version_prefers_the_environment() -> None:
    assert service_version({"SERVICE_VERSION": "v9"}) == "v9"


class ScriptedExporter(InMemorySpanExporter):
    """Gives each export the next outcome. An exception is raised."""

    def __init__(self, *outcomes: SpanExportResult | Exception) -> None:
        super().__init__()
        self._outcomes = list(outcomes)

    def export(self, spans) -> SpanExportResult:
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_export_has_not_failed_when_tracing_is_off(fresh_tracing: None) -> None:
    assert export_failed() is False


@pytest.mark.parametrize("outcome", [SpanExportResult.FAILURE, RuntimeError(SECRET)])
def test_a_failed_export_is_remembered_after_a_later_success(
    fresh_tracing: None, outcome: SpanExportResult | Exception
) -> None:
    ok = SpanExportResult.SUCCESS
    env = {"SERVICE_VERSION": "v1"}
    assert configure_tracing("svc", env, exporter=ScriptedExporter(ok, outcome, ok))
    seen = []
    for _ in range(3):
        with span("one", "tool"):
            pass
        seen.append(export_failed())
    assert seen == [False, True, True]


def test_a_new_provider_starts_without_a_failed_export(
    fresh_tracing: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = {"SERVICE_VERSION": "v1"}
    assert configure_tracing("svc", env, exporter=ScriptedExporter(SpanExportResult.FAILURE))
    with span("one", "tool"):
        pass
    assert export_failed() is True
    monkeypatch.setattr(tracing, "_provider", None)
    assert export_failed() is False
    assert configure_tracing("svc", env, exporter=InMemorySpanExporter())
    assert export_failed() is False


def test_a_backend_that_refuses_the_spans_is_a_failed_export(
    fresh_tracing: None, collector: Collector
) -> None:
    collector.status = 404
    assert configure_tracing("svc", {ENDPOINT: collector.url, "SERVICE_VERSION": "v1"})
    with span("one", "tool"):
        pass
    assert flush_tracing(5) is True
    assert export_failed() is True
