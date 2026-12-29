"""OpenTelemetry traces for the app and the MCP servers. Off unless an endpoint is configured.

Imports nothing else from the project, because the telemetry server image copies only this file.
"""

import json
import logging
import os
import re
import subprocess
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from opentelemetry import baggage, context, trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON, ParentBased
from opentelemetry.trace import (
    NonRecordingSpan,
    Span,
    SpanContext,
    Status,
    StatusCode,
    TraceFlags,
)

ObservationType = Literal[
    "span", "generation", "embedding", "agent", "chain", "tool", "retriever", "guardrail"
]

_ENDPOINT = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
_HEADERS = "OTEL_EXPORTER_OTLP_TRACES_HEADERS"
_GENERIC_HEADERS = "OTEL_EXPORTER_OTLP_HEADERS"
_SDK_DISABLED = "OTEL_SDK_DISABLED"
_ENVIRONMENT = "DEPLOYMENT_ENVIRONMENT"
_VERSION = "SERVICE_VERSION"

_SESSION_ID = "session.id"
_TRACE_NAME = "langfuse.trace.name"
_EXPERIMENT_ID = "langfuse.experiment.id"
_EXPERIMENT_NAME = "langfuse.experiment.name"
_DATASET_ID = "langfuse.experiment.dataset.id"
_ITEM_ID = "langfuse.experiment.item.id"
_ROOT_OBSERVATION_ID = "langfuse.experiment.item.root_observation_id"
_EXPECTED_OUTPUT = "langfuse.experiment.item.expected_output"
_ITEM_METADATA = "langfuse.experiment.item.metadata."
# A fixed list, so baggage from a caller cannot put arbitrary attributes on our spans.
_COPIED_BAGGAGE = (
    _SESSION_ID,
    _TRACE_NAME,
    _EXPERIMENT_ID,
    _EXPERIMENT_NAME,
    _DATASET_ID,
    _ITEM_ID,
    _ROOT_OBSERVATION_ID,
)
_OBSERVATION_TYPE = "langfuse.observation.type"
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"
TOKENS_PREFIX = "copilot.prompt_tokens_est."

_BATCH_DELAY_MS = 1000
_GIT_TIMEOUT_S = 1.0

_log = logging.getLogger(__name__)
_provider: TracerProvider | None = None
_exporter: "_CleanTextExporter | None" = None
_run_tokens: ContextVar[dict[str, int] | None] = ContextVar("run_tokens", default=None)
_current_item: ContextVar["ExperimentItem | None"] = ContextVar("experiment_item", default=None)


class TracingConfigError(Exception):
    """Its text is logged, so it names the variable and never contains the value."""


@dataclass
class ExperimentItem:
    """One dataset item of an experiment run. The next question traced for it gets its values."""

    experiment_id: str
    experiment_name: str
    dataset_id: str
    item_id: str
    expected_output: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)
    trace_id: str | None = None
    # The root span, which Langfuse needs on a score to average it by experiment.
    observation_id: str | None = None


def configure_tracing(
    service_name: str,
    env: Mapping[str, str],
    *,
    trace_roots: bool = True,
    exporter: SpanExporter | None = None,
) -> bool:
    """Turn tracing on for this process and return whether it is on.

    A bad configuration is logged and leaves tracing off. If tracing is already on, nothing changes.
    With `trace_roots=False`, only spans below a sampled parent are recorded.
    An `exporter` replaces the configured endpoint and gets each span as soon as it ends.
    """
    global _provider, _exporter
    if _provider is not None:
        return True
    if exporter is None and not env.get(_ENDPOINT):
        return False
    # The SDK reads only the process environment, and then makes spans that record nothing.
    if any(e.get(_SDK_DISABLED, "").strip().lower() == "true" for e in (env, os.environ)):
        return False
    try:
        provider, clean_exporter = _build_provider(service_name, env, trace_roots, exporter)
    except TracingConfigError as exc:
        _log.warning("tracing is off: %s", exc)
        return False
    except Exception as exc:
        _log.warning("tracing is off: setup failed with %s", type(exc).__name__)
        return False
    # The mcp package gets its tracer from the global provider.
    trace.set_tracer_provider(provider)
    _provider, _exporter = provider, clean_exporter
    return True


def tracing_enabled() -> bool:
    return _provider is not None


@contextmanager
def span(
    name: str, kind: ObservationType, attributes: Mapping[str, Any] | None = None
) -> Iterator[Span]:
    """A span below the current one. An exception is recorded by type only, and raised again."""
    if _provider is None:
        yield trace.INVALID_SPAN
        return
    # The SDK's own error handling would record the exception message.
    with _provider.get_tracer(__name__).start_as_current_span(
        name,
        attributes={**(attributes or {}), _OBSERVATION_TYPE: kind},
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException as exc:
            error_type = type(exc).__name__
            current.set_attribute("error.type", error_type)
            current.set_status(StatusCode.ERROR, error_type)
            raise


@contextmanager
def experiment_item(item: ExperimentItem) -> Iterator[ExperimentItem]:
    token = _current_item.set(item)
    try:
        yield item
    finally:
        _current_item.reset(token)


@contextmanager
def untraced() -> Iterator[None]:
    """Spans opened inside, also in worker threads, are not recorded."""
    if _provider is None:
        yield
        return
    # The ids must be valid, or the parent-based sampler treats the next span as a new root.
    ids = RandomIdGenerator()
    unsampled = SpanContext(ids.generate_trace_id(), ids.generate_span_id(), False, TraceFlags(0))
    token = context.attach(trace.set_span_in_context(NonRecordingSpan(unsampled), Context()))
    try:
        yield
    finally:
        context.detach(token)


@contextmanager
def question_span(name: str, kind: ObservationType, question: str) -> Iterator[Span]:
    """The root span of one question, with a new session id and its own token totals."""
    if _provider is None:
        yield trace.INVALID_SPAN
        return
    item = _current_item.get()
    totals: dict[str, int] = {}
    totals_token = _run_tokens.set(totals)
    # An empty context makes a new trace. Baggage carries the values to the MCP servers.
    values = {_SESSION_ID: uuid.uuid4().hex, _TRACE_NAME: name}
    if item is not None:
        values |= {
            _EXPERIMENT_ID: item.experiment_id,
            _EXPERIMENT_NAME: item.experiment_name,
            _DATASET_ID: item.dataset_id,
            _ITEM_ID: item.item_id,
        }
    fresh = Context()
    for key, value in values.items():
        fresh = baggage.set_baggage(key, value, fresh)
    context_token = context.attach(fresh)
    try:
        messages = messages_json([{"role": "user", "content": question}])
        with span(name, kind, {INPUT_MESSAGES: messages}) as root:
            root_context = root.get_span_context()
            baggage_token = None
            if item is not None:
                item.trace_id = trace.format_trace_id(root_context.trace_id)
                root_id = trace.format_span_id(root_context.span_id)
                item.observation_id = root_id
                root.set_attribute(_ROOT_OBSERVATION_ID, root_id)
                if item.expected_output is not None:
                    root.set_attribute(_EXPECTED_OUTPUT, json.dumps(item.expected_output))
                root.set_attributes({_ITEM_METADATA + k: v for k, v in item.metadata.items()})
                baggage_token = context.attach(baggage.set_baggage(_ROOT_OBSERVATION_ID, root_id))
            try:
                yield root
            finally:
                if baggage_token is not None:
                    context.detach(baggage_token)
                root.set_attributes({TOKENS_PREFIX + k: v for k, v in totals.items()})
    finally:
        context.detach(context_token)
        _run_tokens.reset(totals_token)


def set_output(span: Span, text: str) -> None:
    span.set_attribute(OUTPUT_MESSAGES, messages_json([{"role": "assistant", "content": text}]))


def set_answer(
    span: Span, text: str, refusal_reason: str | None, citations: Sequence[Mapping[str, str]]
) -> None:
    """The output and the checked result, so a later job can read both from the root span alone."""
    set_output(span, text)
    if refusal_reason is not None:
        span.set_attribute("copilot.refusal_reason", refusal_reason)
    cited = [{"chunk_id": c["chunk_id"], "quote": c["quote"]} for c in citations]
    span.set_attribute("copilot.citations", json.dumps(cited, ensure_ascii=False))


def current_trace_id() -> str | None:
    span_context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(span_context.trace_id) if span_context.is_valid else None


def messages_json(messages: list[dict[str, Any]]) -> str:
    """OpenAI chat messages in the OpenTelemetry GenAI message format."""
    converted = [{"role": m.get("role"), "parts": _message_parts(m)} for m in messages]
    return json.dumps(converted, ensure_ascii=False)


def _message_parts(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if message.get("role") == "tool":
        tool_call_id = message.get("tool_call_id")
        return [{"type": "tool_call_response", "id": tool_call_id, "response": content}]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    parts = [
        {"type": "text", "content": part["text"]} if part.get("type") == "text" else part
        for part in content or []
    ]
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        # The arguments stay the model's own text, because they may not be valid JSON.
        parts.append(
            {
                "type": "tool_call",
                "id": call.get("id"),
                "name": function.get("name"),
                "arguments": function.get("arguments"),
            }
        )
    return parts


def estimate_tokens(chars: Mapping[str, int], input_tokens: int) -> dict[str, int]:
    """Split the reported input tokens by each category's share of the characters."""
    total = sum(chars.values())
    if total == 0:
        return dict.fromkeys(chars, 0)
    estimate = {k: n * input_tokens // total for k, n in chars.items()}
    # Tokens lost by rounding down go to the largest remainders, so the parts add up to the input.
    missing = input_tokens - sum(estimate.values())
    by_remainder = sorted(chars, key=lambda k: chars[k] * input_tokens % total, reverse=True)
    for k in by_remainder[:missing]:
        estimate[k] += 1
    return estimate


def add_run_tokens(estimate: Mapping[str, int]) -> None:
    """Add to the totals of the current question. Does nothing outside a question."""
    totals = _run_tokens.get()
    if totals is None:
        return
    for category, tokens in estimate.items():
        totals[category] = totals.get(category, 0) + tokens


def flush_tracing(timeout_s: float) -> bool:
    """Send the finished spans. Returns False if that takes longer than the timeout.

    True does not mean the backend accepted them. `export_failed` tells that.
    """
    if _provider is None:
        return True
    # The SDK's force_flush ignores its timeout. A daemon thread cannot keep the process alive.
    thread = threading.Thread(target=_provider.force_flush, name="tracing-flush", daemon=True)
    thread.start()
    thread.join(timeout_s)
    return not thread.is_alive()


def export_failed() -> bool:
    """Whether any spans were lost since tracing was turned on, because sending them failed."""
    return _provider is not None and _exporter is not None and _exporter.failed


def _build_provider(
    service_name: str, env: Mapping[str, str], trace_roots: bool, exporter: SpanExporter | None
) -> tuple[TracerProvider, "_CleanTextExporter"]:
    environment = env.get(_ENVIRONMENT) or "dev"
    if not re.fullmatch(r"[a-z0-9_-]{1,40}", environment):
        raise TracingConfigError(
            f"{_ENVIRONMENT} needs 1 to 40 lowercase letters, digits, hyphens or underscores"
        )
    if exporter is None:
        endpoint, headers = otlp_target(env)
    version = service_version(env)
    provider = TracerProvider(
        sampler=ParentBased(ALWAYS_ON if trace_roots else ALWAYS_OFF),
        resource=Resource.create(
            {
                "service.name": service_name,
                "service.version": version,
                "deployment.environment.name": environment,
            }
        ),
        # The SDK's exit handler can wait 30 seconds. Entry points call flush_tracing instead.
        shutdown_on_exit=False,
    )
    provider.add_span_processor(_CommonAttributes(version, environment))
    if exporter is None:
        clean = _CleanTextExporter(_otlp_exporter(endpoint, headers))
        processor = BatchSpanProcessor(clean, schedule_delay_millis=_BATCH_DELAY_MS)
        provider.add_span_processor(processor)
    else:
        clean = _CleanTextExporter(exporter)
        provider.add_span_processor(SimpleSpanProcessor(clean))
    return provider, clean


def service_version(env: Mapping[str, str]) -> str:
    return env.get(_VERSION) or _git_version(Path(__file__).parent)


def otlp_target(env: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    """The checked endpoint and headers. Raises TracingConfigError, which never shows a value."""
    endpoint = env.get(_ENDPOINT)
    if not endpoint:
        raise TracingConfigError(f"{_ENDPOINT} is not set")
    _check_endpoint(endpoint)
    return endpoint, _parse_headers(env.get(_HEADERS, ""))


def _check_endpoint(endpoint: str) -> None:
    # The HTTP client puts a URL it rejects into its error message, so check all of it here.
    label = r"[A-Za-z0-9_-]{1,63}"
    ipv6 = r"\[[0-9A-Fa-f:.]+\]"
    try:
        url = urlsplit(endpoint)
        _ = url.port  # raises ValueError when it is not a port number
    except ValueError:
        valid = False
    else:
        host_and_port = url.netloc.rpartition("@")[2]
        valid = (
            url.scheme in ("http", "https")
            and re.fullmatch(rf"({label}(\.{label})*\.?|{ipv6})(:[0-9]*)?", host_and_port)
            # `urlsplit` drops tabs and newlines, and the client reads a backslash as a slash.
            and re.fullmatch(r"[\x21-\x5b\x5d-\x7e]+", endpoint)
        )
    if not valid:
        raise TracingConfigError(f"{_ENDPOINT} is not a valid http or https URL")


def _parse_headers(text: str) -> dict[str, str]:
    headers = {}
    for entry in filter(None, (e.strip() for e in text.split(","))):
        name, _, value = entry.partition("=")
        name, value = name.strip(), unquote(value.strip())
        # The HTTP client puts a value it rejects into its error message, so check it here.
        if not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+", name) or not re.fullmatch(
            r"[\x21-\x7e]([\x20-\x7e]*[\x21-\x7e])?", value
        ):
            raise TracingConfigError(f"{_HEADERS} is not a list of name=value pairs")
        # A copied .env template must not start sending questions with a made-up key.
        if re.search(r"<[^<>]*>", value):
            raise TracingConfigError(f"{_HEADERS} still has a <placeholder> from the template")
        headers[name] = value
    return headers


def _log_only_exception_types(record: logging.LogRecord) -> bool:
    # The message of a connection error holds the full URL, and some backends take a key there.
    if isinstance(record.args, tuple):
        record.args = tuple(
            type(a).__name__ if isinstance(a, BaseException) else a for a in record.args
        )
    record.exc_info = record.exc_text = None
    return True


def _otlp_exporter(endpoint: str, headers: dict[str, str]) -> OTLPSpanExporter:
    logging.getLogger(OTLPSpanExporter.__module__).addFilter(_log_only_exception_types)
    # Even with explicit headers, the exporter reads these variables. It would log bad entries in
    # full and add the generic headers, which belong to another system, to our requests.
    hidden = {k: os.environ.pop(k) for k in (_HEADERS, _GENERIC_HEADERS) if k in os.environ}
    try:
        return OTLPSpanExporter(endpoint=endpoint, headers=headers)
    finally:
        os.environ.update(hidden)


def _git_version(directory: Path) -> str:
    try:
        result = subprocess.run(
            # Without tags, `describe` gives the short commit.
            ["git", "describe", "--always", "--dirty", "--exclude=*"],
            cwd=directory,
            # Our environment holds keys, and git can run configured helper programs.
            env={k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ},
            # A stdio MCP server reads its requests from stdin, so git must not share it.
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


class _CommonAttributes(SpanProcessor):
    """Langfuse filters on spans, so each span carries the session, version and environment."""

    def __init__(self, version: str, environment: str) -> None:
        self._attributes = {
            "langfuse.version": version,
            "deployment.environment.name": environment,
        }

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        span.set_attributes(self._attributes)
        # The mcp package makes its server span current, but not the baggage it received.
        parent = trace.get_current_span(parent_context)
        for name in _COPIED_BAGGAGE:
            value = baggage.get_baggage(name, parent_context)
            if value is None and isinstance(parent, ReadableSpan):
                value = parent.attributes.get(name)
            if value is not None:
                span.set_attribute(name, str(value))


class _CleanTextExporter(SpanExporter):
    """Makes every span safe to export, also those of other packages.

    Replaces lone surrogates, which a model can produce and protobuf cannot encode. One of them in
    a span name would lose the whole batch. Reduces errors to their type, because the mcp package
    records full exception messages and those can hold a URL.
    """

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter
        self.failed = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result: SpanExportResult | None = None
        try:
            result = self._exporter.export([_clean_span(s) for s in spans])
            return result
        finally:
            # The SDK drops the result and swallows an exception, so the loss is noted here.
            if result is not SpanExportResult.SUCCESS:
                self.failed = True

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)


def _error_type(span: ReadableSpan) -> str | None:
    if span.status.status_code is not StatusCode.ERROR:
        return None
    sources = [span.attributes or {}, *(e.attributes or {} for e in span.events)]
    types = (s.get("error.type") or s.get("exception.type") for s in sources)
    return next((str(t) for t in types if t), None)


def _clean_event(event: Event) -> Event:
    hidden = ("exception.message", "exception.stacktrace")
    attributes = {k: v for k, v in (event.attributes or {}).items() if k not in hidden}
    return Event(event.name, _clean(attributes), event.timestamp)


def _clean_span(span: ReadableSpan) -> ReadableSpan:
    return ReadableSpan(
        name=_clean(span.name),
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=_clean(span.attributes),
        events=[_clean_event(e) for e in span.events],
        links=span.links,
        kind=span.kind,
        status=Status(span.status.status_code, _clean(_error_type(span))),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, Mapping):
        return {_clean(k): _clean(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return [_clean(v) for v in value]
    return value
