import os
import subprocess
import threading
from collections.abc import Iterator

import pytest
from mcp_stubs import StubBackends
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once
from otlp_collector import Collector

from core import tracing

# Importing deepeval would load the developer's .env, with real keys, into the test process.
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"


@pytest.fixture(autouse=True)
def no_tracing_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shell that runs the tests may have them set. A test sets the ones it needs."""
    for name in list(os.environ):
        if name.startswith("OTEL_") or name in ("DEPLOYMENT_ENVIRONMENT", "SERVICE_VERSION"):
            monkeypatch.delenv(name)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The waits between score retries, recorded and not waited for."""
    seconds: list[float] = []
    monkeypatch.setattr("evals.experiment._sleep", seconds.append)
    return seconds


@pytest.fixture
def full_env() -> dict[str, str]:
    return {
        "AZURE_OPENAI_ENDPOINT": "https://oai.example.com",
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_SEARCH_ENDPOINT": "https://search.example.com",
        "AZURE_SEARCH_API_KEY": "search-test-key",
    }


@pytest.fixture
def fresh_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tracing that is off and may be configured by the test. It is off again afterwards."""
    import mcp.shared._otel as mcp_otel

    # OpenTelemetry accepts one global provider per process, so each test gets its own "process".
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
    monkeypatch.setattr(tracing, "_provider", None)
    # A proxy tracer keeps the first provider it sees, so the mcp package needs a new one per test.
    monkeypatch.setattr(mcp_otel, "_tracer", trace.get_tracer("mcp-python-sdk"))
    yield
    if tracing._provider is not None:
        tracing._provider.shutdown()


@pytest.fixture
def spans(fresh_tracing: None) -> InMemorySpanExporter:
    """Turns tracing on. Finished spans are in `spans.get_finished_spans()` at once."""
    exporter = InMemorySpanExporter()
    env = {"SERVICE_VERSION": "test-version", "DEPLOYMENT_ENVIRONMENT": "test"}
    assert tracing.configure_tracing("test-service", env, exporter=exporter)
    return exporter


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Iterator[Collector]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    collector = Collector()
    # The default poll interval would make every shutdown wait half a second.
    thread = threading.Thread(target=collector.server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield collector
    collector.server.shutdown()
    collector.server.server_close()
    thread.join()


@pytest.fixture
def backends() -> Iterator[StubBackends]:
    stub = StubBackends()
    yield stub
    stub.stop()


@pytest.fixture
def children() -> Iterator[list[subprocess.Popen]]:
    procs: list[subprocess.Popen] = []
    yield procs
    for p in procs:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for stream in (p.stdout, p.stderr):
            if stream:
                stream.close()
