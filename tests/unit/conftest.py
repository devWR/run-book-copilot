from collections.abc import Iterator

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

from core import tracing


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
