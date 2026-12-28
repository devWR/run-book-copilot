import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass

from fastapi import FastAPI
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor
from opentelemetry.logs import set_logger_provider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

# Without this the HTTP instrumentation emits the old `http.server.duration` in ms with old
# attribute names, and the runbooks' `http_server_request_duration_seconds` never exists. It is set
# at import, not in configure_telemetry: any instrumentor reads it once, at its first use, and
# orders instruments SQLAlchemy before it configures telemetry.
os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "http")

DEFAULT_ENDPOINT = "http://localhost:4318"
_METRIC_INTERVAL_MS = 5000
_FLUSH_TIMEOUT_MS = 2000
_logger_provider: LoggerProvider | None = None


class TelemetryConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class TelemetrySettings:
    service_name: str
    service_version: str
    environment: str
    endpoint: str


def load_telemetry_settings(env: Mapping[str, str]) -> TelemetrySettings:
    name = env.get("SERVICE_NAME", "").strip()
    if not name:
        raise TelemetryConfigError("SERVICE_NAME must be set")
    return TelemetrySettings(
        service_name=name,
        service_version=env.get("SERVICE_VERSION", "dev").strip() or "dev",
        environment=env.get("DEPLOYMENT_ENVIRONMENT", "dev").strip() or "dev",
        endpoint=env.get("OTEL_EXPORTER_OTLP_ENDPOINT", DEFAULT_ENDPOINT).strip().rstrip("/"),
    )


def build_resource(settings: TelemetrySettings) -> Resource:
    return Resource.create(
        {
            "service.name": settings.service_name,
            "service.version": settings.service_version,
            "deployment.environment.name": settings.environment,
        }
    )


def configure_telemetry(settings: TelemetrySettings, app: FastAPI) -> None:
    global _logger_provider
    resource = build_resource(settings)
    endpoint = settings.endpoint

    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(f"{endpoint}/v1/metrics"), export_interval_millis=_METRIC_INTERVAL_MS
    )
    metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))

    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(f"{endpoint}/v1/traces"))
    )
    trace.set_tracer_provider(tracer_provider)

    logger_provider = _logger_provider = LoggerProvider(resource=resource)
    logger_provider.add_log_record_processor(
        BatchLogRecordProcessor(OTLPLogExporter(f"{endpoint}/v1/logs"))
    )
    set_logger_provider(logger_provider)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(LoggingHandler(logger_provider=logger_provider))

    FastAPIInstrumentor.instrument_app(app)
    HTTPXClientInstrumentor().instrument()
    SystemMetricsInstrumentor().instrument()


def flush_telemetry() -> None:
    # A process that exits on purpose (the payments memory fault) would lose its last log lines.
    # The timeout is short because a down collector must not delay the exit: memory keeps
    # growing meanwhile, and the kernel would kill the container before it logs anything.
    for provider in (trace.get_tracer_provider(), metrics.get_meter_provider(), _logger_provider):
        flush = getattr(provider, "force_flush", None)
        if flush is not None:
            flush(timeout_millis=_FLUSH_TIMEOUT_MS)
