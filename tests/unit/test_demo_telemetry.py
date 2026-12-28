import pytest

from demo_system.common.telemetry import (
    TelemetryConfigError,
    build_resource,
    load_telemetry_settings,
)

ENV = {"SERVICE_NAME": "orders", "SERVICE_VERSION": "abc123", "DEPLOYMENT_ENVIRONMENT": "dev"}


def test_settings_read_the_service_identity():
    s = load_telemetry_settings(ENV)
    assert (s.service_name, s.service_version, s.environment) == ("orders", "abc123", "dev")


def test_endpoint_defaults_to_the_local_collector():
    assert load_telemetry_settings(ENV).endpoint == "http://localhost:4318"


def test_endpoint_comes_from_the_standard_variable_without_a_trailing_slash():
    env = {**ENV, "OTEL_EXPORTER_OTLP_ENDPOINT": "http://lgtm:4318/"}
    assert load_telemetry_settings(env).endpoint == "http://lgtm:4318"


def test_version_and_environment_have_defaults():
    s = load_telemetry_settings({"SERVICE_NAME": "payments"})
    assert (s.service_version, s.environment) == ("dev", "dev")


@pytest.mark.parametrize("env", [{}, {"SERVICE_NAME": " "}])
def test_service_name_is_required(env):
    with pytest.raises(TelemetryConfigError):
        load_telemetry_settings(env)


def test_resource_carries_the_three_attributes():
    resource = build_resource(load_telemetry_settings(ENV))
    attrs = resource.attributes
    assert attrs["service.name"] == "orders"
    assert attrs["service.version"] == "abc123"
    assert attrs["deployment.environment.name"] == "dev"


def test_importing_the_module_sets_the_semconv_opt_in():
    # Any instrumentor reads it once, at first use. Orders instruments SQLAlchemy before it
    # configures telemetry, so setting it later left orders on the old http metric names.
    import subprocess
    import sys

    code = (
        "import os; os.environ.pop('OTEL_SEMCONV_STABILITY_OPT_IN', None);"
        "import demo_system.common.telemetry;"
        "print(os.environ.get('OTEL_SEMCONV_STABILITY_OPT_IN'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "http"


def test_flush_gives_every_provider_a_short_timeout(monkeypatch):
    # A collector that is down must not hold up the exit that the memory watchdog needs.
    from demo_system.common import telemetry

    calls = []

    class Provider:
        def __init__(self, name):
            self.name = name

        def force_flush(self, timeout_millis):
            calls.append((self.name, timeout_millis))

    monkeypatch.setattr(telemetry.trace, "get_tracer_provider", lambda: Provider("trace"))
    monkeypatch.setattr(telemetry.metrics, "get_meter_provider", lambda: Provider("metrics"))
    monkeypatch.setattr(telemetry, "_logger_provider", Provider("logs"))
    telemetry.flush_telemetry()
    assert {name for name, _ in calls} == {"trace", "metrics", "logs"}
    assert all(0 < timeout <= 5000 for _, timeout in calls)
