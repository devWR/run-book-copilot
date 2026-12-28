import logging

import pytest

from mcp_servers.serving import configure_logging, parse_args, run
from mcp_servers.telemetry.__main__ import main

ENV = {
    "TELEMETRY_PROMETHEUS_URL": "http://prom:9090",
    "TELEMETRY_LOKI_URL": "http://loki:3100",
    "TELEMETRY_TEMPO_URL": "http://tempo:3200",
}


class StubServer:
    def __init__(self):
        self.calls = []

    def run(self, transport, **kwargs):
        self.calls.append((transport, kwargs))


def test_parse_args_defaults():
    args = parse_args([], prog="x")
    assert (args.transport, args.host, args.port) == ("stdio", "127.0.0.1", 8000)


def test_parse_args_http_with_host_and_port():
    args = parse_args(["--transport", "http", "--host", "0.0.0.0", "--port", "9001"], prog="x")
    assert (args.transport, args.host, args.port) == ("http", "0.0.0.0", 9001)


def test_unknown_transport_exits_with_error():
    with pytest.raises(SystemExit) as exc:
        parse_args(["--transport", "carrier-pigeon"], prog="x")
    assert exc.value.code == 2


def test_http_maps_to_streamable_http():
    server = StubServer()
    run(server, parse_args(["--transport", "http", "--host", "0.0.0.0", "--port", "9001"], "x"))
    transport, kwargs = server.calls[0]
    assert transport == "streamable-http"
    assert (kwargs["host"], kwargs["port"]) == ("0.0.0.0", 9001)
    assert kwargs["stateless_http"] is True


def test_stdio_maps_to_stdio():
    server = StubServer()
    run(server, parse_args([], "x"))
    assert server.calls == [("stdio", {})]


def test_logging_goes_to_stderr_only(capsys):
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging()
        logging.getLogger("t").error("boom-marker")
        captured = capsys.readouterr()
    finally:
        root.handlers[:], root.level = saved
    assert "boom-marker" in captured.err
    assert captured.out == ""


def test_azure_http_logging_policy_is_silenced_below_warning(capsys):
    root = logging.getLogger()
    azure = logging.getLogger("azure.core.pipeline.policies.http_logging_policy")
    saved = root.handlers[:], root.level, azure.level
    try:
        configure_logging()
        azure.info("info-header-dump")
        azure.warning("warn-marker")
        captured = capsys.readouterr()
    finally:
        root.handlers[:], root.level = saved[0], saved[1]
        azure.setLevel(saved[2])
    assert "info-header-dump" not in captured.err
    assert "warn-marker" in captured.err


def test_telemetry_main_missing_url_returns_2_and_names_variable(capsys):
    env = {k: v for k, v in ENV.items() if k != "TELEMETRY_LOKI_URL"}
    assert main([], env) == 2
    captured = capsys.readouterr()
    assert "TELEMETRY_LOKI_URL" in captured.err
    assert captured.out == ""


def test_telemetry_main_bad_limit_returns_2_without_value(capsys):
    assert main([], {**ENV, "TELEMETRY_MAX_POINTS": "s3cret-value-123"}) == 2
    captured = capsys.readouterr()
    assert "TELEMETRY_MAX_POINTS" in captured.err
    assert "s3cret-value-123" not in captured.err
    assert captured.out == ""
