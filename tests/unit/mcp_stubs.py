import http.server
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest

from mcp_servers.telemetry.backends import ReadOnlyClient

ROOT = Path(__file__).resolve().parents[2]
AZURE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://oai.invalid",
    "AZURE_OPENAI_API_KEY": "dummy",
    "AZURE_SEARCH_ENDPOINT": "https://search.invalid",
    "AZURE_SEARCH_API_KEY": "dummy",
}
BASES = {
    "prometheus": "http://prom.test:9090",
    "loki": "http://loki.test:3100",
    "tempo": "http://tempo.test:3200",
}
TRACE_ID = "0af7651916cd43dd8448eb211c80319c"


def make_client(handler) -> ReadOnlyClient:
    """The client carries `seen`, the list of requests that reached the transport."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = ReadOnlyClient(BASES, timeout_s=10, transport=httpx.MockTransport(record))
    client.seen = seen  # type: ignore[attr-defined]
    return client


def prom_matrix(*series: tuple[dict, list[float]], start: int = 1_000) -> dict:
    result = [
        {"metric": metric, "values": [[start + 15 * i, str(v)] for i, v in enumerate(values)]}
        for metric, values in series
    ]
    return {"status": "success", "data": {"resultType": "matrix", "result": result}}


def prom_label_values(values: list[str]) -> dict:
    return {"status": "success", "data": values}


def loki_streams(*streams: tuple[dict, list[tuple[int, str]]]) -> dict:
    result = [
        {"stream": labels, "values": [[str(ts), line] for ts, line in lines]}
        for labels, lines in streams
    ]
    return {"status": "success", "data": {"resultType": "streams", "result": result}}


def tempo_search(*traces: dict) -> dict:
    return {"traces": list(traces)}


def tempo_trace(service: str = "orders", spans: list[tuple[str, int]] | None = None) -> dict:
    spans = spans if spans is not None else [("GET /orders", 120), ("db query", 80)]
    return {
        "batches": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": service}}]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "name": name,
                                "startTimeUnixNano": "1000000000",
                                "endTimeUnixNano": str(1_000_000_000 + ms * 1_000_000),
                                "status": {"code": "STATUS_CODE_UNSET"},
                            }
                            for name, ms in spans
                        ]
                    }
                ],
            }
        ]
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def minimal_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
    # The child needs the repo root and the test helpers on its import path, nothing else.
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "tests" / "unit")])
    env.update(extra or {})
    return env


def start_http(children, cmd: list[str], env: dict[str, str], host_args: list[str] | None = None):
    port = free_port()
    args = ["--transport", "http", "--port", str(port)] + (host_args or [])
    proc = subprocess.Popen(
        cmd + args,
        env=env,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    children.append(proc)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"server exited early: {proc.stderr.read()}")
        try:
            with httpx.Client(timeout=1) as c:
                # Any HTTP answer, even an error status, shows the socket accepts connections.
                c.get(f"http://127.0.0.1:{port}/mcp")
            return port
        except httpx.TransportError:
            time.sleep(0.1)
    proc.terminate()
    pytest.fail(f"server did not listen within 10 s: {proc.stderr.read()}")


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path.startswith("/prom") and path.endswith("/label/service_name/values"):
            body = prom_label_values(["orders", "payments"])
        elif path.startswith("/prom"):
            body = prom_matrix(({"service_name": "orders"}, [1.0, 2.0]))
        elif path.startswith("/loki"):
            body = loki_streams(({"service_name": "orders"}, [(1_000_000_000, "boom")]))
        elif path.startswith("/tempo"):
            body = tempo_search()
        else:
            self.send_error(404)
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        # An embedding request. The openai SDK does not retry a 400.
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_error(400)

    def log_message(self, format: str, *args: object) -> None:
        pass


class StubBackends:
    """One loopback server for all three backends; the path prefix picks the backend."""

    def __init__(self) -> None:
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def env(self) -> dict[str, str]:
        return {
            "TELEMETRY_PROMETHEUS_URL": f"{self.url}/prom",
            "TELEMETRY_LOKI_URL": f"{self.url}/loki",
            "TELEMETRY_TEMPO_URL": f"{self.url}/tempo",
        }

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
