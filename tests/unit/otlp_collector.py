import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import NamedTuple

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest


class ReceivedSpan(NamedTuple):
    service: str
    name: str
    trace_id: str
    span_id: str
    parent_id: str
    attributes: dict[str, str | int]


class Collector:
    """A loopback OTLP endpoint that keeps every request it gets and answers with `status`."""

    def __init__(self) -> None:
        self.status = 200
        self.requests: list[tuple[str, dict[str, str], ExportTraceServiceRequest]] = []
        self._received = threading.Condition()
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                message = ExportTraceServiceRequest.FromString(body)
                headers = {k.lower(): v for k, v in self.headers.items()}
                with collector._received:
                    collector.requests.append((self.path, headers, message))
                    collector._received.notify_all()
                self.send_response(collector.status)
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/traces"

    def spans(self) -> list[ReceivedSpan]:
        found = []
        for _, _, message in self.requests:
            for resource_spans in message.resource_spans:
                resource = _attributes(resource_spans.resource.attributes)
                for scope_spans in resource_spans.scope_spans:
                    found += [
                        ReceivedSpan(
                            str(resource["service.name"]),
                            s.name,
                            s.trace_id.hex(),
                            s.span_id.hex(),
                            s.parent_span_id.hex(),
                            _attributes(s.attributes),
                        )
                        for s in scope_spans.spans
                    ]
        return found

    def wait_for(self, done: Callable[[list[ReceivedSpan]], bool], timeout_s: float) -> bool:
        with self._received:
            return self._received.wait_for(lambda: done(self.spans()), timeout_s)


def _attributes(pairs) -> dict[str, str | int]:
    return {p.key: getattr(p.value, p.value.WhichOneof("value")) for p in pairs}
