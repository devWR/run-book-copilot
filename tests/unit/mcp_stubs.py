import httpx

from mcp_servers.telemetry.backends import ReadOnlyClient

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
