import httpx
import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from mcp_servers.telemetry.backends import BackendError, ReadOnlyClient, RefusedRequest

BASES = {
    "prometheus": "http://prom.test:9090",
    "loki": "http://loki.test:3100",
    "tempo": "http://tempo.test:3200",
}
TRACE = "/api/traces/0af7651916cd43dd8448eb211c80319c"


def make_client(handler):
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = ReadOnlyClient(BASES, timeout_s=10, transport=httpx.MockTransport(record))
    return client, seen


def ok(_request):
    return httpx.Response(200, json={"status": "success"})


def test_get_json_calls_allowlisted_path_with_timeout():
    client, seen = make_client(ok)
    body = client.get_json("prometheus", "/api/v1/query", {"query": "up"})
    assert body == {"status": "success"}
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert seen[0].url.host == "prom.test"
    assert seen[0].url.params["timeout"] == "10s"
    assert seen[0].url.params["query"] == "up"


def test_timeout_param_only_on_prometheus_query_paths():
    client, seen = make_client(ok)
    client.get_json("loki", "/loki/api/v1/query_range", {"query": '{a="b"}'})
    assert "timeout" not in seen[0].url.params


@pytest.mark.parametrize(
    ("method", "backend", "path"),
    [
        ("POST", "prometheus", "/api/v1/query"),
        ("DELETE", "prometheus", "/api/v1/query"),
        ("GET", "other", "/api/v1/query"),
        ("GET", "prometheus", "/api/v1/admin/tsdb/delete_series"),
        ("GET", "prometheus", "http://evil.example/api/v1/query"),
        ("GET", "tempo", "/api/traces/../../api/v1/query"),
        ("GET", "tempo", "/api/traces/xyz"),
        ("GET", "loki", "/api/v1/query"),
    ],
)
def test_refused_before_any_request(method, backend, path):
    client, seen = make_client(ok)
    with pytest.raises(RefusedRequest):
        client.send(method, backend, path)
    assert seen == []


def test_trace_path_accepts_hex_ids_only():
    client, seen = make_client(ok)
    client.get_json("tempo", TRACE)
    assert len(seen) == 1


def test_redirect_is_not_followed():
    client, seen = make_client(
        lambda _r: httpx.Response(302, headers={"location": "http://evil.example/x"})
    )
    with pytest.raises(BackendError):
        client.get_json("prometheus", "/api/v1/query")
    assert len(seen) == 1


def _timeout(request):
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        lambda _r: httpx.Response(503, text="down"),
        _timeout,
        lambda _r: httpx.Response(200, text="not json"),
    ],
)
def test_backend_failures_are_short_and_have_no_url(handler):
    client, _ = make_client(handler)
    with pytest.raises(BackendError) as exc:
        client.get_json("prometheus", "/api/v1/query")
    text = str(exc.value)
    assert "prom.test" not in text
    assert "http" not in text
    assert len(text) < 200


def test_400_keeps_backend_message():
    client, _ = make_client(
        lambda _r: httpx.Response(400, json={"error": "parse error: unexpected end of input"})
    )
    with pytest.raises(BackendError, match="parse error: unexpected end of input"):
        client.get_json("prometheus", "/api/v1/query")


def test_client_ignores_proxy_environment_variables():
    client, _ = make_client(ok)
    assert client._client.trust_env is False


def test_malformed_base_url_is_a_backend_error_without_the_url():
    client = ReadOnlyClient({"loki": "http://[broken"}, timeout_s=10)
    with pytest.raises(BackendError) as info:
        client.get_json("loki", "/loki/api/v1/query_range")
    assert "broken" not in str(info.value)
    client.close()


def test_close_closes_the_http_client():
    client, _ = make_client(ok)
    client.close()
    assert client._client.is_closed


def test_404_has_its_own_fixed_message_without_the_url():
    client, _ = make_client(lambda r: httpx.Response(404, text="trace not found at secret-host"))
    with pytest.raises(BackendError) as exc:
        client.get_json("tempo", TRACE)
    message = str(exc.value)
    assert message == "not found (the trace may have expired)"
    assert "tempo.test" not in message and "secret-host" not in message


def test_404_on_a_non_trace_path_keeps_the_generic_message():
    client, _ = make_client(lambda r: httpx.Response(404))
    with pytest.raises(BackendError, match="status 404") as exc:
        client.get_json("loki", "/loki/api/v1/query_range")
    assert "trace" not in str(exc.value)


def test_other_statuses_keep_the_generic_message():
    client, _ = make_client(lambda r: httpx.Response(503))
    with pytest.raises(BackendError, match="status 503"):
        client.get_json("tempo", TRACE)


# --- spans


@pytest.mark.parametrize(
    ("backend", "path", "status"),
    [
        ("prometheus", "/api/v1/query", 200),
        ("loki", "/loki/api/v1/query_range", 503),
        ("tempo", TRACE, 404),
    ],
)
def test_request_span_has_path_and_status_but_no_host_or_query(spans, backend, path, status):
    client, seen = make_client(lambda _r: httpx.Response(status, json={}))
    client.send("GET", backend, path, {"query": "query-text"})
    [sent] = spans.get_finished_spans()
    assert sent.name == f"GET {backend}"
    assert dict(sent.attributes) == {
        "http.request.method": "GET",
        "url.path": path,
        "http.response.status_code": status,
        "copilot.backend": backend,
        "langfuse.observation.type": "span",
        "langfuse.version": "test-version",
        "deployment.environment.name": "test",
    }
    assert ".test" not in sent.to_json() and "query-text" not in sent.to_json()
    assert not {"traceparent", "tracestate", "baggage"} & set(seen[0].headers)


def test_request_span_covers_reading_the_body(spans):
    names = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            names.append(getattr(trace.get_current_span(), "name", None))
            yield b"{}"

    client, _ = make_client(lambda _r: httpx.Response(200, stream=Body()))
    client.get_json("prometheus", "/api/v1/query")
    assert names == ["GET prometheus"]


def test_request_span_of_a_failure_has_only_the_exception_type(spans):
    def fail(request):
        raise httpx.ReadTimeout("no answer from prom.test", request=request)

    client, _ = make_client(fail)
    with pytest.raises(BackendError):
        client.get_json("prometheus", "/api/v1/query")
    [sent] = spans.get_finished_spans()
    assert sent.status.status_code is StatusCode.ERROR
    assert sent.attributes["error.type"] == sent.status.description == "ReadTimeout"
    assert not sent.events
    assert "prom.test" not in sent.to_json()


def test_refused_request_makes_no_span(spans):
    client, _ = make_client(ok)
    with pytest.raises(RefusedRequest):
        client.send("GET", "loki", "/api/v1/query")
    assert not spans.get_finished_spans()
