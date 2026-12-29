import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from core.tracing import TracingConfigError
from evals import langfuse_api
from evals.langfuse_api import LangfuseApi, LangfuseError, Score

KEY = "Basic c2VjcmV0LWtleQ=="
ENV = {
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://cloud.example.com:8443/api/public/otel/v1/traces",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS": f"authorization={KEY},Langfuse-Project-Id=p1,x-other=1",
}


class Server:
    def __init__(self, *responses):
        self.requests = []
        self._responses = list(responses)

    def __call__(self, request):
        self.requests.append(request)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def bodies(self):
        return [json.loads(r.content) for r in self.requests if r.content]


def api(*responses):
    server = Server(*responses)
    return LangfuseApi.from_env(ENV, httpx.MockTransport(server)), server


def test_host_and_headers_come_from_the_endpoint():
    client, server = api(httpx.Response(200, json={}))
    client.check_access()
    request = server.requests[0]
    assert request.url.host == "cloud.example.com"
    assert request.url.port == 8443
    assert request.headers["authorization"] == KEY
    assert request.headers["langfuse-project-id"] == "p1"
    assert "x-other" not in request.headers


def test_missing_authorization_names_the_variable():
    env = {**ENV, "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "x-other=1"}
    with pytest.raises(TracingConfigError, match="OTEL_EXPORTER_OTLP_TRACES_HEADERS"):
        LangfuseApi.from_env(env)


def test_scores_have_a_type_and_the_eval_environment():
    client, server = api(httpx.Response(202, json={}))
    long_text = "x" * 600
    scores = [
        Score("s1", "t1", "o1", "faithfulness", 0.5),
        Score("s2", "t1", "o1", "verdict", long_text),
    ]
    assert client.send_scores(scores) == 0
    first, second = server.bodies()[0]
    assert first == {
        "id": "s1",
        "traceId": "t1",
        "observationId": "o1",
        "name": "faithfulness",
        "value": 0.5,
        "dataType": "NUMERIC",
        "environment": "eval",
    }
    assert second["dataType"] == "TEXT"
    assert second["value"] == "x" * 500
    assert second["environment"] == "eval"


def test_partly_rejected_scores_return_the_count_and_are_not_resent():
    body = {"accepted": [{}], "rejected": 2, "errors": []}
    client, server = api(httpx.Response(207, json=body))
    assert client.send_scores([Score("s1", "t1", "o1", "n", 1.0)]) == 2
    assert len(server.requests) == 1


def test_a_207_without_a_count_is_an_error():
    client, _ = api(httpx.Response(207, json={"accepted": []}))
    with pytest.raises(LangfuseError, match="unexpected response"):
        client.send_scores([Score("s1", "t1", "o1", "n", 1.0)])


def test_access_check_waits_for_retry_after_and_stop_after_three_tries(monkeypatch):
    waits = []
    monkeypatch.setattr(langfuse_api.time, "sleep", waits.append)
    limited = httpx.Response(429, headers={"Retry-After": "3"})
    client, server = api(
        limited, httpx.Response(429), httpx.Response(429, headers={"Retry-After": "99"})
    )
    with pytest.raises(LangfuseError, match="HTTP 429"):
        client.check_access()
    assert len(server.requests) == 3
    assert waits == [3.0, 1.0]


def test_access_check_succeeds_after_a_retry(monkeypatch):
    monkeypatch.setattr(langfuse_api.time, "sleep", lambda s: None)
    client, server = api(httpx.Response(429), httpx.Response(200, json={}))
    client.check_access()
    assert len(server.requests) == 2


def test_retry_after_is_capped_at_ten_seconds(monkeypatch):
    waits = []
    monkeypatch.setattr(langfuse_api.time, "sleep", waits.append)
    client, _ = api(
        httpx.Response(429, headers={"Retry-After": "99"}), httpx.Response(200, json={"id": "d"})
    )
    client.check_access()
    assert waits == [10.0]


def test_send_scores_does_not_retry():
    client, server = api(httpx.Response(429))
    with pytest.raises(LangfuseError, match="HTTP 429"):
        client.send_scores([Score("s1", "t1", "o1", "n", 1.0)])
    assert len(server.requests) == 1


def test_redirects_are_not_followed():
    client, server = api(httpx.Response(302, headers={"location": "https://other.example.com/"}))
    with pytest.raises(LangfuseError, match="HTTP 302"):
        client.check_access()
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    ("response", "text"),
    [
        (httpx.Response(401), "HTTP 401"),
        (httpx.Response(500), "HTTP 500"),
        (httpx.ConnectError("failed to reach https://cloud.example.com " + KEY), "ConnectError"),
        (httpx.ReadTimeout("timed out " + KEY), "ReadTimeout"),
    ],
)
def test_failures_raise_an_error_without_the_key_or_url(response, text):
    client, _ = api(response)
    with pytest.raises(LangfuseError) as caught:
        client.send_scores([Score("s1", "t1", "o1", "n", 1.0)])
    assert str(caught.value) == text
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert KEY not in repr(caught.value)
    assert "cloud.example.com" not in repr(caught.value)


def test_access_check_asks_for_one_experiment_from_the_last_day():
    client, server = api(httpx.Response(200, json={}))
    before = datetime.now(UTC)
    client.check_access()
    request = server.requests[0]
    assert request.method == "GET"
    assert request.url.path == "/api/public/experiments"
    assert request.url.params["limit"] == "1"
    start = datetime.fromisoformat(request.url.params["fromStartTime"])
    assert timedelta(hours=23) < before - start < timedelta(hours=25)


def test_a_nan_retry_after_counts_as_missing(monkeypatch):
    waits = []
    monkeypatch.setattr(langfuse_api.time, "sleep", waits.append)
    client, _ = api(
        httpx.Response(429, headers={"Retry-After": "nan"}), httpx.Response(200, json={})
    )
    client.check_access()
    assert waits == [1.0]


def test_a_nan_score_is_an_error_with_a_type_name():
    client, server = api()
    with pytest.raises(LangfuseError) as caught:
        client.send_scores([Score("s1", "t1", "o1", "n", float("nan"))])
    assert str(caught.value) == "ValueError"
    assert server.requests == []


def test_an_invalid_url_is_an_error_with_a_type_name():
    client, _ = api()

    def refuse(*args, **kwargs):
        raise httpx.InvalidURL("https://cloud.example.com " + KEY)

    client._client.request = refuse
    with pytest.raises(LangfuseError) as caught:
        client.check_access()
    assert str(caught.value) == "InvalidURL"
    assert caught.value.__context__ is None


def test_an_ipv6_host_keeps_its_brackets():
    env = {
        **ENV,
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://[::1]:3000/api/public/otel/v1/traces",
    }
    server = Server(httpx.Response(200, json={}))
    LangfuseApi.from_env(env, httpx.MockTransport(server)).check_access()
    assert server.requests[0].url.host == "::1"
    assert server.requests[0].url.port == 3000


def test_user_info_in_the_endpoint_is_not_sent():
    env = {
        **ENV,
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://user:pw@cloud.example.com/api/public/otel/v1/traces",
    }
    server = Server(httpx.Response(200, json={}))
    LangfuseApi.from_env(env, httpx.MockTransport(server)).check_access()
    request = server.requests[0]
    assert request.url.userinfo == b""
    assert request.headers["authorization"] == KEY
