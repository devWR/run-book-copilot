import math

import httpx
import pytest

from demo_system.stack import StackClient, StackUrls, wait_for

URLS = StackUrls(
    prometheus="http://prom",
    loki="http://loki",
    tempo="http://tempo",
    services={"orders": "http://orders", "payments": "http://payments"},
)


def client(handler, now=1_000_000.0):
    return StackClient(URLS, "tok", transport=httpx.MockTransport(handler), clock=lambda: now)


def test_prometheus_value_is_the_largest_series_value():
    def handler(request):
        assert request.url.path == "/api/v1/query"
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {
                    "result": [
                        {"metric": {}, "value": [1, "2.5"]},
                        {"metric": {}, "value": [1, "7"]},
                    ]
                },
            },
        )

    assert client(handler).promql("up") == 7.0


def test_prometheus_with_no_series_is_no_data_not_zero():
    handler = lambda r: httpx.Response(200, json={"status": "success", "data": {"result": []}})  # noqa: E731
    assert math.isnan(client(handler).promql("up"))


def test_prometheus_nan_is_no_data():
    handler = lambda r: httpx.Response(  # noqa: E731
        200, json={"data": {"result": [{"metric": {}, "value": [1, "NaN"]}]}}
    )
    assert math.isnan(client(handler).promql("up"))


def test_loki_counts_lines_in_the_window():
    seen = {}

    def handler(request):
        seen.update(request.url.params)
        return httpx.Response(
            200,
            json={
                "data": {"result": [{"values": [["1", "a"], ["2", "b"]]}, {"values": [["3", "c"]]}]}
            },
        )

    assert client(handler).logql('{service_name="orders"}', window_seconds=120) == 3
    assert int(seen["end"]) - int(seen["start"]) == 120 * 1_000_000_000


def test_tempo_counts_traces():
    seen = {}

    def handler(request):
        seen.update(request.url.params)
        return httpx.Response(200, json={"traces": [{"traceID": "a"}, {"traceID": "b"}]})

    assert client(handler).traceql("{ }", window_seconds=60) == 2
    assert int(seen["end"]) - int(seen["start"]) == 60


def test_tempo_without_traces_key_is_zero():
    assert client(lambda r: httpx.Response(200, json={})).traceql("{ }", window_seconds=60) == 0


def test_set_fault_sends_the_bearer_token_and_the_name():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.content
        return httpx.Response(200, json={"name": "slow_query"})

    client(handler).set_fault("orders", "slow_query")
    assert seen["url"] == "http://orders/admin/fault"
    assert seen["auth"] == "Bearer tok"
    assert b"slow_query" in seen["body"]


def test_clearing_a_fault_sends_null():
    seen = {}

    def handler(request):
        seen["body"] = request.content
        return httpx.Response(200, json={"name": None})

    client(handler).set_fault("payments", None)
    assert seen["body"] == b'{"name":null}'


def test_a_rejected_fault_raises():
    with pytest.raises(httpx.HTTPStatusError):
        client(lambda r: httpx.Response(401, json={})).set_fault("orders", "slow_query")


def test_wait_for_returns_true_as_soon_as_the_condition_holds():
    ticks = iter([False, False, True])
    slept = []
    assert wait_for(
        lambda: next(ticks), timeout=100, interval=5, sleep=slept.append, clock=lambda: 0
    )
    assert slept == [5, 5]


def test_wait_for_gives_up_at_the_timeout():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    assert not wait_for(lambda: False, timeout=12, interval=5, sleep=sleep, clock=lambda: now[0])
    assert now[0] >= 12


def test_the_compose_file_is_found_whatever_the_working_directory():
    from pathlib import Path

    from demo_system.stack import COMPOSE_FILE

    assert Path(COMPOSE_FILE).is_absolute() and Path(COMPOSE_FILE).is_file()


def test_urls_come_from_the_environment_with_local_defaults():
    from demo_system.stack import LOCAL_URLS, StackUrls

    assert StackUrls.from_env({}) == LOCAL_URLS
    urls = StackUrls.from_env(
        {"DEMO_PROMETHEUS_URL": "http://prom:9090", "DEMO_ORDERS_URL": "http://o"}
    )
    assert urls.prometheus == "http://prom:9090"
    assert urls.services["orders"] == "http://o"
    assert urls.loki == LOCAL_URLS.loki
