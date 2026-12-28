import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from demo_system.orders.db_metrics import DbMetrics


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make(max_connections: int = 10, clock=None):
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader]).get_meter("test")
    kwargs = {"clock": clock} if clock else {}
    return DbMetrics(meter, max_connections, **kwargs), reader


def collect(reader: InMemoryMetricReader) -> dict:
    found = {}
    data = reader.get_metrics_data()
    for rm in data.resource_metrics if data else []:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                found[metric.name] = metric
    return found


def gauge_value(reader, name: str) -> float:
    (point,) = collect(reader)[name].data.data_points
    return point.value


def test_max_connections_gauge_reports_the_configured_pool_size():
    _, reader = make(max_connections=10)
    metric = collect(reader)["db.client.connection.max"]
    assert metric.unit == "{connection}"
    assert gauge_value(reader, "db.client.connection.max") == 10


def test_pending_requests_start_at_zero():
    _, reader = make()
    assert gauge_value(reader, "db.client.connection.pending_requests") == 0


def test_pending_requests_count_callers_inside_waiting():
    metrics, reader = make()
    with metrics.waiting():
        assert gauge_value(reader, "db.client.connection.pending_requests") == 1
        with metrics.waiting():
            assert gauge_value(reader, "db.client.connection.pending_requests") == 2
    assert gauge_value(reader, "db.client.connection.pending_requests") == 0


def test_pending_requests_drop_when_the_wait_raises():
    metrics, reader = make()
    with pytest.raises(TimeoutError), metrics.waiting():
        raise TimeoutError
    assert gauge_value(reader, "db.client.connection.pending_requests") == 0


def test_query_duration_is_a_histogram_in_seconds_with_both_labels():
    clock = Clock()
    metrics, reader = make(clock=clock)
    with metrics.timed_query("select", "orders"):
        clock.now += 0.25
    metric = collect(reader)["db.client.operation.duration"]
    assert metric.unit == "s"
    (point,) = metric.data.data_points
    assert point.count == 1 and point.sum == pytest.approx(0.25)
    assert dict(point.attributes) == {
        "db.operation.name": "select",
        "db.collection.name": "orders",
    }


def test_query_duration_buckets_resolve_the_runbook_thresholds():
    # The SDK default buckets (0, 5, 10, ...) are meant for milliseconds, so every query under
    # 5 s fell in one bucket and p95 always read 4.75.
    metrics, reader = make(clock=Clock())
    with metrics.timed_query("select", "orders"):
        pass
    (point,) = collect(reader)["db.client.operation.duration"].data.data_points
    bounds = point.explicit_bounds
    assert 0.02 in bounds and 0.2 in bounds and 0.5 in bounds
    assert max(bounds) >= 5 and min(bounds) <= 0.005


def test_a_failing_query_is_still_timed():
    clock = Clock()
    metrics, reader = make(clock=clock)
    with pytest.raises(RuntimeError), metrics.timed_query("select", "orders"):
        clock.now += 3.0
        raise RuntimeError
    (point,) = collect(reader)["db.client.operation.duration"].data.data_points
    assert point.count == 1 and point.sum == pytest.approx(3.0)


def test_queries_with_different_labels_are_separate_series():
    metrics, reader = make()
    with metrics.timed_query("select", "orders"):
        pass
    with metrics.timed_query("insert", "orders"):
        pass
    points = collect(reader)["db.client.operation.duration"].data.data_points
    assert {p.attributes["db.operation.name"] for p in points} == {"select", "insert"}
