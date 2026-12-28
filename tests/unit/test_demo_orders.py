import logging
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from sqlalchemy import create_engine

from demo_system.common.faults import FaultSwitch
from demo_system.orders.app import FAULTS, create_app
from demo_system.orders.db_metrics import DbMetrics
from demo_system.orders.repository import OrdersRepository, PoolTimeout, search_sql
from demo_system.orders.schema import create_schema, seed
from demo_system.orders.settings import OrdersSettings, load_orders_settings

TOKEN = "t"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Harness:
    def __init__(self, tmp_path, payments_handler, **overrides):
        values = {
            "database_url": f"sqlite:///{tmp_path / 'orders.db'}",
            "pool_size": 2,
            "pool_timeout_seconds": 0.2,
            "payments_url": "http://payments",
            "payments_timeout_seconds": 2.0,
            "payments_retries": 1,
            "status_retry_backoff_seconds": 0.1,
            "slow_query_log_ms": 500,
            "handler_delay_seconds": 0.8,
            "query_delay_seconds": 2.5,
            "hold_seconds": 1.5,
        }
        self.settings = OrdersSettings(**{**values, **overrides})
        self.engine = create_engine(
            self.settings.database_url,
            pool_size=self.settings.pool_size,
            max_overflow=0,
            pool_timeout=self.settings.pool_timeout_seconds,
        )
        create_schema(self.engine)
        self.reader = InMemoryMetricReader()
        meter = MeterProvider(metric_readers=[self.reader]).get_meter("t")
        self.metrics = DbMetrics(meter, self.settings.pool_size)
        self.switch = FaultSwitch(FAULTS)
        self.sleeps: list[float] = []
        self.checked_out_during_sleep: list[int] = []

        def fake_sleep(seconds: float) -> None:
            self.sleeps.append(seconds)
            self.checked_out_during_sleep.append(self.engine.pool.checkedout())

        self.payments_calls = 0
        self.checked_out_during_payments: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.payments_calls += 1
            self.checked_out_during_payments.append(self.engine.pool.checkedout())
            return payments_handler(self.payments_calls, request)

        self.payments = httpx.Client(
            base_url=self.settings.payments_url, transport=httpx.MockTransport(handler)
        )
        self.repo = OrdersRepository(
            self.engine, self.metrics, self.switch, self.settings, sleep=fake_sleep
        )
        app = create_app(self.settings, self.switch, TOKEN, self.repo, self.payments, fake_sleep)
        self.client = TestClient(app)


def ok(_n, _request):
    return httpx.Response(200, json={"status": "authorised"})


def fail(_n, _request):
    return httpx.Response(500, json={"detail": "processor error"})


@pytest.fixture
def make(tmp_path):
    return lambda handler=ok, **overrides: Harness(tmp_path, handler, **overrides)


def pending(reader) -> float:
    for rm in reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name == "db.client.connection.pending_requests":
                    return metric.data.data_points[0].value
    raise AssertionError("pending metric missing")


def test_settings_defaults_match_the_corpus():
    s = load_orders_settings({"ORDERS_DATABASE_URL": "postgresql+psycopg://x/y"})
    assert (s.pool_size, s.pool_timeout_seconds) == (10, 5.0)
    assert (s.payments_timeout_seconds, s.payments_retries) == (2.0, 1)
    assert s.slow_query_log_ms == 500


def test_settings_require_a_database_url():
    with pytest.raises(ValueError):
        load_orders_settings({})


def test_checkout_marks_the_order_paid(make):
    h = make()
    response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1999})
    assert response.status_code == 201
    assert response.json() == {"id": 1, "status": "paid"}


def test_checkout_retries_once_then_succeeds(make):
    h = make(lambda n, r: fail(n, r) if n == 1 else ok(n, r))
    response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert response.json()["status"] == "paid"
    assert h.payments_calls == 2


def test_checkout_returns_503_after_the_retry_also_fails(make, caplog):
    h = make(fail)
    with caplog.at_level(logging.WARNING):
        response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert response.status_code == 503
    assert response.json() == {"detail": "payment service unavailable"}
    assert h.payments_calls == 2
    assert caplog.text.count("payment call failed") == 2
    assert h.client.get("/orders", params={"customer_id": 7}).json()[0]["status"] == "failed"


def _fail_set_status_times(h, times):
    real = h.repo.set_status
    calls = {"n": 0}

    def flaky(order_id, status):
        calls["n"] += 1
        if calls["n"] <= times:
            raise PoolTimeout
        real(order_id, status)

    h.repo.set_status = flaky
    return calls


def test_checkout_retries_the_status_update_once(make):
    h = make()
    calls = _fail_set_status_times(h, 1)
    response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert response.status_code == 201
    assert calls["n"] == 2
    assert h.client.get("/orders", params={"customer_id": 7}).json()[0]["status"] == "paid"


def test_checkout_waits_before_retrying_the_status_update(make):
    h = make(status_retry_backoff_seconds=0.25)
    _fail_set_status_times(h, 1)
    h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert h.sleeps == [0.25]


def test_paid_order_with_a_lost_update_returns_202_with_the_order_id(make, caplog):
    h = make()
    _fail_set_status_times(h, 2)
    with caplog.at_level(logging.ERROR):
        response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert response.status_code == 202
    assert response.json()["id"] == 1
    assert response.json()["status"] == "pending"
    assert "order left pending: id=1 intended status=paid" in caplog.text
    assert h.client.get("/orders", params={"customer_id": 7}).json()[0]["status"] == "pending"


def test_failed_payment_with_a_lost_update_still_returns_503(make, caplog):
    h = make(fail)
    _fail_set_status_times(h, 2)
    with caplog.at_level(logging.ERROR):
        response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert response.status_code == 503
    assert "order left pending: id=1 intended status=failed" in caplog.text


def test_no_retry_when_retries_is_zero(make):
    h = make(fail, payments_retries=0)
    h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert h.payments_calls == 1


def test_a_connection_error_counts_as_a_failed_payment_call(make):
    def boom(_n, _request):
        raise httpx.ConnectError("down")

    h = make(boom)
    response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert response.status_code == 503


def test_the_connection_is_released_before_the_payments_call(make):
    h = make()
    h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert h.checked_out_during_payments == [0]


def test_history_returns_the_customers_newest_orders_first(make):
    h = make()
    for _ in range(3):
        h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    h.client.post("/orders", json={"customer_id": 8, "total_cents": 1})
    ids = [o["id"] for o in h.client.get("/orders", params={"customer_id": 7}).json()]
    assert ids == [3, 2, 1]


def test_history_is_limited_to_twenty(make):
    h = make()
    seed(h.engine, customers=1, orders_per_customer=30)
    assert len(h.client.get("/orders", params={"customer_id": 1}).json()) == 20


def test_search_filters_by_status(make):
    h = make(fail)
    h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    found = h.client.get("/orders/search", params={"status": "failed", "days": 1}).json()
    assert [o["status"] for o in found] == ["failed"]
    assert h.client.get("/orders/search", params={"status": "paid", "days": 1}).json() == []


def test_an_exhausted_pool_returns_500_and_logs_the_wait(make, caplog):
    h = make(pool_size=1, pool_timeout_seconds=0.1)
    hold = h.engine.connect()
    try:
        with caplog.at_level(logging.WARNING):
            response = h.client.get("/orders", params={"customer_id": 1})
    finally:
        hold.close()
    assert response.status_code == 500
    assert response.json() == {"detail": "pool timeout"}
    assert "waiting for a database connection" in caplog.text
    assert "pool timeout" in caplog.text
    assert pending(h.reader) == 0


def test_no_wait_is_logged_when_the_pool_has_room(make, caplog):
    h = make()
    with caplog.at_level(logging.WARNING):
        h.client.get("/orders", params={"customer_id": 1})
    assert "waiting for a database connection" not in caplog.text


def test_slow_handler_sleeps_inside_the_handler_only_with_the_fault(make):
    h = make()
    h.client.get("/orders", params={"customer_id": 1})
    assert h.sleeps == []
    h.switch.set("slow_handler")
    h.client.get("/orders", params={"customer_id": 1})
    h.client.get("/orders/search", params={"status": "paid", "days": 1})
    assert h.sleeps == [0.8, 0.8]


def test_slow_handler_does_not_hold_a_connection(make):
    h = make()
    h.switch.set("slow_handler")
    h.client.get("/orders", params={"customer_id": 1})
    assert h.checked_out_during_sleep == [0]


def test_connection_hold_sleeps_while_holding_a_connection(make):
    h = make()
    h.switch.set("connection_hold")
    h.client.get("/orders", params={"customer_id": 1})
    assert h.sleeps == [1.5]
    assert h.checked_out_during_sleep == [1]
    assert h.engine.pool.checkedout() == 0


def test_slow_query_fault_picks_the_slow_statement_and_does_not_sleep_in_the_handler(
    make, monkeypatch
):
    h = make()
    chosen = []

    def spy(slow: bool) -> str:
        chosen.append(slow)
        # SQLite has no pg_sleep, so the plain statement is what actually runs here.
        return search_sql(False)

    monkeypatch.setattr("demo_system.orders.repository.search_sql", spy)
    h.client.get("/orders/search", params={"status": "paid", "days": 1})
    h.switch.set("slow_query")
    h.client.get("/orders/search", params={"status": "paid", "days": 1})
    assert chosen == [False, True]
    assert h.sleeps == []


def test_search_statement_embeds_the_delay_only_in_the_fault_variant():
    assert "pg_sleep" not in search_sql(slow=False)
    assert "pg_sleep" in search_sql(slow=True)


def test_a_slow_statement_is_logged(make, caplog):
    ticks = iter(range(0, 1000, 2))
    h = make()
    h.repo._clock = lambda: next(ticks)
    with caplog.at_level(logging.WARNING):
        h.client.get("/orders", params={"customer_id": 1})
    assert "slow query" in caplog.text


def test_a_fast_statement_is_not_logged(make, caplog):
    h = make()
    with caplog.at_level(logging.WARNING):
        h.client.get("/orders", params={"customer_id": 1})
    assert "slow query" not in caplog.text


@pytest.mark.parametrize("body", [{}, {"customer_id": 1}, {"customer_id": 1, "total_cents": 0}])
def test_checkout_rejects_a_malformed_request(make, body):
    assert make().client.post("/orders", json=body).status_code == 422


def test_orders_accepts_only_its_own_faults(make):
    h = make()
    assert (
        h.client.post("/admin/fault", json={"name": "payment_errors"}, headers=AUTH).status_code
        == 422
    )
    assert (
        h.client.post("/admin/fault", json={"name": "slow_query"}, headers=AUTH).status_code == 200
    )


def test_queries_are_timed_with_both_labels(make):
    h = make()
    h.client.get("/orders", params={"customer_id": 1})
    metrics = {}
    for rm in h.reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                metrics[metric.name] = metric
    point = metrics["db.client.operation.duration"].data.data_points[0]
    assert dict(point.attributes) == {
        "db.operation.name": "select",
        "db.collection.name": "orders",
    }


def test_concurrent_waiters_are_counted_as_pending(make):
    h = make(pool_size=1, pool_timeout_seconds=1.0)
    hold = h.engine.connect()
    seen = []

    def call():
        h.client.get("/orders", params={"customer_id": 1})

    thread = threading.Thread(target=call)
    thread.start()
    for _ in range(100):
        if pending(h.reader) == 1:
            seen.append(1)
            break
        threading.Event().wait(0.01)
    hold.close()
    thread.join()
    assert seen == [1]
    assert pending(h.reader) == 0


def test_a_4xx_from_payments_is_not_retried(make):
    h = make(lambda n, r: httpx.Response(422, json={"detail": "bad"}))
    response = h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert h.payments_calls == 1
    assert response.status_code == 503


def test_a_5xx_from_payments_is_still_retried(make):
    h = make(fail)
    h.client.post("/orders", json={"customer_id": 7, "total_cents": 1})
    assert h.payments_calls == 2


def test_search_rejects_a_window_longer_than_a_year(make):
    h = make()
    assert h.client.get("/orders/search", params={"status": "paid", "days": 366}).status_code == 422
    assert h.client.get("/orders/search", params={"status": "paid", "days": 365}).status_code == 200
