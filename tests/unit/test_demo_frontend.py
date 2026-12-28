import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from demo_system.common.faults import FaultSwitch
from demo_system.frontend.app import FAULTS, create_app
from demo_system.frontend.settings import FrontendSettings, load_frontend_settings

TOKEN = "t"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_client(handler, cache_ttl=30.0, clock=lambda: 0.0):
    settings = FrontendSettings(
        orders_url="http://orders", orders_timeout_seconds=3.0, cache_ttl_seconds=cache_ttl
    )
    orders = httpx.Client(base_url=settings.orders_url, transport=httpx.MockTransport(handler))
    return TestClient(create_app(settings, FaultSwitch(FAULTS), TOKEN, orders, clock))


def test_settings_defaults_match_the_corpus():
    s = load_frontend_settings({})
    assert (s.orders_url, s.orders_timeout_seconds, s.cache_ttl_seconds) == (
        "http://orders",
        3.0,
        30.0,
    )


def test_order_history_is_passed_through():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json=[{"id": 1}])

    response = make_client(handler).get("/api/orders", params={"customer_id": 4})
    assert response.status_code == 200 and response.json() == [{"id": 1}]
    assert seen == ["http://orders/orders?customer_id=4"]


def test_a_slow_orders_call_shows_the_waiting_message_and_logs_the_timeout(caplog):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with caplog.at_level(logging.WARNING):
        response = make_client(handler).get("/api/orders", params={"customer_id": 4})
    assert response.status_code == 504
    assert response.json() == {"detail": "Your orders are taking longer than usual"}
    assert "orders request timed out after 3s" in caplog.text


def test_search_is_passed_through_and_times_out_the_same_way(caplog):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with caplog.at_level(logging.WARNING):
        response = make_client(handler).get("/api/search", params={"status": "paid", "days": 1})
    assert response.status_code == 504
    assert "orders request timed out after 3s" in caplog.text


def test_checkout_passes_a_success_through():
    def handler(request):
        return httpx.Response(201, json={"id": 9, "status": "paid"})

    response = make_client(handler).post(
        "/api/checkout", json={"customer_id": 1, "total_cents": 500}
    )
    assert response.status_code == 201 and response.json() == {"id": 9, "status": "paid"}


def test_an_orders_503_becomes_the_checkout_unavailable_message():
    def handler(request):
        return httpx.Response(503, json={"detail": "payment service unavailable"})

    response = make_client(handler).post(
        "/api/checkout", json={"customer_id": 1, "total_cents": 500}
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Checkout is temporarily unavailable"}


def test_an_orders_500_is_a_502_from_the_frontend():
    def handler(request):
        return httpx.Response(500, json={"detail": "pool timeout"})

    response = make_client(handler).get("/api/orders", params={"customer_id": 4})
    assert response.status_code == 502


def test_the_product_page_is_cached_for_the_ttl():
    now = [0.0]
    client = make_client(lambda r: httpx.Response(200), cache_ttl=30.0, clock=lambda: now[0])
    first = client.get("/products").json()["rendered_at"]
    now[0] = 10.0
    assert client.get("/products").json()["rendered_at"] == first
    now[0] = 31.0
    assert client.get("/products").json()["rendered_at"] != first


def test_the_frontend_has_no_faults_of_its_own():
    client = make_client(lambda r: httpx.Response(200))
    assert client.post("/admin/fault", json={"name": "slow_query"}, headers=AUTH).status_code == 422
    assert client.post("/admin/fault", json={"name": None}, headers=AUTH).status_code == 200


@pytest.mark.parametrize("path", ["/api/orders", "/api/search"])
def test_missing_query_parameters_are_422(path):
    assert make_client(lambda r: httpx.Response(200)).get(path).status_code == 422


def test_search_rejects_a_window_longer_than_a_year():
    client = make_client(lambda r: httpx.Response(200, json=[]))
    assert client.get("/api/search", params={"status": "paid", "days": 366}).status_code == 422
    assert client.get("/api/search", params={"status": "paid", "days": 365}).status_code == 200
