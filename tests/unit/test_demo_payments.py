import logging

import pytest
from fastapi.testclient import TestClient

from demo_system.common.faults import FaultSwitch
from demo_system.payments.app import FAULTS, create_app
from demo_system.payments.fraud_cache import FraudCache
from demo_system.payments.settings import PaymentsSettings, load_payments_settings
from demo_system.payments.watchdog import MemoryWatchdog

TOKEN = "t"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BODY = {"card_fingerprint": "card-1", "amount_cents": 1200}


def test_bounded_cache_evicts_the_oldest_entry():
    cache = FraudCache(max_entries=2, entry_bytes=8, leak_entry_bytes=64)
    for fingerprint in ("a", "b", "c"):
        cache.lookup(fingerprint, leak=False)
    assert len(cache) == 2
    assert cache.lookup("a", leak=False) is False  # evicted, so a miss again


def test_a_repeated_fingerprint_is_a_hit_and_does_not_grow_the_cache():
    cache = FraudCache(max_entries=5, entry_bytes=8, leak_entry_bytes=64)
    assert cache.lookup("a", leak=False) is False
    assert cache.lookup("a", leak=False) is True
    assert len(cache) == 1


@pytest.mark.parametrize("bound", [None, 0])
def test_no_bound_means_the_cache_grows_without_limit(bound):
    cache = FraudCache(max_entries=bound, entry_bytes=8, leak_entry_bytes=64)
    for i in range(50):
        cache.lookup(f"f{i}", leak=False)
    assert len(cache) == 50


def test_leak_mode_ignores_the_bound_and_holds_larger_entries():
    cache = FraudCache(max_entries=2, entry_bytes=8, leak_entry_bytes=64)
    for i in range(10):
        cache.lookup(f"f{i}", leak=True)
    assert len(cache) == 10
    assert cache.bytes_held == 10 * 64


def test_normal_entries_are_small():
    cache = FraudCache(max_entries=10, entry_bytes=8, leak_entry_bytes=64)
    cache.lookup("a", leak=False)
    assert cache.bytes_held == 8


def test_watchdog_does_nothing_below_the_threshold():
    breaches = []
    dog = MemoryWatchdog(
        limit_bytes=1000, threshold=0.9, read_rss=lambda: 899, on_breach=breaches.append
    )
    assert dog.check() is False
    assert breaches == []


def test_watchdog_reports_the_breach_once_at_the_threshold():
    breaches = []
    dog = MemoryWatchdog(
        limit_bytes=1000, threshold=0.9, read_rss=lambda: 900, on_breach=breaches.append
    )
    assert dog.check() is True
    assert dog.check() is True
    assert breaches == [900]


def test_settings_defaults_match_the_corpus():
    s = load_payments_settings({})
    assert s.processor == "primary"
    assert s.processor_timeout_seconds == 1.5
    assert s.memory_limit_bytes == 512 * 1024 * 1024


@pytest.mark.parametrize("value, expected", [("10000", 10000), ("0", None), ("", None)])
def test_cache_bound_unset_or_zero_means_unbounded(value, expected):
    env = {"PAYMENTS_FRAUD_CACHE_MAX_ENTRIES": value}
    assert load_payments_settings(env).fraud_cache_max_entries == expected


def test_cache_bound_unset_entirely_means_unbounded():
    assert load_payments_settings({}).fraud_cache_max_entries is None


@pytest.mark.parametrize(
    "limit, expected", [("512Mi", 512 * 1024**2), ("1Gi", 1024**3), ("2048", 2048)]
)
def test_memory_limit_accepts_kubernetes_style_quantities(limit, expected):
    assert load_payments_settings({"PAYMENTS_MEMORY_LIMIT": limit}).memory_limit_bytes == expected


def test_processor_must_be_primary_or_fallback():
    with pytest.raises(ValueError):
        load_payments_settings({"PAYMENTS_PROCESSOR": "other"})


class Rng:
    def __init__(self, value: float) -> None:
        self.value = value

    def random(self) -> float:
        return self.value


def make_client(random_value: float = 0.99, **overrides):
    settings = PaymentsSettings(
        **{
            "processor": "primary",
            "processor_timeout_seconds": 1.5,
            "fraud_cache_max_entries": 100,
            "memory_limit_bytes": 512 * 1024**2,
            "error_rate": 0.5,
            "processor_latency_seconds": 0.0,
            "cache_entry_bytes": 8,
            "leak_entry_bytes": 64,
            **overrides,
        }
    )
    switch = FaultSwitch(FAULTS)
    app, cache = create_app(settings, switch, TOKEN, Rng(random_value))
    return TestClient(app), switch, cache


def test_authorise_succeeds_when_no_fault_is_active():
    client, _, _ = make_client()
    response = client.post("/payments/authorize", json=BODY)
    assert response.status_code == 200
    assert response.json() == {"status": "authorised"}


@pytest.mark.parametrize(
    "body",
    [{}, {"card_fingerprint": "", "amount_cents": 1}, {"card_fingerprint": "x", "amount_cents": 0}],
)
def test_authorise_rejects_a_malformed_request(body):
    client, _, _ = make_client()
    assert client.post("/payments/authorize", json=body).status_code == 422


def test_payment_errors_fault_fails_a_request_when_the_draw_is_below_the_rate(caplog):
    client, switch, _ = make_client(random_value=0.1)
    switch.set("payment_errors")
    with caplog.at_level(logging.ERROR):
        response = client.post("/payments/authorize", json=BODY)
    assert response.status_code == 500
    assert "processor returned error" in caplog.text


def test_payment_errors_fault_lets_a_request_through_when_the_draw_is_above_the_rate():
    client, switch, _ = make_client(random_value=0.9)
    switch.set("payment_errors")
    assert client.post("/payments/authorize", json=BODY).status_code == 200


def test_no_errors_without_the_fault_even_on_a_low_draw():
    client, _, _ = make_client(random_value=0.0)
    assert client.post("/payments/authorize", json=BODY).status_code == 200


def test_leak_fault_makes_the_cache_ignore_its_bound():
    client, switch, cache = make_client(fraud_cache_max_entries=2)
    switch.set("fraud_cache_leak")
    for i in range(6):
        client.post("/payments/authorize", json={**BODY, "card_fingerprint": f"c{i}"})
    assert len(cache) == 6


def test_without_the_leak_fault_the_cache_stays_bounded():
    client, _, cache = make_client(fraud_cache_max_entries=2)
    for i in range(6):
        client.post("/payments/authorize", json={**BODY, "card_fingerprint": f"c{i}"})
    assert len(cache) == 2


def test_payments_accepts_only_its_own_faults():
    client, _, _ = make_client()
    assert client.post("/admin/fault", json={"name": "slow_query"}, headers=AUTH).status_code == 422
    assert (
        client.post("/admin/fault", json={"name": "payment_errors"}, headers=AUTH).status_code
        == 200
    )


def test_health_needs_no_token():
    client, _, _ = make_client()
    assert client.get("/health").json() == {"status": "ok"}


def test_fallback_processor_does_not_fail_even_with_the_fault_on():
    client, switch, _ = make_client(random_value=0.0, processor="fallback")
    switch.set("payment_errors")
    assert client.post("/payments/authorize", json=BODY).status_code == 200


def make_slow_client(latency: float, timeout: float):
    settings = PaymentsSettings(
        processor="primary",
        processor_timeout_seconds=timeout,
        fraud_cache_max_entries=100,
        memory_limit_bytes=512 * 1024**2,
        error_rate=0.5,
        processor_latency_seconds=latency,
        cache_entry_bytes=8,
        leak_entry_bytes=64,
    )
    sleeps: list[float] = []
    app, _ = create_app(settings, FaultSwitch(FAULTS), TOKEN, Rng(0.99), sleeps.append)
    return TestClient(app), sleeps


def test_a_processor_slower_than_its_timeout_fails_after_waiting_only_the_timeout(caplog):
    client, sleeps = make_slow_client(latency=2.0, timeout=1.5)
    with caplog.at_level(logging.ERROR):
        response = client.post("/payments/authorize", json=BODY)
    assert response.status_code == 500
    assert sleeps == [1.5]
    assert "processor timed out" in caplog.text


def test_a_processor_within_its_timeout_succeeds_after_its_full_latency():
    client, sleeps = make_slow_client(latency=0.5, timeout=1.5)
    assert client.post("/payments/authorize", json=BODY).status_code == 200
    assert sleeps == [0.5]
