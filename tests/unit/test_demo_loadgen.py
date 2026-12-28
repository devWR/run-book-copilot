import threading

import httpx
import pytest

from demo_system.loadgen.traffic import (
    LoadgenSettings,
    load_loadgen_settings,
    pick_request,
    run_worker,
)


def test_profiles_set_the_concurrency():
    normal = load_loadgen_settings({"LOADGEN_PROFILE": "normal"})
    peak = load_loadgen_settings({"LOADGEN_PROFILE": "peak"})
    assert normal.concurrency < 10 < peak.concurrency


def test_normal_is_the_default_profile():
    assert load_loadgen_settings({}).profile == "normal"


def test_an_unknown_profile_is_rejected():
    with pytest.raises(ValueError):
        load_loadgen_settings({"LOADGEN_PROFILE": "huge"})


def test_explicit_concurrency_overrides_the_profile():
    assert load_loadgen_settings({"LOADGEN_CONCURRENCY": "3"}).concurrency == 3


class Rng:
    def __init__(self, *values: float) -> None:
        self.values = list(values)

    def random(self) -> float:
        return self.values.pop(0)

    def randint(self, a: int, b: int) -> int:
        return a


@pytest.mark.parametrize(
    "draw, method, path",
    [
        (0.0, "POST", "/api/checkout"),
        (0.5, "GET", "/api/orders"),
        (0.95, "GET", "/api/search"),
    ],
)
def test_the_mix_covers_checkout_history_and_search(draw, method, path):
    spec = pick_request(Rng(draw), customers=200)
    assert (spec.method, spec.path) == (method, path)


def test_requests_name_a_customer_within_range():
    spec = pick_request(Rng(0.5), customers=200)
    assert spec.params == {"customer_id": 1}


def settings(**kw) -> LoadgenSettings:
    base = dict(
        target="http://frontend", profile="normal", concurrency=1, pause_seconds=0.0, customers=5
    )
    return LoadgenSettings(**{**base, **kw})


def test_a_worker_sends_requests_until_stopped_and_survives_errors():
    stop = threading.Event()
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if len(seen) == 2:
            raise httpx.ConnectError("down", request=request)
        if len(seen) >= 4:
            stop.set()
        return httpx.Response(200, json={})

    client = httpx.Client(base_url="http://frontend", transport=httpx.MockTransport(handler))
    import random

    run_worker(client, settings(), random.Random(1), stop, sleep=lambda s: None)
    assert len(seen) >= 4
