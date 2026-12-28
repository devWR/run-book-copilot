import logging
import os
import random
import signal
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

logger = logging.getLogger("loadgen")

# Peak must exceed the orders pool size (10), or the pool-exhaustion fault cannot show itself.
_PROFILES = {"normal": (4, 0.2), "peak": (16, 0.05)}


@dataclass(frozen=True)
class LoadgenSettings:
    target: str
    profile: str
    concurrency: int
    pause_seconds: float
    customers: int


@dataclass(frozen=True)
class RequestSpec:
    method: str
    path: str
    params: dict[str, Any] = field(default_factory=dict)
    json: dict[str, Any] | None = None


class Rng(Protocol):
    def random(self) -> float: ...

    def randint(self, a: int, b: int) -> int: ...


def load_loadgen_settings(env: Mapping[str, str]) -> LoadgenSettings:
    profile = env.get("LOADGEN_PROFILE", "normal").strip()
    if profile not in _PROFILES:
        raise ValueError(f"LOADGEN_PROFILE must be one of {sorted(_PROFILES)}")
    concurrency, pause = _PROFILES[profile]
    return LoadgenSettings(
        target=env.get("LOADGEN_TARGET", "http://frontend").strip(),
        profile=profile,
        concurrency=int(env.get("LOADGEN_CONCURRENCY", concurrency)),
        pause_seconds=float(env.get("LOADGEN_PAUSE_SECONDS", pause)),
        customers=int(env.get("LOADGEN_CUSTOMERS", "200")),
    )


def pick_request(rng: Rng, customers: int) -> RequestSpec:
    customer = rng.randint(1, customers)
    draw = rng.random()
    if draw < 0.3:
        return RequestSpec(
            "POST",
            "/api/checkout",
            json={"customer_id": customer, "total_cents": 500 + rng.randint(0, 5000)},
        )
    if draw < 0.8:
        return RequestSpec("GET", "/api/orders", params={"customer_id": customer})
    return RequestSpec("GET", "/api/search", params={"status": "paid", "days": 1})


def run_worker(
    client: httpx.Client,
    settings: LoadgenSettings,
    rng: Rng,
    stop: threading.Event,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    while not stop.is_set():
        spec = pick_request(rng, settings.customers)
        try:
            client.request(spec.method, spec.path, params=spec.params, json=spec.json, timeout=10)
        except httpx.HTTPError as error:
            # Errors are the point during a fault; the load must keep going.
            logger.debug("request failed: %s", type(error).__name__)
        sleep(settings.pause_seconds)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = load_loadgen_settings(os.environ)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    logger.info("profile=%s concurrency=%d", settings.profile, settings.concurrency)
    client = httpx.Client(
        base_url=settings.target,
        limits=httpx.Limits(max_connections=settings.concurrency * 2),
    )
    threads = [
        threading.Thread(target=run_worker, args=(client, settings, random.Random(), stop))
        for _ in range(settings.concurrency)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
