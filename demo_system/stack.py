"""Host-side client for the compose stack: fault admin routes and the three query APIs."""

import math
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import httpx

from demo_system.ground_truth import LOAD_PROFILES


@dataclass(frozen=True)
class StackUrls:
    prometheus: str
    loki: str
    tempo: str
    services: Mapping[str, str]

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "StackUrls":
        """Defaults to the local compose stack; DEMO_<NAME>_URL points a tool elsewhere."""

        def pick(name: str, default: str) -> str:
            return environ.get(f"DEMO_{name}_URL", default)

        return cls(
            prometheus=pick("PROMETHEUS", LOCAL_URLS.prometheus),
            loki=pick("LOKI", LOCAL_URLS.loki),
            tempo=pick("TEMPO", LOCAL_URLS.tempo),
            services={name: pick(name.upper(), url) for name, url in LOCAL_URLS.services.items()},
        )


# Loopback only: compose binds every port to 127.0.0.1, so the admin token never leaves the host.
LOCAL_URLS = StackUrls(
    prometheus="http://127.0.0.1:9090",
    loki="http://127.0.0.1:3100",
    tempo="http://127.0.0.1:3200",
    services={
        "frontend": "http://127.0.0.1:8001",
        "orders": "http://127.0.0.1:8002",
        "payments": "http://127.0.0.1:8003",
    },
)


class StackClient:
    def __init__(
        self,
        urls: StackUrls,
        admin_token: str,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._urls = urls
        self._token = admin_token
        self._clock = clock
        self._http = httpx.Client(transport=transport, timeout=15.0)

    def set_fault(self, service: str, name: str | None) -> None:
        response = self._http.post(
            f"{self._urls.services[service]}/admin/fault",
            json={"name": name},
            headers={"Authorization": f"Bearer {self._token}"},
        )
        response.raise_for_status()

    def promql(self, query: str) -> float:
        """The largest value across series, or NaN when there is no data.

        NaN and not 0, so a check on an empty stack cannot pass as if it were healthy.
        """
        response = self._http.get(f"{self._urls.prometheus}/api/v1/query", params={"query": query})
        response.raise_for_status()
        values = [float(s["value"][1]) for s in response.json()["data"]["result"]]
        values = [v for v in values if not math.isnan(v)]
        return max(values) if values else math.nan

    def logql(self, query: str, window_seconds: int) -> int:
        end = int(self._clock() * 1_000_000_000)
        start = end - window_seconds * 1_000_000_000
        response = self._http.get(
            f"{self._urls.loki}/loki/api/v1/query_range",
            params={"query": query, "start": start, "end": end, "limit": 1000},
        )
        response.raise_for_status()
        return sum(len(s["values"]) for s in response.json()["data"]["result"])

    def traceql(self, query: str, window_seconds: int) -> int:
        end = int(self._clock())
        response = self._http.get(
            f"{self._urls.tempo}/api/search",
            params={"q": query, "start": end - window_seconds, "end": end, "limit": 20},
        )
        response.raise_for_status()
        return len(response.json().get("traces", []))

    def close(self) -> None:
        self._http.close()


def wait_for(
    condition: Callable[[], bool],
    timeout: float,
    interval: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    deadline = clock() + timeout
    while True:
        if condition():
            return True
        if clock() >= deadline:
            return False
        sleep(interval)


COMPOSE_FILE = str(Path(__file__).resolve().parent / "docker-compose.yml")


def set_load_profile(
    profile: str,
    runner: Callable[..., object] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> None:
    """Restart only the load generator with another profile."""
    if profile not in LOAD_PROFILES:
        raise ValueError(f"unknown load profile {profile!r}")
    env = dict(os.environ if base_env is None else base_env)
    env["LOADGEN_PROFILE"] = profile
    runner(
        ["docker", "compose", "-f", COMPOSE_FILE, "up", "-d", "--no-deps", "loadgen"],
        env=env,
        check=True,
    )
