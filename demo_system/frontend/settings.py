from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class FrontendSettings:
    orders_url: str
    orders_timeout_seconds: float
    cache_ttl_seconds: float


def load_frontend_settings(env: Mapping[str, str]) -> FrontendSettings:
    return FrontendSettings(
        orders_url=env.get("FRONTEND_ORDERS_URL", "http://orders").strip(),
        orders_timeout_seconds=float(env.get("FRONTEND_ORDERS_TIMEOUT_SECONDS", "3")),
        cache_ttl_seconds=float(env.get("FRONTEND_CACHE_TTL_SECONDS", "30")),
    )
