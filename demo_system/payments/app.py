import logging
import time
from collections.abc import Callable
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from demo_system.common.faults import FaultSwitch, build_admin_router
from demo_system.payments.fraud_cache import FraudCache
from demo_system.payments.settings import PaymentsSettings

FAULTS = frozenset({"payment_errors", "fraud_cache_leak"})
logger = logging.getLogger("payments")


class Rng(Protocol):
    def random(self) -> float: ...


class AuthorizeRequest(BaseModel):
    card_fingerprint: str = Field(min_length=1, max_length=128)
    amount_cents: int = Field(gt=0)


def create_app(
    settings: PaymentsSettings,
    switch: FaultSwitch,
    admin_token: str,
    rng: Rng,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[FastAPI, FraudCache]:
    app = FastAPI(title="payments")
    cache = FraudCache(
        settings.fraud_cache_max_entries, settings.cache_entry_bytes, settings.leak_entry_bytes
    )
    app.include_router(build_admin_router(switch, admin_token))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/payments/authorize")
    def authorize(request: AuthorizeRequest) -> dict[str, str]:
        cache.lookup(request.card_fingerprint, leak=switch.is_active("fraud_cache_leak"))
        # Stands in for the card processor call, which gives up after its timeout. The fallback
        # processor is the documented mitigation, so it never fails.
        timed_out = settings.processor_latency_seconds > settings.processor_timeout_seconds
        sleep(min(settings.processor_latency_seconds, settings.processor_timeout_seconds))
        if timed_out:
            logger.error("processor timed out")
            raise HTTPException(status_code=500, detail="processor timeout")
        failing = switch.is_active("payment_errors") and settings.processor == "primary"
        if failing and rng.random() < settings.error_rate:
            logger.error("processor returned error")
            raise HTTPException(status_code=500, detail="processor error")
        return {"status": "authorised"}

    return app, cache
