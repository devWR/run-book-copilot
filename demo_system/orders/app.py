import logging
import time
from collections.abc import Callable
from datetime import timedelta

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from demo_system.common.faults import FaultSwitch, build_admin_router
from demo_system.orders.repository import OrdersRepository, PoolTimeout
from demo_system.orders.schema import utc_now
from demo_system.orders.settings import OrdersSettings

FAULTS = frozenset({"slow_handler", "slow_query", "connection_hold"})
MAX_SEARCH_DAYS = 365
logger = logging.getLogger("orders")


class CheckoutRequest(BaseModel):
    customer_id: int = Field(gt=0)
    total_cents: int = Field(gt=0)


def create_app(
    settings: OrdersSettings,
    switch: FaultSwitch,
    admin_token: str,
    repo: OrdersRepository,
    payments: httpx.Client,
    sleep: Callable[[float], None] = time.sleep,
) -> FastAPI:
    app = FastAPI(title="orders")
    app.include_router(build_admin_router(switch, admin_token))

    @app.exception_handler(PoolTimeout)
    def pool_timeout(_request, _exc) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "pool timeout"})

    def authorise(order_id: int, total_cents: int) -> bool:
        for _attempt in range(1 + settings.payments_retries):
            try:
                response = payments.post(
                    "/payments/authorize",
                    json={"card_fingerprint": f"order-{order_id}", "amount_cents": total_cents},
                    timeout=settings.payments_timeout_seconds,
                )
                if response.status_code == 200:
                    return True
                retryable = response.status_code >= 500
            except httpx.HTTPError:
                retryable = True
            logger.warning("payment call failed")
            # A 4xx cannot succeed on a second try, so it would only double the load on payments.
            if not retryable:
                break
        return False

    def record_outcome(order_id: int, status: str) -> bool:
        # Payment already happened, so a lost update leaves a charged order marked pending.
        # Under pool exhaustion that is likely, so retry once, after a pause so the retry
        # does not hit the same exhausted pool at once.
        for attempt in range(2):
            try:
                repo.set_status(order_id, status)
                return True
            except PoolTimeout:
                if attempt == 0:
                    sleep(settings.status_retry_backoff_seconds)
        logger.error("order left pending: id=%s intended status=%s", order_id, status)
        return False

    def maybe_delay_handler() -> None:
        # Sleeps outside any database call, so the slow time sits in the handler span alone.
        if switch.is_active("slow_handler"):
            sleep(settings.handler_delay_seconds)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/orders", status_code=201, response_model=None)
    def checkout(request: CheckoutRequest) -> dict[str, int | str] | JSONResponse:
        # No connection is held across the payments call: each repository call opens its own.
        order_id = repo.insert_pending(request.customer_id, request.total_cents)
        paid = authorise(order_id, request.total_cents)
        recorded = record_outcome(order_id, "paid" if paid else "failed")
        if not paid:
            raise HTTPException(status_code=503, detail="payment service unavailable")
        if not recorded:
            # The customer was charged: a plain 500 would invite a retry and a second charge.
            return JSONResponse(
                status_code=202,
                content={"id": order_id, "status": "pending", "detail": "payment taken"},
            )
        return {"id": order_id, "status": "paid"}

    @app.get("/orders")
    def history(customer_id: int = Query(gt=0)) -> list[dict]:
        maybe_delay_handler()
        return repo.history(customer_id)

    @app.get("/orders/search")
    def search(
        status: str = Query(min_length=1), days: int = Query(default=1, ge=1, le=MAX_SEARCH_DAYS)
    ) -> list[dict]:
        maybe_delay_handler()
        return repo.search(status, utc_now() - timedelta(days=days))

    return app
