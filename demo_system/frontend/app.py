import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from demo_system.common.faults import FaultSwitch, build_admin_router
from demo_system.frontend.settings import FrontendSettings

# The frontend renders data from orders and has no failure mode of its own to inject.
FAULTS: frozenset[str] = frozenset()
# Larger values overflow the date arithmetic in orders and look like a real incident.
MAX_SEARCH_DAYS = 365
logger = logging.getLogger("frontend")

_PRODUCTS = [
    {"sku": "mug-01", "name": "Mug", "price_cents": 900},
    {"sku": "tee-02", "name": "T-shirt", "price_cents": 2400},
    {"sku": "cap-03", "name": "Cap", "price_cents": 1500},
]


class CheckoutRequest(BaseModel):
    customer_id: int = Field(gt=0)
    total_cents: int = Field(gt=0)


def create_app(
    settings: FrontendSettings,
    switch: FaultSwitch,
    admin_token: str,
    orders: httpx.Client,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    app = FastAPI(title="frontend")
    app.include_router(build_admin_router(switch, admin_token))
    products_cache: dict[str, Any] = {}

    def call_orders(method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return orders.request(method, path, timeout=settings.orders_timeout_seconds, **kwargs)
        except httpx.TimeoutException:
            logger.warning("orders request timed out after %gs", settings.orders_timeout_seconds)
            raise HTTPException(
                status_code=504, detail="Your orders are taking longer than usual"
            ) from None
        except httpx.HTTPError:
            logger.warning("orders request failed")
            raise HTTPException(status_code=502, detail="Orders is unreachable") from None

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/products")
    def products() -> dict[str, Any]:
        now = clock()
        if not products_cache or now - products_cache["rendered_at"] >= settings.cache_ttl_seconds:
            products_cache.update(rendered_at=now, items=_PRODUCTS)
        return dict(products_cache)

    @app.get("/api/orders")
    def order_history(customer_id: int = Query(gt=0)) -> Any:
        response = call_orders("GET", "/orders", params={"customer_id": customer_id})
        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="Orders returned an error")
        return response.json()

    @app.get("/api/search")
    def search(
        status: str = Query(min_length=1), days: int = Query(default=1, ge=1, le=MAX_SEARCH_DAYS)
    ) -> Any:
        response = call_orders("GET", "/orders/search", params={"status": status, "days": days})
        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="Orders returned an error")
        return response.json()

    @app.post("/api/checkout", status_code=201)
    def checkout(request: CheckoutRequest) -> Any:
        response = call_orders("POST", "/orders", json=request.model_dump())
        if response.status_code == 503:
            raise HTTPException(status_code=503, detail="Checkout is temporarily unavailable")
        if response.status_code != 201:
            raise HTTPException(status_code=502, detail="Orders returned an error")
        return response.json()

    return app
