from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class OrdersSettings:
    database_url: str
    pool_size: int
    pool_timeout_seconds: float
    payments_url: str
    payments_timeout_seconds: float
    payments_retries: int
    status_retry_backoff_seconds: float
    slow_query_log_ms: int
    # The fields below tune the demo faults; the corpus does not document them.
    handler_delay_seconds: float
    query_delay_seconds: float
    hold_seconds: float


def load_orders_settings(env: Mapping[str, str]) -> OrdersSettings:
    url = env.get("ORDERS_DATABASE_URL", "").strip()
    if not url:
        raise ValueError("ORDERS_DATABASE_URL must be set")
    return OrdersSettings(
        database_url=url,
        pool_size=int(env.get("ORDERS_DB_POOL_SIZE", "10")),
        pool_timeout_seconds=float(env.get("ORDERS_DB_POOL_TIMEOUT_SECONDS", "5")),
        payments_url=env.get("ORDERS_PAYMENTS_URL", "http://payments").strip(),
        payments_timeout_seconds=float(env.get("ORDERS_PAYMENTS_TIMEOUT_SECONDS", "2")),
        payments_retries=int(env.get("ORDERS_PAYMENTS_RETRIES", "1")),
        status_retry_backoff_seconds=float(env.get("ORDERS_STATUS_RETRY_BACKOFF_SECONDS", "0.1")),
        slow_query_log_ms=int(env.get("ORDERS_SLOW_QUERY_LOG_MS", "500")),
        handler_delay_seconds=float(env.get("ORDERS_FAULT_HANDLER_DELAY_SECONDS", "0.8")),
        query_delay_seconds=float(env.get("ORDERS_FAULT_QUERY_DELAY_SECONDS", "2.5")),
        hold_seconds=float(env.get("ORDERS_FAULT_HOLD_SECONDS", "1.5")),
    )
