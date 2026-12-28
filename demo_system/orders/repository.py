import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Engine, bindparam, insert, text, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from demo_system.common.faults import FaultSwitch
from demo_system.orders.db_metrics import DbMetrics
from demo_system.orders.schema import orders, utc_now
from demo_system.orders.settings import OrdersSettings

logger = logging.getLogger("orders")

_HISTORY_SQL = text(
    "SELECT id, customer_id, status, total_cents, created_at FROM orders "
    "WHERE customer_id = :customer_id ORDER BY created_at DESC, id DESC LIMIT 20"
)


class PoolTimeout(RuntimeError):
    pass


def search_sql(slow: bool) -> str:
    # The slow variant stands in for a missing index: the delay sits inside the statement, so the
    # database span is long and `db.statement` shows it, as a real sequential scan would.
    source = "orders AS o, pg_sleep(:delay) AS slow" if slow else "orders AS o"
    return (
        "SELECT o.id, o.customer_id, o.status, o.total_cents, o.created_at "
        f"FROM {source} WHERE o.status = :status AND o.created_at > :since "
        "ORDER BY o.created_at DESC LIMIT 50"
    )


def _row(mapping: Any) -> dict[str, Any]:
    created = mapping["created_at"]
    return {
        "id": mapping["id"],
        "customer_id": mapping["customer_id"],
        "status": mapping["status"],
        "total_cents": mapping["total_cents"],
        "created_at": created.isoformat() if isinstance(created, datetime) else str(created),
    }


class OrdersRepository:
    def __init__(
        self,
        engine: Engine,
        metrics: DbMetrics,
        switch: FaultSwitch,
        settings: OrdersSettings,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._engine = engine
        self._metrics = metrics
        self._switch = switch
        self._settings = settings
        self._sleep = sleep
        self._clock = clock

    @contextmanager
    def _connection(self) -> Iterator[Connection]:
        # The pool gives no event for "a caller is waiting", so a full pool is detected up front.
        if self._engine.pool.checkedout() >= self._settings.pool_size:
            logger.warning("waiting for a database connection")
        try:
            with self._metrics.waiting():
                connection = self._engine.connect()
        except PoolTimeoutError:
            logger.error("pool timeout")
            raise PoolTimeout from None
        try:
            if self._switch.is_active("connection_hold"):
                self._sleep(self._settings.hold_seconds)
            yield connection
        finally:
            connection.close()

    def _run(self, connection: Connection, operation: str, statement: Any, params: Any = None):
        start = self._clock()
        with self._metrics.timed_query(operation, "orders"):
            result = connection.execute(statement, params or {})
            rows = result.mappings().all() if result.returns_rows else result
        elapsed_ms = (self._clock() - start) * 1000
        if elapsed_ms > self._settings.slow_query_log_ms:
            logger.warning("slow query: %s took %.0f ms", operation, elapsed_ms)
        return rows

    def insert_pending(self, customer_id: int, total_cents: int) -> int:
        # Explicit RETURNING: Postgres returns rows for an insert implicitly and SQLite does not,
        # so relying on the default made the two dialects take different paths.
        statement = (
            insert(orders)
            .values(
                customer_id=customer_id,
                status="pending",
                total_cents=total_cents,
                created_at=utc_now(),
            )
            .returning(orders.c.id)
        )
        with self._connection() as connection:
            rows = self._run(connection, "insert", statement)
            connection.commit()
            return int(rows[0]["id"])

    def set_status(self, order_id: int, status: str) -> None:
        statement = update(orders).where(orders.c.id == order_id).values(status=status)
        with self._connection() as connection:
            self._run(connection, "update", statement)
            connection.commit()

    def history(self, customer_id: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = self._run(connection, "select", _HISTORY_SQL, {"customer_id": customer_id})
        return [_row(r) for r in rows]

    def search(self, status: str, since: datetime) -> list[dict[str, Any]]:
        slow = self._switch.is_active("slow_query")
        statement = text(search_sql(slow)).bindparams(bindparam("since", type_=DateTime))
        params: dict[str, Any] = {"status": status, "since": since}
        if slow:
            params["delay"] = self._settings.query_delay_seconds
        with self._connection() as connection:
            rows = self._run(connection, "select", statement, params)
        return [_row(r) for r in rows]
