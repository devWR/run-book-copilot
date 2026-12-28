from datetime import UTC, datetime, timedelta

from sqlalchemy import (
    Column,
    DateTime,
    Engine,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    insert,
)

metadata = MetaData()

orders = Table(
    "orders",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("customer_id", Integer, nullable=False),
    Column("status", String(16), nullable=False),
    Column("total_cents", Integer, nullable=False),
    Column("created_at", DateTime, nullable=False),
    Index("orders_customer_id_idx", "customer_id"),
    Index("orders_created_at_idx", "created_at"),
)

order_items = Table(
    "order_items",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("order_id", Integer, ForeignKey("orders.id"), nullable=False),
    Column("sku", String(32), nullable=False),
    Column("quantity", Integer, nullable=False),
    Index("order_items_order_id_idx", "order_id"),
)


def utc_now() -> datetime:
    # Naive UTC: the columns hold no time zone, so every writer and reader must agree on one.
    return datetime.now(UTC).replace(tzinfo=None)


def create_schema(engine: Engine) -> None:
    metadata.create_all(engine)


def seed(engine: Engine, customers: int, orders_per_customer: int) -> None:
    """Idempotent only on an empty table: a second call adds rows again."""
    now = utc_now()
    rows = [
        {
            "customer_id": customer,
            "status": "paid",
            "total_cents": 1000 + n,
            "created_at": now - timedelta(minutes=n + customer),
        }
        for customer in range(1, customers + 1)
        for n in range(orders_per_customer)
    ]
    if not rows:
        return
    with engine.begin() as connection:
        connection.execute(insert(orders), rows)
