import logging
import os
import time

import httpx
from opentelemetry import metrics
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import OperationalError

from demo_system.common.faults import FaultSwitch, read_admin_token
from demo_system.common.telemetry import configure_telemetry, load_telemetry_settings
from demo_system.orders.app import FAULTS, create_app
from demo_system.orders.db_metrics import DbMetrics
from demo_system.orders.repository import OrdersRepository
from demo_system.orders.schema import create_schema, orders, seed
from demo_system.orders.settings import load_orders_settings

_SEED_CUSTOMERS = 200
_SEED_ORDERS_PER_CUSTOMER = 25
_DB_WAIT_SECONDS = 60
logger = logging.getLogger("orders")


def _prepare_database(engine) -> None:
    # Compose starts Postgres and orders together, so the first connections can be refused.
    deadline = time.monotonic() + _DB_WAIT_SECONDS
    while True:
        try:
            create_schema(engine)
            break
        except OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)
    with engine.connect() as connection:
        empty = connection.execute(select(func.count()).select_from(orders)).scalar_one() == 0
    if empty:
        seed(engine, _SEED_CUSTOMERS, _SEED_ORDERS_PER_CUSTOMER)


def build():
    settings = load_orders_settings(os.environ)
    switch = FaultSwitch(FAULTS)
    engine = create_engine(
        settings.database_url,
        pool_size=settings.pool_size,
        # No overflow: the pool maximum must equal pool_size, or the max gauge would lie.
        max_overflow=0,
        pool_timeout=settings.pool_timeout_seconds,
    )
    _prepare_database(engine)
    SQLAlchemyInstrumentor().instrument(engine=engine)
    repo = OrdersRepository(
        engine,
        DbMetrics(metrics.get_meter("orders"), settings.pool_size),
        switch,
        settings,
    )
    payments = httpx.Client(base_url=settings.payments_url)
    app = create_app(settings, switch, read_admin_token(os.environ), repo, payments)
    configure_telemetry(load_telemetry_settings(os.environ), app)
    return app


app = build()
