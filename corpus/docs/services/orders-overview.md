# Orders service overview

Owner: Team Harbor. On-call: `harbor-oncall@example.com`. Last reviewed: 2026-11-20.

## What it does

`orders` creates orders, stores them in Postgres, and calls `payments` to authorise the payment at checkout. It also serves order history and order search to the frontend.

## Dependencies

| Dependency | Protocol | Used for | Timeout | Retries |
|---|---|---|---|---|
| Postgres (`orders` database) | SQL | order storage | 5 s pool wait | none |
| `payments` | HTTP | authorise payments | 2 s | 1 |

## Request flow at checkout

1. Frontend calls `POST /orders`.
2. Orders opens a transaction and inserts the order with status `pending`.
3. Orders commits, then calls `POST /payments/authorize`. The transaction is closed before the payment call, so no connection is held during it.
4. Orders updates the order to `paid` or `failed`.

## Failure behaviour

- Payments fails twice (the call plus one retry): orders returns **503** with `payment service unavailable`.
- No database connection within 5 s: orders returns **500** with `pool timeout`.
- Bugs in orders return **500**.

## Runtime

- Python 3.12, FastAPI, SQLAlchemy with a connection pool.
- Telemetry over OTLP with `service.name = orders`. Exports database client metrics, including connection pool usage.
