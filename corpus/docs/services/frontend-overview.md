# Frontend service overview

Owner: Team Lantern. On-call: `lantern-oncall@example.com`. Last reviewed: 2026-11-15.

## What it does

`frontend` serves the shop web pages and a small JSON API for the browser. It renders product, cart and order history pages. It keeps no data of its own.

## Dependencies

| Dependency | Protocol | Used for | Timeout |
|---|---|---|---|
| `orders` | HTTP | create orders, read order history | 3 s |

The frontend does not call `payments` directly. Checkout goes through `orders`, which calls `payments`.

## Runtime

- Python 3.12, FastAPI, served by uvicorn.
- One replica by default, scaled to zero when idle. Cold start takes about 10 seconds.
- Telemetry: traces, metrics and logs over OTLP with `service.name = frontend`.

## Failure behaviour

- If `orders` does not answer within 3 s, the frontend shows "Your orders are taking longer than usual" and logs `orders request timed out after 3s`.
- If `orders` returns 503, the frontend shows "Checkout is temporarily unavailable".
