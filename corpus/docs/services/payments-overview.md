# Payments service overview

Owner: Team Ledger. On-call: `ledger-oncall@example.com`. Last reviewed: 2026-11-19.

## What it does

`payments` authorises card payments for orders. It checks a request against fraud rules and then calls the card processor sandbox. It is called only by `orders`.

## Dependencies

| Dependency | Protocol | Used for | Timeout |
|---|---|---|---|
| Card processor sandbox | HTTPS | authorise the card | 1.5 s |
| Fallback processor | HTTPS | used when `PAYMENTS_PROCESSOR=fallback` | 1.5 s |

Payments has no database. It keeps an in-process cache of fraud-rule results, keyed by card fingerprint.

## Failure behaviour

- Processor errors and bugs return **500** to orders. Orders then returns 503 to its caller.
- When memory reaches the 512 MiB limit, the process is killed and the replica restarts.

## Runtime

- Python 3.12, FastAPI, uvicorn. Memory limit 512 MiB.
- Telemetry over OTLP with `service.name = payments`. Exports the process memory metric `process_memory_usage_bytes`.
