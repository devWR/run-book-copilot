# Orders SLOs and dashboards

Owner: Team Harbor. Last reviewed: 2026-11-20.

## Service level objectives

| Objective | Target | Window |
|---|---|---|
| Availability (non-5xx responses) | 99.5% | 30 days |
| Latency p95 | below 400 ms | 30 days |
| Checkout success | 99% | 30 days |

## Dashboards

- **Orders overview**: request rate, status codes, latency by route.
- **Orders database**: query duration by operation, connection pool used versus max, pending connection requests.
- **Shop end-to-end**: shows whether latency starts in frontend, orders or payments.

## Alerts

| Alert | Condition | Severity | Runbook |
|---|---|---|---|
| OrdersHighLatency | p95 above 400 ms for 10 minutes | warning | Orders high latency |
| Orders503Spike | 503 ratio above 2% for 5 minutes | page | Orders returns 503 |
| OrdersPoolSaturated | pool used equals max for 5 minutes | page | Orders connection pool exhaustion |
| OrdersSlowQueries | query p95 above 200 ms for 10 minutes | warning | Orders slow database query |
