# Payments SLOs and dashboards

Owner: Team Ledger. Last reviewed: 2026-11-19.

## Service level objectives

| Objective | Target | Window |
|---|---|---|
| Availability (non-5xx responses) | 99.9% | 30 days |
| Authorisation latency p95 | below 800 ms | 30 days |

## Dashboards

- **Payments overview**: request rate, error ratio, latency, processor errors.
- **Payments runtime**: process memory against the 512 MiB limit, restarts.

## Alerts

| Alert | Condition | Severity | Runbook |
|---|---|---|---|
| PaymentsErrorRatio | 5xx ratio above 1% for 5 minutes | page | Payments 5xx errors |
| PaymentsMemoryHigh | memory above 80% of the limit for 15 minutes | warning | Payments memory leak |
| PaymentsRestarting | more than 2 restarts in 1 hour | page | Payments restarts sometimes |
