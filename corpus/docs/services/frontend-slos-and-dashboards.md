# Frontend SLOs and dashboards

Owner: Team Lantern. Last reviewed: 2026-11-15.

## Service level objectives

| Objective | Target | Window |
|---|---|---|
| Availability (non-5xx responses) | 99.5% | 30 days |
| Page latency p95 | below 1.5 s | 30 days |

## Dashboards

- **Frontend overview** in Grafana: request rate, error ratio, latency percentiles, and the latency of calls to orders.
- **Shop end-to-end**: one row per service (frontend, orders, payments) to see where latency starts.

## Alerts

| Alert | Condition | Severity |
|---|---|---|
| FrontendHighLatency | p95 above 1.5 s for 10 minutes | warning |
| FrontendErrorBudgetBurn | 5xx ratio above 2% for 5 minutes | page |

When FrontendHighLatency fires, start with the runbook "Frontend is slow". The cause is usually downstream.
