# Frontend is slow

Owner: Team Lantern (frontend). Last reviewed: 2026-11-18.

Use this runbook when users or synthetic checks report that pages in the shop frontend load slowly, but the frontend returns no errors.

## Symptoms

- Page load p95 above 1.5 s on the frontend dashboard.
- `http_server_request_duration_seconds` p95 for `service_name="frontend"` rises, while its error rate stays flat.
- No restarts and no CPU saturation on the frontend replicas.

## Why the frontend is rarely the cause

The frontend renders pages from data it fetches from `orders`. It holds no database and does almost no work of its own. In past incidents a slow frontend was a slow dependency in more than nine cases out of ten. Start downstream, not in the frontend.

## Diagnosis

1. Compare frontend latency with orders latency over the same window:

   ```promql
   histogram_quantile(0.95, sum by (le, service_name) (
     rate(http_server_request_duration_seconds_bucket{service_name=~"frontend|orders"}[5m])))
   ```

   If both curves rise together, the delay comes from `orders`. Continue with [Orders high latency](orders-high-latency.md).

2. Open a slow frontend trace in Tempo and look at the child spans:

   ```traceql
   { resource.service.name = "frontend" && duration > 1s }
   ```

   Check which child span holds most of the time. A long `GET /orders` client span means the time is spent in `orders`.

3. If frontend latency rises alone, check recent frontend deploys and the frontend CPU metric before anything else.

## Mitigation

- If the cause is downstream, follow the runbook for that service. Do not restart the frontend; it does not help.
- If a frontend deploy is the cause, roll back to the previous revision.

## Escalation

Page Team Lantern on-call (`lantern-oncall@example.com`) only when the delay is inside the frontend. For downstream causes, page the owner of that service.
