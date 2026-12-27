# Orders timeouts

Owner: Team Harbor (orders). Last reviewed: 2026-11-21.

Use this runbook when callers of `orders` time out, usually the frontend after 3 seconds.

## Symptoms

- Frontend logs show `orders request timed out after 3s`.
- `orders` p99 latency above 3 s, while p50 may still look normal.
- Only some endpoints are affected, most often `GET /orders/search`.

## Diagnosis

1. Find which endpoints are slow:

   ```promql
   histogram_quantile(0.99, sum by (le, http_route) (
     rate(http_server_request_duration_seconds_bucket{service_name="orders"}[5m])))
   ```

2. Open a slow trace for that route:

   ```traceql
   { resource.service.name = "orders" && span.http.route = "/orders/search" && duration > 2s }
   ```

   If a single database span takes most of the time, the cause is a slow query. Continue with [Orders slow database query](orders-slow-database-query.md).

3. Check the query time metric:

   ```promql
   histogram_quantile(0.95, sum by (le, db_operation_name) (
     rate(db_client_operation_duration_seconds_bucket{service_name="orders"}[5m])))
   ```

4. If database spans are short but there is a long wait before them, check pool exhaustion instead.

## Mitigation

Fix the slow query; see the linked runbook. Raising the frontend timeout only hides the problem.

## Escalation

Team Harbor on-call: `harbor-oncall@example.com`.
