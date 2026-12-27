# Orders high latency

Owner: Team Harbor (orders). Last reviewed: 2026-11-20.

Use this runbook when `orders` responds slowly but without errors and without timeouts.

## Symptoms

- `orders` p95 latency above its 400 ms objective.
- Upstream, the frontend is reported as slow.
- Error rate is normal. Database connection pool usage is normal.

## Diagnosis

1. Confirm latency in `orders`:

   ```promql
   histogram_quantile(0.95, sum by (le) (
     rate(http_server_request_duration_seconds_bucket{service_name="orders"}[5m])))
   ```

2. Find slow traces and open one:

   ```traceql
   { resource.service.name = "orders" && duration > 500ms }
   ```

   Look at where the time goes inside the `orders` server span:
   - A long span inside the handler itself, with short database and payments spans, means the delay is in the orders code. This is the most common pattern after a deploy.
   - A long `SELECT` span means a slow query. Go to [Orders slow database query](orders-slow-database-query.md).
   - A long gap before the first database span means the request waited for a connection. Go to [Orders connection pool exhaustion](orders-connection-pool-exhaustion.md).
   - A long `POST /payments` client span means `payments` is slow.

3. Check whether the latency started with a deploy or a configuration change:

   ```logql
   {service_name="orders"} |= "config" |= "changed"
   ```

## Mitigation

- Delay in handler code after a deploy: roll back the orders revision.
- Delay from a configuration flag: revert the flag.
- Do not scale out first. Extra replicas do not fix a slow code path and they add database connections.

## Escalation

Team Harbor on-call: `harbor-oncall@example.com`.
