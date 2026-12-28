# Orders returns 503

Owner: Team Harbor (orders). Last reviewed: 2026-11-22.

Use this runbook when callers of `orders` see HTTP 503 responses.

## How orders produces a 503

`orders` returns 503 when a dependency it needs to finish the request fails. It does not return 503 for its own bugs or for a full connection pool; those are 500 (`pool timeout` after 5 s without a database connection). If you see 500 with `pool timeout`, use [Orders connection pool exhaustion](orders-connection-pool-exhaustion.md) instead. The dependency for checkout is `payments`. When `payments` fails, `orders` retries once and then answers 503 with the body `payment service unavailable`.

So a 503 from orders usually means the root cause is in **payments**, not in orders.

## Diagnosis

1. Check the orders status codes:

   ```promql
   sum by (http_response_status_code) (
     rate(http_server_request_duration_seconds_count{service_name="orders"}[5m]))
   ```

2. Check payments errors over the same window:

   ```promql
   sum(rate(http_server_request_duration_seconds_count{service_name="payments", http_response_status_code=~"5.."}[5m]))
   ```

   If payments 5xx rises at the same moment as orders 503, continue with [Payments 5xx errors](payments-5xx-errors.md).

3. Confirm in a trace. Find an orders request that returned 503:

   ```traceql
   { resource.service.name = "orders" && span.http.response.status_code = 503 }
   ```

   The child span `POST /payments` will have status error, and the payments server span below it shows the real error.

4. Check orders logs for the retry message:

   ```logql
   {service_name="orders"} |= "payment call failed"
   ```

## Mitigation

Mitigate in payments. Restarting orders does not help, because orders is healthy.

## Escalation

Page Team Ledger (payments) on-call: `ledger-oncall@example.com`. Inform Team Harbor.
