# Orders slow database query

Owner: Team Harbor (orders). Last reviewed: 2026-11-21.

Use this runbook when a database query in `orders` takes much longer than normal.

## Symptoms

- `db_client_operation_duration_seconds` p95 for `orders` above 200 ms. Normal is under 20 ms.
- Long `SELECT` spans in orders traces.
- Callers report orders timeouts on search and history endpoints.
- Connection pool usage rises as a side effect, because slow queries hold connections longer.

## Diagnosis

1. Confirm the query time:

   ```promql
   histogram_quantile(0.95, sum by (le, db_operation_name, db_collection_name) (
     rate(db_client_operation_duration_seconds_bucket{service_name="orders"}[5m])))
   ```

2. Find the statement in a trace:

   ```traceql
   { resource.service.name = "orders" && span.db.system = "postgresql" && duration > 200ms }
   ```

   The span attribute `db.query.text` holds the statement. A sequential scan over `orders` filtered by `customer_id` is the classic case.

3. Check the slow-query log line that orders writes for statements over 500 ms:

   ```logql
   {service_name="orders"} |= "slow query"
   ```

4. In Postgres, check the plan. Run `EXPLAIN ANALYZE` on the statement from the span. Look for `Seq Scan on orders`.

## Telling it apart from pool exhaustion

Both cause timeouts. With a slow query, the database span itself is long. With pool exhaustion, the database span is short and the time is spent waiting before it starts. Check the span first, then the pool metric.

## Mitigation

- Missing index: the index `orders_customer_id_idx` must exist. Recreate it with `CREATE INDEX CONCURRENTLY`.
- A new query from a deploy: roll back the orders revision.
- A runaway query: cancel it with `pg_cancel_backend(pid)`.

## Escalation

Team Harbor on-call: `harbor-oncall@example.com`.
