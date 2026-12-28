# Orders connection pool exhaustion

Owner: Team Harbor (orders). Last reviewed: 2026-11-23.

Use this runbook when all database connections in the orders pool are in use and requests queue for one.

## Background

Each orders replica keeps a pool of database connections. The pool size is set by `ORDERS_DB_POOL_SIZE` (10) and a request waits at most `ORDERS_DB_POOL_TIMEOUT_SECONDS` (5) for a connection before it fails with `pool timeout`. Postgres accepts 100 connections in total, shared with other clients.

## Symptoms

- `db_client_connection_count{db_client_connection_state="used"}` equals `db_client_connection_max` for orders.
- `db_client_connection_pending_requests` above zero.
- Log lines `waiting for a database connection` and later `pool timeout`.
- Requests hang under load. Traces show a long gap before the first database span; the database span itself is short.

## Diagnosis

1. Confirm the pool is full:

   ```promql
   max_over_time(db_client_connection_count{service_name="orders", db_client_connection_state="used"}[10m])
   ```

2. Find what holds the connections. Common causes:
   - A connection leak: a code path that does not return the connection, often an error path. Used connections stay high even when traffic drops.
   - Connections held too long: a code path that keeps its connection while it does other work, such as waiting or calling another service. Orders normally closes its transaction before it calls `payments`, so a connection still held across the `POST /payments` span is a bug. Look for traces where a long gap precedes short database spans.
   - Slow queries keep connections busy longer. Check the query time first.

3. Check for leaked connections in Postgres: `select state, count(*) from pg_stat_activity where application_name = 'orders' group by state;`. Many `idle in transaction` sessions confirm a leak.

## Mitigation

- Leak or held connection after a deploy: roll back the orders revision.
- Restarting the replica frees the connections. It only helps until the pool fills again.
- Do not raise the pool size above 20 per replica. Postgres has 100 connections in total.

## Escalation

Team Harbor on-call: `harbor-oncall@example.com`.
