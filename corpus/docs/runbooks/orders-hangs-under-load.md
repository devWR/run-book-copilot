# Orders hangs under load

Owner: Team Harbor (orders). Last reviewed: 2026-11-23.

Use this runbook when `orders` stops responding, or responds very slowly, only when traffic is high.

## Symptoms

- At normal traffic `orders` is fine. During peaks, requests hang for seconds and then time out.
- CPU on the orders replicas stays low while requests hang.
- No errors from `payments` and no slow queries in Postgres.

## Why low CPU matters

A service that is slow and busy is short of CPU. A service that is slow and idle is waiting for something. For orders, the usual thing it waits for is a free database connection from its pool.

## Diagnosis

1. Check the pool:

   ```promql
   db_client_connection_count{service_name="orders", db_client_connection_state="used"}
   ```

   Compare with `db_client_connection_max{service_name="orders"}`. If used equals max during the hang, the pool is exhausted.

2. Check requests waiting for a connection:

   ```promql
   db_client_connection_pending_requests{service_name="orders"}
   ```

3. Check the logs:

   ```logql
   {service_name="orders"} |= "waiting for a database connection"
   ```

If the pool is at its maximum, continue with [Orders connection pool exhaustion](orders-connection-pool-exhaustion.md).

## Telling it apart from high latency

Plain high latency in orders code shows long handler spans at any traffic level, and the pool stays below its maximum. Pool exhaustion appears only under load, and traces show a long wait before the database span starts.

## Escalation

Team Harbor on-call: `harbor-oncall@example.com`.
