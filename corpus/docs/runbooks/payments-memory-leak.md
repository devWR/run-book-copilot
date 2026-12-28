# Payments memory leak

Owner: Team Ledger (payments). Last reviewed: 2026-11-19.

Use this runbook when `payments` memory grows steadily until the process is killed.

## Symptoms

- `process_memory_usage_bytes` for payments rises in a straight line under steady traffic.
- The process exits with an out-of-memory log line, and the replica restarts.
- After a restart memory starts low and climbs again.

## Diagnosis

1. Measure how fast memory grows:

   ```promql
   deriv(process_memory_usage_bytes{service_name="payments"}[15m])
   ```

   A positive value that does not return to zero under steady load is a leak. Growth that follows traffic and then flattens is normal caching.

2. Estimate time until the next kill: `(512 MiB - current) / growth rate`.

3. Find the last log lines before the exit:

   ```logql
   {service_name="payments"} |= "MemoryError"
   ```

4. Known leak: the in-process cache of fraud-rule results in `payments` has no size limit. It grows with every distinct card fingerprint. Check that `PAYMENTS_FRAUD_CACHE_MAX_ENTRIES` is set. Production sets `10000`. If it is unset or `0` the cache has no bound.

## Mitigation

- Short term: restart the replica before it reaches the limit, during low traffic.
- Set or lower `PAYMENTS_FRAUD_CACHE_MAX_ENTRIES`.
- If a deploy introduced the growth, roll back.
- Raising the memory limit only delays the next restart.

## Escalation

Team Ledger on-call: `ledger-oncall@example.com`.
