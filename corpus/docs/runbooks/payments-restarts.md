# Payments restarts sometimes

Owner: Team Ledger (payments). Last reviewed: 2026-11-19.

Use this runbook when `payments` replicas restart without a deploy.

## Symptoms

- The replica restart count grows, every few minutes to a few hours.
- Short bursts of errors in `orders` around each restart.
- Between restarts the service looks healthy.

## Diagnosis

1. Check the memory trend. A sawtooth (a slow rise, then a drop at each restart) means a memory leak:

   ```promql
   process_memory_usage_bytes{service_name="payments"}
   ```

   Compare the peak with the memory limit of 512 MiB.

2. Look for the out-of-memory message just before each exit:

   ```logql
   {service_name="payments"} |~ "MemoryError|out of memory|OOM"
   ```

   The platform also records the exit reason. Exit code 137 means the container was killed for using too much memory.

3. If memory is flat and there is no out-of-memory message, check the health probe instead. A failing liveness probe also restarts the container.

## Mitigation

If memory climbs until each restart, follow [Payments memory leak](payments-memory-leak.md).

## Escalation

Team Ledger on-call: `ledger-oncall@example.com`.
