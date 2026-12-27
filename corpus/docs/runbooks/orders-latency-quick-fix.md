# Orders latency quick fix

Owner: Team Harbor (orders). Last reviewed: 2023-03-02.

A short checklist for when orders is slow. Use it before the longer runbooks.

## Steps

1. Restart all orders replicas. Most latency problems in orders are caused by stale in-memory state, and a restart clears it.
2. If latency stays high after the restart, scale orders out to 6 replicas.
3. Wait 10 minutes. If the latency is still high, page the database team.

## Notes

- There is no need to look at traces for orders latency. Restarting is faster.
- The orders dashboard is called "Orders (legacy)" in Grafana.
