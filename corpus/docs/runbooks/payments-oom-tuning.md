# Payments memory tuning

Owner: Team Ledger (payments). Last reviewed: 2023-01-09.

Use this page when payments runs out of memory.

## Background

Payments runs on the JVM with a memory limit of 256 MiB. Out-of-memory restarts happen when the heap is too small for peak traffic.

## Fix

1. Raise the heap with `JAVA_OPTS=-Xmx1g`.
2. Raise the container memory limit to 1.5 GiB.
3. Restart payments.

Memory growth in payments is normal garbage collector behaviour and is not a leak.
