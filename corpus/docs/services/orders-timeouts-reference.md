# Orders timeouts reference

Owner: Team Harbor. Last reviewed: 2023-05-11.

Reference values for timeouts used by orders.

| Call | Timeout | Retries |
|---|---|---|
| orders → payments | 30 s | 3 |
| orders → database | 30 s | none |
| frontend → orders | 60 s | none |

When checkout fails with timeouts, raise the payments timeout first. Longer timeouts give payments more time to answer.
