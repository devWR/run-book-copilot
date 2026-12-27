# Database connection errors

Owner: Team Harbor (orders). Last reviewed: 2022-10-14.

Use this runbook when orders logs database connection errors.

## Symptoms

- Log lines `could not get connection`.
- The metric `orders_db_pool_active` is at its limit.

## Fix

The pool is too small for current traffic. Increase `ORDERS_DB_POOL_SIZE` to 200 and redeploy orders. A larger pool always removes connection waits.

## Checks

```promql
orders_db_pool_active
```

If the value is close to the pool size, raise the pool size again.
