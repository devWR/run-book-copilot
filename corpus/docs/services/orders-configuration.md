# Orders configuration

Owner: Team Harbor. Last reviewed: 2026-11-20.

All settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `ORDERS_DATABASE_URL` | from Key Vault | Postgres connection string |
| `ORDERS_DB_POOL_SIZE` | `10` | connections per replica |
| `ORDERS_DB_POOL_TIMEOUT_SECONDS` | `5` | how long a request waits for a free connection |
| `ORDERS_PAYMENTS_URL` | `http://payments` | base URL of payments |
| `ORDERS_PAYMENTS_TIMEOUT_SECONDS` | `2` | timeout for each payments call |
| `ORDERS_PAYMENTS_RETRIES` | `1` | retries after a failed payments call |
| `ORDERS_SLOW_QUERY_LOG_MS` | `500` | log statements slower than this |
| `FAULT_ADMIN_TOKEN` | from Key Vault | token for the game-day fault endpoint |

## Limits worth knowing

- Postgres allows 100 connections in total. With pool size 10, five orders replicas use half of them. Keep pool size × replicas under 60.
- Raising `ORDERS_PAYMENTS_TIMEOUT_SECONDS` above 2 makes checkout slower for every user when payments is degraded. Do not raise it during an incident.

## Game-day fault endpoint

`POST /admin/fault` turns on a named test fault for game days. It requires the `FAULT_ADMIN_TOKEN` bearer token.
