# Payments configuration

Owner: Team Ledger. Last reviewed: 2026-11-19.

All settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `PAYMENTS_PROCESSOR` | `primary` | `primary` or `fallback` |
| `PAYMENTS_PROCESSOR_TIMEOUT_SECONDS` | `1.5` | timeout for each processor call |
| `PAYMENTS_FRAUD_CACHE_MAX_ENTRIES` | unset (no bound) | upper bound of the fraud-rule cache; production sets `10000` |
| `PAYMENTS_MEMORY_LIMIT` | `512Mi` | container memory limit |
| `FAULT_ADMIN_TOKEN` | from Key Vault | token for the game-day fault endpoint |

## Notes

- If `PAYMENTS_FRAUD_CACHE_MAX_ENTRIES` is unset or `0`, the cache has no bound. That was the cause of the memory incident in 2026-08.
- The payments timeout used by orders (2 s) must stay above the processor timeout (1.5 s), so orders sees the real error instead of its own timeout.

## Game-day fault endpoint

`POST /admin/fault` turns on a named test fault for game days. It requires the `FAULT_ADMIN_TOKEN` bearer token.
