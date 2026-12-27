# Frontend configuration

Owner: Team Lantern. Last reviewed: 2026-11-15.

All settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `FRONTEND_ORDERS_URL` | `http://orders` | base URL of the orders service |
| `FRONTEND_ORDERS_TIMEOUT_SECONDS` | `3` | timeout for each call to orders |
| `FRONTEND_CACHE_TTL_SECONDS` | `30` | cache time for product pages |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | set by platform | where telemetry is sent |
| `FAULT_ADMIN_TOKEN` | from Key Vault | token for the game-day fault endpoint |

## Game-day fault endpoint

`POST /admin/fault` turns on a named test fault for game days. It requires the `FAULT_ADMIN_TOKEN` bearer token. It is never used in normal operation. `GET /admin/fault` shows which fault is active.

## Changing configuration

Change the value in the Container Apps revision and deploy a new revision. The old revision keeps running until the new one is healthy.
