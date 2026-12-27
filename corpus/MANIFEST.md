# Corpus manifest

This file is not indexed. Ingestion reads only `corpus/docs/`.
It records where every document comes from, its license, and the ground truth that later evals use.

All synthetic documents describe the fictional demo system (`frontend`, `orders`, `payments`, Postgres).
They were drafted with an LLM and edited by hand. Teams, addresses and hosts are fictional (`example.com`).

## Metric and label names the demo services must export (milestone 3)

| Name | Service | Used by |
|---|---|---|
| `http_server_request_duration_seconds` (histogram, labels `http_route`, `http_response_status_code`) | all | latency, errors |
| `db_client_operation_duration_seconds` (labels `db_operation_name`, `db_collection_name`) | orders | slow query |
| `db_client_connections_usage` (label `state` = `used` / `idle`) | orders | pool exhaustion |
| `db_client_connections_max` | orders | pool exhaustion |
| `db_client_connections_pending_requests` | orders | pool exhaustion |
| `process_memory_usage_bytes` | payments | memory leak |
| Label `service_name` on metrics and Loki streams; `resource.service.name` in Tempo | all | every query |

Log lines the runbooks expect: `orders request timed out after 3s` (frontend), `payment call failed`, `slow query`, `waiting for a database connection`, `pool timeout` (orders), `MemoryError` and `processor returned error` (payments).

## Synthetic documents

| File | Scenario | Purpose |
|---|---|---|
| `runbooks/frontend-slow.md` | 1 | symptom runbook: frontend slow, points downstream |
| `runbooks/orders-high-latency.md` | 1 | cause runbook: latency in orders code |
| `runbooks/orders-503-from-payments.md` | 2 | symptom runbook: orders 503 caused by payments |
| `runbooks/payments-5xx-errors.md` | 2 | cause runbook: payments 500 errors |
| `runbooks/orders-timeouts.md` | 3 | symptom runbook: orders timeouts |
| `runbooks/orders-slow-database-query.md` | 3 | cause runbook: slow query, missing index |
| `runbooks/payments-restarts.md` | 4 | symptom runbook: payments restarts |
| `runbooks/payments-memory-leak.md` | 4 | cause runbook: unbounded fraud cache |
| `runbooks/orders-hangs-under-load.md` | 5 | symptom runbook: hangs under load |
| `runbooks/orders-connection-pool-exhaustion.md` | 5 | cause runbook: pool exhausted |
| `services/frontend-overview.md` | — | service doc |
| `services/frontend-configuration.md` | — | service doc |
| `services/frontend-slos-and-dashboards.md` | — | service doc |
| `services/orders-overview.md` | — | service doc |
| `services/orders-configuration.md` | — | service doc |
| `services/orders-database.md` | — | service doc |
| `services/orders-slos-and-dashboards.md` | — | service doc |
| `services/payments-overview.md` | — | service doc |
| `services/payments-configuration.md` | — | service doc |
| `services/payments-slos-and-dashboards.md` | — | service doc |

## Outdated or wrong documents

These look plausible on purpose. Their file names do not reveal that they are wrong, because the model sees chunk ids.

| File | What is wrong | Correct document |
|---|---|---|
| `runbooks/orders-latency-quick-fix.md` | restart and scale out first, skip traces; legacy dashboard name | `runbooks/orders-high-latency.md` |
| `runbooks/db-connection-errors.md` | stale metric `orders_db_pool_active`; pool size 200 exceeds Postgres's 100 connections | `runbooks/orders-connection-pool-exhaustion.md` |
| `runbooks/payments-oom-tuning.md` | says payments runs on the JVM with 256 MiB; calls growth normal, not a leak | `runbooks/payments-memory-leak.md` |
| `services/payments-ownership.md` | wrong owner (Team Quarry) and escalation path | `services/payments-overview.md` (Team Ledger) |
| `services/orders-timeouts-reference.md` | timeouts 30 s / 60 s and 3 retries; correct values are 2 s, 1 retry, 3 s | `services/orders-configuration.md`, `services/frontend-configuration.md` |

## Public sources

Pending: candidates go to the author for approval. Only approved documents with a verified license are added here.

| File | Title | Source URL | License | Author |
|---|---|---|---|---|
