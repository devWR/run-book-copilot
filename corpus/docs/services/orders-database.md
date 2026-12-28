# Orders database

Owner: Team Harbor. Last reviewed: 2026-11-21.

## Engine and size

Postgres 16, one instance, database `orders`. About 2 million rows in `orders` and 6 million in `order_items`.

## Main tables

| Table | Key | Important indexes |
|---|---|---|
| `orders` | `id` | `orders_customer_id_idx` on `customer_id`, `orders_created_at_idx` on `created_at` |
| `order_items` | `id` | `order_items_order_id_idx` on `order_id` |

## Hot queries

- Order history: `SELECT ... FROM orders WHERE customer_id = $1 ORDER BY created_at DESC LIMIT 20`. It depends on `orders_customer_id_idx`. Without it the query becomes a sequential scan and takes seconds.
- Order search: `SELECT ... FROM orders WHERE status = $1 AND created_at > $2`.

## Metrics

Orders exports these database client metrics over OTLP:

| Metric | Meaning |
|---|---|
| `db_client_operation_duration_seconds` | query duration histogram, labels `db_operation_name`, `db_collection_name` |
| `db_client_connection_count` | connections by `db_client_connection_state` (`used`, `idle`) |
| `db_client_connection_max` | the pool size |
| `db_client_connection_pending_requests` | requests waiting for a connection |

## Maintenance

Create or rebuild indexes with `CREATE INDEX CONCURRENTLY`, so writes are not blocked.
