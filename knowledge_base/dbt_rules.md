# dbt & SQL Transformation Rules (`pipemedic`)

- **document_id:** `DBT-RULES`
- **table_name:** `all`
- **error_type:** `general_rules`

## Core Data Quality & Safety Rules
1. **Snapshot-First Remediation:** Always take a live `<table_name>_copy` snapshot using `create_table_snapshot` before testing any mutating SQL. All `UPDATE`, `DELETE`, `INSERT`, or `ALTER` dry-run patches MUST target `<table_name>_copy`, never the original production table.
2. **Bounded Mutations Only:** Every `DELETE` and `UPDATE` must include an explicit, non-trivial `WHERE` clause. Unbounded mutations and `DROP` / `TRUNCATE` statements are strictly forbidden.
3. **Order Total Integrity:** `orders.total_amount` must never be `NULL` and must match `SUM(order_items.quantity * order_items.unit_price)` grouped by `order_id`.
4. **Order Uniqueness:** `orders.external_order_ref` is the business key; duplicate rows must be resolved by keeping the newest record ordered by `ingested_at DESC, order_id DESC`.
5. **Payment Normalization:** Payment amounts must be standardized to numeric/integer cents without currency symbols (`$`, `,`), and status codes normalized to lowercase (`captured`, `pending`, `failed`).
6. **Human Approval Gate:** Every generated `PatchReport` must set `requires_human_approval = True` before promoting any verified fix from `*_copy` to production.
