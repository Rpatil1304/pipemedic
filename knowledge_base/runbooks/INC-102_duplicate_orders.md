# Incident Post-Mortem: INC-102 — Duplicate Business Keys in `orders`

- **incident_id:** `INC-102`
- **table_name:** `orders`
- **error_type:** `duplicate_keys`
- **severity:** `HIGH`

## Symptoms
- Daily revenue totals appear inflated or doubled for historical partitions.
- `profile_null_distribution("orders", "external_order_ref")` reports `duplicate_count > 0` and raises `DUPLICATE_KEYS_DETECTED`.
- `COUNT(*) > COUNT(DISTINCT external_order_ref)` in `orders`.

## Root Cause
An ETL retry job re-ingested batches without an `ON CONFLICT (external_order_ref)` deduplication guard, inserting a second row per `external_order_ref` with a newer `ingested_at` timestamp.

## Diagnostic Checks
1. Check schema constraints on `orders` using `get_table_schema("orders")` (notice `external_order_ref` has an index `idx_orders_external_ref` but lacks a `UNIQUE` constraint).
2. Profile `external_order_ref` with `profile_null_distribution("orders", "external_order_ref")` to measure `duplicate_count`.

## Safe Remediation Pattern (Target `orders_copy`)
Deduplicate using a `ROW_NUMBER()` window function partitioned by `external_order_ref`, keeping the newest record by `ingested_at DESC, order_id DESC`:
```sql
WITH ranked_orders AS (
    SELECT
        order_id,
        ROW_NUMBER() OVER (
            PARTITION BY external_order_ref
            ORDER BY ingested_at DESC, order_id DESC
        ) AS rn
    FROM orders_copy
)
DELETE FROM orders_copy o
USING ranked_orders r
WHERE o.order_id = r.order_id
  AND r.rn > 1;
```
- **Follow-up prevention:** After human review, add a `UNIQUE` constraint on `external_order_ref` in production.
