# Incident Post-Mortem: INC-101 — Null Spike in `orders` (`total_amount` & `customer_id`)

- **incident_id:** `INC-101`
- **table_name:** `orders` (also affects `stg_orders_raw`)
- **error_type:** `null_spike`
- **severity:** `HIGH`

## Symptoms
- Sudden increase (>5%) in `NULL` values in `orders.total_amount` and/or `orders.customer_id` for the current `order_date` partition.
- `profile_null_distribution("orders", "total_amount")` or `profile_null_distribution("orders", "customer_id")` flags `HIGH_NULL_RATE`.
- Downstream revenue dashboards under-report today's sales despite normal order counts.

## Root Cause
Upstream `checkout_service_v2` intermittently drops `total_amount` and `customer_id` payloads during partial timeout retries before landing records into `stg_orders_raw` and `orders`. Line-item records in `order_items` (`quantity`, `unit_price`) remain intact and accurate.

## Diagnostic Checks
1. Profile `orders` on `total_amount` and `customer_id` using `profile_null_distribution`.
2. Compare `order_items` coverage for affected `order_id` values (`SELECT COUNT(*) FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.total_amount IS NULL`).

## Safe Remediation Pattern (Target `orders_copy`)
1. **Backfill `orders_copy.total_amount`** deterministically from `order_items`:
```sql
UPDATE orders_copy o
SET total_amount = sub.computed_total
FROM (
    SELECT order_id, SUM(quantity * unit_price) AS computed_total
    FROM order_items
    GROUP BY order_id
) sub
WHERE o.order_id = sub.order_id
  AND o.total_amount IS NULL;
```
2. **Handle NULL `customer_id`:** Quarantine or flag rows where `customer_id IS NULL` for upstream replay rather than inventing synthetic customer IDs, or update `status = 'quarantined_missing_customer'` where `customer_id IS NULL`.
