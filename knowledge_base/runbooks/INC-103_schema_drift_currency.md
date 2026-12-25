# Incident Post-Mortem: INC-103 — Schema Drift in `stg_payments`

- **incident_id:** `INC-103`
- **table_name:** `stg_payments`
- **error_type:** `schema_drift`
- **severity:** `MEDIUM`

## Symptoms
- Downstream payment reconciliation jobs fail with type mismatch or missing column errors (`amount_cents` / `payment_status` not found).
- `get_table_schema("stg_payments")` shows:
  - `amount` (`character varying` / `VARCHAR(32)`) containing currency-formatted strings such as `"$49.99"` instead of expected `amount_cents` (`integer`).
  - `status_code` (`character varying`) instead of expected `payment_status`.

## Root Cause
The upstream payment gateway bumped its webhook schema without backwards compatibility: it replaced integer cents (`amount_cents`) with formatted dollar strings (`amount`) and renamed `payment_status` to `status_code`.

## Diagnostic Checks
1. Run `get_table_schema("stg_payments")` and compare column names and `data_type` values against `knowledge_base/data_dictionary.json`.
2. Verify `SELECT` parsing on `stg_payments_copy` using `run_explain_query`.

## Safe Remediation Pattern (Target `stg_payments_copy`)
Normalize the drifted `amount` strings cleanly inside `stg_payments_copy` (stripping `$` and commas before numeric conversion) and standardize `status_code` values in-place or via typed columns:
```sql
UPDATE stg_payments_copy
SET
    amount = CAST(ROUND(CAST(REPLACE(REPLACE(amount, '$', ''), ',', '') AS NUMERIC(12, 2)) * 100) AS INTEGER)::TEXT,
    status_code = LOWER(TRIM(status_code))
WHERE amount LIKE '$%';
```
Or, when altering the snapshot table schema to restore canonical types:
```sql
ALTER TABLE stg_payments_copy
    ALTER COLUMN amount TYPE INTEGER
    USING ROUND(REPLACE(REPLACE(amount, '$', ''), ',', '')::NUMERIC * 100)::INTEGER;
```
- **Note:** Always dry-run on `stg_payments_copy` first so original `stg_payments` remains untouched until verified.
