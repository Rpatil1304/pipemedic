"""Unit tests for PostgreSQL error-log parsing (pgAdmin & client error feed)."""

from src.db.log_watcher import parse_pg_error_logs


SAMPLE_LOG = """
2026-12-25 17:21:32 IST ERROR:  null value in column "order_date" of relation "orders_copy" violates not-null constraint
2026-12-25 17:21:32 IST DETAIL:  Failing row contains (2322, TEST-NULL-DT, null).
2026-12-25 17:21:32 IST STATEMENT:  INSERT INTO orders_copy (external_order_ref, order_date) VALUES ('TEST-NULL-DT', NULL)
2026-12-25 17:24:46 IST LOG:  checkpoint starting: time
2026-12-25 17:40:10 IST ERROR:  column c.name does not exist at character 24
2026-12-25 17:40:10 IST HINT:  Perhaps you meant to reference the column "c.full_name".
2026-12-25 17:40:10 IST STATEMENT:  SELECT c.customer_id, c.name
\tFROM customers c
\tJOIN orders o ON c.customer_id = o.customer_id;
"""


def test_parse_pg_error_logs_filters_copy_by_default_and_handles_multiline():
    errs = parse_pg_error_logs(SAMPLE_LOG, limit=10, include_copy_tables=False)
    assert len(errs) == 1
    assert errs[0]["error"] == "column c.name does not exist at character 24"
    assert "c.full_name" in errs[0]["hint"]
    assert "JOIN orders o" in errs[0]["statement"]
    assert errs[0]["table_name"] == "customers"


def test_parse_pg_error_logs_can_include_copy_tables_newest_first():
    errs = parse_pg_error_logs(SAMPLE_LOG, limit=10, include_copy_tables=True)
    assert len(errs) == 2
    assert errs[0]["table_name"] == "customers"
    assert errs[1]["table_name"] == "orders_copy"
