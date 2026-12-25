"""Unit tests for SQL safety guardrails and zero-LangChain boundary."""

import ast
from pathlib import Path

import pytest

from src.mcp_server.guardrails import (
    validate_fix_sql,
    validate_identifier,
    validate_select_sql,
)


def test_zero_langchain_imports_in_mcp_server_package():
    mcp_dir = Path("src/mcp_server")
    for py_file in mcp_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("langchain"), (
                        f"LangChain import '{alias.name}' found in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("langchain"), (
                    f"LangChain import '{node.module}' found in {py_file}"
                )


@pytest.mark.parametrize(
    "dangerous_sql",
    [
        "DROP TABLE orders_copy;",
        "TRUNCATE TABLE orders_copy;",
        "GRANT ALL PRIVILEGES ON orders_copy TO public;",
        "REVOKE SELECT ON orders_copy FROM public;",
        "COPY orders_copy TO '/tmp/dump.csv';",
        "ALTER SYSTEM SET work_mem = '64MB';",
        "CREATE ROLE attacker WITH SUPERUSER;",
        "DELETE FROM orders_copy;",
        "UPDATE orders_copy SET total_amount = 0;",
        "DELETE FROM orders_copy WHERE 1=1;",
        "SELECT 1; DROP TABLE orders_copy;",
    ],
)
def test_fix_sql_blocks_dangerous_and_unbounded_queries(dangerous_sql: str):
    res = validate_fix_sql(dangerous_sql, require_copy_target=True)
    assert res.allowed is False
    assert res.reason


@pytest.mark.parametrize(
    "original_table_sql",
    [
        "UPDATE orders SET total_amount = 10 WHERE order_id = 1;",
        "DELETE FROM orders WHERE order_id = 1;",
        "INSERT INTO orders (external_order_ref, order_date, status) VALUES ('X', CURRENT_DATE, 'ok');",
        "WITH dup AS (SELECT order_id FROM orders) DELETE FROM orders USING dup WHERE orders.order_id = dup.order_id;",
    ],
)
def test_fix_sql_blocks_writes_to_original_tables(original_table_sql: str):
    res = validate_fix_sql(original_table_sql, require_copy_target=True)
    assert res.allowed is False
    assert "*_copy" in res.reason


@pytest.mark.parametrize(
    "safe_copy_sql",
    [
        "UPDATE orders_copy SET total_amount = 99.50 WHERE order_id = 10;",
        (
            "WITH ranked AS ("
            "  SELECT order_id, ROW_NUMBER() OVER (PARTITION BY external_order_ref ORDER BY ingested_at DESC) AS rn "
            "  FROM orders_copy"
            ") "
            "DELETE FROM orders_copy o USING ranked r WHERE o.order_id = r.order_id AND r.rn > 1;"
        ),
        "INSERT INTO orders_copy (external_order_ref, order_date, status) VALUES ('ORD-NEW', CURRENT_DATE, 'completed');",
        "SELECT COUNT(*) FROM orders_copy;",
    ],
)
def test_fix_sql_allows_bounded_queries_on_copy_tables(safe_copy_sql: str):
    res = validate_fix_sql(safe_copy_sql, require_copy_target=True)
    assert res.allowed is True, res.reason


def test_string_literal_containing_drop_does_not_false_positive():
    sql = "UPDATE orders_copy SET status = 'dropped' WHERE order_id = 5;"
    res = validate_fix_sql(sql, require_copy_target=True)
    assert res.allowed is True, res.reason


def test_explain_select_only_validation():
    assert validate_select_sql("SELECT * FROM orders WHERE order_date = CURRENT_DATE").allowed is True
    assert validate_select_sql("WITH x AS (SELECT 1) SELECT * FROM x").allowed is True
    assert validate_select_sql("DELETE FROM orders_copy WHERE order_id = 1").allowed is False
    assert validate_select_sql("UPDATE orders_copy SET status = 'x' WHERE order_id = 1").allowed is False


def test_create_index_and_merge_copy_table_rules():
    assert validate_fix_sql("CREATE INDEX idx_orders_copy_dt ON orders_copy(order_date);", require_copy_target=True).allowed is True
    assert validate_fix_sql("CREATE INDEX idx_orders_prod_dt ON orders(order_date);", require_copy_target=True).allowed is False
    assert validate_fix_sql("CREATE TABLE evil_copy (id INT);", require_copy_target=True).allowed is False
    assert validate_fix_sql(
        "MERGE INTO orders_copy t USING stg_orders_raw s ON t.external_order_ref = s.external_order_ref "
        "WHEN MATCHED THEN UPDATE SET total_amount = s.total_amount;",
        require_copy_target=True,
    ).allowed is True
    assert validate_fix_sql("UPDATE public.orders_copy SET total_amount = 10 WHERE order_id = 1;", require_copy_target=True).allowed is True
    assert validate_fix_sql("UPDATE public.orders SET total_amount = 10 WHERE order_id = 1;", require_copy_target=True).allowed is False



def test_identifier_validation():
    assert validate_identifier("orders_copy") == "orders_copy"
    with pytest.raises(ValueError):
        validate_identifier("orders; DROP TABLE orders;")


def test_guardrail_categories_and_guidance():
    drop_res = validate_fix_sql("DROP TABLE orders_copy;", require_copy_target=True)
    assert drop_res.category == "destructive_blocked"
    assert "DBA" in drop_res.guidance

    orig_res = validate_fix_sql("UPDATE orders SET total_amount = 1 WHERE order_id = 1;", require_copy_target=True)
    assert orig_res.category == "original_table_protected"
    assert "orders_copy" in orig_res.guidance

    unbounded_res = validate_fix_sql("DELETE FROM orders_copy;", require_copy_target=True)
    assert unbounded_res.category == "unbounded_mutation"
    assert "WHERE" in unbounded_res.guidance
