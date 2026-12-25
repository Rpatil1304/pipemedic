"""Integration tests calling the standalone FastMCP server over stdio."""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.db.connection import get_connection


PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def _call_tool(tool_name: str, arguments: dict) -> dict:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            text = result.content[0].text
            return json.loads(text)


def test_mcp_create_snapshot_and_schema():
    snap = asyncio.run(_call_tool("create_table_snapshot", {"table_name": "orders"}))
    assert snap["status"] == "snapshot_created"
    assert snap["snapshot_table"] == "orders_copy"
    assert snap["row_count"] > 0

    schema = asyncio.run(_call_tool("get_table_schema", {"table_name": "orders"}))
    col_names = {c["column_name"] for c in schema["columns"]}
    assert {"order_id", "external_order_ref", "total_amount", "customer_id"}.issubset(col_names)
    assert len(schema["indexes"]) >= 1


def test_mcp_profile_null_and_duplicates():
    null_profile = asyncio.run(
        _call_tool(
            "profile_null_distribution",
            {"table_name": "orders", "column_name": "total_amount"},
        )
    )
    assert null_profile["null_count"] > 0
    assert "HIGH_NULL_RATE" in null_profile["anomaly_flags"]

    dup_profile = asyncio.run(
        _call_tool(
            "profile_null_distribution",
            {"table_name": "orders", "column_name": "external_order_ref"},
        )
    )
    assert dup_profile["duplicate_count"] > 0
    assert "DUPLICATE_KEYS_DETECTED" in dup_profile["anomaly_flags"]


def test_mcp_run_explain_query():
    res = asyncio.run(
        _call_tool(
            "run_explain_query",
            {"sql": "SELECT order_id, total_amount FROM orders WHERE total_amount IS NULL"},
        )
    )
    assert res["passed"] is True
    assert res["total_cost"] >= 0
    assert len(res["node_types"]) >= 1


def test_mcp_dry_run_fix_sql_rolls_back_and_protects_original():
    # Ensure snapshot exists
    asyncio.run(_call_tool("create_table_snapshot", {"table_name": "orders"}))

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM orders_copy WHERE total_amount IS NULL")
            nulls_before = int(cur.fetchone()["cnt"])

    # Original table writes must be blocked by guardrails
    blocked = asyncio.run(
        _call_tool(
            "dry_run_fix_sql",
            {"sql": "UPDATE orders SET total_amount = 0 WHERE total_amount IS NULL"},
        )
    )
    assert blocked["passed"] is False
    assert blocked["blocked_by_guardrail"] is True

    # Copy table fix should pass and roll back completely
    backfill_sql = """
    UPDATE orders_copy o
    SET total_amount = sub.calc_total
    FROM (
        SELECT order_id, SUM(quantity * unit_price) AS calc_total
        FROM order_items
        GROUP BY order_id
    ) sub
    WHERE o.order_id = sub.order_id
      AND o.total_amount IS NULL
    """
    dry_run = asyncio.run(_call_tool("dry_run_fix_sql", {"sql": backfill_sql}))
    assert dry_run["passed"] is True
    assert dry_run["rolled_back"] is True
    assert dry_run["affected_rows"] == nulls_before

    # Confirm orders_copy still has the exact same NULL count after rollback
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM orders_copy WHERE total_amount IS NULL")
            nulls_after = int(cur.fetchone()["cnt"])
    assert nulls_after == nulls_before


def test_mcp_list_tables_and_sample_column_values():
    tbls = asyncio.run(_call_tool("list_tables", {"schema_name": "public"}))
    names = {t["table_name"] for t in tbls["tables"]}
    assert {"customers", "orders", "order_items", "stg_payments"}.issubset(names)

    all_tbls = asyncio.run(_call_tool("list_tables", {}))
    assert all_tbls["table_count"] >= tbls["table_count"]

    samples = asyncio.run(
        _call_tool(
            "sample_column_values",
            {"table_name": "stg_payments", "column_name": "amount", "limit": 5},
        )
    )
    assert len(samples["top_samples"]) >= 1
    assert any(str(s["value"]).startswith("$") for s in samples["top_samples"])


def test_mcp_run_diagnostic_query_and_snapshot_constraints():
    diag_ok = asyncio.run(
        _call_tool(
            "run_diagnostic_query",
            {
                "sql": "SELECT status, COUNT(*) AS cnt FROM orders GROUP BY status ORDER BY cnt DESC",
                "max_rows": 5,
            },
        )
    )
    assert diag_ok["passed"] is True
    assert diag_ok["row_count_returned"] >= 1
    assert "status" in diag_ok["columns"]

    diag_blocked = asyncio.run(
        _call_tool(
            "run_diagnostic_query",
            {"sql": "DELETE FROM orders_copy WHERE order_id = 1"},
        )
    )
    assert diag_blocked["passed"] is False
    assert diag_blocked["blocked_by_guardrail"] is True

    diag_err = asyncio.run(
        _call_tool(
            "run_diagnostic_query",
            {"sql": "SELECT nonexistent_col FROM orders"},
        )
    )
    assert diag_err["passed"] is False
    assert diag_err["sqlstate"] == "42703"

    # Snapshot preserves NOT NULL constraint on orders_copy.order_date
    asyncio.run(_call_tool("create_table_snapshot", {"table_name": "orders"}))
    null_violation = asyncio.run(
        _call_tool(
            "dry_run_fix_sql",
            {
                "sql": "INSERT INTO orders_copy (external_order_ref, order_date, status) VALUES ('TEST-NULL-DT', NULL, 'completed')"
            },
        )
    )
    assert null_violation["passed"] is False
    assert null_violation["sqlstate"] == "23502"

