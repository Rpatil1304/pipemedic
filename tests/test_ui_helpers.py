"""Unit tests for UI helper functions (zero Gemini API calls)."""

from src.ui.mcp_bridge import build_production_sql, promote_verified_patch


def test_build_production_sql_rewrites_copy_table():
    sql = "UPDATE orders_copy o SET total_amount = 10 WHERE o.order_id = 1;"
    prod = build_production_sql(sql, "orders_copy", "orders")
    assert "orders_copy" not in prod
    assert "UPDATE orders o" in prod


def test_promote_verified_patch_blocks_dangerous_and_select():
    blocked = promote_verified_patch("DROP TABLE orders;")
    assert blocked["promoted"] is False
    assert blocked["blocked_by_guardrail"] is True

    unbounded = promote_verified_patch("DELETE FROM orders;")
    assert unbounded["promoted"] is False
    assert unbounded["blocked_by_guardrail"] is True

    readonly = promote_verified_patch("SELECT COUNT(*) FROM orders;")
    assert readonly["promoted"] is False
    assert readonly["blocked_by_guardrail"] is False
