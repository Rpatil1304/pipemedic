"""End-to-end tests for the generalized tool-calling SchemaPilot agent.

Runs against the real ChromaDB knowledge base, real FastMCP stdio server,
and seeded PostgreSQL database, using a deterministic scripted tool-calling
LLM so tests exercise `bind_tools`, `ToolMessage` loops, `dry_run_fix_sql`
rollbacks, broken SELECT query repair, and escalation without requiring a live API key.
"""

from typing import Any

from langchain_core.messages import AIMessage

from src.agent.agent_graph import run_diagnosis
from src.agent.schemas import DiagnosisSummary
from src.db.connection import get_connection


class _ScriptedToolCallingLLM:
    """Deterministic stub implementing `.bind_tools()` and `.with_structured_output()`."""

    def __init__(self, turns: list[AIMessage], summary: DiagnosisSummary) -> None:
        self._turns = list(turns)
        self._summary = summary
        self._structured_mode = False
        self.tool_call_prompts: list[list[Any]] = []

    def bind_tools(self, _tools: list[Any]) -> "_ScriptedToolCallingLLM":
        return self

    def with_structured_output(self, _schema: Any) -> "_ScriptedToolCallingLLM":
        clone = _ScriptedToolCallingLLM(self._turns, self._summary)
        clone._structured_mode = True
        return clone

    async def ainvoke(self, messages: list[Any]) -> Any:
        if self._structured_mode:
            return self._summary
        self.tool_call_prompts.append(messages)
        idx = min(len(self.tool_call_prompts) - 1, len(self._turns) - 1)
        return self._turns[idx]


def test_e2e_null_spike_orders():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM orders WHERE total_amount IS NULL")
            expected_nulls = int(cur.fetchone()["cnt"])

    backfill_sql = (
        "UPDATE orders_copy o "
        "SET total_amount = sub.computed_total "
        "FROM (SELECT order_id, SUM(quantity * unit_price) AS computed_total FROM order_items GROUP BY order_id) sub "
        "WHERE o.order_id = sub.order_id AND o.total_amount IS NULL"
    )
    llm = _ScriptedToolCallingLLM(
        turns=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_table_schema", "args": {"table_name": "orders"}, "id": "t1"},
                    {"name": "profile_null_distribution", "args": {"table_name": "orders", "column_name": "total_amount"}, "id": "t2"},
                    {"name": "create_table_snapshot", "args": {"table_name": "orders"}, "id": "t3"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "dry_run_fix_sql", "args": {"sql": backfill_sql}, "id": "t4"}],
            ),
            AIMessage(content="Verified backfill SQL for orders_copy."),
        ],
        summary=DiagnosisSummary(
            incident_summary="Null spike detected in orders.total_amount.",
            error_type="null_spike",
            root_cause_diagnosis="Checkout service omitted total_amount; order_items remains intact (INC-101).",
            verified_sql_patch=backfill_sql,
            target_table="orders",
            snapshot_table="orders_copy",
        ),
    )

    report = run_diagnosis(
        alert_message="Today's orders have a high spike of NULL total_amount",
        target_table="orders",
        target_column="total_amount",
        llm=llm,
    )

    assert report.status == "verified"
    assert report.dry_run_passed is True
    assert report.dry_run_affected_rows == expected_nulls
    assert report.attempts_used == 1
    assert report.requires_human_approval is True
    assert "dry_run_fix_sql" in report.tool_calls_made
    assert any(c.identifier == "INC-101" for c in report.citations)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM orders_copy WHERE total_amount IS NULL")
            after_nulls = int(cur.fetchone()["cnt"])
    assert after_nulls == expected_nulls


def test_e2e_duplicate_orders():
    dedup_sql = (
        "WITH ranked_orders AS ("
        "  SELECT order_id, ROW_NUMBER() OVER (PARTITION BY external_order_ref ORDER BY ingested_at DESC, order_id DESC) AS rn "
        "  FROM orders_copy"
        ") "
        "DELETE FROM orders_copy o USING ranked_orders r WHERE o.order_id = r.order_id AND r.rn > 1"
    )
    llm = _ScriptedToolCallingLLM(
        turns=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "profile_null_distribution", "args": {"table_name": "orders", "column_name": "external_order_ref"}, "id": "t1"},
                    {"name": "create_table_snapshot", "args": {"table_name": "orders"}, "id": "t2"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "dry_run_fix_sql", "args": {"sql": dedup_sql}, "id": "t3"}],
            ),
            AIMessage(content="Verified deduplication SQL."),
        ],
        summary=DiagnosisSummary(
            incident_summary="Duplicate external_order_ref rows inflating revenue in orders.",
            error_type="duplicate_keys",
            root_cause_diagnosis="Double ETL run inserted duplicate external_order_ref rows (INC-102).",
            verified_sql_patch=dedup_sql,
            target_table="orders",
            snapshot_table="orders_copy",
        ),
    )

    report = run_diagnosis(
        alert_message="Revenue looks doubled due to duplicate external_order_ref rows",
        target_table="orders",
        target_column="external_order_ref",
        llm=llm,
    )

    assert report.status == "verified"
    assert report.dry_run_passed is True
    assert report.dry_run_affected_rows > 0
    assert report.attempts_used == 1
    assert any(c.identifier == "INC-102" for c in report.citations)


def test_e2e_broken_select_query_repair():
    repaired_select = (
        "SELECT payment_id, "
        "CAST(ROUND(CAST(REPLACE(REPLACE(amount, '$', ''), ',', '') AS NUMERIC(12, 2)) * 100) AS INTEGER) AS amount_cents, "
        "LOWER(TRIM(status_code)) AS payment_status "
        "FROM stg_payments "
        "WHERE LOWER(TRIM(status_code)) = 'captured'"
    )
    llm = _ScriptedToolCallingLLM(
        turns=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "list_tables", "args": {"schema_name": "public"}, "id": "t1"},
                    {"name": "get_table_schema", "args": {"table_name": "stg_payments"}, "id": "t2"},
                    {"name": "sample_column_values", "args": {"table_name": "stg_payments", "column_name": "amount", "limit": 5}, "id": "t3"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "run_explain_query", "args": {"sql": repaired_select}, "id": "t4"},
                    {"name": "dry_run_fix_sql", "args": {"sql": repaired_select}, "id": "t5"},
                ],
            ),
            AIMessage(content="Repaired broken SELECT query for drifted stg_payments columns."),
        ],
        summary=DiagnosisSummary(
            incident_summary="Repaired broken SELECT query against drifted stg_payments schema.",
            error_type="schema_drift",
            root_cause_diagnosis="stg_payments uses VARCHAR amount ('$49.99') and status_code instead of amount_cents and payment_status.",
            verified_sql_patch=repaired_select,
            target_table="stg_payments",
            snapshot_table="",
        ),
    )

    report = run_diagnosis(
        alert_message="Payment reconciliation query failing after upstream change",
        failing_sql="SELECT payment_id, amount_cents, payment_status FROM stg_payments WHERE payment_status = 'captured'",
        sql_error='column "amount_cents" does not exist',
        llm=llm,
    )

    assert report.status == "verified"
    assert report.dry_run_passed is True
    assert report.dry_run_affected_rows > 0
    assert "list_tables" in report.tool_calls_made
    assert "sample_column_values" in report.tool_calls_made
    assert "run_explain_query" in report.tool_calls_made


def test_e2e_self_correction_retries_and_recovers():
    good_sql = (
        "UPDATE orders_copy o "
        "SET total_amount = sub.computed_total "
        "FROM (SELECT order_id, SUM(quantity * unit_price) AS computed_total FROM order_items GROUP BY order_id) sub "
        "WHERE o.order_id = sub.order_id AND o.total_amount IS NULL"
    )
    llm = _ScriptedToolCallingLLM(
        turns=[
            AIMessage(
                content="",
                tool_calls=[{"name": "create_table_snapshot", "args": {"table_name": "orders"}, "id": "t1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "dry_run_fix_sql",
                        "args": {"sql": "UPDATE orders_copy SET nonexistent_col = 0 WHERE total_amount IS NULL"},
                        "id": "t2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "dry_run_fix_sql", "args": {"sql": good_sql}, "id": "t3"}],
            ),
            AIMessage(content="Recovered on attempt 2."),
        ],
        summary=DiagnosisSummary(
            incident_summary="Null spike in orders.total_amount.",
            error_type="null_spike",
            root_cause_diagnosis="Recovered after PostgreSQL flagged missing column.",
            verified_sql_patch=good_sql,
            target_table="orders",
            snapshot_table="orders_copy",
        ),
    )

    report = run_diagnosis(
        alert_message="Today's orders have a high spike of NULL total_amount",
        target_table="orders",
        target_column="total_amount",
        max_retries=3,
        llm=llm,
    )

    assert report.status == "verified"
    assert report.dry_run_passed is True
    assert report.attempts_used == 2
    assert len(report.error_history) == 1
    assert "nonexistent_col" in report.error_history[0]


def test_e2e_escalates_when_retries_exhausted():
    bad_sql = "UPDATE orders SET total_amount = 0 WHERE total_amount IS NULL"
    llm = _ScriptedToolCallingLLM(
        turns=[
            AIMessage(
                content="",
                tool_calls=[{"name": "dry_run_fix_sql", "args": {"sql": bad_sql}, "id": "t1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "dry_run_fix_sql", "args": {"sql": bad_sql}, "id": "t2"}],
            ),
        ],
        summary=DiagnosisSummary(
            incident_summary="Unsafe attempt blocked by guardrails.",
            error_type="null_spike",
            root_cause_diagnosis="Proposed SQL targeted original table instead of snapshot.",
            verified_sql_patch=bad_sql,
            target_table="orders",
            snapshot_table="orders_copy",
        ),
    )

    report = run_diagnosis(
        alert_message="Today's orders have a high spike of NULL total_amount",
        target_table="orders",
        target_column="total_amount",
        max_retries=2,
        llm=llm,
    )

    assert report.status == "escalated_to_human"
    assert report.dry_run_passed is False
    assert report.attempts_used == 2
    assert len(report.error_history) == 2
    assert report.requires_human_approval is True
    assert "orders_copy" in report.escalation_reason or "Original table protection" in report.escalation_reason
    assert len(report.manual_next_steps) >= 1


def test_e2e_general_join_aggregation_query_repair():
    # Simulates an arbitrary SQL error involving an unseen table ('customers')
    # with no table-specific runbook, exercising list_tables + get_table_schema +
    # run_diagnostic_query + dry_run_fix_sql.
    repaired_join_sql = (
        "SELECT c.customer_id, c.full_name, c.country, COUNT(o.order_id) AS order_count, "
        "COALESCE(SUM(o.total_amount), 0) AS total_spend "
        "FROM customers c "
        "JOIN orders o ON c.customer_id = o.customer_id "
        "GROUP BY c.customer_id, c.full_name, c.country "
        "ORDER BY total_spend DESC"
    )
    llm = _ScriptedToolCallingLLM(
        turns=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "list_tables", "args": {}, "id": "j1"},
                    {"name": "get_table_schema", "args": {"table_name": "customers"}, "id": "j2"},
                    {"name": "get_table_schema", "args": {"table_name": "orders"}, "id": "j3"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "run_diagnostic_query", "args": {"sql": repaired_join_sql, "max_rows": 5}, "id": "j4"},
                    {"name": "dry_run_fix_sql", "args": {"sql": repaired_join_sql}, "id": "j5"},
                ],
            ),
            AIMessage(content="Repaired missing column c.name -> c.full_name and added missing GROUP BY columns."),
        ],
        summary=DiagnosisSummary(
            incident_summary="Repaired broken JOIN/GROUP BY query across customers and orders.",
            error_type="missing_column",
            root_cause_diagnosis="customers has column 'full_name' (not 'name') and non-aggregated columns must appear in GROUP BY.",
            verified_sql_patch=repaired_join_sql,
            target_table="customers",
            snapshot_table="",
        ),
    )

    report = run_diagnosis(
        alert_message="Customer spend report query fails in analytics job",
        target_table="customers",
        failing_sql=(
            "SELECT c.customer_id, c.name, c.country, COUNT(o.order_id) "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "GROUP BY c.customer_id"
        ),
        sql_error='column c.name does not exist',
        business_rule="Repair SELECT query only (no table mutations)",
        llm=llm,
    )

    assert report.status == "verified"
    assert report.dry_run_passed is True
    assert report.target_table == "customers"
    assert "run_diagnostic_query" in report.tool_calls_made
    assert any(c.identifier == "run_diagnostic_query" for c in report.citations)
    assert any(c.source_type in {"runbook", "dbt_rules"} for c in report.citations)
    assert "Repair SELECT query only" in llm.tool_call_prompts[0][1].content
