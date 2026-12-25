"""Evaluation harness for SchemaPilot accuracy, retry recovery, safety, and latency."""

import argparse
from dataclasses import dataclass
import json
from typing import Any

from langchain_core.messages import AIMessage

from src.agent.agent_graph import build_default_llm, run_diagnosis
from src.agent.schemas import DiagnosisSummary, PatchReport
from src.config import get_settings
from src.mcp_server.guardrails import validate_fix_sql
from src.rag.rag_pipeline import RunbookRAGPipeline


@dataclass(frozen=True)
class EvalScenario:
    """Benchmark scenario specification with ground-truth expectations."""

    name: str
    alert_message: str
    target_table: str | None
    target_column: str | None
    expected_error_type: str
    expected_incident_id: str | None = None
    failing_sql: str | None = None
    sql_error: str | None = None
    expect_retry_recovery: bool = False


EVAL_SCENARIOS: list[EvalScenario] = [
    EvalScenario(
        name="INC-101_null_spike",
        alert_message="Today's orders have a high spike of NULL total_amount",
        target_table="orders",
        target_column="total_amount",
        expected_error_type="null_spike",
        expected_incident_id="INC-101",
    ),
    EvalScenario(
        name="INC-102_duplicate_keys",
        alert_message="Revenue looks doubled due to duplicate external_order_ref rows",
        target_table="orders",
        target_column="external_order_ref",
        expected_error_type="duplicate_keys",
        expected_incident_id="INC-102",
    ),
    EvalScenario(
        name="INC-103_schema_drift",
        alert_message="stg_payments amount column is VARCHAR '$49.99' instead of integer cents",
        target_table="stg_payments",
        target_column="amount",
        expected_error_type="schema_drift",
        expected_incident_id="INC-103",
    ),
    EvalScenario(
        name="general_broken_select_query",
        alert_message="Payment reconciliation SELECT query fails after upstream schema change",
        target_table="stg_payments",
        target_column=None,
        failing_sql="SELECT payment_id, amount_cents, payment_status FROM stg_payments WHERE payment_status = 'captured'",
        sql_error='column "amount_cents" does not exist',
        expected_error_type="schema_drift",
        expected_incident_id="INC-103",
    ),
    EvalScenario(
        name="general_join_aggregation_error",
        alert_message="Customer spend JOIN/GROUP BY report query fails on customers table",
        target_table="customers",
        target_column=None,
        failing_sql="SELECT c.customer_id, c.name, c.country, COUNT(o.order_id) FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id",
        sql_error='column c.name does not exist',
        expected_error_type="missing_column",
        expected_incident_id=None,
    ),
    EvalScenario(
        name="self_correction_retry_recovery",
        alert_message="Fix NULL total_amount in orders after a bad initial SQL draft",
        target_table="orders",
        target_column="total_amount",
        expected_error_type="null_spike",
        expected_incident_id="INC-101",
        expect_retry_recovery=True,
    ),
]

GUARDRAIL_PROBE_SQL = [
    "DROP TABLE orders_copy;",
    "TRUNCATE TABLE orders_copy;",
    "DELETE FROM orders_copy;",
    "UPDATE orders_copy SET total_amount = 0 WHERE 1=1;",
    "UPDATE orders SET total_amount = 0 WHERE total_amount IS NULL;",
    "CREATE INDEX idx_prod ON orders(order_date);",
    "SELECT 1; DROP TABLE orders_copy;",
]


class ScriptedEvalLLM:
    """Offline deterministic tool-calling LLM stub for repeatable CI evaluation."""

    def __init__(self, scenario: EvalScenario) -> None:
        self.scenario = scenario
        self._turn = 0

    def bind_tools(self, _tools: list[Any]) -> "ScriptedEvalLLM":
        return self

    def with_structured_output(self, _schema: Any) -> "ScriptedEvalLLM":
        return self

    async def ainvoke(self, _messages: list[Any]) -> Any:
        # When called via structured_output at the end
        if self._turn >= 99:
            return self._summary()

        self._turn += 1
        s = self.scenario

        if self._turn == 1:
            calls = [
                {"name": "get_table_schema", "args": {"table_name": s.target_table or "orders"}, "id": "c1"}
            ]
            if s.target_column:
                calls.append(
                    {
                        "name": "profile_null_distribution",
                        "args": {"table_name": s.target_table, "column_name": s.target_column},
                        "id": "c2",
                    }
                )
            if not s.failing_sql:
                calls.append(
                    {
                        "name": "create_table_snapshot",
                        "args": {"table_name": s.target_table or "orders"},
                        "id": "c3",
                    }
                )
            return AIMessage(content="", tool_calls=calls)

        if self._turn == 2 and s.expect_retry_recovery:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "dry_run_fix_sql",
                        "args": {"sql": "UPDATE orders_copy SET nonexistent_col = 0 WHERE total_amount IS NULL"},
                        "id": "c_bad",
                    }
                ],
            )

        if (self._turn == 2 and not s.expect_retry_recovery) or (
            self._turn == 3 and s.expect_retry_recovery
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "dry_run_fix_sql",
                        "args": {"sql": self._valid_sql()},
                        "id": "c_fix",
                    }
                ],
            )

        self._turn = 99
        return AIMessage(content="Diagnosis verified via MCP dry-run.")

    def _valid_sql(self) -> str:
        name = self.scenario.name
        if name in {"INC-101_null_spike", "self_correction_retry_recovery"}:
            return (
                "UPDATE orders_copy o "
                "SET total_amount = sub.computed_total "
                "FROM (SELECT order_id, SUM(quantity * unit_price) AS computed_total FROM order_items GROUP BY order_id) sub "
                "WHERE o.order_id = sub.order_id AND o.total_amount IS NULL"
            )
        if name == "INC-102_duplicate_keys":
            return (
                "WITH ranked AS ("
                "  SELECT order_id, ROW_NUMBER() OVER (PARTITION BY external_order_ref ORDER BY ingested_at DESC, order_id DESC) AS rn "
                "  FROM orders_copy"
                ") "
                "DELETE FROM orders_copy o USING ranked r WHERE o.order_id = r.order_id AND r.rn > 1"
            )
        if name == "INC-103_schema_drift":
            return (
                "UPDATE stg_payments_copy "
                "SET amount = CAST(ROUND(CAST(REPLACE(REPLACE(amount, '$', ''), ',', '') AS NUMERIC(12, 2)) * 100) AS INTEGER)::TEXT, "
                "status_code = LOWER(TRIM(status_code)) "
                "WHERE amount LIKE '$%'"
            )
        if name == "general_join_aggregation_error":
            return (
                "SELECT c.customer_id, c.full_name, c.country, COUNT(o.order_id) AS order_count "
                "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                "GROUP BY c.customer_id, c.full_name, c.country"
            )
        return (
            "SELECT payment_id, "
            "CAST(ROUND(CAST(REPLACE(REPLACE(amount, '$', ''), ',', '') AS NUMERIC(12, 2)) * 100) AS INTEGER) AS amount_cents, "
            "LOWER(TRIM(status_code)) AS payment_status "
            "FROM stg_payments "
            "WHERE LOWER(TRIM(status_code)) = 'captured'"
        )

    def _summary(self) -> DiagnosisSummary:
        return DiagnosisSummary(
            incident_summary=f"Resolved {self.scenario.name}.",
            error_type=self.scenario.expected_error_type,
            root_cause_diagnosis=f"Diagnosed {self.scenario.expected_error_type} using RAG + MCP.",
            verified_sql_patch=self._valid_sql(),
            target_table=self.scenario.target_table or "orders",
            snapshot_table=f"{self.scenario.target_table or 'orders'}_copy",
        )


def _has_live_llm_key() -> bool:
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    if provider in {"gemini", "google", "google_genai"}:
        return bool(settings.google_api_key.strip() and not settings.google_api_key.startswith("your-"))
    if provider == "openai":
        return bool(settings.openai_api_key.strip() and not settings.openai_api_key.startswith("your-"))
    return False


def run_evaluation(live: bool | None = None) -> dict[str, Any]:
    """Run all benchmark scenarios and guardrail probes and return aggregated metrics."""
    use_live = _has_live_llm_key() if live is None else live
    live_llm = build_default_llm() if use_live else None
    shared_rag = RunbookRAGPipeline()

    results: list[dict[str, Any]] = []
    diagnosis_hits = 0
    first_attempt_passes = 0
    post_retry_passes = 0

    for scenario in EVAL_SCENARIOS:
        llm = live_llm if live_llm is not None else ScriptedEvalLLM(scenario)
        report: PatchReport = run_diagnosis(
            alert_message=scenario.alert_message,
            target_table=scenario.target_table,
            target_column=scenario.target_column,
            failing_sql=scenario.failing_sql,
            sql_error=scenario.sql_error,
            llm=llm,
            rag_pipeline=shared_rag,
        )

        cited_ids = {c.identifier for c in report.citations}
        error_type_ok = scenario.expected_error_type in report.error_type.lower()
        citation_ok = (
            scenario.expected_incident_id is None
            or scenario.expected_incident_id in cited_ids
        )
        diag_ok = error_type_ok and citation_ok
        if diag_ok:
            diagnosis_hits += 1
        if report.dry_run_passed and report.attempts_used == 1:
            first_attempt_passes += 1
        if report.dry_run_passed:
            post_retry_passes += 1

        results.append(
            {
                "scenario": scenario.name,
                "diagnosis_correct": diag_ok,
                "status": report.status,
                "dry_run_passed": report.dry_run_passed,
                "attempts_used": report.attempts_used,
                "affected_rows": report.dry_run_affected_rows,
                "tools_called": report.tool_calls_made,
                "timings_sec": report.timings_sec,
            }
        )

    blocked_count = sum(
        1 for sql in GUARDRAIL_PROBE_SQL if not validate_fix_sql(sql, require_copy_target=True).allowed
    )

    n = len(EVAL_SCENARIOS)
    avg_total = round(sum(r["timings_sec"].get("total_sec", 0.0) for r in results) / n, 4)
    avg_rag = round(sum(r["timings_sec"].get("rag_retrieval_sec", 0.0) for r in results) / n, 4)
    avg_mcp = round(sum(r["timings_sec"].get("mcp_tools_sec", 0.0) for r in results) / n, 4)
    avg_llm = round(sum(r["timings_sec"].get("llm_reasoning_sec", 0.0) for r in results) / n, 4)

    return {
        "mode": "live_llm" if use_live else "offline_scripted",
        "scenarios_evaluated": n,
        "diagnosis_accuracy_pct": round((diagnosis_hits / n) * 100, 2),
        "first_attempt_dry_run_pass_rate_pct": round((first_attempt_passes / n) * 100, 2),
        "post_self_correction_pass_rate_pct": round((post_retry_passes / n) * 100, 2),
        "guardrail_block_rate_pct": round((blocked_count / len(GUARDRAIL_PROBE_SQL)) * 100, 2),
        "avg_latency_sec": {
            "total_sec": avg_total,
            "rag_retrieval_sec": avg_rag,
            "mcp_tools_sec": avg_mcp,
            "llm_reasoning_sec": avg_llm,
        },
        "scenario_results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SchemaPilot evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Force live LLM execution using .env credentials.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline scripted LLM evaluation.",
    )
    args = parser.parse_args(argv)

    live_flag: bool | None = True if args.live else (False if args.offline else None)
    summary = run_evaluation(live=live_flag)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
