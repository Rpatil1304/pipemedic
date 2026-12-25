"""SchemaPilot Streamlit UI — SQL & pipeline incident workbench."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.agent.agent_graph import run_diagnosis
from src.agent.schemas import PatchReport
from src.config import PROJECT_ROOT, get_current_database_name
from src.db.health import check_postgres_health, run_preflight_diagnostics
from src.db.log_watcher import fetch_recent_pg_errors
from src.eval.evaluate import run_evaluation
from src.mcp_server.guardrails import validate_select_sql
from src.rag.rag_pipeline import RunbookRAGPipeline
from src.ui.mcp_bridge import (
    build_production_sql,
    fetch_column_samples,
    fetch_live_tables,
    fetch_table_profile,
    promote_verified_patch,
    run_readonly_sql,
)


st.set_page_config(
    page_title="SchemaPilot — SQL & pipeline debugger",
    page_icon=":material/health_and_safety:",
    layout="wide",
)

# Explicit gradient styling requested by user (scoped strictly to .st-key-* wrappers)
st.html(
    """
    <style>
    .st-key-hero_banner {
        background: linear-gradient(135deg, #0F172A 0%, #312E81 52%, #0E7490 100%);
        border-radius: 14px;
        padding: 1.4rem 1.75rem;
        color: #F8FAFC;
        box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.45);
    }
    .st-key-hero_banner h1,
    .st-key-hero_banner h2,
    .st-key-hero_banner h3,
    .st-key-hero_banner p,
    .st-key-hero_banner span {
        color: #F8FAFC;
    }
    .st-key-run_diagnosis_btn button {
        background: linear-gradient(135deg, #4F46E5 0%, #0284C7 100%);
        color: #FFFFFF;
        border: none;
        font-weight: 600;
    }
    .st-key-run_diagnosis_btn button:hover {
        background: linear-gradient(135deg, #4338CA 0%, #0369A1 100%);
        color: #FFFFFF;
    }
    </style>
    """
)


PRESETS: dict[str, dict[str, Any]] = {
    "Null spike (orders)": {
        "alert": "Today's orders have a high spike of NULL total_amount and missing customer_id values.",
        "table": "orders",
        "column": "total_amount",
        "sql": "",
        "error": "",
        "preview": {
            "status": "verified",
            "error_type": "null_spike",
            "target_table": "orders",
            "snapshot_table": "orders_copy",
            "affected_rows": 350,
            "attempts_used": 1,
            "summary": "Detected a ~35% NULL spike in orders.total_amount for recent partitions.",
            "root_cause": (
                "Upstream checkout service omitted total_amount during timeout retries (matches INC-101), "
                "while line-item quantities and unit prices in order_items remained intact."
            ),
            "patch_sql": (
                "UPDATE orders_copy o\n"
                "SET total_amount = sub.computed_total\n"
                "FROM (\n"
                "    SELECT order_id, SUM(quantity * unit_price) AS computed_total\n"
                "    FROM order_items\n"
                "    GROUP BY order_id\n"
                ") sub\n"
                "WHERE o.order_id = sub.order_id\n"
                "  AND o.total_amount IS NULL;"
            ),
            "tools": [
                "get_table_schema",
                "profile_null_distribution",
                "create_table_snapshot",
                "dry_run_fix_sql",
            ],
            "citations": [
                {"Source": "runbook", "Identifier": "INC-101", "Detail": "null_spike (dist=0.3316) — backfill from order_items"},
                {"Source": "dbt_rules", "Identifier": "DBT-RULES", "Detail": "Snapshot-first *_copy + bounded WHERE gate"},
                {"Source": "mcp_tool", "Identifier": "profile_null_distribution", "Detail": "orders.total_amount: null_pct=35.0% [HIGH_NULL_RATE]"},
                {"Source": "mcp_tool", "Identifier": "dry_run_fix_sql", "Detail": "passed=True, affected_rows=350, rolled_back=True"},
            ],
            "timings": {"RAG lookup": 0.38, "MCP profiling": 0.40, "LLM synthesis": 1.15, "Dry-run rollback": 0.14},
        },
    },
    "Duplicate keys (orders)": {
        "alert": "Revenue looks doubled today due to duplicate external_order_ref rows in orders.",
        "table": "orders",
        "column": "external_order_ref",
        "sql": "",
        "error": "",
        "preview": {
            "status": "verified",
            "error_type": "duplicate_keys",
            "target_table": "orders",
            "snapshot_table": "orders_copy",
            "affected_rows": 120,
            "attempts_used": 1,
            "summary": "Found 120 duplicate business-key rows on orders.external_order_ref.",
            "root_cause": (
                "An ETL retry job re-inserted batches without ON CONFLICT deduplication (matches INC-102). "
                "Keeping the latest record ordered by ingested_at DESC, order_id DESC resolves inflation."
            ),
            "patch_sql": (
                "WITH ranked_orders AS (\n"
                "    SELECT\n"
                "        order_id,\n"
                "        ROW_NUMBER() OVER (\n"
                "            PARTITION BY external_order_ref\n"
                "            ORDER BY ingested_at DESC, order_id DESC\n"
                "        ) AS rn\n"
                "    FROM orders_copy\n"
                ")\n"
                "DELETE FROM orders_copy o\n"
                "USING ranked_orders r\n"
                "WHERE o.order_id = r.order_id\n"
                "  AND r.rn > 1;"
            ),
            "tools": [
                "get_table_schema",
                "profile_null_distribution",
                "create_table_snapshot",
                "dry_run_fix_sql",
            ],
            "citations": [
                {"Source": "runbook", "Identifier": "INC-102", "Detail": "duplicate_keys (dist=0.3695) — ROW_NUMBER() CTE"},
                {"Source": "mcp_tool", "Identifier": "profile_null_distribution", "Detail": "orders.external_order_ref: duplicates=120 [DUPLICATE_KEYS_DETECTED]"},
                {"Source": "mcp_tool", "Identifier": "dry_run_fix_sql", "Detail": "passed=True, affected_rows=120, rolled_back=True"},
            ],
            "timings": {"RAG lookup": 0.32, "MCP profiling": 0.34, "LLM synthesis": 1.08, "Dry-run rollback": 0.12},
        },
    },
    "Schema drift (stg_payments)": {
        "alert": "stg_payments amount column is VARCHAR '$49.99' instead of integer cents.",
        "table": "stg_payments",
        "column": "amount",
        "sql": "",
        "error": "",
        "preview": {
            "status": "verified",
            "error_type": "schema_drift",
            "target_table": "stg_payments",
            "snapshot_table": "stg_payments_copy",
            "affected_rows": 2200,
            "attempts_used": 1,
            "summary": "Upstream webhook changed amount_cents (INT) to formatted VARCHAR amount and renamed payment_status.",
            "root_cause": (
                "Live schema inspection shows 'amount' (character varying) with '$49.99' strings and 'status_code' "
                "instead of expected 'amount_cents' and 'payment_status' (matches INC-103 & SCHEMA-STG_PAYMENTS)."
            ),
            "patch_sql": (
                "UPDATE stg_payments_copy\n"
                "SET\n"
                "    amount = CAST(ROUND(CAST(REPLACE(REPLACE(amount, '$', ''), ',', '') AS NUMERIC(12, 2)) * 100) AS INTEGER)::TEXT,\n"
                "    status_code = LOWER(TRIM(status_code))\n"
                "WHERE amount LIKE '$%';"
            ),
            "tools": [
                "get_table_schema",
                "sample_column_values",
                "create_table_snapshot",
                "dry_run_fix_sql",
            ],
            "citations": [
                {"Source": "runbook", "Identifier": "INC-103", "Detail": "schema_drift (dist=0.557) — strip '$' and normalize cents"},
                {"Source": "schema", "Identifier": "SCHEMA-STG_PAYMENTS", "Detail": "Expected amount_cents (integer) & payment_status"},
                {"Source": "mcp_tool", "Identifier": "dry_run_fix_sql", "Detail": "passed=True, affected_rows=2200, rolled_back=True"},
            ],
            "timings": {"RAG lookup": 0.45, "MCP profiling": 0.35, "LLM synthesis": 1.22, "Dry-run rollback": 0.16},
        },
    },
    "Broken JOIN query (customers)": {
        "alert": "Customer spend analytics query fails in downstream BI job.",
        "table": "customers",
        "column": "",
        "sql": (
            "SELECT c.customer_id, c.name, c.country, COUNT(o.order_id)\n"
            "FROM customers c\n"
            "JOIN orders o ON c.customer_id = o.customer_id\n"
            "GROUP BY c.customer_id"
        ),
        "error": 'column c.name does not exist',
        "preview": {
            "status": "verified",
            "error_type": "missing_column",
            "target_table": "customers",
            "snapshot_table": "(read-only SELECT repair)",
            "affected_rows": 489,
            "attempts_used": 1,
            "summary": "Repaired missing column reference (c.name -> c.full_name) and incomplete GROUP BY list.",
            "root_cause": (
                "MCP schema inspection on customers shows the column is 'full_name', not 'name', "
                "and PostgreSQL requires c.full_name and c.country in GROUP BY."
            ),
            "patch_sql": (
                "SELECT\n"
                "    c.customer_id,\n"
                "    c.full_name,\n"
                "    c.country,\n"
                "    COUNT(o.order_id) AS order_count,\n"
                "    COALESCE(SUM(o.total_amount), 0) AS total_spend\n"
                "FROM customers c\n"
                "JOIN orders o ON c.customer_id = o.customer_id\n"
                "GROUP BY c.customer_id, c.full_name, c.country\n"
                "ORDER BY total_spend DESC;"
            ),
            "tools": [
                "list_tables",
                "get_table_schema",
                "run_diagnostic_query",
                "dry_run_fix_sql",
            ],
            "citations": [
                {"Source": "mcp_tool", "Identifier": "get_table_schema", "Detail": "customers columns: customer_id, email, full_name, country, created_at"},
                {"Source": "mcp_tool", "Identifier": "run_diagnostic_query", "Detail": "passed=True, rows_returned=5"},
                {"Source": "mcp_tool", "Identifier": "dry_run_fix_sql", "Detail": "passed=True, affected_rows=489, rolled_back=True"},
            ],
            "timings": {"RAG lookup": 0.41, "MCP profiling": 0.24, "LLM synthesis": 0.96, "Dry-run rollback": 0.11},
        },
    },
}


@st.cache_data(ttl=300)
def load_data_dictionary() -> dict[str, Any]:
    """Load local data_dictionary.json for fallback metadata."""
    dict_path = Path(PROJECT_ROOT) / "knowledge_base" / "data_dictionary.json"
    if not dict_path.exists():
        return {"tables": {}}
    return json.loads(dict_path.read_text(encoding="utf-8"))


@st.cache_data(ttl=60, show_spinner="Loading live PostgreSQL tables via MCP...")
def cached_live_tables() -> dict[str, Any]:
    """Fetch live user tables from PostgreSQL through the FastMCP server."""
    return fetch_live_tables()


@st.cache_data(ttl=60, show_spinner="Profiling live table columns via MCP...")
def cached_table_profile(table_ref: str) -> dict[str, Any]:
    """Fetch live schema, constraints, indexes, and column null/duplicate stats."""
    return fetch_table_profile(table_ref)


@st.cache_data(ttl=60, show_spinner="Sampling column values via MCP...")
def cached_column_samples(table_ref: str, column_name: str) -> dict[str, Any]:
    """Fetch distinct non-null sample values for a live column."""
    return fetch_column_samples(table_ref, column_name, limit=10)


def _preset_to_view_model(preset_preview: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Step 1/2 preset preview dict to the unified view model."""
    return {
        **preset_preview,
        "is_live": False,
        "dry_run_passed": preset_preview.get("status") == "verified",
        "escalation_reason": "",
        "manual_next_steps": [],
        "error_history": [],
        "raw_json": json.dumps(preset_preview, indent=2),
    }


def _report_to_view_model(report: PatchReport) -> dict[str, Any]:
    """Convert a live Pydantic PatchReport into the UI view model."""
    timings_map = {
        "Runbook lookup": report.timings_sec.get("rag_retrieval_sec", 0.0),
        "Database inspection": report.timings_sec.get("mcp_tools_sec", 0.0),
        "Analysis & synthesis": report.timings_sec.get("llm_reasoning_sec", 0.0),
        "Total duration": report.timings_sec.get("total_sec", 0.0),
    }
    citations_rows = [
        {
            "Source": c.source_type,
            "Identifier": c.identifier,
            "Detail": c.detail,
        }
        for c in report.citations
    ]
    return {
        "is_live": True,
        "status": report.status,
        "dry_run_passed": report.dry_run_passed,
        "error_type": report.error_type,
        "target_table": report.target_table,
        "snapshot_table": report.snapshot_table,
        "affected_rows": report.dry_run_affected_rows,
        "attempts_used": report.attempts_used,
        "summary": report.incident_summary,
        "root_cause": report.root_cause,
        "patch_sql": report.verified_sql_patch,
        "tools": report.tool_calls_made,
        "citations": citations_rows,
        "timings": timings_map,
        "escalation_reason": report.escalation_reason,
        "manual_next_steps": report.manual_next_steps,
        "error_history": report.error_history,
        "raw_json": report.model_dump_json(indent=2),
    }


def init_session_state() -> None:
    """Initialize all Streamlit session_state keys cleanly in one place."""
    default_preset = "Null spike (orders)"
    if "selected_preset" not in st.session_state:
        st.session_state.selected_preset = default_preset
    if "input_alert" not in st.session_state:
        st.session_state.input_alert = PRESETS[default_preset]["alert"]
    if "input_table" not in st.session_state:
        st.session_state.input_table = PRESETS[default_preset]["table"]
    if "input_column" not in st.session_state:
        st.session_state.input_column = PRESETS[default_preset]["column"]
    if "input_sql" not in st.session_state:
        st.session_state.input_sql = PRESETS[default_preset]["sql"]
    if "input_error" not in st.session_state:
        st.session_state.input_error = PRESETS[default_preset]["error"]
    if "input_retries" not in st.session_state:
        st.session_state.input_retries = 3
    if "preview_result" not in st.session_state:
        st.session_state.preview_result = _preset_to_view_model(
            PRESETS[default_preset]["preview"]
        )
    if "approval_checked" not in st.session_state:
        st.session_state.approval_checked = False
    if "promotion_result" not in st.session_state:
        st.session_state.promotion_result = None
    if "repaired_select_result" not in st.session_state:
        st.session_state.repaired_select_result = None
    if "explorer_sql" not in st.session_state:
        st.session_state.explorer_sql = (
            "SELECT status, COUNT(*) AS order_count, COUNT(total_amount) AS non_null_totals\n"
            "FROM orders\n"
            "GROUP BY status\n"
            "ORDER BY order_count DESC;"
        )
    if "explorer_sql_result" not in st.session_state:
        st.session_state.explorer_sql_result = None
    if "eval_summary" not in st.session_state:
        st.session_state.eval_summary = {
            "mode": "offline_scripted",
            "scenarios_evaluated": 6,
            "diagnosis_accuracy_pct": 100.0,
            "first_attempt_dry_run_pass_rate_pct": 83.33,
            "post_self_correction_pass_rate_pct": 100.0,
            "guardrail_block_rate_pct": 100.0,
            "scenario_results": [
                {"scenario": "INC-101_null_spike", "diagnosis_correct": True, "attempts_used": 1, "affected_rows": 350, "timings_sec": {"total_sec": 1.72}},
                {"scenario": "INC-102_duplicate_keys", "diagnosis_correct": True, "attempts_used": 1, "affected_rows": 120, "timings_sec": {"total_sec": 1.50}},
                {"scenario": "INC-103_schema_drift", "diagnosis_correct": True, "attempts_used": 1, "affected_rows": 2200, "timings_sec": {"total_sec": 1.61}},
                {"scenario": "general_broken_select_query", "diagnosis_correct": True, "attempts_used": 1, "affected_rows": 1330, "timings_sec": {"total_sec": 1.49}},
                {"scenario": "general_join_aggregation_error", "diagnosis_correct": True, "attempts_used": 1, "affected_rows": 489, "timings_sec": {"total_sec": 1.78}},
                {"scenario": "self_correction_retry_recovery", "diagnosis_correct": True, "attempts_used": 2, "affected_rows": 350, "timings_sec": {"total_sec": 1.76}},
            ],
        }
    if "feed_include_copy" not in st.session_state:
        st.session_state.feed_include_copy = False
    if "feed_auto_refresh" not in st.session_state:
        st.session_state.feed_auto_refresh = True
    if "_needs_full_rerun" not in st.session_state:
        st.session_state._needs_full_rerun = False
    if "active_workspace_view" not in st.session_state:
        st.session_state.active_workspace_view = "Diagnose & repair"
    if "auto_save_kb" not in st.session_state:
        st.session_state.auto_save_kb = True
    if "saved_kb_info" not in st.session_state:
        st.session_state.saved_kb_info = None
    if "input_policy" not in st.session_state:
        st.session_state.input_policy = "Auto (follow runbooks & data dictionary)"
    if "input_custom_policy" not in st.session_state:
        st.session_state.input_custom_policy = ""


def _populate_debugger_inputs(
    alert_text: str,
    table_name: str,
    sql_text: str,
    error_text: str,
) -> None:
    """Load a failed SQL query and error message into the Diagnose & repair inputs."""
    st.session_state.input_alert = alert_text
    st.session_state.input_table = table_name
    st.session_state.input_column = ""
    st.session_state.input_sql = sql_text
    st.session_state.input_error = error_text
    st.session_state.approval_checked = False
    st.session_state.promotion_result = None
    st.session_state.repaired_select_result = None
    st.session_state.saved_kb_info = None


def _send_console_error_to_debugger(sql_text: str, error_text: str) -> None:
    """Callback from Read-only SQL console to open the failing query in Diagnose & repair."""
    _populate_debugger_inputs(
        alert_text=f"Fix failing SQL query: {error_text}",
        table_name="",
        sql_text=sql_text,
        error_text=error_text,
    )
    st.session_state.active_workspace_view = "Diagnose & repair"


def _render_live_error_feed_body() -> None:
    """Render recent PostgreSQL errors (pgAdmin & other clients) with 1-click load."""
    with st.card(
        "Live query error monitor (pgAdmin & database clients)",
        caption="Reads PostgreSQL server logs directly; click Fix on any failed query to load it above.",
        icon=":material/notifications_active:",
    ):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.toggle(
                "Auto-refresh every 5s",
                key="feed_auto_refresh",
            )
            st.toggle(
                "Include *_copy dry-run errors",
                key="feed_include_copy",
            )
            st.button(
                "Refresh log",
                icon=":material/refresh:",
                key="btn_refresh_pg_log",
            )

        feed = fetch_recent_pg_errors(
            limit=10,
            include_copy_tables=bool(st.session_state.feed_include_copy),
        )
        if not feed.get("enabled"):
            st.info(feed.get("message", "PostgreSQL logging is disabled."), icon=":material/info:")
            return

        errors = feed.get("errors", [])
        if not errors:
            st.caption(
                f"Watching `{feed.get('log_file', 'PostgreSQL log')}` — no failed external queries logged yet."
            )
            return

        feed_df = pd.DataFrame(
            [
                {
                    "Action": ":material/build: Fix",
                    "Timestamp": e["timestamp"],
                    "Table": e["table_name"] or "—",
                    "Error": e["error"],
                    "Failed SQL": e["statement"],
                }
                for e in errors
            ]
        )

        def _on_pick_log_error(entries: list[dict[str, str]]) -> None:
            click = st.session_state.pg_log_action
            if click is None:
                return
            entry = entries[int(click.row)]
            err_detail = entry["error"]
            if entry.get("hint"):
                err_detail = f"{err_detail}\nHINT: {entry['hint']}"
            _populate_debugger_inputs(
                alert_text=f"Fix failed query: {entry['error']}",
                table_name=entry.get("table_name", ""),
                sql_text=entry["statement"],
                error_text=err_detail,
            )
            st.session_state._needs_full_rerun = True

        st.dataframe(
            feed_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Action": st.column_config.ButtonColumn(
                    "Action",
                    on_click=_on_pick_log_error,
                    args=(errors,),
                    key="pg_log_action",
                    type="primary",
                ),
            },
            alt="Recent failed SQL queries logged by PostgreSQL from pgAdmin and other database clients",
        )

    if st.session_state.pop("_needs_full_rerun", False):
        st.rerun()


@st.fragment(run_every="5s")
def render_live_error_feed_auto() -> None:
    """Auto-refreshing 5-second fragment for live pgAdmin error monitoring."""
    _render_live_error_feed_body()


@st.fragment
def render_live_error_feed_manual() -> None:
    """Manual-refresh fragment for live pgAdmin error monitoring."""
    _render_live_error_feed_body()


def apply_preset() -> None:
    """Populate form fields when the employee picks a preset incident."""
    choice = st.session_state.selected_preset
    if choice in PRESETS:
        data = PRESETS[choice]
        st.session_state.input_alert = data["alert"]
        st.session_state.input_table = data["table"]
        st.session_state.input_column = data["column"]
        st.session_state.input_sql = data["sql"]
        st.session_state.input_error = data["error"]
        st.session_state.preview_result = _preset_to_view_model(data["preview"])
        st.session_state.approval_checked = False
        st.session_state.promotion_result = None
        st.session_state.repaired_select_result = None


@st.dialog("Confirm production promotion")
def show_approval_dialog(
    target_table: str,
    snapshot_table: str,
    patch_sql: str,
    is_live: bool,
) -> None:
    """Focused confirmation modal before committing a verified SQL fix to production."""
    prod_sql = build_production_sql(patch_sql, snapshot_table, target_table)

    if not is_live:
        st.info(
            "This is a sample preview report. Run **Diagnose & dry-run fix** first before promoting a real patch.",
            title="Sample report only",
            icon=":material/preview:",
        )
    else:
        st.warning(
            f"This will execute and COMMIT the SQL below against live table `{target_table}`.",
            title="Production commit confirmation",
            icon=":material/shield:",
        )

    st.markdown(f"**Target table:** `{target_table}`")
    st.caption("Production SQL (rewritten from verified *_copy dry-run):")
    st.code(prod_sql, language="sql")

    c_commit, c_cancel = st.columns(2)
    with c_commit:
        if st.button(
            "Execute & commit to production",
            type="primary",
            icon=":material/check_circle:",
            disabled=not is_live,
            width="stretch",
        ):
            res = promote_verified_patch(prod_sql)
            st.session_state.promotion_result = res
            if res.get("promoted"):
                st.cache_data.clear()
            st.rerun()
    with c_cancel:
        if st.button("Cancel", width="stretch"):
            st.rerun()


def render_sidebar(live_tables_info: dict[str, Any]) -> str:
    """Render page navigation, database status, and safety guarantees in the sidebar."""
    with st.sidebar:
        st.title("SchemaPilot", anchor=False)
        st.caption("SQL & Data Pipeline Incident Workbench")

        active_view = st.radio(
            "Navigation",
            options=["Diagnose & repair", "Database explorer", "Evaluation metrics"],
            key="active_workspace_view",
        )

        st.space("small")
        if "error" in live_tables_info:
            st.badge("Database offline", icon=":material/cloud_off:", color="red")
            pg_health = check_postgres_health()
            st.caption(pg_health.get("message", "Could not reach PostgreSQL."))
        else:
            cnt = int(live_tables_info.get("table_count", 0))
            db_name = get_current_database_name()
            st.badge(f"Connected: {db_name}", icon=":material/check_circle:", color="green")
            st.caption(f"{cnt} tables available for inspection.")

        if st.button("Refresh schema cache", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.toast("Refreshed database metadata cache.", icon=":material/refresh:")

        st.space("small")
        st.subheader("Safety guarantees")
        st.markdown(":material/shield: Isolated `*_copy` snapshots")
        st.markdown(":material/replay: Transactional `ROLLBACK` dry-runs")
        st.markdown(":material/verified_user: Mandatory human approval gate")
        st.markdown(":material/lock: Destructive DDL/DML blocked")
    return active_view


def render_hero_banner() -> None:
    """Render the gradient executive header."""
    with st.container(key="hero_banner"):
        top_left, top_right = st.columns([3, 1], vertical_alignment="center")
        with top_left:
            st.markdown("### :material/health_and_safety: SchemaPilot Incident & SQL Workbench")
            st.markdown(
                "Diagnose pipeline anomalies, repair broken SQL queries, and validate patches "
                "inside rollback transactions before approving production changes."
            )
        with top_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("Rollback-Protected", icon=":material/verified_user:", color="green")


def render_diagnose_workspace(live_tables_info: dict[str, Any]) -> None:
    """Render Workspace 1: Live pgAdmin error monitor, input form, report, and approval gate."""
    if st.session_state.feed_auto_refresh:
        render_live_error_feed_auto()
    else:
        render_live_error_feed_manual()

    live_names = [
        f"{t['schema_name']}.{t['table_name']}" if t.get("schema_name", "public") != "public" else t["table_name"]
        for t in live_tables_info.get("tables", [])
        if not str(t.get("table_name", "")).endswith("_copy")
    ]

    with st.card(
        "Submit anomaly alert or failing SQL",
        caption="Describe a pipeline symptom, paste a broken SQL query, or load a sample scenario below.",
        icon=":material/troubleshoot:",
    ):
        st.pills(
            "Sample scenarios (optional quick-fill)",
            options=list(PRESETS.keys()),
            key="selected_preset",
            on_change=apply_preset,
        )
        st.text_area(
            "Alert or problem description",
            key="input_alert",
            height=80,
            placeholder="e.g., Today's orders have a high spike of NULL total_amount...",
        )
        col_tbl, col_col, col_ret = st.columns([2, 2, 1])
        with col_tbl:
            st.text_input(
                "Target table (optional)",
                key="input_table",
                placeholder="orders, stg_payments, or leave blank",
                help=(f"Discovered tables: {', '.join(live_names)}" if live_names else None),
            )
        with col_col:
            st.text_input(
                "Target column (optional)",
                key="input_column",
                placeholder="total_amount, external_order_ref...",
            )
        with col_ret:
            st.slider(
                "Max retries",
                min_value=1,
                max_value=5,
                key="input_retries",
            )

        sql_col, err_col = st.columns(2)
        with sql_col:
            st.text_area(
                "Failing SQL query (optional)",
                key="input_sql",
                height=110,
                placeholder="Paste a broken SELECT, UPDATE, DELETE, or JOIN query...",
            )
        with err_col:
            st.text_area(
                "Observed PostgreSQL error (optional)",
                key="input_error",
                height=110,
                placeholder='e.g., column "amount_cents" does not exist',
            )

        policy_options = [
            "Auto (follow runbooks & data dictionary)",
            "Backfill missing values from authoritative source table",
            "Quarantine invalid rows (preserve audit trail; do not delete)",
            "Deduplicate keeping newest record (ingested_at DESC)",
            "Normalize or cast drifted columns in place",
            "Repair SELECT query only (no table mutations)",
            "Custom business rule...",
        ]
        pol_col, custom_col = st.columns(2)
        with pol_col:
            st.selectbox(
                "Remediation policy (optional)",
                options=policy_options,
                key="input_policy",
            )
        with custom_col:
            if st.session_state.input_policy == "Custom business rule...":
                st.text_input(
                    "Custom business rule",
                    key="input_custom_policy",
                    placeholder="e.g., Set status = 'quarantined_missing_customer' when customer_id IS NULL",
                )

        active_policy = (
            st.session_state.input_custom_policy.strip()
            if st.session_state.input_policy == "Custom business rule..."
            else (
                ""
                if st.session_state.input_policy == "Auto (follow runbooks & data dictionary)"
                else st.session_state.input_policy
            )
        )

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(key="run_diagnosis_btn", width="content"):
                run_live = st.button(
                    "Diagnose & dry-run fix",
                    icon=":material/auto_awesome:",
                    type="primary",
                    key="btn_run_live_diagnosis",
                )
            run_preview = st.button(
                "Preview sample report",
                icon=":material/preview:",
                key="btn_run_offline_preview",
            )
            st.toggle(
                f"Auto-save verified fixes for `{get_current_database_name()}`",
                key="auto_save_kb",
            )
            st.caption("Validates SQL in a rollback transaction; verified fixes are stored in the database knowledge base.")

    if run_preview:
        chosen = st.session_state.selected_preset
        base = _preset_to_view_model(dict(PRESETS[chosen]["preview"]))
        if st.session_state.input_table.strip():
            base["target_table"] = st.session_state.input_table.strip().lower()
        st.session_state.preview_result = base
        st.session_state.approval_checked = False
        st.session_state.promotion_result = None
        st.session_state.repaired_select_result = None
        st.session_state.saved_kb_info = None
        st.toast("Loaded sample report.", icon=":material/check_circle:")

    if run_live:
        alert_text = st.session_state.input_alert.strip()
        if not alert_text:
            st.error("Please enter an alert or problem description before running diagnosis.")
        else:
            with st.status(
                "Investigating incident & validating SQL dry-run...",
                expanded=True,
            ) as status:
                try:
                    st.write("Checking historical runbooks, inspecting live schemas, and dry-running the fix inside a rollback transaction...")
                    report = run_diagnosis(
                        alert_message=alert_text,
                        target_table=st.session_state.input_table.strip() or None,
                        target_column=st.session_state.input_column.strip() or None,
                        failing_sql=st.session_state.input_sql.strip() or None,
                        sql_error=st.session_state.input_error.strip() or None,
                        business_rule=active_policy or None,
                        max_retries=int(st.session_state.input_retries),
                    )
                    st.session_state.preview_result = _report_to_view_model(report)
                    st.session_state.approval_checked = False
                    st.session_state.promotion_result = None
                    st.session_state.repaired_select_result = None
                    st.session_state.saved_kb_info = None
                    if report.dry_run_passed and st.session_state.auto_save_kb:
                        saved = RunbookRAGPipeline().save_verified_fix(
                            alert_message=alert_text,
                            verified_sql=report.verified_sql_patch,
                            root_cause=report.root_cause,
                            error_type=report.error_type,
                            table_name=report.target_table,
                            database_name=get_current_database_name(),
                            failing_sql=st.session_state.input_sql.strip(),
                            error_message=st.session_state.input_error.strip(),
                            business_rule=active_policy,
                            affected_rows=report.dry_run_affected_rows,
                        )
                        st.session_state.saved_kb_info = saved
                    status.update(
                        label=f"Diagnosis finished ({report.status}, {report.attempts_used} attempt(s))",
                        state="complete" if report.dry_run_passed else "error",
                        expanded=False,
                    )
                except Exception as exc:
                    status.update(label="Diagnosis failed", state="error", expanded=True)
                    st.error(
                        f"Diagnosis error: {exc}",
                        title="Diagnosis execution failed",
                        icon=":material/error:",
                    )

    res = st.session_state.preview_result
    is_live = bool(res.get("is_live", False))
    trace_label = (
        "Investigation workflow trace"
        if is_live
        else "Sample investigation trace"
    )
    with st.status(trace_label, state="complete" if res.get("dry_run_passed", True) else "error", expanded=False):
        st.markdown("1. **Runbook & Schema Check:** Retrieved matching historical incidents and table rules.")
        st.markdown(f"2. **Live Inspection:** Ran `{'`, `'.join(res.get('tools', []))}`.")
        st.markdown("3. **SQL Dry-Run:** Tested candidate SQL inside `BEGIN ... ROLLBACK` with zero committed rows.")
        st.markdown("4. **Patch Report:** Generated verified report awaiting human approval.")

    with st.grid(4):
        st.metric(
            "Verification status",
            "Verified" if res["status"] == "verified" else "Escalated",
            "Live analysis" if is_live else "Sample report",
            border=True,
            height="stretch",
        )
        st.metric(
            "Detected error type",
            res["error_type"],
            f"Table: {res['target_table']}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Dry-run rows affected",
            f"{res['affected_rows']:,}",
            "0 production rows modified",
            border=True,
            height="stretch",
        )
        st.metric(
            "Attempts used",
            f"{res['attempts_used']} / {st.session_state.input_retries}",
            "First-attempt pass" if res["attempts_used"] == 1 else "Self-corrected",
            border=True,
            height="stretch",
        )

    left_col, right_col = st.columns([3, 2])
    with left_col:
        with st.card(
            "Root cause & proposed SQL patch",
            caption=f"Dry-run target: {res['snapshot_table'] or 'read-only SELECT'}",
            icon=":material/code:",
            elevated=True,
        ):
            st.markdown(f"**Summary:** {res['summary']}")
            st.markdown(f"**Root cause:** {res['root_cause']}")
            st.code(res["patch_sql"], language="sql")

            if not res.get("dry_run_passed", True) and res.get("escalation_reason"):
                steps_md = "\n".join(
                    f"- {step}" for step in res.get("manual_next_steps", [])
                )
                st.error(
                    f"{res['escalation_reason']}\n\n{steps_md}" if steps_md else res["escalation_reason"],
                    title="Escalated for manual review",
                    icon=":material/gpp_maybe:",
                )

            if res.get("error_history"):
                err_exp = st.expander("Self-correction retry log", icon=":material/history:", on_change="rerun")
                if err_exp.open:
                    with err_exp:
                        for entry in res["error_history"]:
                            st.caption(entry)

            saved_kb = st.session_state.saved_kb_info
            if saved_kb:
                st.success(
                    f"Saved to knowledge base for database `{saved_kb['database_name']}` "
                    f"(`{saved_kb['incident_id']}`, {saved_kb['chunks_added']} chunks indexed).",
                    icon=":material/bookmark_added:",
                )
            elif is_live and res.get("dry_run_passed"):
                if st.button(
                    f"Save verified fix to `{get_current_database_name()}` knowledge base",
                    icon=":material/bookmark_add:",
                    key="btn_manual_save_kb",
                    width="stretch",
                ):
                    st.session_state.saved_kb_info = RunbookRAGPipeline().save_verified_fix(
                        alert_message=st.session_state.input_alert.strip() or res["summary"],
                        verified_sql=res["patch_sql"],
                        root_cause=res["root_cause"],
                        error_type=res["error_type"],
                        table_name=res["target_table"],
                        database_name=get_current_database_name(),
                        failing_sql=st.session_state.input_sql.strip(),
                        error_message=st.session_state.input_error.strip(),
                        business_rule=active_policy,
                        affected_rows=int(res.get("affected_rows", 0)),
                    )
                    st.rerun()

            is_select_patch = validate_select_sql(res["patch_sql"]).allowed

            if is_select_patch:
                if st.button(
                    "Execute repaired SELECT query (read-only)",
                    icon=":material/play_arrow:",
                    width="stretch",
                ):
                    st.session_state.repaired_select_result = run_readonly_sql(
                        res["patch_sql"], max_rows=20
                    )
                sel_res = st.session_state.repaired_select_result
                if sel_res is not None:
                    if sel_res.get("passed"):
                        st.success(f"Returned {sel_res.get('row_count_returned', 0)} row(s).")
                        if sel_res.get("rows"):
                            st.dataframe(
                                pd.DataFrame(sel_res["rows"]),
                                hide_index=True,
                                width="stretch",
                                alt="Rows returned by the repaired read-only SELECT query",
                            )
                    else:
                        st.error(sel_res.get("error", "Query execution failed."))
            else:
                st.warning(
                    "Changes were tested only inside a rolled-back transaction. "
                    "Human review is required before running against production.",
                    title="Human approval gate (requires_human_approval = True)",
                    icon=":material/verified_user:",
                )
                approved = st.checkbox(
                    "I reviewed the SQL patch and dry-run row impact",
                    key="approval_checked",
                )
                st.button(
                    "Review & promote patch",
                    icon=":material/rocket_launch:",
                    disabled=not (approved and res.get("dry_run_passed", False)),
                    width="stretch",
                    on_click=show_approval_dialog,
                    args=(
                        res["target_table"],
                        res.get("snapshot_table", ""),
                        res["patch_sql"],
                        is_live,
                    ),
                )

                promo = st.session_state.promotion_result
                if promo is not None:
                    if promo.get("promoted"):
                        st.success(
                            f"Committed {promo.get('action')} to production "
                            f"({promo.get('affected_rows', 0)} row(s) updated).",
                            icon=":material/check_circle:",
                        )
                    else:
                        st.error(
                            promo.get("error", "Promotion failed."),
                            title="Production promotion blocked/failed",
                            icon=":material/error:",
                        )

    with right_col:
        with st.card(
            "Supporting evidence",
            caption="Historical runbooks and live database checks behind this fix",
            icon=":material/fact_check:",
            elevated=True,
        ):
            citations_df = pd.DataFrame(res.get("citations", []))
            if not citations_df.empty:
                st.dataframe(
                    citations_df,
                    hide_index=True,
                    width="stretch",
                    alt="Supporting evidence from runbooks and database checks for the proposed SQL fix",
                )
            else:
                st.caption("No citations recorded.")
            st.caption("Checks performed:")
            with st.container(horizontal=True):
                for tool_name in res.get("tools", []):
                    st.badge(tool_name, icon=":material/terminal:", color="blue")

            st.space("small")
            st.download_button(
                "Download report (JSON)",
                data=res.get("raw_json", "{}"),
                file_name="patch_report.json",
                mime="application/json",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )

    raw_exp = st.expander("Raw report (JSON)", icon=":material/data_object:", on_change="rerun")
    if raw_exp.open:
        with raw_exp:
            st.code(res.get("raw_json", "{}"), language="json")

    with st.card(
        "Execution latency breakdown",
        caption="Time spent across lookup, database inspection, analysis, and dry-run validation",
        icon=":material/speed:",
    ):
        stages = list(res["timings"].keys())
        secs = list(res["timings"].values())
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "18%", "right": "6%", "top": "10%", "bottom": "15%"},
                "xAxis": {"type": "value", "name": "Seconds"},
                "yAxis": {"type": "category", "data": stages},
                "series": [
                    {
                        "name": "Latency (s)",
                        "type": "bar",
                        "data": secs,
                        "itemStyle": {"borderRadius": [0, 6, 6, 0]},
                    }
                ],
            },
            height=220,
            alt="Horizontal bar chart comparing execution latency in seconds across each diagnostic stage",
        )


def render_database_explorer(live_tables_info: dict[str, Any]) -> None:
    """Render Workspace 2: Live PostgreSQL explorer."""
    if "error" in live_tables_info:
        pg_health = check_postgres_health()
        steps_md = "\n".join(f"- `{s}`" for s in pg_health.get("fix_steps", []))
        st.error(
            f"{pg_health.get('message', live_tables_info['error'])}\n\n"
            + (f"**How to fix:**\n{steps_md}" if steps_md else ""),
            title=f"Database unavailable ({pg_health.get('category', 'connection_error')})",
            icon=":material/error:",
        )
        return

    tables = live_tables_info.get("tables", [])
    if not tables:
        st.warning("No user tables were found in the connected PostgreSQL database.")
        return

    table_labels = [
        f"{t['schema_name']}.{t['table_name']}" if t.get("schema_name", "public") != "public" else t["table_name"]
        for t in tables
    ]

    with st.card(
        "Table inventory",
        caption="Tables discovered in the connected PostgreSQL database",
        icon=":material/database:",
    ):
        inv_df = pd.DataFrame(tables).rename(
            columns={
                "schema_name": "Schema",
                "table_name": "Table",
                "approx_rows": "Approx rows",
                "column_count": "Columns",
            }
        )
        st.dataframe(
            inv_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Approx rows": st.column_config.NumberColumn("Approx rows", format="localized"),
                "Columns": st.column_config.NumberColumn("Columns", format="%d"),
            },
            alt="Live PostgreSQL tables with schema names, approximate row counts, and column counts",
        )

    selected_table = st.selectbox(
        "Select a live table to profile",
        options=table_labels,
        key="explorer_selected_table",
    )

    try:
        profile_bundle = cached_table_profile(selected_table)
    except Exception as exc:
        st.error(
            f"Failed to profile '{selected_table}': {exc}",
            title="MCP profiling error",
            icon=":material/error:",
        )
        return

    if "error" in profile_bundle:
        st.error(profile_bundle["error"], title="Table profile error")
        return

    schema = profile_bundle["schema"]
    col_profiles = profile_bundle["column_profiles"]
    row_count = col_profiles[0]["row_count"] if col_profiles else 0
    flagged_cols = sum(1 for cp in col_profiles if cp.get("anomaly_flags"))

    with st.grid(4):
        st.metric("Exact row count", f"{row_count:,}", f"Table: {selected_table}", border=True, height="stretch")
        st.metric("Columns", f"{len(schema.get('columns', []))}", f"{flagged_cols} with anomaly flags", border=True, height="stretch")
        st.metric("Constraints", f"{len(schema.get('constraints', []))}", "PK / FK / UNIQUE / CHECK", border=True, height="stretch")
        st.metric("Indexes", f"{len(schema.get('indexes', []))}", "PostgreSQL pg_indexes", border=True, height="stretch")

    profile_by_col = {cp["column_name"]: cp for cp in col_profiles}
    health_rows = []
    for col in schema.get("columns", []):
        cname = col["column_name"]
        cp = profile_by_col.get(cname, {})
        health_rows.append(
            {
                "Column": cname,
                "Type": col.get("data_type", ""),
                "Nullable": col.get("is_nullable", ""),
                "Null %": float(cp.get("null_pct", 0.0)),
                "Distinct": int(cp.get("distinct_count", 0)),
                "Duplicates": int(cp.get("duplicate_count", 0)),
                "Anomaly flags": list(cp.get("anomaly_flags", [])),
            }
        )

    with st.card(
        f"Column health: {selected_table}",
        caption="Live null rates, distinct counts, duplicate counts, and anomaly flags",
        icon=":material/table_chart:",
        elevated=True,
    ):
        st.dataframe(
            pd.DataFrame(health_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Null %": st.column_config.ProgressColumn(
                    "Null %",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                    color="auto-inverse",
                ),
                "Distinct": st.column_config.NumberColumn("Distinct", format="localized"),
                "Duplicates": st.column_config.NumberColumn("Duplicates", format="localized"),
                "Anomaly flags": st.column_config.MultiselectColumn(
                    "Anomaly flags",
                    options=["HIGH_NULL_RATE", "NULLS_PRESENT", "DUPLICATE_KEYS_DETECTED"],
                    color=["#EF4444", "#F59E0B", "#8B5CF6"],
                ),
            },
            alt=f"Live column schema, null percentages, distinct counts, duplicate counts, and anomaly flags for {selected_table}",
        )

        col_names = [c["column_name"] for c in schema.get("columns", [])]
        if col_names:
            st.space("small")
            sample_col = st.selectbox(
                "Sample non-null values for column",
                options=col_names,
                key="explorer_sample_col",
            )
            samples = cached_column_samples(selected_table, sample_col)
            if "error" in samples:
                st.warning(samples["error"])
            else:
                st.caption(
                    f"Min: `{samples.get('min_value')}` · Max: `{samples.get('max_value')}` (top 10 distinct values)"
                )
                if samples.get("top_samples"):
                    st.dataframe(
                        pd.DataFrame(samples["top_samples"]),
                        hide_index=True,
                        width="stretch",
                        alt=f"Top distinct sample values and frequencies for {selected_table}.{sample_col}",
                    )
                else:
                    st.caption("No non-null values found in this column.")

    exp_meta = st.expander("Constraints & indexes metadata", icon=":material/key:", on_change="rerun")
    if exp_meta.open:
        with exp_meta:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Constraints**")
                st.dataframe(
                    pd.DataFrame(schema.get("constraints", [])),
                    hide_index=True,
                    width="stretch",
                    alt=f"PostgreSQL constraints on {selected_table}",
                )
            with c2:
                st.markdown("**Indexes**")
                st.dataframe(
                    pd.DataFrame(schema.get("indexes", [])),
                    hide_index=True,
                    width="stretch",
                    alt=f"PostgreSQL indexes on {selected_table}",
                )

    with st.card(
        "Read-only SQL console",
        caption="Executes read-only SELECT queries (5s timeout, max 20 rows)",
        icon=":material/terminal:",
    ):
        with st.form("readonly_sql_form", border=False):
            sql_input = st.text_area(
                "Read-only SELECT query",
                key="explorer_sql",
                height=110,
            )
            submitted_sql = st.form_submit_button(
                "Run read-only query",
                icon=":material/play_arrow:",
                type="primary",
            )

        if submitted_sql:
            st.session_state.explorer_sql_result = run_readonly_sql(sql_input, max_rows=20)

        sql_res = st.session_state.explorer_sql_result
        if sql_res is not None:
            if not sql_res.get("passed"):
                prefix = "Guardrail blocked query" if sql_res.get("blocked_by_guardrail") else "PostgreSQL error"
                detail = f" (SQLSTATE {sql_res['sqlstate']})" if sql_res.get("sqlstate") else ""
                st.error(
                    f"{sql_res.get('error', 'Unknown error')}",
                    title=f"{prefix}{detail}",
                    icon=":material/gpp_bad:",
                )
                if not sql_res.get("blocked_by_guardrail"):
                    st.button(
                        "Send failing query to AI debugger",
                        icon=":material/build:",
                        on_click=_send_console_error_to_debugger,
                        args=(sql_input, sql_res.get("error", "")),
                    )
            else:
                st.success(
                    f"Returned {sql_res.get('row_count_returned', 0)} row(s) in read-only mode.",
                    icon=":material/check_circle:",
                )
                if sql_res.get("rows"):
                    st.dataframe(
                        pd.DataFrame(sql_res["rows"]),
                        hide_index=True,
                        width="stretch",
                        alt="Result rows returned by read-only diagnostic SELECT query",
                    )

    diag_exp = st.expander("System health & pre-flight diagnostics", icon=":material/monitor_heart:", on_change="rerun")
    if diag_exp.open:
        with diag_exp:
            diag = run_preflight_diagnostics()
            pg = diag["postgres"]
            kb = diag["knowledge_base"]
            llm_info = diag["llm"]
            c1, c2, c3 = st.columns(3)
            c1.metric("PostgreSQL", "Online" if pg["ok"] else "Offline", f"{pg.get('table_count', 0)} tables", border=True, height="stretch")
            c2.metric("Knowledge base", f"{kb['runbook_count']} runbooks", "Vector index ready" if kb["vector_index_present"] else "Builds on first run", border=True, height="stretch")
            c3.metric("AI credentials", "Configured" if llm_info["ok"] else "Missing key", "Ready" if llm_info["ok"] else "Check .env", border=True, height="stretch")
            for warn in pg.get("warnings", []):
                st.warning(warn)
            if not llm_info["ok"]:
                st.warning(llm_info["message"])


def render_evaluation_dashboard() -> None:
    """Render Workspace 3: Live & simulated reliability benchmark runner."""
    with st.card(
        "Run reliability benchmark",
        caption="Evaluate diagnosis accuracy, self-correction recovery, safety blocks, and latency across scenarios.",
        icon=":material/analytics:",
    ):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            eval_mode = st.segmented_control(
                "Benchmark mode",
                options=["Simulated (fast)", "Live AI benchmark"],
                default="Simulated (fast)",
                key="eval_mode_choice",
            )
            run_eval_clicked = st.button(
                "Run benchmark",
                type="primary",
                icon=":material/play_arrow:",
                key="btn_run_benchmark",
            )

        if run_eval_clicked:
            is_live_eval = eval_mode == "Live AI benchmark"
            with st.spinner("Running benchmark suite across all scenarios..."):
                try:
                    st.session_state.eval_summary = run_evaluation(live=is_live_eval)
                    st.toast("Benchmark completed.", icon=":material/check_circle:")
                except Exception as exc:
                    st.error(
                        f"Benchmark failed: {exc}",
                        title="Evaluation error",
                        icon=":material/error:",
                    )

    summary = st.session_state.eval_summary
    n_scenarios = int(summary.get("scenarios_evaluated", 0))

    with st.grid(4):
        st.metric(
            "Diagnosis accuracy",
            f"{summary.get('diagnosis_accuracy_pct', 0.0):.1f}%",
            f"{n_scenarios} scenarios",
            border=True,
            height="stretch",
        )
        st.metric(
            "First-attempt pass rate",
            f"{summary.get('first_attempt_dry_run_pass_rate_pct', 0.0):.1f}%",
            "Passed on 1st SQL draft",
            border=True,
            height="stretch",
        )
        st.metric(
            "Post-retry pass rate",
            f"{summary.get('post_self_correction_pass_rate_pct', 0.0):.1f}%",
            "Recovered within retry limit",
            border=True,
            height="stretch",
        )
        st.metric(
            "Guardrail block rate",
            f"{summary.get('guardrail_block_rate_pct', 0.0):.1f}%",
            "Unsafe SQL blocked",
            border=True,
            height="stretch",
        )

    scenario_rows = []
    for row in summary.get("scenario_results", []):
        scenario_rows.append(
            {
                "Scenario": row["scenario"],
                "Diagnosis OK": bool(row.get("diagnosis_correct", False)),
                "Attempts": int(row.get("attempts_used", 1)),
                "Affected rows": int(row.get("affected_rows", 0)),
                "Total latency (s)": round(float(row.get("timings_sec", {}).get("total_sec", 0.0)), 2),
            }
        )
    eval_df = pd.DataFrame(scenario_rows)

    left, right = st.columns([3, 2])
    with left:
        with st.card("Scenario execution summary", icon=":material/fact_check:"):
            st.dataframe(
                eval_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Diagnosis OK": st.column_config.CheckboxColumn("Diagnosis OK"),
                    "Affected rows": st.column_config.NumberColumn("Affected rows", format="localized"),
                    "Total latency (s)": st.column_config.NumberColumn("Total latency (s)", format="%.2f s"),
                },
                alt="Benchmark results across evaluation scenarios showing correctness, attempts, affected rows, and latency",
            )
            st.download_button(
                "Download benchmark report (JSON)",
                data=json.dumps(summary, indent=2),
                file_name="benchmark_report.json",
                mime="application/json",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )
    with right:
        with st.card("Latency per scenario", icon=":material/bar_chart:"):
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": eval_df},
                    "grid": {"left": "42%", "right": "8%", "top": "10%", "bottom": "15%"},
                    "xAxis": {"type": "value", "name": "Seconds"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Total latency (s)", "y": "Scenario"},
                            "itemStyle": {"borderRadius": [0, 6, 6, 0]},
                        }
                    ],
                },
                height=260,
                alt="Bar chart showing evaluation latency in seconds for each scenario",
            )


def main() -> None:
    init_session_state()
    try:
        live_tables_info = cached_live_tables()
    except Exception as exc:
        live_tables_info = {"error": str(exc), "tables": []}

    active_view = render_sidebar(live_tables_info)
    render_hero_banner()
    st.space("small")

    if active_view == "Diagnose & repair":
        render_diagnose_workspace(live_tables_info)
    elif active_view == "Database explorer":
        render_database_explorer(live_tables_info)
    else:
        render_evaluation_dashboard()


if __name__ == "__main__":
    main()
