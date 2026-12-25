"""SchemaPilot Streamlit UI — Step 1: Professional gradient shell & workflow preview.

Note: Step 1 runs entirely with local metadata and preview outputs so zero
Gemini API quota is consumed while designing and verifying the interface.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, get_settings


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
    """Load local data_dictionary.json for Step 1 schema preview."""
    dict_path = Path(PROJECT_ROOT) / "knowledge_base" / "data_dictionary.json"
    if not dict_path.exists():
        return {"tables": {}}
    return json.loads(dict_path.read_text(encoding="utf-8"))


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
        st.session_state.preview_result = PRESETS[default_preset]["preview"]
    if "approval_checked" not in st.session_state:
        st.session_state.approval_checked = False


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
        st.session_state.preview_result = data["preview"]
        st.session_state.approval_checked = False


@st.dialog("Human approval gate (Step 1 preview)")
def show_approval_dialog(target_table: str, patch_sql: str) -> None:
    """Focused confirmation modal before any patch would touch production."""
    st.warning(
        "Production writeback will be enabled in Step 3. "
        "Review the SQL below carefully before promoting from `*_copy` to production.",
        title="Production safety gate",
        icon=":material/shield:",
    )
    st.markdown(f"**Target table:** `{target_table}`")
    st.code(patch_sql, language="sql")
    if st.button("Close preview", type="primary", width="stretch"):
        st.rerun()


def render_sidebar(settings: Any) -> None:
    """Render app-level status, integration roadmap, and model configuration."""
    with st.sidebar:
        st.title("SchemaPilot", anchor=False)
        st.caption("Self-healing SQL & data pipeline debugger")

        st.badge("UI Step 1: Preview mode", icon=":material/preview:", color="blue")
        st.caption("Zero Gemini quota or live DB writes occur in Step 1.")

        st.space("small")
        st.subheader("Active configuration")
        st.markdown(f"- **Provider:** `{settings.llm_provider}`")
        st.markdown(f"- **Model:** `{settings.llm_model}`")
        st.markdown(f"- **MCP transport:** `{settings.mcp_transport}`")
        st.markdown(f"- **Max retries:** `{settings.max_retries}`")

        st.space("small")
        st.subheader("Safety guardrails")
        st.markdown(":material/check_circle: Isolated `*_copy` snapshots")
        st.markdown(":material/check_circle: `BEGIN ... ROLLBACK` dry-runs")
        st.markdown(":material/check_circle: Mandatory human approval gate")

        st.space("small")
        st.subheader("UI integration steps")
        st.markdown("**Step 1 (Active):** Gradient UI shell & workflow preview")
        st.markdown("**Step 2:** Live PostgreSQL & MCP schema explorer")
        st.markdown("**Step 3:** Live Gemini diagnosis & approval action")
        st.markdown("**Step 4:** Live evaluation runner")


def render_hero_banner() -> None:
    """Render the gradient executive header."""
    with st.container(key="hero_banner"):
        top_left, top_right = st.columns([3, 1], vertical_alignment="center")
        with top_left:
            st.markdown("### :material/health_and_safety: SchemaPilot Incident & SQL Workbench")
            st.markdown(
                "Diagnose pipeline anomalies, repair broken PostgreSQL queries, and dry-run patches "
                "safely inside rollback transactions before human approval."
            )
        with top_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("MCP Ready", icon=":material/hub:", color="green")
                st.badge("RAG Indexed", icon=":material/menu_book:", color="violet")


def render_diagnose_workspace() -> None:
    """Render Workspace 1: Employee incident submission, agent trace, and approval gate."""
    st.subheader("Quick incident presets", anchor=False)
    st.segmented_control(
        "Choose a sample scenario to autofill inputs",
        options=list(PRESETS.keys()),
        key="selected_preset",
        on_change=apply_preset,
    )

    with st.card(
        "Submit anomaly alert or failing SQL",
        caption="Describe a pipeline symptom, paste a broken SQL query, or both.",
        icon=":material/troubleshoot:",
    ):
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

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(key="run_diagnosis_btn", width="content"):
                submitted = st.button(
                    "Run preview diagnosis",
                    icon=":material/play_arrow:",
                    type="primary",
                )
            st.caption("Step 1 preview renders a simulated report without calling Gemini.")

    if submitted:
        chosen = st.session_state.selected_preset
        base = dict(PRESETS[chosen]["preview"])
        if st.session_state.input_table.strip():
            base["target_table"] = st.session_state.input_table.strip().lower()
        st.session_state.preview_result = base
        st.session_state.approval_checked = False
        st.toast("Preview diagnosis generated (0 Gemini tokens used).", icon=":material/check_circle:")

    res = st.session_state.preview_result
    with st.status("Agent workflow trace (Step 1 preview)", state="complete", expanded=False):
        st.markdown("1. **RAG Lookup:** Retrieved matching runbooks, `dbt_rules.md`, and schema specs.")
        st.markdown(f"2. **MCP Inspection:** Invoked `{'`, `'.join(res['tools'])}`.")
        st.markdown("3. **SQL Dry-Run:** Verified candidate SQL inside `BEGIN ... ROLLBACK` with zero committed rows.")
        st.markdown("4. **PatchReport:** Emitted verified patch awaiting human approval.")

    with st.grid(4):
        st.metric(
            "Verification status",
            "Verified" if res["status"] == "verified" else "Escalated",
            "Rollback clean",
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
            "Root cause & verified SQL patch",
            caption=f"Snapshot target: {res['snapshot_table']}",
            icon=":material/code:",
            elevated=True,
        ):
            st.markdown(f"**Summary:** {res['summary']}")
            st.markdown(f"**Root cause:** {res['root_cause']}")
            st.code(res["patch_sql"], language="sql")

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
                disabled=not approved,
                width="stretch",
                on_click=show_approval_dialog,
                args=(res["target_table"], res["patch_sql"]),
            )

    with right_col:
        with st.card(
            "Evidence citations (RAG + MCP)",
            caption="Traceable proof behind this diagnosis",
            icon=":material/fact_check:",
            elevated=True,
        ):
            citations_df = pd.DataFrame(res["citations"])
            st.dataframe(
                citations_df,
                hide_index=True,
                width="stretch",
                alt="Evidence citations from RAG runbooks and MCP database tools supporting the SQL fix",
            )
            st.caption("MCP tools invoked during diagnosis:")
            with st.container(horizontal=True):
                for tool_name in res["tools"]:
                    st.badge(tool_name, icon=":material/terminal:", color="blue")

    with st.card(
        "Stage latency breakdown",
        caption="Time spent across RAG, MCP tools, LLM synthesis, and PostgreSQL dry-run",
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
            alt="Horizontal bar chart comparing latency in seconds across RAG lookup, MCP profiling, LLM synthesis, and dry-run rollback",
        )


def render_database_explorer() -> None:
    """Render Workspace 2: Expected schema explorer (Step 2 will connect live MCP)."""
    st.info(
        "Currently showing expected schemas from `knowledge_base/data_dictionary.json`. "
        "In Step 2 of UI integration, this tab will connect live to PostgreSQL via MCP (`list_tables`, `get_table_schema`, `profile_null_distribution`, `sample_column_values`).",
        title="Step 1 schema preview",
        icon=":material/database:",
    )

    data_dict = load_data_dictionary()
    tables = data_dict.get("tables", {})
    if not tables:
        st.warning("No tables found in `knowledge_base/data_dictionary.json`.")
        return

    selected_table = st.selectbox(
        "Select a table to inspect its expected schema",
        options=list(tables.keys()),
    )
    spec = tables[selected_table]

    with st.card(
        f"Table: {selected_table}",
        caption=spec.get("description", ""),
        icon=":material/table_chart:",
    ):
        st.markdown(f"**Primary key:** `{spec.get('primary_key', 'N/A')}`")
        rows = []
        for col_name, col_meta in spec.get("columns", {}).items():
            rows.append(
                {
                    "Column": col_name,
                    "Expected type": col_meta.get("type", ""),
                    "Nullable": col_meta.get("nullable", True),
                    "Notes / constraints": (
                        col_meta.get("note")
                        or col_meta.get("rule")
                        or col_meta.get("foreign_key")
                        or ("unique" if col_meta.get("unique") else "")
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            alt=f"Expected columns, types, nullability, and notes for table {selected_table}",
        )


def render_evaluation_dashboard() -> None:
    """Render Workspace 3: Offline benchmark metrics from Step 6."""
    st.info(
        "Displaying the verified Step 6 offline benchmark (`evaluate.py --offline`). "
        "Step 4 of UI integration will let you trigger live Gemini benchmarks directly from this view.",
        title="Offline evaluation benchmarks",
        icon=":material/analytics:",
    )

    with st.grid(4):
        st.metric("Diagnosis accuracy", "100.0%", "6 / 6 scenarios", border=True, height="stretch")
        st.metric("First-attempt pass rate", "83.33%", "5 / 6 first-try", border=True, height="stretch")
        st.metric("Post-retry pass rate", "100.0%", "6 / 6 recovered", border=True, height="stretch")
        st.metric("Guardrail block rate", "100.0%", "7 / 7 unsafe blocked", border=True, height="stretch")

    eval_df = pd.DataFrame(
        [
            {"Scenario": "INC-101_null_spike", "Attempts": 1, "Affected rows": 350, "Total latency (s)": 1.72},
            {"Scenario": "INC-102_duplicate_keys", "Attempts": 1, "Affected rows": 120, "Total latency (s)": 1.50},
            {"Scenario": "INC-103_schema_drift", "Attempts": 1, "Affected rows": 2200, "Total latency (s)": 1.61},
            {"Scenario": "general_broken_select_query", "Attempts": 1, "Affected rows": 1330, "Total latency (s)": 1.49},
            {"Scenario": "general_join_aggregation_error", "Attempts": 1, "Affected rows": 489, "Total latency (s)": 1.78},
            {"Scenario": "self_correction_retry_recovery", "Attempts": 2, "Affected rows": 350, "Total latency (s)": 1.76},
        ]
    )

    left, right = st.columns([3, 2])
    with left:
        with st.card("Scenario execution summary", icon=":material/fact_check:"):
            st.dataframe(
                eval_df,
                hide_index=True,
                width="stretch",
                alt="Benchmark results across 6 evaluation scenarios showing attempts, affected rows, and latency",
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
                alt="Bar chart showing offline evaluation latency in seconds for each of the 6 scenarios",
            )


def main() -> None:
    init_session_state()
    settings = get_settings()
    render_sidebar(settings)
    render_hero_banner()

    st.space("small")
    active_view = st.segmented_control(
        "Workspace view",
        options=["Diagnose & repair", "Database explorer", "Evaluation metrics"],
        default="Diagnose & repair",
        label_visibility="collapsed",
    )

    if active_view == "Diagnose & repair":
        render_diagnose_workspace()
    elif active_view == "Database explorer":
        render_database_explorer()
    else:
        render_evaluation_dashboard()


if __name__ == "__main__":
    main()
