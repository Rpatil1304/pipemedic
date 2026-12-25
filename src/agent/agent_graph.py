"""Generalized tool-calling LangGraph agent for SchemaPilot (Gemini/OpenAI + MCP + RAG)."""

import asyncio
import json
import sys
import time
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from src.agent.schemas import (
    AgentState,
    DiagnosisSummary,
    EvidenceCitation,
    PatchReport,
)
from src.config import PROJECT_ROOT, get_current_database_name, get_settings
from src.db.health import check_postgres_health
from src.rag.rag_pipeline import RunbookRAGPipeline


SYSTEM_PROMPT = """You are SchemaPilot, a senior PostgreSQL and data-pipeline reliability engineer.

You have MCP tools to inspect any PostgreSQL schema, profile columns, sample values, run read-only diagnostic queries, explain query plans, create safe `*_copy` snapshots, and dry-run SQL inside `BEGIN ... ROLLBACK`.

Your workflow:
1. Read the user's alert / failing SQL / PostgreSQL error AND the historical runbooks/schemas retrieved by RAG (if any). Even if no runbook matches the exact table or error, diagnose directly from live database evidence.
2. Call MCP tools as needed to verify facts from the live database:
   - `list_tables` to discover tables across schemas and find join targets.
   - `get_table_schema` to inspect exact columns, types, constraints, and indexes.
   - `profile_null_distribution` / `sample_column_values` to check NULL rates, duplicates, min/max bounds, or value formats.
   - `run_diagnostic_query` to run a safe read-only `SELECT` (bounded to <=25 rows) to inspect JOIN mismatches, orphan keys, division-by-zero rows, malformed strings, or aggregation issues.
   - `run_explain_query` to inspect query plans and detect `Seq Scan` bottlenecks.
   - `create_table_snapshot` before testing any mutating fix on a table (`<table_name>_copy`, preserving constraints and indexes).
3. Validate your final SQL fix by calling `dry_run_fix_sql`:
   - If fixing table data, constraints, indexes, or schema drift: your SQL MUST target `<table_name>_copy` (never the original table), be a single statement (`UPDATE`, `DELETE`, `INSERT`, `MERGE`, `ALTER`, or `CREATE INDEX`), and include a non-trivial `WHERE` clause on `UPDATE`/`DELETE`.
   - If repairing a broken `SELECT` query: pass the repaired `SELECT` statement to `dry_run_fix_sql` (it executes inside `BEGIN ... ROLLBACK` to verify it runs cleanly with no runtime errors).
4. If `dry_run_fix_sql` returns `passed: false`, read the error, `sqlstate`, `detail`, and `hint` carefully, inspect any missing columns/tables if needed, fix the SQL, and call `dry_run_fix_sql` again.
5. Once `dry_run_fix_sql` returns `passed: true` (or if retries are exhausted), stop calling tools and provide a concise final diagnosis explaining the root cause and verified SQL.
"""


def _parse_tool_output(raw: Any) -> dict[str, Any]:
    """Normalize LangChain MCP tool output into a Python dictionary."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"result": parsed}
        except json.JSONDecodeError:
            return {"raw_text": raw}
    if isinstance(raw, list):
        texts: list[str] = []
        for item in raw:
            if isinstance(item, dict) and "text" in item:
                texts.append(str(item["text"]))
            elif isinstance(item, str):
                texts.append(item)
        joined = "\n".join(texts).strip()
        if joined:
            try:
                parsed = json.loads(joined)
                return parsed if isinstance(parsed, dict) else {"result": parsed}
            except json.JSONDecodeError:
                return {"raw_text": joined}
    return {"raw": str(raw)}


def build_default_llm() -> BaseChatModel:
    """Create the configured chat model (Gemini or OpenAI) from settings."""
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    google_key = settings.google_api_key.strip()
    openai_key = settings.openai_api_key.strip()
    has_google = bool(google_key and not google_key.startswith("your-"))
    has_openai = bool(openai_key and not openai_key.startswith("your-"))

    # If openai is still selected with a placeholder key while Gemini key is set, use Gemini.
    if provider == "openai" and not has_openai and has_google:
        provider = "gemini"
        model_name = "gemini-2.5-flash" if settings.llm_model.startswith("gpt-") else settings.llm_model
    else:
        model_name = settings.llm_model

    if provider in {"gemini", "google", "google_genai"}:
        if not has_google:
            raise ValueError(
                "GOOGLE_API_KEY is not configured in .env. Set a valid Gemini API key before running the LLM agent."
            )
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=google_key,
            temperature=0,
        )

    if provider == "openai":
        if not has_openai:
            raise ValueError(
                "OPENAI_API_KEY is not configured in .env. Set a valid OpenAI API key before running the LLM agent."
            )
        return ChatOpenAI(
            model=model_name,
            api_key=openai_key,
            temperature=0,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use 'gemini' or 'openai', or pass a custom llm."
    )


def _build_initial_user_message(state: AgentState) -> str:
    """Format the alert, optional failing SQL/error, and RAG chunks for the LLM."""
    rag_blocks: list[str] = []
    for chunk in state.get("retrieved_runbooks", []):
        rag_blocks.append(
            f"[{chunk.get('incident_id')} | {chunk.get('error_type')} | {chunk.get('source')}]\n"
            f"{chunk.get('content', '').strip()}"
        )
    rag_section = "\n\n---\n\n".join(rag_blocks) or "No matching runbooks found."

    parts = [
        f"ALERT / PROBLEM: {state['alert_message']}",
        f"TARGET TABLE: {state.get('target_table') or 'not specified (discover via list_tables)'}",
        f"TARGET COLUMN: {state.get('target_column') or 'not specified'}",
    ]
    if state.get("failing_sql"):
        parts.append(f"FAILING SQL:\n{state['failing_sql']}")
    if state.get("sql_error"):
        parts.append(f"OBSERVED DATABASE ERROR:\n{state['sql_error']}")
    if state.get("business_rule"):
        parts.append(
            f"BUSINESS POLICY / REMEDIATION PREFERENCE (MUST FOLLOW):\n{state['business_rule']}"
        )

    parts.append(f"=== RETRIEVED RUNBOOKS & EXPECTED SCHEMAS (RAG) ===\n{rag_section}")
    return "\n\n".join(parts)


def _classify_citation_source(source_path: str) -> Literal["runbook", "schema", "dbt_rules"]:
    """Map a RAG source path to a structured EvidenceCitation source_type."""
    if "data_dictionary" in source_path:
        return "schema"
    if "dbt_rules" in source_path:
        return "dbt_rules"
    return "runbook"


def _extract_text_content(message: BaseMessage | None) -> str:
    """Extract readable text from an AIMessage across OpenAI/Gemini content formats."""
    if message is None:
        return ""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
            elif isinstance(item, str):
                chunks.append(item)
        return "\n".join(chunks).strip()
    return str(content).strip()


def build_agent_graph(
    tools_by_name: dict[str, Any],
    llm: Any,
    rag_pipeline: RunbookRAGPipeline | None = None,
):
    """Compile the generalized tool-calling SchemaPilot LangGraph workflow."""
    rag = rag_pipeline or RunbookRAGPipeline()
    mcp_tools = list(tools_by_name.values())
    llm_with_tools = llm.bind_tools(mcp_tools)
    structured_llm = llm.with_structured_output(DiagnosisSummary)

    def retrieve_runbooks(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query_parts = [state["alert_message"]]
        if state.get("sql_error"):
            query_parts.append(state["sql_error"] or "")
        if state.get("failing_sql"):
            query_parts.append(state["failing_sql"] or "")
        if state.get("business_rule"):
            query_parts.append(state["business_rule"] or "")
        query_text = "\n".join(p for p in query_parts if p)

        hits = rag.retrieve(
            query=query_text,
            table_name=state.get("target_table") or None,
            database_name=get_current_database_name(),
            include_global_fallback=True,
            top_k=5,
        )
        timings = dict(state.get("timings_sec", {}))
        timings["rag_retrieval_sec"] = round(time.perf_counter() - t0, 4)

        init_msgs: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=_build_initial_user_message(
                    {**state, "retrieved_runbooks": hits}
                )
            ),
        ]
        return {
            "retrieved_runbooks": hits,
            "messages": init_msgs,
            "timings_sec": timings,
        }

    async def agent_reason(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        ai_msg: AIMessage = await llm_with_tools.ainvoke(state["messages"])

        timings = dict(state.get("timings_sec", {}))
        timings["llm_reasoning_sec"] = round(
            timings.get("llm_reasoning_sec", 0.0) + (time.perf_counter() - t0), 4
        )
        return {
            "messages": [ai_msg],
            "timings_sec": timings,
        }

    async def execute_mcp_tools(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []

        tool_messages: list[ToolMessage] = []
        calls_made = list(state.get("tool_calls_made", []))
        observations = list(state.get("tool_observations", []))
        history = list(state.get("error_history", []))
        dry_run_result = dict(state.get("dry_run_result", {}))
        snapshot_table = state.get("snapshot_table", "")
        last_sql = state.get("last_proposed_sql", "")
        attempts = int(state.get("attempts_used", 0))
        retries = int(state.get("retry_count", 0))
        steps = int(state.get("tool_steps", 0)) + 1

        for idx, tc in enumerate(tool_calls):
            name = tc["name"]
            args = tc.get("args", {}) or {}
            tc_id = tc.get("id") or f"call_{steps}_{idx}"
            calls_made.append(name)

            tool_obj = tools_by_name.get(name)
            if tool_obj is None:
                parsed = {"error": f"Unknown MCP tool '{name}'."}
            else:
                try:
                    raw_out = await tool_obj.ainvoke(args)
                    parsed = _parse_tool_output(raw_out)
                except Exception as exc:
                    parsed = {"error": f"Tool execution error for '{name}': {exc}"}

            observations.append({"tool": name, "args": args, "result": parsed})

            if name == "create_table_snapshot" and parsed.get("snapshot_table"):
                snapshot_table = str(parsed["snapshot_table"])

            if name == "dry_run_fix_sql":
                last_sql = str(args.get("sql", "")).strip()
                dry_run_result = parsed
                attempts += 1
                if not parsed.get("passed", False):
                    err = parsed.get("error") or parsed.get("raw_text") or "Dry-run failed."
                    history.append(f"Attempt {attempts}: {err} | SQL: {last_sql}")
                    retries += 1

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(parsed),
                    tool_call_id=tc_id,
                    name=name,
                )
            )

        timings = dict(state.get("timings_sec", {}))
        timings["mcp_tools_sec"] = round(
            timings.get("mcp_tools_sec", 0.0) + (time.perf_counter() - t0), 4
        )

        return {
            "messages": tool_messages,
            "tool_calls_made": calls_made,
            "tool_observations": observations,
            "snapshot_table": snapshot_table,
            "last_proposed_sql": last_sql,
            "dry_run_result": dry_run_result,
            "attempts_used": attempts,
            "retry_count": retries,
            "tool_steps": steps,
            "error_history": history,
            "timings_sec": timings,
        }

    def route_after_agent(
        state: AgentState,
    ) -> Literal["execute_mcp_tools", "emit_patch_report"]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []
        if not tool_calls:
            return "emit_patch_report"
        if int(state.get("tool_steps", 0)) >= int(state.get("max_tool_steps", 15)):
            return "emit_patch_report"
        return "execute_mcp_tools"

    def route_after_tools(
        state: AgentState,
    ) -> Literal["agent_reason", "emit_patch_report"]:
        dry_run = state.get("dry_run_result", {})
        if (
            dry_run
            and not dry_run.get("passed", False)
            and int(state.get("retry_count", 0)) >= int(state.get("max_retries", 3))
        ):
            return "emit_patch_report"
        if int(state.get("tool_steps", 0)) >= int(state.get("max_tool_steps", 15)):
            return "emit_patch_report"
        return "agent_reason"

    async def emit_patch_report(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        dry_run = state.get("dry_run_result", {})
        passed = bool(dry_run.get("passed", False))
        last_ai_text = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                last_ai_text = _extract_text_content(msg)
                break

        summary_prompt = (
            f"Summarize the completed investigation into the structured DiagnosisSummary.\n"
            f"Alert: {state['alert_message']}\n"
            f"Last Assistant Analysis: {last_ai_text or 'N/A'}\n"
            f"Last Dry-Run SQL: {state.get('last_proposed_sql') or 'N/A'}\n"
            f"Dry-Run Passed: {passed}\n"
            f"Error History: {state.get('error_history', [])}"
        )
        summary_result: Any = None
        try:
            summary_result = await structured_llm.ainvoke(
                [
                    SystemMessage(
                        content="Extract an accurate DiagnosisSummary grounded strictly in the observed tool outputs."
                    ),
                    HumanMessage(content=summary_prompt),
                ]
            )
        except Exception:
            summary_result = None

        if isinstance(summary_result, DiagnosisSummary):
            summary = summary_result
        else:
            summary = DiagnosisSummary(
                incident_summary=state["alert_message"],
                error_type="unknown",
                root_cause_diagnosis=last_ai_text or "See supporting evidence and dry-run log.",
                verified_sql_patch=state.get("last_proposed_sql", ""),
                target_table=state.get("target_table") or "",
                snapshot_table=state.get("snapshot_table") or "",
            )

        citations: list[EvidenceCitation] = []
        seen_ids: set[str] = set()
        for chunk in state.get("retrieved_runbooks", []):
            inc_id = str(chunk.get("incident_id", ""))
            if inc_id and inc_id not in seen_ids:
                seen_ids.add(inc_id)
                citations.append(
                    EvidenceCitation(
                        source_type=_classify_citation_source(str(chunk.get("source", ""))),
                        identifier=inc_id,
                        detail=f"{chunk.get('error_type')} (dist={chunk.get('distance')}) from {chunk.get('source')}",
                    )
                )

        for obs in state.get("tool_observations", []):
            tname = obs["tool"]
            res = obs["result"]
            if tname == "get_table_schema" and "columns" in res:
                cols = [c.get("column_name", "") for c in res.get("columns", [])]
                citations.append(
                    EvidenceCitation(
                        source_type="mcp_tool",
                        identifier="get_table_schema",
                        detail=f"{res.get('table_name')}: columns [{', '.join(cols)}]",
                    )
                )
            elif tname == "profile_null_distribution" and res.get("anomaly_flags"):
                citations.append(
                    EvidenceCitation(
                        source_type="mcp_tool",
                        identifier="profile_null_distribution",
                        detail=(
                            f"{res.get('table_name')}.{res.get('column_name')}: "
                            f"null_pct={res.get('null_pct')}%, duplicates={res.get('duplicate_count')}, "
                            f"flags={res.get('anomaly_flags')}"
                        ),
                    )
                )
            elif tname == "run_explain_query":
                citations.append(
                    EvidenceCitation(
                        source_type="mcp_tool",
                        identifier="run_explain_query",
                        detail=f"passed={res.get('passed')}, nodes={res.get('node_types', [])}, warnings={res.get('warnings', [])}",
                    )
                )
            elif tname == "run_diagnostic_query":
                citations.append(
                    EvidenceCitation(
                        source_type="mcp_tool",
                        identifier="run_diagnostic_query",
                        detail=f"passed={res.get('passed')}, rows_returned={res.get('row_count_returned', 0)}",
                    )
                )

        if dry_run:
            citations.append(
                EvidenceCitation(
                    source_type="mcp_tool",
                    identifier="dry_run_fix_sql",
                    detail=(
                        f"passed={passed}, affected_rows={dry_run.get('affected_rows', 0)}, "
                        f"rolled_back={dry_run.get('rolled_back', False)}"
                    ),
                )
            )

        observed_table = next(
            (
                str(obs["result"].get("source_table") or obs["result"].get("table_name"))
                for obs in state.get("tool_observations", [])
                if obs["tool"] in {"create_table_snapshot", "get_table_schema", "profile_null_distribution"}
                and (obs["result"].get("source_table") or obs["result"].get("table_name"))
            ),
            "",
        )
        target_tbl = (
            state.get("target_table")
            or summary.target_table
            or observed_table
            or "unknown"
        )
        snapshot_tbl = (
            state.get("snapshot_table")
            or summary.snapshot_table
            or (f"{target_tbl}_copy" if target_tbl != "unknown" else "")
        )

        timings = dict(state.get("timings_sec", {}))
        timings["llm_reasoning_sec"] = round(
            timings.get("llm_reasoning_sec", 0.0) + (time.perf_counter() - t0), 4
        )

        escalation_reason = ""
        manual_next_steps: list[str] = []
        if not passed:
            escalation_reason = str(
                dry_run.get("error")
                or (state.get("error_history") or ["Dry-run validation did not pass."])[-1]
            )
            if dry_run.get("guidance"):
                manual_next_steps.append(str(dry_run["guidance"]))
            if dry_run.get("blocked_by_guardrail"):
                manual_next_steps.append(
                    "Review safety policy restrictions before running administrative or destructive SQL manually."
                )
            else:
                manual_next_steps.append(
                    "Inspect the PostgreSQL error history and table schema, then adjust the SQL manually before running."
                )

        report = PatchReport(
            incident_summary=summary.incident_summary,
            root_cause=summary.root_cause_diagnosis,
            error_type=summary.error_type,
            target_table=target_tbl,
            snapshot_table=snapshot_tbl,
            citations=citations,
            verified_sql_patch=state.get("last_proposed_sql") or summary.verified_sql_patch,
            dry_run_passed=passed,
            dry_run_affected_rows=int(dry_run.get("affected_rows", 0)),
            attempts_used=max(int(state.get("attempts_used", 1)), 1),
            status="verified" if passed else "escalated_to_human",
            requires_human_approval=True,
            escalation_reason=escalation_reason,
            manual_next_steps=manual_next_steps,
            error_history=state.get("error_history", []),
            tool_calls_made=state.get("tool_calls_made", []),
            timings_sec=timings,
        )
        return {"final_report": report}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve_runbooks", retrieve_runbooks)
    graph.add_node("agent_reason", agent_reason)
    graph.add_node("execute_mcp_tools", execute_mcp_tools)
    graph.add_node("emit_patch_report", emit_patch_report)

    graph.add_edge(START, "retrieve_runbooks")
    graph.add_edge("retrieve_runbooks", "agent_reason")
    graph.add_conditional_edges("agent_reason", route_after_agent)
    graph.add_conditional_edges("execute_mcp_tools", route_after_tools)
    graph.add_edge("emit_patch_report", END)

    return graph.compile()


async def arun_diagnosis(
    alert_message: str,
    target_table: str | None = None,
    target_column: str | None = None,
    failing_sql: str | None = None,
    sql_error: str | None = None,
    business_rule: str | None = None,
    max_retries: int | None = None,
    llm: Any | None = None,
    rag_pipeline: RunbookRAGPipeline | None = None,
) -> PatchReport:
    """Run the generalized SchemaPilot tool-calling diagnosis over MCP stdio."""
    t_start = time.perf_counter()
    settings = get_settings()
    pg_health = check_postgres_health(settings.database_url)
    if not pg_health["ok"]:
        fixes = " | ".join(pg_health.get("fix_steps", []))
        raise ConnectionError(
            f"{pg_health['message']} Next steps: {fixes}" if fixes else pg_health["message"]
        )

    active_llm = llm or build_default_llm()
    retries = settings.max_retries if max_retries is None else max_retries

    client = MultiServerMCPClient(
        {
            "pipemedic": {
                "command": sys.executable,
                "args": ["-m", "src.mcp_server.mcp_server"],
                "cwd": str(PROJECT_ROOT),
                "transport": "stdio",
            }
        }
    )

    async with client.session("pipemedic") as session:
        tools = await load_mcp_tools(session)
        tools_by_name = {tool.name: tool for tool in tools}

        app = build_agent_graph(
            tools_by_name=tools_by_name,
            llm=active_llm,
            rag_pipeline=rag_pipeline,
        )
        initial_state: AgentState = {
            "alert_message": alert_message,
            "target_table": target_table.strip().lower() if target_table else None,
            "target_column": target_column.strip().lower() if target_column else None,
            "failing_sql": failing_sql.strip() if failing_sql else None,
            "sql_error": sql_error.strip() if sql_error else None,
            "business_rule": business_rule.strip() if business_rule else None,
            "messages": [],
            "tool_calls_made": [],
            "tool_observations": [],
            "retry_count": 0,
            "max_retries": retries,
            "tool_steps": 0,
            "max_tool_steps": 15,
            "attempts_used": 0,
            "error_history": [],
            "timings_sec": {},
        }
        final_state = await app.ainvoke(initial_state)

    report: PatchReport = final_state["final_report"]
    report.timings_sec["total_sec"] = round(time.perf_counter() - t_start, 4)
    return report


def run_diagnosis(
    alert_message: str,
    target_table: str | None = None,
    target_column: str | None = None,
    failing_sql: str | None = None,
    sql_error: str | None = None,
    business_rule: str | None = None,
    max_retries: int | None = None,
    llm: Any | None = None,
    rag_pipeline: RunbookRAGPipeline | None = None,
) -> PatchReport:
    """Synchronous wrapper around `arun_diagnosis`."""
    return asyncio.run(
        arun_diagnosis(
            alert_message=alert_message,
            target_table=target_table,
            target_column=target_column,
            failing_sql=failing_sql,
            sql_error=sql_error,
            business_rule=business_rule,
            max_retries=max_retries,
            llm=llm,
            rag_pipeline=rag_pipeline,
        )
    )
