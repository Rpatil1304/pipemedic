"""MCP client helpers for live PostgreSQL inspection from the Streamlit UI.

Zero LLM/Gemini calls — invokes only deterministic FastMCP read tools over stdio.
"""

import asyncio
import json
import re
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import psycopg

from src.config import PROJECT_ROOT
from src.db.connection import get_connection
from src.mcp_server.guardrails import validate_fix_sql


def _server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )


async def _call_single_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(tool_name, arguments=arguments)
            return json.loads(res.content[0].text)


async def _fetch_table_profile_async(table_ref: str) -> dict[str, Any]:
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            schema_res = await session.call_tool(
                "get_table_schema", arguments={"table_name": table_ref}
            )
            schema = json.loads(schema_res.content[0].text)
            if "error" in schema:
                return {"error": schema["error"]}

            profiles: list[dict[str, Any]] = []
            for col in schema.get("columns", []):
                col_name = col["column_name"]
                prof_res = await session.call_tool(
                    "profile_null_distribution",
                    arguments={"table_name": table_ref, "column_name": col_name},
                )
                profiles.append(json.loads(prof_res.content[0].text))

            return {
                "schema": schema,
                "column_profiles": profiles,
            }


def fetch_live_tables() -> dict[str, Any]:
    """List all user PostgreSQL tables via MCP `list_tables`."""
    return asyncio.run(_call_single_tool("list_tables", {}))


def fetch_table_profile(table_ref: str) -> dict[str, Any]:
    """Fetch live schema, constraints, indexes, and column null/duplicate stats."""
    return asyncio.run(_fetch_table_profile_async(table_ref))


def fetch_column_samples(
    table_ref: str, column_name: str, limit: int = 10
) -> dict[str, Any]:
    """Fetch distinct non-null sample values and min/max bounds via MCP."""
    return asyncio.run(
        _call_single_tool(
            "sample_column_values",
            {"table_name": table_ref, "column_name": column_name, "limit": limit},
        )
    )


def run_readonly_sql(sql: str, max_rows: int = 20) -> dict[str, Any]:
    """Execute a strictly read-only SELECT query via MCP `run_diagnostic_query`."""
    return asyncio.run(
        _call_single_tool(
            "run_diagnostic_query",
            {"sql": sql, "max_rows": max_rows},
        )
    )


def build_production_sql(
    verified_sql: str, snapshot_table: str, target_table: str
) -> str:
    """Rewrite a dry-run *_copy patch to target the original production table."""
    clean_snap = snapshot_table.strip()
    clean_target = target_table.strip()
    if "." in clean_snap:
        clean_snap = clean_snap.split(".")[-1]
    if "." in clean_target:
        clean_target = clean_target.split(".")[-1]
    if not clean_snap and clean_target and clean_target != "unknown":
        clean_snap = f"{clean_target}_copy"
    if not clean_snap or not clean_target:
        return verified_sql.strip()
    return re.sub(
        rf"\b{re.escape(clean_snap)}\b",
        clean_target,
        verified_sql.strip(),
        flags=re.IGNORECASE,
    )


def promote_verified_patch(prod_sql: str) -> dict[str, Any]:
    """Execute a human-approved patch against PostgreSQL after guardrail checks."""
    check = validate_fix_sql(prod_sql, require_copy_target=False)
    if not check.allowed:
        return {
            "promoted": False,
            "blocked_by_guardrail": True,
            "error": check.reason,
        }

    if check.action == "SELECT":
        return {
            "promoted": False,
            "blocked_by_guardrail": False,
            "error": "SELECT queries are read-only and do not mutate production tables.",
        }

    clean_sql = check.normalized_sql.rstrip(";")
    with get_connection(autocommit=False) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = '15000'")
                cur.execute(clean_sql)
                affected_rows = max(int(cur.rowcount), 0)
            conn.commit()
        except psycopg.Error as exc:
            conn.rollback()
            return {
                "promoted": False,
                "blocked_by_guardrail": False,
                "error": str(exc).strip(),
                "sqlstate": exc.sqlstate,
            }

    return {
        "promoted": True,
        "blocked_by_guardrail": False,
        "action": check.action,
        "target_tables": check.target_tables,
        "affected_rows": affected_rows,
    }
