"""Standalone FastMCP server for SchemaPilot database diagnostics and dry-runs.

STRICT RULE: Zero LangChain imports anywhere in src/mcp_server/.
Communicates over standard MCP (stdio or streamable-http) and returns compact
JSON summaries rather than raw table dumps.
"""

from typing import Any

from mcp.server.fastmcp import FastMCP
import psycopg
from psycopg import sql as pg_sql

from src.config import get_settings
from src.db.connection import get_connection
from src.mcp_server.guardrails import (
    parse_table_ref,
    validate_fix_sql,
    validate_identifier,
    validate_select_sql,
)


mcp = FastMCP("SchemaPilot-DB-Diagnostics")

KEY_LIKE_COLUMN_TOKENS = ("id", "ref", "email", "key", "code")


def _table_exists(cur: psycopg.Cursor, schema_name: str, table_name: str) -> bool:
    """Check whether schema_name.table_name exists."""
    cur.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = %s AND table_name = %s
        """,
        (schema_name, table_name),
    )
    return cur.fetchone() is not None


def _column_exists(
    cur: psycopg.Cursor, schema_name: str, table_name: str, column_name: str
) -> bool:
    """Check whether column_name exists on schema_name.table_name."""
    cur.execute(
        """
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = %s
          AND table_name = %s
          AND column_name = %s
        """,
        (schema_name, table_name, column_name),
    )
    return cur.fetchone() is not None


def _format_pg_error(exc: psycopg.Error) -> dict[str, Any]:
    """Extract compact, actionable PostgreSQL error details and hints."""
    diag = getattr(exc, "diag", None)
    payload: dict[str, Any] = {
        "error": str(exc).strip(),
        "sqlstate": exc.sqlstate,
    }
    if diag is not None:
        for attr, key in (
            ("message_detail", "detail"),
            ("message_hint", "hint"),
            ("table_name", "pg_table"),
            ("column_name", "pg_column"),
            ("constraint_name", "constraint"),
        ):
            val = getattr(diag, attr, None)
            if val:
                payload[key] = val
    return payload


def _collect_plan_nodes(plan_node: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Walk a PostgreSQL EXPLAIN JSON plan tree to collect node types and warnings."""
    node_types: list[str] = []
    warnings: list[str] = []

    node_type = str(plan_node.get("Node Type", "Unknown"))
    node_types.append(node_type)
    plan_rows = int(plan_node.get("Plan Rows", 0) or 0)
    relation = plan_node.get("Relation Name")

    if node_type == "Seq Scan" and plan_rows >= 500:
        target = f" on '{relation}'" if relation else ""
        warnings.append(f"Sequential scan{target} scanning ~{plan_rows} rows.")

    for child in plan_node.get("Plans", []) or []:
        child_types, child_warnings = _collect_plan_nodes(child)
        node_types.extend(child_types)
        warnings.extend(child_warnings)

    return node_types, warnings


@mcp.tool()
def list_tables(schema_name: str | None = None) -> dict[str, Any]:
    """List tables with approximate row estimates and column counts.

    Pass `schema_name` (e.g. 'public') to filter to one schema, or omit / pass '*'
    to list tables across all non-system schemas.
    """
    filter_schema: str | None = None
    if schema_name and schema_name.strip() not in {"", "*"}:
        filter_schema = validate_identifier(schema_name, kind="schema_name").lower()

    with get_connection() as conn:
        with conn.cursor() as cur:
            if filter_schema:
                cur.execute(
                    """
                    SELECT
                        t.table_schema AS schema_name,
                        t.table_name,
                        COALESCE(s.n_live_tup, 0) AS approx_rows,
                        COUNT(c.column_name) AS column_count
                    FROM information_schema.tables t
                    LEFT JOIN pg_stat_user_tables s
                        ON s.schemaname = t.table_schema AND s.relname = t.table_name
                    LEFT JOIN information_schema.columns c
                        ON c.table_schema = t.table_schema AND c.table_name = t.table_name
                    WHERE t.table_schema = %s
                      AND t.table_type = 'BASE TABLE'
                    GROUP BY t.table_schema, t.table_name, s.n_live_tup
                    ORDER BY t.table_schema, t.table_name
                    """,
                    (filter_schema,),
                )
            else:
                cur.execute(
                    """
                    SELECT
                        t.table_schema AS schema_name,
                        t.table_name,
                        COALESCE(s.n_live_tup, 0) AS approx_rows,
                        COUNT(c.column_name) AS column_count
                    FROM information_schema.tables t
                    LEFT JOIN pg_stat_user_tables s
                        ON s.schemaname = t.table_schema AND s.relname = t.table_name
                    LEFT JOIN information_schema.columns c
                        ON c.table_schema = t.table_schema AND c.table_name = t.table_name
                    WHERE t.table_schema NOT IN ('pg_catalog', 'information_schema')
                      AND t.table_type = 'BASE TABLE'
                    GROUP BY t.table_schema, t.table_name, s.n_live_tup
                    ORDER BY t.table_schema, t.table_name
                    """
                )
            tables = [dict(row) for row in cur.fetchall()]

    return {
        "schema_name": filter_schema or "all_user_schemas",
        "table_count": len(tables),
        "tables": tables,
    }


@mcp.tool()
def create_table_snapshot(table_name: str) -> dict[str, Any]:
    """Create or refresh a live `<table_name>_copy` snapshot preserving constraints/indexes.

    Captures the up-to-date state of the source table right when an anomaly is
    detected so fix experiments never touch or risk the original table.
    """
    schema_name, clean_table = parse_table_ref(table_name)
    if clean_table.endswith("_copy"):
        return {
            "status": "error",
            "error": f"Pass the original source table name, not '{clean_table}'.",
        }

    snapshot_table = f"{clean_table}_copy"

    with get_connection() as conn:
        with conn.cursor() as cur:
            if not _table_exists(cur, schema_name, clean_table):
                return {
                    "status": "error",
                    "error": f"Table '{schema_name}.{clean_table}' does not exist.",
                }

            src_ident = pg_sql.Identifier(schema_name, clean_table)
            dst_ident = pg_sql.Identifier(schema_name, snapshot_table)
            cur.execute(pg_sql.SQL("DROP TABLE IF EXISTS {}").format(dst_ident))
            cur.execute(
                pg_sql.SQL(
                    "CREATE TABLE {} (LIKE {} INCLUDING CONSTRAINTS INCLUDING INDEXES INCLUDING DEFAULTS)"
                ).format(dst_ident, src_ident)
            )
            cur.execute(
                pg_sql.SQL("INSERT INTO {} SELECT * FROM {}").format(dst_ident, src_ident)
            )
            cur.execute(
                pg_sql.SQL("SELECT COUNT(*) AS row_count FROM {}").format(dst_ident)
            )
            row_count = int(cur.fetchone()["row_count"])
        conn.commit()

    return {
        "status": "snapshot_created",
        "schema_name": schema_name,
        "source_table": clean_table,
        "snapshot_table": snapshot_table,
        "row_count": row_count,
    }


@mcp.tool()
def get_table_schema(table_name: str) -> dict[str, Any]:
    """Return columns, data types, constraints, and indexes for a table."""
    schema_name, clean_table = parse_table_ref(table_name)

    with get_connection() as conn:
        with conn.cursor() as cur:
            if not _table_exists(cur, schema_name, clean_table):
                return {"error": f"Table '{schema_name}.{clean_table}' does not exist."}

            cur.execute(
                """
                SELECT
                    column_name,
                    data_type,
                    udt_name,
                    is_nullable,
                    column_default
                FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s
                ORDER BY ordinal_position
                """,
                (schema_name, clean_table),
            )
            columns = [dict(row) for row in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    con.conname AS constraint_name,
                    CASE con.contype
                        WHEN 'p' THEN 'PRIMARY KEY'
                        WHEN 'f' THEN 'FOREIGN KEY'
                        WHEN 'u' THEN 'UNIQUE'
                        WHEN 'c' THEN 'CHECK'
                        ELSE con.contype::text
                    END AS constraint_type,
                    pg_get_constraintdef(con.oid) AS definition
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.conrelid
                JOIN pg_namespace nsp ON nsp.oid = rel.relnamespace
                WHERE nsp.nspname = %s AND rel.relname = %s
                ORDER BY con.conname
                """,
                (schema_name, clean_table),
            )
            constraints = [dict(row) for row in cur.fetchall()]

            cur.execute(
                """
                SELECT indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = %s AND tablename = %s
                ORDER BY indexname
                """,
                (schema_name, clean_table),
            )
            indexes = [dict(row) for row in cur.fetchall()]

    return {
        "schema_name": schema_name,
        "table_name": clean_table,
        "columns": columns,
        "constraints": constraints,
        "indexes": indexes,
    }


@mcp.tool()
def profile_null_distribution(table_name: str, column_name: str) -> dict[str, Any]:
    """Profile row counts, NULL rates, distinct counts, and duplicates for a column."""
    schema_name, clean_table = parse_table_ref(table_name)
    clean_col = validate_identifier(column_name, kind="column_name").lower()

    with get_connection() as conn:
        with conn.cursor() as cur:
            if not _table_exists(cur, schema_name, clean_table):
                return {"error": f"Table '{schema_name}.{clean_table}' does not exist."}
            if not _column_exists(cur, schema_name, clean_table, clean_col):
                return {
                    "error": f"Column '{clean_col}' does not exist on table '{schema_name}.{clean_table}'."
                }

            query = pg_sql.SQL(
                """
                SELECT
                    COUNT(*) AS row_count,
                    COUNT({col}) AS non_null_count,
                    COUNT(*) - COUNT({col}) AS null_count,
                    COUNT(DISTINCT {col}) AS distinct_count
                FROM {tbl}
                """
            ).format(
                col=pg_sql.Identifier(clean_col),
                tbl=pg_sql.Identifier(schema_name, clean_table),
            )
            cur.execute(query)
            stats = cur.fetchone()

    row_count = int(stats["row_count"])
    non_null_count = int(stats["non_null_count"])
    null_count = int(stats["null_count"])
    distinct_count = int(stats["distinct_count"])
    null_pct = round((null_count / row_count) * 100, 2) if row_count > 0 else 0.0
    duplicate_count = max(non_null_count - distinct_count, 0)

    anomaly_flags: list[str] = []
    if null_pct >= 5.0:
        anomaly_flags.append("HIGH_NULL_RATE")
    elif null_count > 0:
        anomaly_flags.append("NULLS_PRESENT")

    if duplicate_count > 0 and any(tok in clean_col for tok in KEY_LIKE_COLUMN_TOKENS):
        anomaly_flags.append("DUPLICATE_KEYS_DETECTED")

    return {
        "schema_name": schema_name,
        "table_name": clean_table,
        "column_name": clean_col,
        "row_count": row_count,
        "non_null_count": non_null_count,
        "null_count": null_count,
        "null_pct": null_pct,
        "distinct_count": distinct_count,
        "duplicate_count": duplicate_count,
        "anomaly_flags": anomaly_flags,
    }


@mcp.tool()
def sample_column_values(
    table_name: str, column_name: str, limit: int = 10
) -> dict[str, Any]:
    """Return top distinct non-null sample values and min/max for a column (compact, safe)."""
    schema_name, clean_table = parse_table_ref(table_name)
    clean_col = validate_identifier(column_name, kind="column_name").lower()
    bounded_limit = max(1, min(int(limit), 20))

    with get_connection() as conn:
        with conn.cursor() as cur:
            if not _table_exists(cur, schema_name, clean_table):
                return {"error": f"Table '{schema_name}.{clean_table}' does not exist."}
            if not _column_exists(cur, schema_name, clean_table, clean_col):
                return {
                    "error": f"Column '{clean_col}' does not exist on table '{schema_name}.{clean_table}'."
                }

            col_ident = pg_sql.Identifier(clean_col)
            tbl_ident = pg_sql.Identifier(schema_name, clean_table)

            cur.execute(
                pg_sql.SQL(
                    """
                    SELECT LEFT({col}::text, 80) AS val, COUNT(*) AS freq
                    FROM {tbl}
                    WHERE {col} IS NOT NULL
                    GROUP BY LEFT({col}::text, 80)
                    ORDER BY freq DESC
                    LIMIT %s
                    """
                ).format(col=col_ident, tbl=tbl_ident),
                (bounded_limit,),
            )
            samples = [
                {"value": row["val"], "count": int(row["freq"])}
                for row in cur.fetchall()
            ]

            cur.execute(
                pg_sql.SQL(
                    "SELECT LEFT(MIN({col})::text, 80) AS min_val, LEFT(MAX({col})::text, 80) AS max_val FROM {tbl}"
                ).format(col=col_ident, tbl=tbl_ident)
            )
            bounds = cur.fetchone()

    return {
        "schema_name": schema_name,
        "table_name": clean_table,
        "column_name": clean_col,
        "min_value": bounds["min_val"] if bounds else None,
        "max_value": bounds["max_val"] if bounds else None,
        "top_samples": samples,
    }


@mcp.tool()
def run_diagnostic_query(sql: str, max_rows: int = 20) -> dict[str, Any]:
    """Execute a read-only SELECT query with strict row & timeout limits for debugging.

    Useful for checking JOIN mismatches, orphan keys, malformed values, or
    verifying why an arbitrary SQL query fails or returns unexpected results.
    """
    check = validate_select_sql(sql)
    if not check.allowed:
        return {
            "passed": False,
            "blocked_by_guardrail": True,
            "error": check.reason,
        }

    bounded_rows = max(1, min(int(max_rows), 25))
    clean_sql = check.normalized_sql.rstrip(";")

    with get_connection(autocommit=False) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL statement_timeout = '5000'")
                cur.execute(
                    f"SELECT * FROM ({clean_sql}) AS _diag_subq LIMIT %s",
                    (bounded_rows,),
                )
                raw_rows = cur.fetchall()
                columns = [desc.name for desc in (cur.description or [])]
        except psycopg.Error as exc:
            conn.rollback()
            return {
                "passed": False,
                "blocked_by_guardrail": False,
                **_format_pg_error(exc),
            }
        finally:
            conn.rollback()

    compact_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        compact_rows.append(
            {
                k: (str(v)[:120] if v is not None and len(str(v)) > 120 else v)
                for k, v in row.items()
            }
        )

    return {
        "passed": True,
        "blocked_by_guardrail": False,
        "columns": columns,
        "row_count_returned": len(compact_rows),
        "rows": compact_rows,
    }


@mcp.tool()
def run_explain_query(sql: str) -> dict[str, Any]:
    """Run PostgreSQL EXPLAIN (FORMAT JSON) on a read-only SELECT query."""
    check = validate_select_sql(sql)
    if not check.allowed:
        return {
            "passed": False,
            "blocked_by_guardrail": True,
            "error": check.reason,
        }

    clean_sql = check.normalized_sql.rstrip(";")
    with get_connection(autocommit=False) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL statement_timeout = '5000'")
                cur.execute(f"EXPLAIN (FORMAT JSON) {clean_sql}")
                row = cur.fetchone()
        except psycopg.Error as exc:
            conn.rollback()
            return {
                "passed": False,
                "blocked_by_guardrail": False,
                **_format_pg_error(exc),
            }
        finally:
            conn.rollback()

    explain_payload = row["QUERY PLAN"]
    top_plan = explain_payload[0]["Plan"]
    node_types, warnings = _collect_plan_nodes(top_plan)

    return {
        "passed": True,
        "blocked_by_guardrail": False,
        "total_cost": float(top_plan.get("Total Cost", 0.0)),
        "plan_rows": int(top_plan.get("Plan Rows", 0)),
        "node_types": node_types,
        "warnings": warnings,
    }


@mcp.tool()
def dry_run_fix_sql(sql: str) -> dict[str, Any]:
    """Validate and dry-run candidate fix SQL inside a BEGIN ... ROLLBACK transaction.

    Enforces guardrails including *_copy target protection and guarantees zero
    persistent changes to PostgreSQL.
    """
    check = validate_fix_sql(sql, require_copy_target=True)
    if not check.allowed:
        return {
            "passed": False,
            "blocked_by_guardrail": True,
            "guardrail_category": check.category,
            "guidance": check.guidance,
            "error": check.reason,
            "target_tables": check.target_tables,
            "affected_rows": 0,
            "rolled_back": False,
        }

    clean_sql = check.normalized_sql.rstrip(";")
    with get_connection(autocommit=False) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = '10000'")
                cur.execute(clean_sql)
                affected_rows = max(int(cur.rowcount), 0)
        except psycopg.Error as exc:
            conn.rollback()
            return {
                "passed": False,
                "blocked_by_guardrail": False,
                **_format_pg_error(exc),
                "target_tables": check.target_tables,
                "affected_rows": 0,
                "rolled_back": True,
            }
        finally:
            conn.rollback()

    return {
        "passed": True,
        "blocked_by_guardrail": False,
        "action": check.action,
        "target_tables": check.target_tables,
        "affected_rows": affected_rows,
        "rolled_back": True,
    }


if __name__ == "__main__":
    settings = get_settings()
    transport = (
        "streamable-http"
        if settings.mcp_transport == "streamable-http"
        else "stdio"
    )
    mcp.run(transport=transport)
