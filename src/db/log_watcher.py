"""Read and parse recent failed SQL statements from PostgreSQL server logs.

Uses PostgreSQL's built-in `pg_ls_logdir()` and `pg_read_file()` functions over the
existing database connection so failed queries from pgAdmin or any other client
can be surfaced in the SchemaPilot UI without OS-level file permission issues.
"""

import re
from typing import Any

import psycopg

from src.db.connection import get_connection


# Matches standard PostgreSQL stderr log prefix:
# e.g. "2026-12-25 17:21:32 IST ERROR:  ..." or "2026-12-25 17:21:32.123 UTC [1234] ERROR:  ..."
LOG_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\s+[A-Z0-9/+:-]+)?)\s+(?:\[[^\]]+\]\s+)?([A-Z]+):\s+(.*)$"
)
RELATION_RE = re.compile(r'relation\s+"([^"]+)"', re.IGNORECASE)
SQL_TABLE_RE = re.compile(
    r"\b(?:FROM|UPDATE|INTO|JOIN|TABLE)\s+([A-Za-z_][A-Za-z0-9_.]*)",
    re.IGNORECASE,
)


def _infer_table_name(error_msg: str, statement: str) -> str:
    """Best-effort table extraction from error text or SQL statement."""
    rel_match = RELATION_RE.search(error_msg)
    if rel_match:
        return rel_match.group(1).lower()
    sql_match = SQL_TABLE_RE.search(statement)
    if sql_match:
        tbl = sql_match.group(1).split(".")[-1].lower()
        if tbl not in {"(", "select", "values"}:
            return tbl
    return ""


def parse_pg_error_logs(
    log_text: str,
    limit: int = 15,
    include_copy_tables: bool = False,
) -> list[dict[str, str]]:
    """Parse PostgreSQL stderr log lines into structured recent error records."""
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    active_field = ""

    def _flush() -> None:
        nonlocal current, active_field
        if current is None:
            return
        stmt = current.get("statement", "").strip()
        err = current.get("error", "").strip()
        if err and stmt:
            table_name = _infer_table_name(err, stmt)
            is_copy = table_name.endswith("_copy") or "_copy" in stmt.lower()
            if include_copy_tables or not is_copy:
                entries.append(
                    {
                        "timestamp": current["timestamp"],
                        "error": err,
                        "detail": current.get("detail", "").strip(),
                        "hint": current.get("hint", "").strip(),
                        "statement": stmt,
                        "table_name": table_name,
                    }
                )
        current = None
        active_field = ""

    for raw_line in log_text.splitlines():
        line = raw_line.rstrip("\r\n")
        match = LOG_LINE_RE.match(line)
        if match:
            ts, level, msg = match.groups()
            if level in {"ERROR", "FATAL", "PANIC"}:
                _flush()
                current = {
                    "timestamp": ts.strip(),
                    "error": msg.strip(),
                    "detail": "",
                    "hint": "",
                    "statement": "",
                }
                active_field = "error"
            elif current is not None and level in {"DETAIL", "HINT", "STATEMENT"}:
                field = level.lower()
                current[field] = msg.strip()
                active_field = field
            else:
                _flush()
        elif current is not None and active_field and line.startswith(("\t", " ")):
            # Continuation line for multi-line SQL statements or errors
            sep = "\n" if active_field == "statement" else " "
            current[active_field] = f"{current[active_field]}{sep}{line.strip()}"

    _flush()
    # Return newest errors first
    return list(reversed(entries))[:limit]


def fetch_recent_pg_errors(
    limit: int = 15,
    tail_bytes: int = 65536,
    include_copy_tables: bool = False,
) -> dict[str, Any]:
    """Fetch recent failed SQL queries logged by PostgreSQL (pgAdmin & all clients)."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SHOW logging_collector")
                collector = str(cur.fetchone()["logging_collector"]).strip().lower()
                if collector != "on":
                    return {
                        "enabled": False,
                        "log_file": "",
                        "errors": [],
                        "message": (
                            "PostgreSQL `logging_collector` is currently off. "
                            "Enable `logging_collector = on` and `log_min_error_statement = error` in `postgresql.conf`."
                        ),
                    }

                cur.execute("SHOW log_directory")
                log_dir = str(cur.fetchone()["log_directory"]).strip().rstrip("/\\")

                cur.execute(
                    "SELECT name, size FROM pg_ls_logdir() ORDER BY modification DESC LIMIT 2"
                )
                files = cur.fetchall()
                if not files:
                    return {
                        "enabled": True,
                        "log_file": "",
                        "errors": [],
                        "message": "No PostgreSQL log files found yet.",
                    }

                combined_chunks: list[str] = []
                for file_row in reversed(files):
                    fname = str(file_row["name"])
                    fsize = int(file_row["size"])
                    if fsize <= 0:
                        continue
                    offset = max(0, fsize - tail_bytes)
                    length = min(tail_bytes, fsize - offset)
                    rel_path = f"{log_dir}/{fname}" if log_dir else fname
                    cur.execute(
                        "SELECT pg_read_file(%s, %s, %s) AS content",
                        (rel_path, offset, length),
                    )
                    chunk = str(cur.fetchone()["content"] or "")
                    if offset > 0 and "\n" in chunk:
                        chunk = chunk.split("\n", 1)[1]
                    combined_chunks.append(chunk)

        parsed = parse_pg_error_logs(
            "\n".join(combined_chunks),
            limit=limit,
            include_copy_tables=include_copy_tables,
        )
        return {
            "enabled": True,
            "log_file": str(files[0]["name"]),
            "errors": parsed,
            "message": "",
        }
    except psycopg.Error as exc:
        return {
            "enabled": False,
            "log_file": "",
            "errors": [],
            "message": f"Unable to inspect PostgreSQL logs: {exc}",
        }
