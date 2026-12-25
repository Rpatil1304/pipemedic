"""Infrastructure and database pre-flight diagnostics for SchemaPilot.

Detects unreachable PostgreSQL ports, authentication failures, missing databases,
empty schemas, and disabled query logging, returning exact remediation steps.
"""

import socket
from typing import Any
from urllib.parse import urlparse

import psycopg

from src.config import PROJECT_ROOT, get_settings


def _parse_db_url(database_url: str) -> dict[str, Any]:
    """Extract host, port, user, and database name from a PostgreSQL DSN."""
    parsed = urlparse(database_url)
    return {
        "host": parsed.hostname or "localhost",
        "port": parsed.port or 5432,
        "user": parsed.username or "postgres",
        "database": parsed.path.lstrip("/") or "pipemedic",
    }


def check_tcp_port(host: str, port: int, timeout: float = 1.5) -> bool:
    """Return True if a TCP connection succeeds to host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_postgres_health(database_url: str | None = None) -> dict[str, Any]:
    """Run non-destructive PostgreSQL connectivity, schema, and logging checks."""
    settings = get_settings()
    dsn = database_url or settings.database_url
    info = _parse_db_url(dsn)
    host, port, db_name = info["host"], info["port"], info["database"]

    if not check_tcp_port(host, port):
        return {
            "ok": False,
            "category": "db_unreachable",
            "host": host,
            "port": port,
            "database": db_name,
            "message": f"PostgreSQL is not reachable at {host}:{port}.",
            "fix_steps": [
                f"Start local PostgreSQL service (Windows PowerShell): Start-Service postgresql*",
                "Or start the project container: docker-compose up -d",
                f"Verify DATABASE_URL host/port in .env (currently {host}:{port}).",
            ],
        }

    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM information_schema.tables
                    WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
                      AND table_type = 'BASE TABLE'
                    """
                )
                table_count = int(cur.fetchone()[0])
                cur.execute("SHOW logging_collector")
                logging_collector = str(cur.fetchone()[0]).strip().lower()
                cur.execute("SHOW log_min_error_statement")
                log_min_err = str(cur.fetchone()[0]).strip().lower()
    except psycopg.Error as exc:
        err_text = str(exc).strip()
        lower = err_text.lower()
        if "password authentication failed" in lower or "no password supplied" in lower:
            return {
                "ok": False,
                "category": "auth_failed",
                "host": host,
                "port": port,
                "database": db_name,
                "message": f"PostgreSQL authentication failed for user '{info['user']}'.",
                "fix_steps": [
                    "Update username/password in DATABASE_URL inside .env.",
                    "Confirm the PostgreSQL user password matches your local or Docker setup.",
                ],
            }
        if "does not exist" in lower and "database" in lower:
            return {
                "ok": False,
                "category": "database_missing",
                "host": host,
                "port": port,
                "database": db_name,
                "message": f"Database '{db_name}' does not exist on {host}:{port}.",
                "fix_steps": [
                    f"Create the database: psql -U {info['user']} -c \"CREATE DATABASE {db_name};\"",
                    "Then seed sample tables: python -m src.db.seed_db",
                ],
            }
        return {
            "ok": False,
            "category": "connection_error",
            "host": host,
            "port": port,
            "database": db_name,
            "message": f"PostgreSQL connection error: {err_text}",
            "fix_steps": [
                "Verify DATABASE_URL in .env and ensure PostgreSQL is accepting connections."
            ],
        }

    warnings: list[str] = []
    fix_steps: list[str] = []
    if table_count == 0:
        warnings.append(f"Database '{db_name}' has 0 user tables.")
        fix_steps.append("Seed demo tables if needed: python -m src.db.seed_db")
    if logging_collector != "on" or log_min_err not in {"error", "warning", "notice", "info", "debug1", "debug2", "debug3", "debug4", "debug5"}:
        warnings.append("PostgreSQL error-statement logging is disabled; external pgAdmin errors won't appear in the monitor.")
        fix_steps.append("Set logging_collector = on and log_min_error_statement = error in postgresql.conf, then restart PostgreSQL.")

    return {
        "ok": True,
        "category": "healthy",
        "host": host,
        "port": port,
        "database": db_name,
        "table_count": table_count,
        "logging_collector": logging_collector,
        "log_min_error_statement": log_min_err,
        "warnings": warnings,
        "fix_steps": fix_steps,
        "message": f"Connected to '{db_name}' on {host}:{port} ({table_count} tables).",
    }


def run_preflight_diagnostics() -> dict[str, Any]:
    """Check PostgreSQL, knowledge base directory, and LLM API key readiness."""
    settings = get_settings()
    pg = check_postgres_health(settings.database_url)

    kb_files = list((PROJECT_ROOT / "knowledge_base").rglob("*.md"))
    has_chroma = settings.rag_persist_dir.exists()

    provider = settings.llm_provider.strip().lower()
    google_ok = bool(settings.google_api_key.strip() and not settings.google_api_key.startswith("your-"))
    openai_ok = bool(settings.openai_api_key.strip() and not settings.openai_api_key.startswith("your-"))
    llm_ready = google_ok if provider in {"gemini", "google", "google_genai"} else (openai_ok or google_ok)

    return {
        "postgres": pg,
        "knowledge_base": {
            "ok": len(kb_files) > 0,
            "runbook_count": len(kb_files),
            "vector_index_present": has_chroma,
        },
        "llm": {
            "ok": llm_ready,
            "provider": provider,
            "message": "" if llm_ready else "Set GOOGLE_API_KEY (or OPENAI_API_KEY) in .env to run live diagnosis.",
        },
    }
