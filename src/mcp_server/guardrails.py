"""SQL safety guardrails for SchemaPilot MCP tools.

Strictly decoupled from any LLM/LangChain imports.
Enforces:
- Single-statement validation (blocks stacked statements)
- Destructive keyword blocklist (DROP, TRUNCATE, GRANT, REVOKE, COPY, ALTER SYSTEM, etc.)
- Unbounded mutation guard (DELETE and UPDATE require a top-level WHERE clause)
- Copy-table write protection (mutations must target *_copy snapshot tables)
- Read-only SELECT verification for EXPLAIN queries
- Strict identifier syntax validation
"""

from dataclasses import dataclass, field
import re

import sqlparse
from sqlparse.sql import Function, Identifier, Parenthesis, Statement, Where
from sqlparse.tokens import DML, Keyword, String


SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Single-word keywords always blocked inside fix SQL
BLOCKED_SINGLE_KEYWORDS = {
    "DROP",
    "TRUNCATE",
    "GRANT",
    "REVOKE",
    "COPY",
    "VACUUM",
    "CLUSTER",
    "REINDEX",
    "LOCK",
    "DO",
    "CALL",
    "EXECUTE",
    "PREPARE",
    "DEALLOCATE",
}

# Multi-word administrative/DDL phrases blocked inside fix SQL
BLOCKED_PHRASE_PATTERNS = [
    re.compile(r"\bALTER\s+(SYSTEM|ROLE|USER|DATABASE|GROUP|TABLESPACE)\b", re.IGNORECASE),
    re.compile(r"\bCREATE\s+(ROLE|USER|DATABASE|EXTENSION|TABLE|VIEW|TRIGGER|FUNCTION|SCHEMA)\b", re.IGNORECASE),
]

READ_ONLY_DISALLOWED_KEYWORDS = BLOCKED_SINGLE_KEYWORDS | {
    "INSERT",
    "UPDATE",
    "DELETE",
    "MERGE",
    "ALTER",
    "CREATE",
    "SET",
    "COMMENT",
}

ALLOWED_FIX_ACTIONS = {"SELECT", "INSERT", "UPDATE", "DELETE", "ALTER", "MERGE", "CREATE"}
MUTATING_ACTIONS = {"INSERT", "UPDATE", "DELETE", "ALTER", "MERGE", "CREATE"}


@dataclass(frozen=True)
class GuardrailResult:
    """Structured outcome from SQL guardrail validation."""

    allowed: bool
    reason: str
    action: str = ""
    target_tables: list[str] = field(default_factory=list)
    normalized_sql: str = ""
    category: str = "allowed"
    guidance: str = ""


def validate_identifier(name: str, kind: str = "identifier") -> str:
    """Ensure a SQL identifier is a simple, unquoted safe name."""
    cleaned = name.strip()
    if not SAFE_IDENTIFIER_RE.match(cleaned):
        raise ValueError(
            f"Unsafe {kind} '{name}': only letters, digits, and underscores are allowed."
        )
    return cleaned


def parse_table_ref(table_ref: str) -> tuple[str, str]:
    """Parse an optional `schema.table` reference into validated `(schema, table)`."""
    cleaned = table_ref.strip()
    if "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid table reference '{table_ref}': expected 'table' or 'schema.table'."
            )
        schema_name = validate_identifier(parts[0], kind="schema_name").lower()
        table_name = validate_identifier(parts[1], kind="table_name").lower()
        return schema_name, table_name
    return "public", validate_identifier(cleaned, kind="table_name").lower()


def _parse_single_statement(sql: str) -> tuple[Statement | None, str]:
    """Strip comments and verify SQL contains exactly one non-empty statement."""
    if not sql or not sql.strip():
        return None, "SQL query cannot be empty."

    stripped = sqlparse.format(sql, strip_comments=True).strip()
    if not stripped:
        return None, "SQL query contains only comments or whitespace."

    statements = [
        stmt for stmt in sqlparse.parse(stripped) if str(stmt).strip().rstrip(";")
    ]
    if len(statements) == 0:
        return None, "SQL query contains no executable statement."
    if len(statements) > 1:
        return None, "Multiple stacked SQL statements are not allowed."

    return statements[0], ""


def _strip_string_literals(stmt: Statement) -> str:
    """Rebuild statement text with single-quoted string literals masked out."""
    parts: list[str] = []
    for tok in stmt.flatten():
        if tok.ttype in String or tok.ttype == String.Single:
            parts.append("''")
        else:
            parts.append(tok.value)
    return "".join(parts)


def _extract_non_ws_tokens(stmt: Statement) -> list:
    """Return top-level non-whitespace tokens of a parsed SQL statement."""
    return [tok for tok in stmt.tokens if not tok.is_whitespace]


def _extract_dml_action(stmt: Statement) -> str:
    """Determine the primary SQL verb, including queries that begin with WITH CTEs."""
    tokens = _extract_non_ws_tokens(stmt)
    if not tokens:
        return ""

    first = tokens[0]
    first_upper = first.value.strip().upper()
    if first.ttype in DML:
        return first_upper
    if first.ttype in Keyword and first_upper in {"ALTER", "DROP", "TRUNCATE", "CREATE", "GRANT", "REVOKE", "COPY"}:
        return first_upper

    # For WITH ... CTE queries, scan top-level tokens after WITH for the main DML verb
    if first_upper == "WITH":
        for tok in tokens[1:]:
            if tok.ttype in DML:
                return tok.value.strip().upper()
    return first_upper


def _has_top_level_where(stmt: Statement) -> bool:
    """Return True if the statement has a top-level WHERE clause with predicates."""
    for tok in stmt.tokens:
        if isinstance(tok, Where):
            clause_body = tok.value.strip()[5:].strip()
            if not clause_body:
                return False
            # Reject trivial tautologies like WHERE 1=1 or WHERE TRUE
            normalized_body = re.sub(r"\s+", "", clause_body.upper()).rstrip(";")
            if normalized_body in {"1=1", "TRUE", "(TRUE)", "(1=1)"}:
                return False
            return True
    return False


def _extract_table_name(tok) -> str:
    """Extract unqualified lowercase table name from an Identifier or Function token."""
    if isinstance(tok, (Identifier, Function)):
        real_name = tok.get_real_name()
        if real_name:
            return real_name.strip('"').lower()
    raw = tok.value.strip().split()[0].strip('"')
    if "." in raw:
        raw = raw.split(".")[-1].strip('"')
    return raw.lower()


def _extract_mutation_targets(stmt: Statement, action: str) -> list[str]:
    """Identify target table(s) for INSERT, UPDATE, DELETE, MERGE, ALTER, or CREATE INDEX."""
    tokens = _extract_non_ws_tokens(stmt)
    targets: list[str] = []

    for idx, tok in enumerate(tokens):
        val_upper = tok.value.strip().upper()
        if action == "UPDATE" and tok.ttype in DML and val_upper == "UPDATE":
            if idx + 1 < len(tokens):
                targets.append(_extract_table_name(tokens[idx + 1]))
            break

        if action == "DELETE" and tok.ttype in DML and val_upper == "DELETE":
            next_idx = idx + 1
            if next_idx < len(tokens) and tokens[next_idx].value.strip().upper() == "FROM":
                next_idx += 1
            if next_idx < len(tokens):
                targets.append(_extract_table_name(tokens[next_idx]))
            break

        if action == "INSERT" and tok.ttype in DML and val_upper == "INSERT":
            next_idx = idx + 1
            if next_idx < len(tokens) and tokens[next_idx].value.strip().upper() == "INTO":
                next_idx += 1
            if next_idx < len(tokens):
                targets.append(_extract_table_name(tokens[next_idx]))
            break

        if action == "MERGE" and val_upper == "MERGE":
            next_idx = idx + 1
            if next_idx < len(tokens) and tokens[next_idx].value.strip().upper() == "INTO":
                next_idx += 1
            if next_idx < len(tokens):
                targets.append(_extract_table_name(tokens[next_idx]))
            break

        if action == "ALTER" and tok.ttype in Keyword and val_upper == "ALTER":
            next_idx = idx + 1
            if next_idx < len(tokens) and tokens[next_idx].value.strip().upper() == "TABLE":
                next_idx += 1
            if (
                next_idx + 1 < len(tokens)
                and tokens[next_idx].value.strip().upper() == "IF"
                and tokens[next_idx + 1].value.strip().upper() == "EXISTS"
            ):
                next_idx += 2
            if next_idx < len(tokens):
                targets.append(_extract_table_name(tokens[next_idx]))
            break

        if action == "CREATE" and tok.ttype in Keyword and val_upper == "CREATE":
            for on_idx in range(idx + 1, len(tokens)):
                if tokens[on_idx].value.strip().upper() == "ON" and on_idx + 1 < len(tokens):
                    targets.append(_extract_table_name(tokens[on_idx + 1]))
                    break
            break

    return [t for t in targets if t]


def _check_blocked_keywords(masked_sql: str, blocked_words: set[str]) -> str | None:
    """Return the first blocked keyword found in masked SQL, or None."""
    for word in sorted(blocked_words):
        if re.search(rf"\b{re.escape(word)}\b", masked_sql, re.IGNORECASE):
            return word
    for pattern in BLOCKED_PHRASE_PATTERNS:
        match = pattern.search(masked_sql)
        if match:
            return match.group(0).upper()
    return None


def validate_select_sql(sql: str) -> GuardrailResult:
    """Validate that SQL is strictly a single read-only SELECT query."""
    stmt, err = _parse_single_statement(sql)
    if err or stmt is None:
        return GuardrailResult(allowed=False, reason=err)

    masked = _strip_string_literals(stmt)
    blocked = _check_blocked_keywords(masked, READ_ONLY_DISALLOWED_KEYWORDS)
    if blocked:
        return GuardrailResult(
            allowed=False,
            reason=f"Read-only violation: '{blocked}' is not allowed in EXPLAIN queries.",
        )

    action = _extract_dml_action(stmt)
    if action != "SELECT":
        return GuardrailResult(
            allowed=False,
            reason=f"Only read-only SELECT queries are allowed for EXPLAIN (got '{action or 'UNKNOWN'}').",
            action=action,
        )

    return GuardrailResult(
        allowed=True,
        reason="Read-only SELECT query validated.",
        action=action,
        normalized_sql=str(stmt).strip(),
    )


def validate_fix_sql(sql: str, require_copy_target: bool = True) -> GuardrailResult:
    """Validate candidate fix SQL before dry-run execution inside a rollback transaction."""
    stmt, err = _parse_single_statement(sql)
    if err or stmt is None:
        return GuardrailResult(
            allowed=False,
            reason=err,
            category="syntax_or_multi_stmt",
            guidance="Provide a single valid PostgreSQL statement without stacked semicolons.",
        )

    masked = _strip_string_literals(stmt)
    blocked = _check_blocked_keywords(masked, BLOCKED_SINGLE_KEYWORDS)
    if blocked:
        return GuardrailResult(
            allowed=False,
            reason=f"Blocked SQL keyword detected: '{blocked}' is forbidden by safety guardrails.",
            category="destructive_blocked",
            guidance=(
                f"'{blocked}' is restricted from automated execution; a DBA must review and run "
                "destructive or administrative operations manually."
            ),
        )

    action = _extract_dml_action(stmt)
    if action not in ALLOWED_FIX_ACTIONS:
        return GuardrailResult(
            allowed=False,
            reason=f"Unsupported SQL action '{action or 'UNKNOWN'}'. Allowed: {sorted(ALLOWED_FIX_ACTIONS)}.",
            action=action,
            category="unsupported_ddl",
            guidance="Use SELECT, INSERT, UPDATE, DELETE, MERGE, ALTER, or CREATE INDEX on '*_copy' snapshots.",
        )

    if action == "CREATE" and not re.match(
        r"^\s*CREATE\s+(?:UNIQUE\s+)?INDEX\b", masked, re.IGNORECASE
    ):
        return GuardrailResult(
            allowed=False,
            reason="Only CREATE [UNIQUE] INDEX on '*_copy' tables is allowed for CREATE statements.",
            action=action,
            category="unsupported_ddl",
            guidance="Table/view/role creation requires manual DBA migration outside automated dry-runs.",
        )

    if action in {"DELETE", "UPDATE"} and not _has_top_level_where(stmt):
        return GuardrailResult(
            allowed=False,
            reason=f"Unbounded {action} blocked: a non-trivial top-level WHERE clause is required.",
            action=action,
            category="unbounded_mutation",
            guidance=f"Add an explicit, non-trivial WHERE clause to scope the {action} to affected rows only.",
        )

    targets = _extract_mutation_targets(stmt, action) if action in MUTATING_ACTIONS else []
    if action in MUTATING_ACTIONS and not targets:
        return GuardrailResult(
            allowed=False,
            reason=f"Could not determine target table for {action} statement.",
            action=action,
            category="syntax_or_multi_stmt",
            guidance="Specify an explicit target table in the SQL statement.",
        )

    if require_copy_target and action in MUTATING_ACTIONS:
        non_copy = [t for t in targets if not t.endswith("_copy")]
        if non_copy:
            return GuardrailResult(
                allowed=False,
                reason=(
                    f"Original table protection: mutations are restricted to '*_copy' "
                    f"snapshot tables (blocked target: {', '.join(non_copy)})."
                ),
                action=action,
                target_tables=targets,
                category="original_table_protected",
                guidance=(
                    f"Create a snapshot via create_table_snapshot and target "
                    f"'{non_copy[0]}_copy' for safe dry-run validation."
                ),
            )

    return GuardrailResult(
        allowed=True,
        reason="SQL passed all safety guardrails.",
        action=action,
        target_tables=targets,
        normalized_sql=str(stmt).strip(),
        category="allowed",
    )
