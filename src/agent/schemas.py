"""Pydantic models and LangGraph state definitions for the SchemaPilot agent."""

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


class EvidenceCitation(BaseModel):
    """Single piece of RAG or MCP diagnostic evidence supporting a diagnosis."""

    source_type: Literal["runbook", "schema", "dbt_rules", "mcp_tool"]
    identifier: str = Field(
        description="Runbook ID (e.g. INC-101), schema ID, or MCP tool name."
    )
    detail: str = Field(
        description="Concise summary of the evidence observed from this source."
    )


class DiagnosisSummary(BaseModel):
    """Structured final explanation framed by the LLM after tool verification."""

    incident_summary: str = Field(
        description="One-sentence summary of the detected SQL/pipeline issue."
    )
    error_type: str = Field(
        description="Normalized anomaly or SQL error category (e.g. null_spike, duplicate_keys, schema_drift, query_bug)."
    )
    root_cause_diagnosis: str = Field(
        description="Root cause explanation correlating RAG runbooks and MCP tool observations."
    )
    verified_sql_patch: str = Field(
        description="Final repaired PostgreSQL statement (targeting *_copy for mutations, or repaired SELECT)."
    )
    target_table: str = Field(
        default="",
        description="Primary table investigated.",
    )
    snapshot_table: str = Field(
        default="",
        description="Snapshot *_copy table used for safe dry-runs, if applicable.",
    )


class PatchReport(BaseModel):
    """Final verified (or escalated) remediation report emitted by SchemaPilot."""

    incident_summary: str
    root_cause: str
    error_type: str
    target_table: str
    snapshot_table: str
    citations: list[EvidenceCitation] = Field(default_factory=list)
    verified_sql_patch: str
    dry_run_passed: bool
    dry_run_affected_rows: int = 0
    attempts_used: int = Field(ge=1)
    status: Literal["verified", "escalated_to_human"]
    requires_human_approval: bool = True
    escalation_reason: str = ""
    manual_next_steps: list[str] = Field(default_factory=list)
    error_history: list[str] = Field(default_factory=list)
    tool_calls_made: list[str] = Field(default_factory=list)
    timings_sec: dict[str, float] = Field(default_factory=dict)


class AgentState(TypedDict, total=False):
    """Mutable state passed across nodes in the SchemaPilot LangGraph workflow."""

    alert_message: str
    target_table: str | None
    target_column: str | None
    failing_sql: str | None
    sql_error: str | None
    business_rule: str | None
    snapshot_table: str
    retrieved_runbooks: list[dict[str, Any]]
    messages: Annotated[list[BaseMessage], add]
    tool_calls_made: list[str]
    tool_observations: list[dict[str, Any]]
    last_proposed_sql: str
    dry_run_result: dict[str, Any]
    retry_count: int
    max_retries: int
    tool_steps: int
    max_tool_steps: int
    attempts_used: int
    error_history: list[str]
    timings_sec: dict[str, float]
    final_report: PatchReport
