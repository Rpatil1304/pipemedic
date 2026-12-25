# SchemaPilot: Self-Healing Data Pipeline & SQL Incident Debugger

## Overview

SchemaPilot is an AI-powered data reliability workbench for diagnosing and repairing PostgreSQL pipeline anomalies and failing SQL queries. It combines retrieval-augmented generation (RAG) over historical incident runbooks, a standalone Model Context Protocol (MCP) database server, a self-correcting LangGraph agent, and a Streamlit workbench.

## Core Capabilities

- **Automated Anomaly & Query Diagnosis:** Investigates data issues (null spikes, duplicate keys, schema drift) as well as arbitrary broken `SELECT`, `JOIN`, `GROUP BY`, `UPDATE`, `DELETE`, `INSERT`, `MERGE`, and `ALTER` statements.
- **Standalone FastMCP Tool Server:** Exposes 8 deterministic PostgreSQL diagnostic and dry-run tools decoupled from the LLM orchestration layer.
- **Transactional Rollback Sandbox:** Tests candidate SQL fixes against constraint-preserving `*_copy` snapshot tables inside `BEGIN ... ROLLBACK` transactions, ensuring zero unapproved modifications to production tables.
- **SQL Safety Guardrails:** Blocks destructive or administrative commands (`DROP`, `TRUNCATE`, `GRANT`, `REVOKE`, `COPY`, `ALTER SYSTEM`, `CREATE TABLE`/`ROLE`), rejects unbounded `DELETE`/`UPDATE` queries missing a `WHERE` clause, and provides structured escalation guidance.
- **Self-Correction & Business Policy Enforcement:** Captures PostgreSQL error diagnostics (`sqlstate`, `detail`, `hint`) to iteratively refine failing SQL for up to `max_retries` attempts while following configurable remediation policies.
- **Database-Scoped Self-Learning Knowledge Base:** Indexes incident post-mortems, transformation rules, and table schemas in ChromaDB, and persists newly verified fixes per database for future retrieval.
- **Live Client Error Monitoring & Web Workbench:** Streams recent failed queries from PostgreSQL server logs (including pgAdmin and external clients) into a Streamlit dashboard with live table profiling, a read-only SQL console, a mandatory human approval gate, and an evaluation benchmark suite.

## Architecture Summary

```mermaid
flowchart TD
    A["Alert / Failing SQL / Live PG Error Log"] --> B["Hybrid RAG Lookup (ChromaDB)"]
    B --> C["Tool-Calling Agent (LangGraph + Gemini/OpenAI)"]
    C <--> D["FastMCP Server (8 PostgreSQL Tools)"]
    D --> E["Rollback Dry-Run (*_copy + SQL Guardrails)"]
    E -->|"Error & retries < max_retries"| C
    E -->|Passed| F["Structured PatchReport (Human Approval Gate)"]
    E -->|"Blocked / Retries Exhausted"| G["Escalation Report + Manual Steps"]
```

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Database & Driver** | PostgreSQL 15+, `psycopg` (v3) |
| **Tool Protocol** | `mcp` (`FastMCP`) |
| **Vector Store & Embeddings** | `chromadb`, `tokenizers` (`<1.0.0`), ONNX MiniLM |
| **Agent & LLM** | `langchain`, `langgraph`, `langchain-mcp-adapters`, `langchain-google-genai`, `langchain-openai` |
| **Validation & Parsing** | `pydantic` (v2), `sqlparse` |
| **Web Interface** | `streamlit` (`>=1.57`) |
| **Testing** | `pytest` |
