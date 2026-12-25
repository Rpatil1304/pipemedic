# SchemaPilot: Self-Healing Data Pipeline & Anomaly Debugger

> **Status:** Implemented & Verified (PostgreSQL + FastMCP + ChromaDB RAG + LangGraph Tool-Calling Agent + Evaluation Suite)

---

## 1. What Is This Project About? (In Simple Terms)

In an e-commerce data platform, automated data pipelines (ETL jobs) copy order, customer, and payment data into a **PostgreSQL** warehouse every night so business teams can view dashboards the next morning.

Suddenly, one morning a dashboard breaks:
- Half of today's orders show **`NULL` revenue** (null spike),
- Revenue looks **doubled** because the same order got inserted twice (duplicate records), or
- A pipeline job crashes because an upstream team renamed or changed a column type (schema drift).

Normally, a data engineer or analyst has to:
1. Dig through old incident docs, Slack threads, and SQL runbooks to see if this happened before.
2. Run manual `SELECT`, `COUNT`, and `EXPLAIN` queries against PostgreSQL to figure out what broke.
3. Write a SQL fix, test it carefully without breaking production data, and get approval to run it.

**SchemaPilot** automates this entire detective + repair workflow using an AI agent:
1. **Reads past lessons (RAG):** Searches historical incident post-mortems, data dictionaries, and dbt/SQL rules to see how similar bugs were fixed before.
2. **Inspects the live database safely (MCP Server):** Connects to PostgreSQL through a standalone **Model Context Protocol (MCP)** server that exposes safe, compact diagnostic tools (no dumping thousands of raw rows into the LLM!).
3. **Finds the root cause & writes a SQL fix:** Combines historical runbook evidence with live database profiling to diagnose *why* it broke and generate a targeted SQL patch.
4. **Tests the fix without touching real data (Rollback Sandbox):** Runs the proposed SQL inside a `BEGIN; ... ROLLBACK;` transaction. If PostgreSQL throws an error, the agent reads the error and fixes its own SQL (up to **3 retries**).
5. **Produces a verified report:** Outputs a structured **Pydantic JSON Patch Report** with evidence citations and a `requires_human_approval: true` flag before anything is ever applied permanently.

---

## 2. Why This Architecture Stands Out

- **Decoupled Tooling (MCP):** `mcp_server.py` uses pure `FastMCP` with **zero LangChain imports**. Any MCP-compatible client (LangGraph, Claude Desktop, Cursor, or custom scripts) can reuse the exact same database server.
- **Self-Correction Loop (LangGraph):** Instead of failing on the first bad SQL draft, the agent captures real PostgreSQL errors from `dry_run_fix_sql` and iterates up to 3 times.
- **Production Safety Guardrails:** Blocks destructive commands (`DROP`, `TRUNCATE`, unbounded `DELETE`), forces read-only inspection on `EXPLAIN`, and never commits mutations to the live database during diagnosis.
- **Context-Bloat Prevention:** Profiling tools return compact JSON summaries (counts, percentages, anomaly flags) rather than dumping raw table rows into the prompt.
- **Measurable Engineering Rigor:** Tracks diagnosis accuracy, first-attempt vs. post-retry dry-run pass rate, and end-to-end latency.

---

## 3. High-Level Architecture & Flow

```mermaid
flowchart TD
    U["User / Alert: 'orders_daily has null revenue spike'"] --> RAG["1. Retrieve Runbooks (RAG)<br/>Chroma / FAISS + Metadata Filter"]
    RAG --> MCP1["2. Profile Live Table (MCP)<br/>get_table_schema & profile_null_distribution"]
    MCP1 --> DIAG["3. Diagnose Root Cause<br/>Correlate live stats + past post-mortems"]
    DIAG --> GEN["4. Generate SQL Fix<br/>Respect SQL safety guardrails"]
    GEN --> DRY["5. Dry-Run Validate (MCP)<br/>dry_run_fix_sql inside BEGIN ... ROLLBACK"]
    DRY -->|Pass| OUT["6. Emit Pydantic JSON Patch Report<br/>(SQL Fix + Evidence + human_approval=true)"]
    DRY -->|"Fail & retries < 3"| ERR["Feed PostgreSQL Error Traceback to Agent"]
    ERR --> GEN
    DRY -->|"Fail & retries == 3"| FAIL["Escalate to Human Engineer with Logs"]
```

---

## 4. Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Core backend, MCP server, RAG, and agent orchestration |
| **Database** | PostgreSQL 15+ (via Docker or local install) | Stores e-commerce analytics tables & simulated pipeline failures |
| **DB Driver** | `psycopg` (v3) / `psycopg2-binary` | Executes metadata queries, profiling SQL, `EXPLAIN`, and rollback transactions |
| **MCP Server** | `mcp` (`FastMCP`) | Standalone tool server exposing 4 deterministic database tools (no LangChain dependency) |
| **RAG & Vector Store** | `chromadb` or `faiss-cpu` + Embeddings (`sentence-transformers` or OpenAI) | Indexes Markdown/JSON runbooks with metadata filtering (`incident_id`, `table_name`, `error_type`) |
| **Orchestration** | `langchain` + `langgraph` + `langchain-mcp-adapters` | Connects to `mcp_server.py` via `stdio` or `streamable-http` and runs the stateful retry loop |
| **Data Validation** | `pydantic` (v2) | Enforces structured JSON Patch Report output and tool schemas |
| **SQL Safety Parsing** | `sqlparse` / `sqlglot` (plus regex rules) | AST-level validation to block `DROP`, `TRUNCATE`, and unbounded `DELETE` |
| **Testing & Eval** | `pytest` + custom evaluation harness | Unit tests, MCP integration tests, and accuracy/latency/pass-rate benchmarks |

---

## 5. Planned Repository Structure

```text
pipemedic/
├── README.md                        # Project overview, architecture, & step-by-step guide
├── pyproject.toml                   # Dependencies & project configuration (or requirements.txt)
├── .env.example                     # DB credentials, LLM API keys, transport config
├── docker-compose.yml               # Local PostgreSQL container setup
│
├── knowledge_base/                  # Historical incident docs & schemas for RAG
│   ├── runbooks/
│   │   ├── INC-101_null_customer_id.md
│   │   ├── INC-102_duplicate_orders.md
│   │   └── INC-103_schema_drift_currency.md
│   ├── data_dictionary.json         # Expected columns, types, constraints per table
│   └── dbt_rules.md                 # Business logic & transformation rules
│
├── src/
│   ├── __init__.py
│   ├── config.py                    # Settings loader (DB URL, model config, retry limits)
│   ├── db/
│   │   ├── __init__.py
│   │   ├── connection.py            # PostgreSQL connection helper
│   │   └── seed_db.py               # Creates e-commerce tables & injects 3 failure scenarios
│   ├── mcp_server/
│   │   ├── __init__.py
│   │   ├── guardrails.py            # SQL safety checker (blocks DROP, TRUNCATE, unbounded DELETE)
│   │   └── mcp_server.py            # Standalone FastMCP server (NO LangChain imports)
│   ├── rag/
│   │   ├── __init__.py
│   │   └── rag_pipeline.py          # Chunks, embeds, indexes & metadata-filters runbooks
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── schemas.py               # Pydantic models (PatchReport, EvidenceCitation, etc.)
│   │   └── agent_graph.py           # LangGraph workflow + MCPAdapter + 3-retry self-correction
│   └── eval/
│       ├── __init__.py
│       └── evaluate.py              # Measures accuracy, 1st-pass vs retry dry-run rate, latency
│
├── tests/
│   ├── test_guardrails.py           # Tests SQL blocker rules
│   ├── test_mcp_tools.py            # Tests all 4 MCP tools against seeded Postgres
│   └── test_agent_e2e.py            # End-to-end scenario tests
│
└── scripts/
    └── run_diagnosis.py             # CLI entry point to trigger SchemaPilot on a broken table
```

---

## 6. Component-by-Component Implementation Details

### Component A: PostgreSQL Seed Scenarios (`src/db/seed_db.py`)
Sets up a realistic e-commerce schema (`customers`, `orders`, `order_items`, `stg_orders_raw`) and injects **3 classic pipeline failures**:

1. **Scenario 1 — Null Spike (`orders` / `stg_orders_raw`):**
   - **What broke:** An upstream checkout service started sending missing `customer_id` or `total_amount` values after a deployment, causing ~35% `NULL` values in `orders.total_amount` (or `customer_id`) for today's partition.
   - **Expected Diagnosis:** Detect high null percentage via `profile_null_distribution`, match `INC-101`, and propose a safe backfill from `order_items` (`SUM(qty * unit_price)`) or quarantine null rows.

2. **Scenario 2 — Duplicate Primary / Business Keys (`orders`):**
   - **What broke:** An ETL retry ran twice without `ON CONFLICT` deduplication, creating duplicate `order_id` / `(external_order_ref, created_date)` rows and inflating revenue metrics.
   - **Expected Diagnosis:** `profile_null_distribution` shows `total_rows > distinct_count` on the business key; RAG matches `INC-102`; fix proposes safe CTE/window-function deduplication (`ROW_NUMBER() OVER (PARTITION BY ...)` keeping the latest `ingested_at`).

3. **Scenario 3 — Schema Drift (`stg_payments` -> `orders`):**
   - **What broke:** Upstream changed `amount_cents` (`INTEGER`) to `amount` (`VARCHAR` with `"$49.99"` strings) or renamed `payment_status` -> `status_code`. Downstream queries fail or silently drop values.
   - **Expected Diagnosis:** `get_table_schema` reveals unexpected column names/types compared to `data_dictionary.json`; RAG matches `INC-103`; fix casts/normalizes or maps the drifted column safely.

---

### Component B: Standalone FastMCP Server (`src/mcp_server/mcp_server.py`)
**Strict Rule:** **Do NOT import LangChain** anywhere in `mcp_server.py`. It communicates over standard MCP (`stdio` or `streamable-http`) and returns compact JSON dictionaries.

1. **`get_table_schema(table_name: str)`**
   - Queries `information_schema.columns`, `pg_constraint`, and `pg_indexes`.
   - Returns: column names, data types, `is_nullable`, primary/foreign keys, and indexes.
2. **`profile_null_distribution(table_name: str, column_name: str)`**
   - Validates `table_name` and `column_name` against existing schema identifiers (prevents SQL injection).
   - Executes aggregate SQL (`COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`).
   - Returns compact JSON: `row_count`, `null_count`, `null_pct`, `distinct_count`, `duplicate_count`, and `anomaly_flags` (e.g., `["HIGH_NULL_RATE", "DUPLICATE_KEYS_DETECTED"]`).
3. **`run_explain_query(sql: str)`**
   - Verifies the query is strictly a single read-only `SELECT` statement.
   - Runs `EXPLAIN (FORMAT JSON) <sql>` (does **not** use `ANALYZE` on mutating queries; only `EXPLAIN` plan inspection).
   - Returns compact summary: `total_cost`, `plan_rows`, `node_types` (flags `Seq Scan` warnings on large tables).
4. **`dry_run_fix_sql(sql: str)`**
   - First runs the **SQL Safety Guardrail** check (rejects `DROP`, `TRUNCATE`, unbounded `DELETE` without a `WHERE` clause, `ALTER SYSTEM`, multiple stacked destructive statements).
   - Opens a transaction: `BEGIN;` -> executes `sql` -> captures `cursor.rowcount` and any `psycopg` exception/traceback -> executes `ROLLBACK;`.
   - Guarantees **zero persistent mutations** to PostgreSQL while proving whether the fix actually compiles and executes cleanly.

---

### Component C: RAG Runbook Knowledge Base (`src/rag/rag_pipeline.py`)
- **Documents:** Markdown post-mortems (`INC-101`, `INC-102`, `INC-103`), `data_dictionary.json`, and `dbt_rules.md`.
- **Metadata attached to every chunk:**
  - `incident_id` (e.g., `"INC-102"`)
  - `table_name` (e.g., `"orders"`)
  - `error_type` (e.g., `"duplicate_keys"`, `"null_spike"`, `"schema_drift"`)
- **Retrieval:** Uses vector similarity search combined with **metadata filtering** (e.g., filter by `table_name="orders"` when investigating the `orders` table) so irrelevant incidents don't confuse the agent.

---

### Component D: LangGraph Agent & Self-Correction Loop (`src/agent/agent_graph.py`)
- Connects to `mcp_server.py` dynamically using `langchain-mcp-adapters` (`MultiServerMCPClient` / `MCPAdapter` over `stdio` or `streamable-http`).
- **Agent State (`TypedDict` / Pydantic):**
  - `alert_message`: Input symptom (e.g., *"orders table has unexpected null values in total_amount"*)
  - `target_table`, `target_column`
  - `retrieved_runbooks`: Relevant RAG snippets + citations
  - `db_profile`: Compact JSON from MCP schema & profiling tools
  - `root_cause_diagnosis`: Explanation linking live data + historical runbook
  - `proposed_sql`: Candidate fix SQL
  - `dry_run_result`: Success status, `affected_rows`, or PostgreSQL error message
  - `retry_count`: Tracks retries (`0` to `3`)
  - `final_report`: Structured Pydantic `PatchReport`
- **Graph Nodes & Edges:**
  1. `retrieve_runbooks` (RAG lookup)
  2. `profile_live_table` (calls MCP `get_table_schema` + `profile_null_distribution`, optionally `run_explain_query`)
  3. `diagnose_and_generate_fix` (LLM reasons over RAG + MCP stats and writes SQL)
  4. `dry_run_validate` (calls MCP `dry_run_fix_sql`)
  5. **Conditional Edge:**
     - If `dry_run_result.passed == True` -> go to `emit_patch_report`.
     - If `dry_run_result.passed == False` and `retry_count < 3` -> increment `retry_count`, feed PostgreSQL traceback back to `diagnose_and_generate_fix`.
     - If `retry_count >= 3` -> emit failure report requiring manual intervention.
- **Structured Output (`PatchReport` Pydantic Model):**
  - `incident_summary`
  - `root_cause`
  - `citations` (list of `incident_id`s and MCP profiling metrics)
  - `verified_sql_patch`
  - `dry_run_affected_rows`
  - `attempts_used` (1 = first-attempt pass, >1 = self-corrected)
  - `requires_human_approval: bool = True`

---

### Component E: Guardrails & Evaluation Metrics (`src/eval/evaluate.py`)
1. **SQL Safety Guardrails:**
   - Blocklist: `DROP`, `TRUNCATE`, `GRANT`, `REVOKE`, `CREATE ROLE`, `COPY`.
   - Unbounded mutation guard: Reject `DELETE` or `UPDATE` without a `WHERE` clause (unless explicitly flagged as a deduplication CTE with bounded conditions).
   - Identifier validation: Whitelist table/column names against PostgreSQL metadata before interpolating identifiers.
2. **Evaluation Metrics Tracked:**
   - **Diagnosis Accuracy (%):** Does the agent identify the true injected root cause across all scenarios?
   - **First-Attempt Dry-Run Pass Rate (%):** How often does the first generated SQL pass `dry_run_fix_sql`?
   - **Post-Self-Correction Pass Rate (%):** How often does the agent recover within 3 retries after an initial SQL error?
   - **End-to-End Latency (seconds):** Total wall-clock time per diagnosis, broken down by RAG, MCP profiling, LLM reasoning, and dry-run steps.

---

## 7. How This Project Is Built (Step-by-Step Build & Verification Plan)

### Build Strategy (Bottom-Up Layering)
The system is constructed bottom-up so each layer can be verified independently before an LLM is connected:
1. **Database & Failure Sandbox:** Stand up local PostgreSQL via Docker and seed realistic e-commerce tables alongside reproducible data anomalies.
2. **Standalone MCP Tool Server (`FastMCP`):** Build `mcp_server.py` and `guardrails.py` with pure `psycopg` and SQL parsing (**zero LangChain imports**), then test every tool directly over `stdio`.
3. **Metadata-Filtered RAG Store:** Author incident post-mortems, `data_dictionary.json`, and `dbt_rules.md`, then embed and index them in `chromadb`/`faiss-cpu` with structured metadata filters.
4. **LangChain + LangGraph Custom Agent:** Use `langchain` and `langchain-mcp-adapters` (`MultiServerMCPClient`) to bind the MCP tools and structured `Pydantic` (`PatchReport`) output into a custom `LangGraph` state machine with a bounded 3-retry self-correction loop.
5. **CLI & Evaluation Harness:** Expose a CLI entrypoint (`scripts/run_diagnosis.py`) and an evaluation runner (`src/eval/evaluate.py`) to benchmark accuracy, retry recovery, and latency.

Implementation and verification follow these ordered phases:

### Step 1: Project Scaffolding, Environment & PostgreSQL Setup
1. Create project configuration and environment files: `pyproject.toml`, `.env.example`, `docker-compose.yml`, `src/config.py`, and `src/db/connection.py`.
2. Create a Python virtual environment (`python -m venv .venv`) and install dependencies (`psycopg[binary]`, `mcp`, `pydantic`, `chromadb` or `faiss-cpu`, `langchain`, `langgraph`, `langchain-mcp-adapters`, `sqlparse`, `pytest`).
3. Start the local PostgreSQL container (`docker-compose up -d`), configure `.env` with `DATABASE_URL` and LLM API keys, and verify database connectivity via `src/db/connection.py`.

### Step 2: Seed the Database (`seed_db.py`)
1. Write `src/db/seed_db.py` to create the e-commerce tables (`customers`, `orders`, `order_items`, `stg_orders_raw`, `stg_payments`) and inject the 3 failure scenarios (Null Spike, Duplicate Keys, Schema Drift).
2. Run `python -m src.db.seed_db` and verify row counts and injected anomalies using `psql` or a quick Python query check.

### Step 3: Build & Test `mcp_server.py` Standalone (Before LangGraph)
1. Implement `src/mcp_server/guardrails.py` (SQL blocklist, unbounded `DELETE`/`UPDATE` rejection, identifier whitelisting) and `src/mcp_server/mcp_server.py` using `FastMCP`.
2. Verify **zero LangChain imports** exist anywhere in `src/mcp_server/`.
3. Test guardrails and all 4 MCP tools locally before wiring up the AI agent:
   - **Unit Tests (`pytest tests/test_guardrails.py`):** Confirm dangerous statements (`DROP`, `TRUNCATE`, unbounded `DELETE`) are blocked and safe queries pass.
   - **MCP Inspector:** Run `mcp dev src/mcp_server/mcp_server.py` (or `npx @modelcontextprotocol/inspector python src/mcp_server/mcp_server.py`) to interactively invoke all 4 tools in a browser UI.
   - **Python MCP Client / Integration Tests (`pytest tests/test_mcp_tools.py`):** Use `mcp.ClientSession` over `stdio` to call `get_table_schema("orders")`, `profile_null_distribution("orders", "total_amount")`, `run_explain_query(...)`, and `dry_run_fix_sql(...)`, confirming that `dry_run_fix_sql` leaves PostgreSQL unchanged after `ROLLBACK`.

### Step 4: Build the RAG Knowledge Base (`rag_pipeline.py`)
1. Author the 3 historical incident Markdown files (`INC-101_null_customer_id.md`, `INC-102_duplicate_orders.md`, `INC-103_schema_drift_currency.md`), `data_dictionary.json`, and `dbt_rules.md` under `knowledge_base/`.
2. Implement `src/rag/rag_pipeline.py` to chunk, embed, and index documents with `incident_id`, `table_name`, and `error_type` metadata.
3. Verify metadata-filtered retrieval returns the expected runbook for each failure scenario.

### Step 5: Wire Up Custom LangGraph Agent, LangChain MCP Integration & CLI
1. Define `PatchReport`, `EvidenceCitation`, and `AgentState` models in `src/agent/schemas.py`.
2. Implement `src/agent/agent_graph.py`: connect to `mcp_server.py` via `langchain-mcp-adapters` (`stdio`), wire `langchain` LLM calls with structured `Pydantic` output, and build the 5-node `LangGraph` workflow with the conditional retry edge (`max_retries = 3`).
3. Implement `scripts/run_diagnosis.py` as the CLI entrypoint to trigger diagnosis on a target table/alert.
4. Run `pytest tests/test_agent_e2e.py` across all 3 failure scenarios and verify self-correction (e.g., intentionally feeding a column mismatch that triggers a retry and recovers within 3 attempts).

### Step 6: Run Evaluation & Document Results
1. Run `python -m src.eval.evaluate` across all test scenarios (including edge cases and blocked dangerous SQL).
   - Offline deterministic benchmark (`python -m src.eval.evaluate --offline`, 6 scenarios + 7 guardrail probes):
     - **Diagnosis Accuracy:** `100.0%`
     - **First-Attempt Dry-Run Pass Rate:** `83.33%`
     - **Post-Self-Correction Pass Rate:** `100.0%`
     - **Guardrail Block Rate:** `100.0%`
     - **Average Offline End-to-End Latency:** `1.6425s` (`rag_retrieval_sec: 0.4809s`, `mcp_tools_sec: 0.3202s`)
2. Run live Gemini evaluation (`python -m src.eval.evaluate --live`) or CLI diagnosis:
   ```powershell
   python scripts/run_diagnosis.py --alert "Customer spend query fails" --sql "SELECT c.customer_id, c.name FROM customers c JOIN orders o ON c.customer_id = o.customer_id" --error "column c.name does not exist"
   ```

---

## 8. Key Engineering Highlights
- **Agentic AI Engineering:** Built a stateful **LangGraph** self-healing workflow with bounded retry loops and structured **Pydantic** outputs.
- **Model Context Protocol (MCP):** Designed a reusable, framework-agnostic **FastMCP** tool server cleanly decoupled from the orchestration layer.
- **Production Safety & RAG:** Combined metadata-filtered **RAG** runbook retrieval with transactional `BEGIN ... ROLLBACK` SQL dry-runs and AST/rule-based SQL guardrails.
- **Evaluation Mindset:** Measured diagnosis accuracy, first-try vs. self-corrected pass rates, and end-to-end latency.
