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

## 4. Tech Stack (In Simple Language)

| Part of the App | Tool / Library Used | What It Does (Plain English) |
| :--- | :--- | :--- |
| **Core Language** | Python 3.11+ | Runs the backend, AI workflow, database tools, and web UI |
| **Database** | PostgreSQL 15+ (local install or Docker) | Stores the e-commerce tables (`orders`, `customers`, `stg_payments`, etc.) |
| **Database Connector** | `psycopg` (v3) | Connects Python to PostgreSQL to inspect schemas and test SQL inside rollback transactions |
| **Database Tool Server (MCP)** | `mcp` (`FastMCP`) | Gives the AI 8 safe, read/dry-run database tools instead of raw database access |
| **Knowledge Search (RAG)** | `chromadb` + `tokenizers` (`<1.0.0`) + local ONNX MiniLM embeddings | Searches past incident post-mortems, expected schemas, and SQL rules |
| **AI Agent & Models** | `langchain` + `langgraph` + `langchain-mcp-adapters` + `langchain-google-genai` (Gemini) / `langchain-openai` | Lets Gemini (or OpenAI) decide which tools to call, write SQL fixes, and retry up to 3 times if SQL fails |
| **SQL Safety Checker** | `sqlparse` + custom rules | Blocks dangerous queries (`DROP`, `TRUNCATE`, `DELETE` without `WHERE`, writes to production tables) |
| **Structured Output** | `pydantic` (v2) | Forces the final report into a clean, predictable format (`PatchReport`) |
| **Web Interface** | `streamlit` (`>=1.57`) | Provides the browser dashboard (`app.py`) for employees to diagnose issues, browse tables, and run benchmarks |
| **Testing & Benchmarks** | `pytest` + `src/eval/evaluate.py` | Unit tests (26), MCP & end-to-end tests (12), and accuracy/latency/safety scoring |

---

### Required Parameters & Settings (`.env`, Web UI, and CLI)

#### A. Environment File (`.env`)
Copy `.env.example` to `.env` in the project root and set these values:

| Parameter | Required? | Default Value | Plain-English Meaning |
| :--- | :--- | :--- | :--- |
| `DATABASE_URL` | **Required** | `postgresql://postgres:postgres@localhost:5432/pipemedic` | Connection string for your PostgreSQL database (`username:password@host:port/dbname`) |
| `LLM_PROVIDER` | **Required** | `gemini` | Which AI provider to use: `"gemini"` or `"openai"` |
| `LLM_MODEL` | **Required** | `gemini-2.5-flash` | Model name to run (e.g., `gemini-2.5-flash` for Gemini, or `gpt-4o-mini` for OpenAI) |
| `GOOGLE_API_KEY` | **Required** *(if using Gemini)* | — | Your Google Gemini API key (only needed when running live AI diagnosis/benchmarks) |
| `OPENAI_API_KEY` | Optional *(required only if `LLM_PROVIDER=openai`)* | — | Your OpenAI API key if you switch `LLM_PROVIDER` to `openai` |
| `MCP_TRANSPORT` | Optional | `stdio` | How the agent talks to the MCP tool server (`stdio` starts it automatically) |
| `RAG_PERSIST_DIR` | Optional | `.chroma_db` | Folder where the indexed runbook vectors are saved locally |
| `MAX_RETRIES` | Optional | `3` | Maximum number of times the AI can retry fixing broken SQL after a PostgreSQL error |

#### B. Web UI Inputs (`streamlit run app.py`)
When an employee opens the **Diagnose & repair** tab:

| Field | Required? | What to Enter |
| :--- | :--- | :--- |
| **Alert or problem description** | **Required** | Plain-English description of what broke (e.g., *"Today's orders have NULL total_amount"*) |
| **Target table** | Optional | Table name if known (e.g., `orders`, `stg_payments`). Leave blank to let the AI discover tables automatically |
| **Target column** | Optional | Specific column to inspect first (e.g., `total_amount`) |
| **Failing SQL query** | Optional | Paste a broken `SELECT`, `JOIN`, `UPDATE`, or `DELETE` query if you want the AI to repair it |
| **Observed PostgreSQL error** | Optional | Paste the database error message (e.g., `column "amount_cents" does not exist`) |
| **Max retries** | Optional (default `3`) | Slider from `1` to `5` controlling how many self-correction attempts are allowed |

#### C. Command-Line Parameters (`scripts/run_diagnosis.py` & `src/eval/evaluate.py`)
- **Diagnosis CLI (`python scripts/run_diagnosis.py`):**
  - `--alert "..."` (**Required**) — Problem or symptom description
  - `--table orders` (Optional) — Target table name
  - `--column total_amount` (Optional) — Target column name
  - `--sql "SELECT ..."` (Optional) — Broken SQL query to fix
  - `--error "..."` (Optional) — PostgreSQL error text
  - `--max-retries 3` (Optional) — Retry limit override
  - `--json` (Optional) — Output raw JSON only
- **Evaluation CLI (`python -m src.eval.evaluate`):**
  - `--offline` (Optional) — Runs deterministic simulated benchmark (0 AI API calls)
  - `--live` (Optional) — Runs benchmark using your live Gemini/OpenAI key from `.env`

---

## 5. Repository Structure

```text
pipemedic/
├── README.md                        # Project overview, architecture, & step-by-step guide
├── pyproject.toml                   # Dependencies & project configuration
├── requirements.txt                 # Pinned pip requirements (incl. tokenizers<1.0.0 & streamlit)
├── .env.example                     # DB credentials, Gemini/OpenAI API keys, transport config
├── docker-compose.yml               # Local PostgreSQL container setup
├── app.py                           # Streamlit web UI (diagnosis workbench, DB explorer, benchmarks)
├── .streamlit/
│   └── config.toml                  # Custom light/dark theme tokens and sidebar styling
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
│   ├── config.py                    # Settings loader (DB URL, Gemini/OpenAI config, retry limits)
│   ├── db/
│   │   ├── __init__.py
│   │   ├── connection.py            # PostgreSQL connection helper
│   │   └── seed_db.py               # Creates e-commerce tables & injects 3 failure scenarios
│   ├── mcp_server/
│   │   ├── __init__.py
│   │   ├── guardrails.py            # SQL safety checker (blocks DROP, TRUNCATE, unbounded DELETE/UPDATE)
│   │   └── mcp_server.py            # Standalone FastMCP server (8 tools, ZERO LangChain imports)
│   ├── rag/
│   │   ├── __init__.py
│   │   └── rag_pipeline.py          # Chunks, embeds, indexes & hybrid-filters runbooks
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── schemas.py               # Pydantic models (PatchReport, EvidenceCitation, AgentState)
│   │   └── agent_graph.py           # LangGraph tool-calling workflow + MCP + bounded retry loop
│   └── eval/
│       ├── __init__.py
│       └── evaluate.py              # Measures accuracy, 1st-pass vs retry dry-run rate, latency
│
├── tests/
│   ├── test_guardrails.py           # Unit tests for SQL blocker rules & zero-LangChain check (24 tests)
│   ├── test_ui_helpers.py           # Unit tests for UI production-promotion guardrails (2 tests)
│   ├── test_mcp_tools.py            # Integration tests for all 8 MCP tools against Postgres (6 tests)
│   └── test_agent_e2e.py            # End-to-end tool-calling & retry tests (6 tests)
│
└── scripts/
    └── run_diagnosis.py             # CLI entry point (--alert, --table, --column, --sql, --error)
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
**Strict Rule:** **Do NOT import LangChain** anywhere in `src/mcp_server/`. It communicates over standard MCP (`stdio` or `streamable-http`) and exposes **8 compact JSON tools**:

1. **`list_tables(schema_name: str | None = None)`** — Discovers user tables, approximate row counts, and column counts across `public` or all non-system schemas.
2. **`create_table_snapshot(table_name: str)`** — Creates/refreshes `<table_name>_copy` using `LIKE ... INCLUDING CONSTRAINTS INCLUDING INDEXES INCLUDING DEFAULTS` so dry-runs enforce real `NOT NULL`/`UNIQUE`/`CHECK` constraints without touching production.
3. **`get_table_schema(table_name: str)`** — Queries `information_schema.columns`, `pg_constraint`, and `pg_indexes` (supports `schema.table`).
4. **`profile_null_distribution(table_name: str, column_name: str)`** — Returns `row_count`, `null_count`, `null_pct`, `distinct_count`, `duplicate_count`, and `anomaly_flags` (`HIGH_NULL_RATE`, `DUPLICATE_KEYS_DETECTED`).
5. **`sample_column_values(table_name: str, column_name: str, limit: int = 10)`** — Returns top distinct non-null values (truncated to 80 chars, max 20 items) plus `min_value`/`max_value`.
6. **`run_diagnostic_query(sql: str, max_rows: int = 20)`** — Executes a read-only `SELECT` query (`SET TRANSACTION READ ONLY`, `5s` timeout, `<=25` rows) to inspect `JOIN` mismatches, orphan keys, or malformed values.
7. **`run_explain_query(sql: str)`** — Runs `EXPLAIN (FORMAT JSON) <sql>` on read-only `SELECT` queries and flags `Seq Scan` bottlenecks.
8. **`dry_run_fix_sql(sql: str)`** — Enforces SQL guardrails (including `*_copy` target protection for mutations; supports `SELECT`, `INSERT`, `UPDATE`, `DELETE`, `MERGE`, `ALTER`, and `CREATE INDEX` on `*_copy`), executes inside `BEGIN ... ROLLBACK` with `10s` timeout, and returns `affected_rows` or PostgreSQL `sqlstate`/`detail`/`hint` diagnostics.

---

### Component C: Hybrid RAG Runbook Knowledge Base (`src/rag/rag_pipeline.py`)
- **Documents:** Markdown post-mortems (`INC-101`, `INC-102`, `INC-103`), `data_dictionary.json`, and `dbt_rules.md` (**23 chunks** total).
- **Metadata attached to every chunk:** `incident_id`, `table_name`, `error_type`, `source`.
- **Hybrid Retrieval:** Combines metadata-filtered vector search (`table_name` or `"all"`) with `include_global_fallback=True` so even unseen tables (e.g., `customers`) still surface relevant remediation patterns.

---

### Component D: Generalized Tool-Calling LangGraph Agent (`src/agent/agent_graph.py`)
- Connects to `mcp_server.py` dynamically using `langchain-mcp-adapters` (`MultiServerMCPClient` + `load_mcp_tools` over `stdio`) and supports **Gemini (`ChatGoogleGenerativeAI`)** and **OpenAI (`ChatOpenAI`)**.
- Accepts either an anomaly alert (`--alert`, optional `--table`/`--column`) **or** an arbitrary broken SQL query (`--sql`, `--error`).
- **Graph Nodes & Edges:**
  1. `retrieve_runbooks` (Hybrid RAG lookup)
  2. `agent_reason` (`llm.bind_tools(mcp_tools)` decides which MCP tools to invoke)
  3. `execute_mcp_tools` (Executes tool calls over the open MCP session, tracks `dry_run_fix_sql` attempts and `error_history`)
  4. **Conditional Retry Loop:** Continues reasoning/retrying up to `max_retries` (default `3`) when `dry_run_fix_sql` fails, feeding PostgreSQL `sqlstate`/`hint` errors back to the LLM.
  5. `emit_patch_report` (Synthesizes structured Pydantic `PatchReport` grounded in observed tool outputs with `requires_human_approval=True`).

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

### Component F: Streamlit Web UI (`app.py`)
- Styled with [.streamlit/config.toml](.streamlit/config.toml) (dual light/dark theme) and a gradient executive header.
- Provides three workspaces:
  1. **Diagnose & repair:** Quick incident presets, alert/table/SQL/error inputs, live AI diagnosis & rollback dry-run, supporting evidence, latency breakdown, and **Human approval gate** production promotion.
  2. **Database explorer:** Live PostgreSQL table inventory, column null/duplicate health bars, value sampling, and a read-only `SELECT` console.
  3. **Evaluation metrics:** Simulated and live benchmark runner with KPI cards, scenario table, and latency chart.
- Run locally with:
  ```powershell
  streamlit run app.py
  ```

---

## 7. How This Project Is Built (Step-by-Step Build & Verification Plan)

### Build Strategy (Bottom-Up Layering)
The system is constructed bottom-up so each layer can be verified independently before an LLM is connected:
1. **Database & Failure Sandbox:** Stand up local PostgreSQL via Docker and seed realistic e-commerce tables alongside reproducible data anomalies.
2. **Standalone MCP Tool Server (`FastMCP`):** Build `mcp_server.py` and `guardrails.py` with pure `psycopg` and SQL parsing (**zero LangChain imports**), then test every tool directly over `stdio`.
3. **Metadata-Filtered RAG Store:** Author incident post-mortems, `data_dictionary.json`, and `dbt_rules.md`, then embed and index them in `chromadb`/`faiss-cpu` with structured metadata filters.
4. **LangChain + LangGraph Custom Agent:** Use `langchain`, `langchain-google-genai`/`langchain-openai`, and `langchain-mcp-adapters` (`MultiServerMCPClient`) to bind the 8 MCP tools and structured `Pydantic` (`PatchReport`) output into a tool-calling `LangGraph` state machine with a bounded 3-retry self-correction loop.
5. **CLI & Evaluation Harness:** Expose a generalized CLI entrypoint (`scripts/run_diagnosis.py`) and an evaluation runner (`src/eval/evaluate.py`) to benchmark accuracy, retry recovery, and latency.
6. **Streamlit Web UI (`app.py`):** Provide a gradient-styled workbench with an incident & SQL diagnosis workspace, human approval gate, schema explorer, and evaluation dashboard.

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
3. Test guardrails and all 8 MCP tools locally before wiring up the AI agent:
   - **Unit Tests (`pytest tests/test_guardrails.py`):** Confirm dangerous statements (`DROP`, `TRUNCATE`, unbounded `DELETE`) are blocked and safe queries pass.
   - **MCP Inspector:** Run `mcp dev src/mcp_server/mcp_server.py` (or `npx @modelcontextprotocol/inspector python src/mcp_server/mcp_server.py`) to interactively invoke all 8 tools in a browser UI.
   - **Python MCP Client / Integration Tests (`pytest tests/test_mcp_tools.py`):** Use `mcp.ClientSession` over `stdio` to call `list_tables()`, `create_table_snapshot()`, `get_table_schema("orders")`, `profile_null_distribution("orders", "total_amount")`, `sample_column_values()`, `run_diagnostic_query()`, `run_explain_query(...)`, and `dry_run_fix_sql(...)`, confirming that `dry_run_fix_sql` leaves PostgreSQL unchanged after `ROLLBACK`.

### Step 4: Build the RAG Knowledge Base (`rag_pipeline.py`)
1. Author the 3 historical incident Markdown files (`INC-101_null_customer_id.md`, `INC-102_duplicate_orders.md`, `INC-103_schema_drift_currency.md`), `data_dictionary.json`, and `dbt_rules.md` under `knowledge_base/`.
2. Implement `src/rag/rag_pipeline.py` to chunk, embed, and index documents with `incident_id`, `table_name`, and `error_type` metadata.
3. Verify metadata-filtered retrieval returns the expected runbook for each failure scenario.

### Step 5: Wire Up Custom LangGraph Agent, LangChain MCP Integration & CLI
1. Define `PatchReport`, `EvidenceCitation`, and `AgentState` models in `src/agent/schemas.py`.
2. Implement `src/agent/agent_graph.py`: connect to `mcp_server.py` via `langchain-mcp-adapters` (`stdio`), bind the 8 MCP tools to Gemini/OpenAI (`bind_tools`) with structured `Pydantic` (`PatchReport`) output, and enforce the conditional retry edge (`max_retries = 3`).
3. Implement `scripts/run_diagnosis.py` as the CLI entrypoint supporting `--alert`, `--table`, `--column`, `--sql`, and `--error`.
4. Run `pytest tests/test_agent_e2e.py` across the 3 failure scenarios, broken `SELECT`/`JOIN` query repair, self-correction recovery, and retry exhaustion.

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
