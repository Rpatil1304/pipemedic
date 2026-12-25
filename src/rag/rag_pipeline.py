"""Metadata-filtered RAG pipeline for SchemaPilot incident runbooks & schemas.

Indexes Markdown incident post-mortems, dbt_rules.md, and per-table entries
from data_dictionary.json into a local persistent ChromaDB collection with
structured metadata (`incident_id`, `table_name`, `error_type`, `source`).
"""

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from src.config import PROJECT_ROOT, get_current_database_name, get_settings


KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
COLLECTION_NAME = "schemapilot_runbooks"

META_LINE_RE = re.compile(
    r"^-\s+\*\*(incident_id|document_id|database_name|table_name|error_type):\*\*\s+`([^`]+)`",
    re.MULTILINE,
)


def _split_markdown_sections(text: str, max_chars: int = 1200) -> list[str]:
    """Split Markdown by level-2 headings while keeping chunks reasonably sized."""
    sections = re.split(r"(?m)(?=^##\s+)", text.strip())
    chunks: list[str] = []
    header = sections[0].strip() if sections else ""

    for idx, section in enumerate(sections):
        part = section.strip()
        if not part:
            continue
        # Prefix body sections with top-level metadata header for standalone context
        combined = part if idx == 0 else f"{header}\n\n{part}"
        if len(combined) <= max_chars:
            chunks.append(combined)
        else:
            for start in range(0, len(combined), max_chars):
                chunks.append(combined[start : start + max_chars])
    return chunks or [text.strip()]


def _extract_markdown_metadata(text: str, file_path: Path) -> dict[str, str]:
    """Extract incident_id, database_name, table_name, and error_type tags from Markdown."""
    found = dict(META_LINE_RE.findall(text))
    doc_id = found.get("incident_id") or found.get("document_id") or file_path.stem
    db_name = found.get("database_name", "all").strip().lower()
    raw_table = found.get("table_name", "all").split()[0].strip().lower()
    error_type = found.get("error_type", "general").strip().lower()
    try:
        source = str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        source = file_path.name
    return {
        "incident_id": doc_id,
        "database_name": db_name,
        "table_name": raw_table,
        "error_type": error_type,
        "source": source,
    }


def load_knowledge_base_chunks(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
) -> list[dict[str, Any]]:
    """Load and chunk runbooks, dbt rules, and data dictionary into records."""
    records: list[dict[str, Any]] = []

    md_files = sorted(list((kb_dir / "runbooks").glob("*.md")))
    dbt_rules_path = kb_dir / "dbt_rules.md"
    if dbt_rules_path.exists():
        md_files.append(dbt_rules_path)

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        meta = _extract_markdown_metadata(text, md_path)
        for idx, chunk in enumerate(_split_markdown_sections(text)):
            records.append(
                {
                    "id": f"{meta['incident_id']}__chunk_{idx}",
                    "content": chunk,
                    "metadata": meta,
                }
            )

    dict_path = kb_dir / "data_dictionary.json"
    if dict_path.exists() and dict_path.stat().st_size > 0:
        data_dict = json.loads(dict_path.read_text(encoding="utf-8"))
        dict_db = str(data_dict.get("database", "all")).strip().lower() or "all"
        for table_name, table_spec in data_dict.get("tables", {}).items():
            table_doc = json.dumps(
                {"table_name": table_name, **table_spec},
                indent=2,
            )
            records.append(
                {
                    "id": f"SCHEMA__{table_name}",
                    "content": f"Expected schema for table `{table_name}`:\n{table_doc}",
                    "metadata": {
                        "incident_id": f"SCHEMA-{table_name.upper()}",
                        "database_name": dict_db,
                        "table_name": table_name.lower(),
                        "error_type": "schema_drift",
                        "source": "knowledge_base/data_dictionary.json",
                    },
                }
            )

    return records


class RunbookRAGPipeline:
    """ChromaDB-backed RAG pipeline with metadata filtering."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        embedding_function: Any | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir or settings.rag_persist_dir)
        self.kb_dir = Path(kb_dir)
        self.collection_name = collection_name
        self.embedding_function = (
            embedding_function or embedding_functions.DefaultEmbeddingFunction()
        )
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(self, force_rebuild: bool = False) -> int:
        """Index all knowledge base chunks into ChromaDB. Returns chunk count."""
        if force_rebuild:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        collection = self._get_collection()
        if collection.count() > 0 and not force_rebuild:
            return int(collection.count())

        chunks = load_knowledge_base_chunks(self.kb_dir)
        if not chunks:
            return 0

        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["content"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )
        return len(chunks)

    def retrieve(
        self,
        query: str,
        table_name: str | None = None,
        error_type: str | None = None,
        database_name: str | None = None,
        include_global_rules: bool = True,
        include_global_fallback: bool = False,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant runbook/schema chunks filtered by metadata.

        When `database_name` is supplied, limits scoped retrieval to entries
        tagged for that specific database or `"all"`. When `include_global_fallback`
        is True, also merges top unfiltered semantic hits for unseen tables.
        """
        collection = self._get_collection()
        if collection.count() == 0:
            self.build_index()
            collection = self._get_collection()
        elif database_name:
            # Upgrade older indexes that predate the `database_name` metadata tag.
            sample = collection.peek(limit=1)
            metas = sample.get("metadatas") or []
            if metas and "database_name" not in metas[0]:
                self.build_index(force_rebuild=True)
                collection = self._get_collection()

        clauses: list[dict[str, Any]] = []
        if database_name:
            clean_db = database_name.strip().lower()
            clauses.append(
                {"$or": [{"database_name": clean_db}, {"database_name": "all"}]}
            )
        if table_name:
            clean_table = table_name.strip().lower()
            if "." in clean_table:
                clean_table = clean_table.split(".")[-1]
            if clean_table.endswith("_copy"):
                clean_table = clean_table[:-5]
            if include_global_rules:
                clauses.append(
                    {"$or": [{"table_name": clean_table}, {"table_name": "all"}]}
                )
            else:
                clauses.append({"table_name": clean_table})

        if error_type:
            clauses.append({"error_type": error_type.strip().lower()})

        where_filter: dict[str, Any] | None = None
        if len(clauses) == 1:
            where_filter = clauses[0]
        elif len(clauses) > 1:
            where_filter = {"$and": clauses}

        n_results = min(top_k, max(collection.count(), 1))
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
        )

        formatted = self._format_query_results(results)

        if include_global_fallback and where_filter is not None and len(formatted) < top_k:
            global_where = clauses[0] if database_name else None
            global_results = collection.query(
                query_texts=[query],
                n_results=n_results,
                where=global_where,
            )
            seen_ids = {item["id"] for item in formatted}
            for item in self._format_query_results(global_results):
                if item["id"] not in seen_ids:
                    formatted.append(item)
                    seen_ids.add(item["id"])
                if len(formatted) >= top_k:
                    break

        return formatted

    def save_verified_fix(
        self,
        *,
        alert_message: str,
        verified_sql: str,
        root_cause: str,
        error_type: str = "query_fix",
        table_name: str = "all",
        database_name: str | None = None,
        failing_sql: str = "",
        error_message: str = "",
        business_rule: str = "",
        affected_rows: int = 0,
    ) -> dict[str, Any]:
        """Persist a verified fix as a Markdown runbook for `database_name` and index it."""
        clean_db = (database_name or get_current_database_name()).strip().lower()
        clean_table = (table_name or "all").strip().lower()
        if "." in clean_table:
            clean_table = clean_table.split(".")[-1]
        if clean_table.endswith("_copy"):
            clean_table = clean_table[:-5]
        clean_error_type = (error_type or "query_fix").strip().lower()

        runbooks_dir = self.kb_dir / "runbooks"
        runbooks_dir.mkdir(parents=True, exist_ok=True)

        now_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_db = re.sub(r"[^a-z0-9_]+", "_", clean_db)
        safe_tbl = re.sub(r"[^a-z0-9_]+", "_", clean_table)
        incident_id = f"LEARNED-{safe_db.upper()}-{now_tag}"
        file_path = runbooks_dir / f"{safe_db}__{safe_tbl}__{now_tag}.md"

        failing_block = (
            f"\n**Failed SQL:**\n```sql\n{failing_sql.strip()}\n```\n"
            if failing_sql.strip()
            else ""
        )
        error_block = (
            f"- **PostgreSQL Error:** `{error_message.strip()}`\n"
            if error_message.strip()
            else ""
        )
        policy_block = (
            f"- **Business Policy Applied:** {business_rule.strip()}\n"
            if business_rule.strip()
            else ""
        )

        md_content = (
            f"# Learned Incident Fix: {incident_id} — {clean_error_type} on `{clean_table}`\n\n"
            f"- **incident_id:** `{incident_id}`\n"
            f"- **database_name:** `{clean_db}`\n"
            f"- **table_name:** `{clean_table}`\n"
            f"- **error_type:** `{clean_error_type}`\n"
            f"- **dry_run_affected_rows:** `{affected_rows}`\n\n"
            f"## Symptoms\n"
            f"- **Alert:** {alert_message.strip()}\n"
            f"{error_block}"
            f"{policy_block}"
            f"{failing_block}\n"
            f"## Root Cause\n"
            f"{root_cause.strip()}\n\n"
            f"## Verified Fix Pattern\n"
            f"```sql\n{verified_sql.strip()}\n```\n"
        )
        file_path.write_text(md_content, encoding="utf-8")

        meta = _extract_markdown_metadata(md_content, file_path)
        chunks = _split_markdown_sections(md_content)
        ids = [f"{meta['incident_id']}__chunk_{idx}" for idx in range(len(chunks))]
        metadatas = [meta for _ in chunks]

        collection = self._get_collection()
        collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)

        return {
            "saved": True,
            "incident_id": incident_id,
            "database_name": clean_db,
            "table_name": clean_table,
            "file_path": str(file_path),
            "chunks_added": len(chunks),
        }

    @staticmethod
    def _format_query_results(results: dict[str, Any]) -> list[dict[str, Any]]:
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        formatted: list[dict[str, Any]] = []
        for doc_id, content, meta, dist in zip(ids, docs, metas, distances):
            formatted.append(
                {
                    "id": doc_id,
                    "incident_id": meta.get("incident_id", ""),
                    "database_name": meta.get("database_name", "all"),
                    "table_name": meta.get("table_name", ""),
                    "error_type": meta.get("error_type", ""),
                    "source": meta.get("source", ""),
                    "distance": round(float(dist), 4),
                    "content": content,
                }
            )
        return formatted


if __name__ == "__main__":
    rag = RunbookRAGPipeline()
    count = rag.build_index(force_rebuild=True)
    print(f"Indexed {count} knowledge base chunks into {rag.persist_dir}\n")

    test_queries = [
        ("orders", "Today's orders have a high spike of NULL total_amount"),
        ("orders", "Revenue looks doubled due to duplicate external_order_ref rows"),
        ("stg_payments", "amount column is VARCHAR '$49.99' instead of integer cents"),
    ]
    for tbl, q in test_queries:
        hits = rag.retrieve(query=q, table_name=tbl, top_k=2)
        print(f"Query [{tbl}]: {q}")
        for hit in hits:
            print(
                f"  -> {hit['incident_id']} ({hit['error_type']}, dist={hit['distance']}) [{hit['source']}]"
            )
        print()
