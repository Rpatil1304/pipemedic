"""Metadata-filtered RAG pipeline for SchemaPilot incident runbooks & schemas.

Indexes Markdown incident post-mortems, dbt_rules.md, and per-table entries
from data_dictionary.json into a local persistent ChromaDB collection with
structured metadata (`incident_id`, `table_name`, `error_type`, `source`).
"""

import json
from pathlib import Path
import re
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from src.config import PROJECT_ROOT, get_settings


KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
COLLECTION_NAME = "schemapilot_runbooks"

META_LINE_RE = re.compile(
    r"^-\s+\*\*(incident_id|document_id|table_name|error_type):\*\*\s+`([^`]+)`",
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
    """Extract incident_id, table_name, and error_type tags from Markdown."""
    found = dict(META_LINE_RE.findall(text))
    doc_id = found.get("incident_id") or found.get("document_id") or file_path.stem
    raw_table = found.get("table_name", "all").split()[0].strip().lower()
    error_type = found.get("error_type", "general").strip().lower()
    return {
        "incident_id": doc_id,
        "table_name": raw_table,
        "error_type": error_type,
        "source": str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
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
        include_global_rules: bool = True,
        include_global_fallback: bool = False,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant runbook/schema chunks filtered by metadata.

        When `include_global_fallback` is True and `table_name` is supplied, also
        merges top unfiltered semantic hits so unseen tables can still leverage
        general incident patterns (e.g. null_spike, duplicate_keys, schema_drift).
        """
        collection = self._get_collection()
        if collection.count() == 0:
            self.build_index()
            collection = self._get_collection()

        clauses: list[dict[str, Any]] = []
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
            global_results = collection.query(
                query_texts=[query],
                n_results=n_results,
                where=None,
            )
            seen_ids = {item["id"] for item in formatted}
            for item in self._format_query_results(global_results):
                if item["id"] not in seen_ids:
                    formatted.append(item)
                    seen_ids.add(item["id"])
                if len(formatted) >= top_k:
                    break

        return formatted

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
