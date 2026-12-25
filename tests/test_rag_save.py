"""Unit tests for saving and retrieving database-scoped learned fixes."""

from src.rag.rag_pipeline import RunbookRAGPipeline


def test_save_verified_fix_and_database_scoping(tmp_path):
    kb_dir = tmp_path / "kb"
    persist_dir = tmp_path / "chroma"
    rag = RunbookRAGPipeline(persist_dir=persist_dir, kb_dir=kb_dir)

    res_a = rag.save_verified_fix(
        alert_message="Broken customer spend query",
        verified_sql="SELECT c.customer_id, c.full_name FROM customers c;",
        root_cause="Column is named full_name, not name.",
        error_type="missing_column",
        table_name="customers",
        database_name="pipemedic",
        failing_sql="SELECT c.customer_id, c.name FROM customers c;",
        error_message="column c.name does not exist",
        business_rule="Repair SELECT query only (no table mutations)",
        affected_rows=200,
    )
    assert res_a["saved"] is True
    assert res_a["database_name"] == "pipemedic"
    assert res_a["chunks_added"] >= 1
    from pathlib import Path
    assert "Repair SELECT query only" in Path(res_a["file_path"]).read_text(encoding="utf-8")

    # Matching database retrieves the learned fix
    hits_pipemedic = rag.retrieve(
        query="column c.name does not exist on customers",
        table_name="customers",
        database_name="pipemedic",
        include_global_fallback=True,
        top_k=4,
    )
    assert any(h["incident_id"] == res_a["incident_id"] for h in hits_pipemedic)

    # A different database must NOT retrieve pipemedic-specific fixes
    hits_other = rag.retrieve(
        query="column c.name does not exist on customers",
        table_name="customers",
        database_name="other_warehouse",
        include_global_fallback=True,
        top_k=4,
    )
    assert all(h["incident_id"] != res_a["incident_id"] for h in hits_other)
