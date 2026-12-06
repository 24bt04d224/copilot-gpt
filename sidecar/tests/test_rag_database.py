"""Tests for KnowledgeDatabase (SQLite + FTS5 + sqlite-vec + profile isolation)."""

from __future__ import annotations

import numpy as np
from app.rag.database import KnowledgeDatabase, build_safe_fts_query
from app.rag.models import ChunkRecord, DocumentRecord, DocumentType, Profile


def _unit_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=384).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def test_schema_migrations_and_integrity(tmp_path):
    db = KnowledgeDatabase(tmp_path / "k.db")
    assert db.integrity_check() is True
    p = Profile(profile_id="p1", candidate_name="Alex", technical_skills=["Python", "FastAPI"])
    db.upsert_profile(p)
    loaded = db.get_profile("p1")
    assert loaded is not None and loaded.candidate_name == "Alex"
    db.close()


def test_fts5_special_characters_and_sql_injection(tmp_path):
    db = KnowledgeDatabase(tmp_path / "k.db")
    db.upsert_profile(Profile(profile_id="p1", candidate_name="Alex"))
    doc = DocumentRecord(
        doc_id="d1",
        profile_id="p1",
        doc_type=DocumentType.RESUME,
        title="Resume",
        source_path="resume.pdf",
        content_hash="h1",
    )
    chunks = [
        ChunkRecord(
            chunk_id="c1",
            doc_id="d1",
            profile_id="p1",
            doc_type="resume",
            text="Built high-throughput services in C++, C#, and Node.js with AWS EC2 and Docker.",
            chunk_hash="ch1",
            chunk_index=0,
            heading="Skills",
        )
    ]
    db.store_document(doc, chunks, embeddings=[_unit_vec(1)])

    for q in ["C++", "C#", "Node.js", "AWS EC2", "'; DROP TABLE chunks; --", 'OR "AND" NOT']:
        assert isinstance(build_safe_fts_query(q), str)
        res = db.search_fts("p1", q)
        if q in ("C++", "C#", "Node.js", "AWS EC2"):
            assert len(res) == 1
    assert db.integrity_check() is True
    db.close()


def test_atomic_replace_delete_and_profile_isolation(tmp_path):
    db = KnowledgeDatabase(tmp_path / "k.db")
    db.upsert_profile(Profile(profile_id="p1", candidate_name="Alex"))
    db.upsert_profile(Profile(profile_id="p2", candidate_name="Sam"))

    v1 = _unit_vec(10)
    v2 = _unit_vec(20)
    db.store_document(
        DocumentRecord(doc_id="d1", profile_id="p1", doc_type=DocumentType.PROJECT_DOC, title="P1", source_path="a.md", content_hash="h1"),
        [ChunkRecord(chunk_id="c1", doc_id="d1", profile_id="p1", doc_type="project_doc", text="PulseAPI uses MongoDB", chunk_hash="ch1", chunk_index=0)],
        embeddings=[v1],
    )
    db.store_document(
        DocumentRecord(doc_id="d2", profile_id="p2", doc_type=DocumentType.PROJECT_DOC, title="P2", source_path="b.md", content_hash="h2"),
        [ChunkRecord(chunk_id="c2", doc_id="d2", profile_id="p2", doc_type="project_doc", text="FinLedger uses PostgreSQL", chunk_hash="ch2", chunk_index=0)],
        embeddings=[v2],
    )

    # Profile isolation
    assert [r["chunk_id"] for r in db.search_fts("p1", "FinLedger")] == []
    assert [r["chunk_id"] for r in db.search_vectors("p1", v2)] == ["c1"]

    # Atomic replace
    db.store_document(
        DocumentRecord(doc_id="d1", profile_id="p1", doc_type=DocumentType.PROJECT_DOC, title="P1v2", source_path="a.md", content_hash="h1b"),
        [ChunkRecord(chunk_id="c1b", doc_id="d1", profile_id="p1", doc_type="project_doc", text="PulseAPI migrated to Redis", chunk_hash="ch1b", chunk_index=0)],
        embeddings=[v1],
    )
    assert db.search_fts("p1", "MongoDB") == []
    assert len(db.search_fts("p1", "Redis")) == 1

    # Delete removes chunks, FTS, and vectors
    assert db.delete_document("p1", "d1") is True
    assert db.search_fts("p1", "Redis") == []
    assert db.search_vectors("p1", v1) == []
    db.close()
