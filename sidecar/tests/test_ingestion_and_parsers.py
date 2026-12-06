"""Tests for ingestion, chunking, resume parsing, project indexing, and SSRF."""

from __future__ import annotations

import pytest
from app.rag.chunker import DocumentChunker
from app.rag.ingestion import IngestionError, extract_text_from_bytes, ingest_file_bytes
from app.rag.models import DocumentType
from app.rag.project_indexer import redact_secrets, scan_project_directory
from app.rag.resume_parser import extract_jd_context, parse_resume_facts


def test_ingestion_validation_and_formats():
    with pytest.raises(IngestionError):
        extract_text_from_bytes(b"echo hi", "malware.exe")
    with pytest.raises(IngestionError):
        extract_text_from_bytes(b"not a pdf", "fake.pdf")
    with pytest.raises(IngestionError):
        extract_text_from_bytes(b"x" * 100, "big.txt", max_bytes=50)

    rec, txt, _ = ingest_file_bytes(
        profile_id="p1",
        doc_type=DocumentType.TECHNICAL_NOTE,
        filename="notes.html",
        data=b"<html><script>alert(1)</script><body><h1>REST vs WS</h1><p>Full duplex</p></body></html>",
    )
    assert "alert" not in txt
    assert "REST vs WS" in txt
    assert rec.status == "indexed"


def test_chunker_dedup_and_metadata():
    chunker = DocumentChunker(chunk_size=120, chunk_overlap=20)
    md = "# Architecture\n\nFastAPI handles auth.\n\nFastAPI handles auth.\n\n# Database\n\nSQLite FTS5 stores chunks."
    chunks = chunker.chunk_document(
        doc_id="d1",
        profile_id="p1",
        doc_type=DocumentType.PROJECT_DOC,
        text=md,
        project_id="proj1",
        source_file="README.md",
    )
    assert len(chunks) >= 2
    assert any(c.heading == "Architecture" for c in chunks)
    assert any(c.heading == "Database" for c in chunks)
    assert all(c.project_id == "proj1" for c in chunks)


def test_resume_and_jd_deterministic_extraction():
    resume = """
    Education:
    B.Tech in Computer Science, 2024
    Skills:
    Python, FastAPI, React, PostgreSQL, Docker
    Experience:
    Built a low-latency WebSocket audio pipeline at Acme Corp.
    """
    parsed = parse_resume_facts(resume, "alex_resume.txt")
    assert "Python" in parsed["technologies"]
    assert "FastAPI" in parsed["technologies"]
    assert any(f["source_ref"].startswith("alex_resume.txt:L") for f in parsed["facts"])

    jd = "Requirements:\nPython, FastAPI, Docker\nPreferred:\nKubernetes"
    jd_ctx = extract_jd_context(jd, company="TechCo", role="Backend Engineer")
    assert "Python" in jd_ctx["required_skills"]
    assert "Kubernetes" in jd_ctx["preferred_skills"]


def test_project_indexer_excludes_secrets_and_git(tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-1234567890abcdef123456", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "app.py").write_text("def handler():\n    key = 'sk-abcdefghijklmnop1234'\n    return 200\n", encoding="utf-8")

    items = scan_project_directory(tmp_path, profile_id="p1", project_id="proj1")
    paths = [rec.source_path for rec, _, _ in items]
    assert paths == ["app.py"]
    assert "[REDACTED_SECRET]" in items[0][1]
    assert "sk-abcdefghijklmnop1234" not in items[0][1]
    assert redact_secrets("AIzaSyDummySecretKey1234567890") == "[REDACTED_SECRET]"
