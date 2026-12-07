"""Tests for AdaptiveRetriever routing, paraphrases, synonyms, conflicts, and latency."""

from __future__ import annotations

import pytest

from app.rag.adaptive import AdaptiveRetriever
from app.rag.chunker import DocumentChunker
from app.rag.database import KnowledgeDatabase
from app.rag.embeddings import LocalEmbedder
from app.rag.models import DocumentRecord, DocumentType, Profile
from app.rag.retriever import HybridRetriever


def _setup_adaptive(tmp_path) -> tuple[KnowledgeDatabase, AdaptiveRetriever]:
    db = KnowledgeDatabase(tmp_path / "adaptive.db")
    embedder = LocalEmbedder()
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=60)

    db.upsert_profile(Profile(profile_id="profile_alex", candidate_name="Alex"))
    db.upsert_profile(Profile(profile_id="profile_sam", candidate_name="Sam"))

    docs = [
        (
            "alex_resume",
            "profile_alex",
            DocumentType.RESUME,
            "alex_resume.txt",
            None,
            "# Education\nB.Tech Computer Science 2024.\n# Skills\nPython, FastAPI, React, TypeScript, PostgreSQL, Docker, Kubernetes, JWT, OAuth2.\n# Experience\nBackend Intern at CloudScale: built REST and WebSocket microservices.",
        ),
        (
            "alex_pulse",
            "profile_alex",
            DocumentType.PROJECT_DOC,
            "pulse_readme.md",
            "proj_pulse",
            "# PulseAPI\nPulseAPI is a low-latency WebSocket gateway built with FastAPI and Redis pub/sub.\n# Auth\nUses JWT bearer tokens and OAuth2 scopes.",
        ),
        (
            "alex_vault_v1",
            "profile_alex",
            DocumentType.PROJECT_DOC,
            "vault_v1.md",
            "proj_vault",
            "# VectorVault\nVectorVault uses SQLite FTS5 with 384-dim embeddings and RRF.",
        ),
        (
            "alex_vault_v2",
            "profile_alex",
            DocumentType.PROJECT_DOC,
            "vault_v2.md",
            "proj_vault",
            "# VectorVault Update\nVectorVault was later updated to use 768-dim embeddings with BM25.",
        ),
        (
            "sam_ledger",
            "profile_sam",
            DocumentType.PROJECT_DOC,
            "finledger.md",
            "proj_fin",
            "# FinLedger\nDouble-entry accounting service in Rust and PostgreSQL.",
        ),
    ]
    for did, pid, dtype, src, proj, text in docs:
        chunks = chunker.chunk_document(
            doc_id=did, profile_id=pid, doc_type=dtype, text=text, project_id=proj, source_file=src
        )
        vecs = embedder.embed_texts([c.text for c in chunks])
        db.store_document(
            DocumentRecord(
                doc_id=did,
                profile_id=pid,
                doc_type=dtype,
                title=src,
                source_path=src,
                content_hash=did,
                project_id=proj,
            ),
            chunks,
            embeddings=vecs,
        )

    hybrid = HybridRetriever(db, embedder)
    adaptive = AdaptiveRetriever(hybrid)
    return db, adaptive


def test_exact_tech_and_resume_facts_use_fts5_direct_and_avoid_embeddings(tmp_path):
    db, adaptive = _setup_adaptive(tmp_path)
    try:
        res1 = adaptive.retrieve("profile_alex", "PulseAPI WebSocket gateway")
        assert res1.route == "fts5_direct"
        assert res1.embedding_calls_avoided == 1
        assert res1.missing_information is False
        assert any(r.doc_id == "alex_pulse" for r in res1.results)

        res2 = adaptive.retrieve("profile_alex", "What education degree does Alex have?")
        assert res2.route == "fts5_direct"
        assert res2.embedding_calls_avoided == 1
        assert any(r.doc_id == "alex_resume" for r in res2.results)
        assert adaptive.embedding_calls_avoided == 2
        assert res1.latency_ms >= 0.0
    finally:
        db.close()


def test_weak_fts_falls_back_to_hybrid(tmp_path):
    db, adaptive = _setup_adaptive(tmp_path)
    try:
        # Strict threshold forces FTS5 fallback to Hybrid
        strict = AdaptiveRetriever(adaptive.hybrid, fts_min_score=0.99)
        res = strict.retrieve("profile_alex", "PulseAPI real-time messaging")
        assert res.route == "fts5_fallback_hybrid"
        assert res.embedding_calls_avoided == 0
        assert any(r.doc_id == "alex_pulse" for r in res.results)
    finally:
        db.close()


def test_ambiguous_paraphrase_and_synonyms_use_hybrid(tmp_path):
    db, adaptive = _setup_adaptive(tmp_path)
    try:
        paraphrase = adaptive.retrieve("profile_alex", "Tell me about your real-time streaming work")
        assert paraphrase.route == "hybrid"
        assert any(r.doc_id == "alex_resume" for r in paraphrase.results)

        synonym = adaptive.retrieve("profile_alex", "k8s and auth")
        assert len(synonym.results) > 0
        assert any(r.doc_id in ("alex_resume", "alex_pulse") for r in synonym.results)
    finally:
        db.close()


def test_followup_question_uses_conversation_context(tmp_path):
    db, adaptive = _setup_adaptive(tmp_path)
    try:
        history = [
            {"role": "interviewer", "content": "Tell me about PulseAPI."},
            {"role": "candidate", "content": "I built PulseAPI as a WebSocket gateway."},
        ]
        res = adaptive.retrieve(
            "profile_alex",
            "What about auth in that project?",
            conversation_history=history,
        )
        assert res.route == "followup_context"
        assert res.conversation_context_used is True
        assert any(r.doc_id == "alex_pulse" for r in res.results)
    finally:
        db.close()


def test_general_technical_question_threshold_and_unsupported_personal(tmp_path):
    db, adaptive = _setup_adaptive(tmp_path)
    try:
        gen = adaptive.retrieve(
            "profile_alex",
            "Explain how consistent hashing works in distributed caches.",
            category="SystemDesign",
        )
        assert gen.route in ("general_technical_skipped", "general_technical_retrieved")
        assert gen.missing_information is False

        unsupported = adaptive.retrieve(
            "profile_alex",
            "Tell me about your COBOL mainframe banking project.",
        )
        assert unsupported.route == "unsupported_personal"
        assert unsupported.missing_information is True
        assert unsupported.results == []
    finally:
        db.close()


def test_conflicting_documents_and_latency_tracking(tmp_path):
    db, adaptive = _setup_adaptive(tmp_path)
    try:
        res = adaptive.retrieve("profile_alex", "VectorVault embeddings")
        doc_ids = {r.doc_id for r in res.results}
        assert "alex_vault_v1" in doc_ids or "alex_vault_v2" in doc_ids
        assert all(r.profile_id == "profile_alex" for r in res.results)
        assert adaptive.total_queries == 1
        assert len(adaptive.latencies_ms) == 1
        assert adaptive.latencies_ms[0] < 500.0
    finally:
        db.close()
