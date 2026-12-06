"""Tests for LocalEmbedder, HybridRetriever, QuestionAwareRetriever, SpeculativeRetriever, Memory, and ContextBuilder."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from app.rag.chunker import DocumentChunker
from app.rag.context_builder import ContextBuilder
from app.rag.database import KnowledgeDatabase
from app.rag.embeddings import LocalEmbedder
from app.rag.memory import ConversationMemory
from app.rag.models import DocumentRecord, DocumentType, Profile
from app.rag.retriever import HybridRetriever, QuestionAwareRetriever, SpeculativeRetriever


def test_local_embedder_lexical_fallback_under_memory_pressure(tmp_path):
    embedder = LocalEmbedder(cache_dir=tmp_path / "fastembed")
    with patch("app.rag.embeddings.get_resource_status", return_value={"usable_budget_mb": 200.0}):
        assert embedder.ensure_loaded() is False
        assert embedder.embed_texts(["hello"]) is None
        assert "Lexical-only fallback" in (embedder.disabled_reason or "")


def test_hybrid_retrieval_and_p03_context_contract(tmp_path):
    db = KnowledgeDatabase(tmp_path / "k.db")
    db.upsert_profile(Profile(profile_id="p1", candidate_name="Alex"))
    embedder = LocalEmbedder()  # Uses E:\DevTools\AIModels\fastembed (BAAI/bge-small-en-v1.5)
    chunker = DocumentChunker(chunk_size=400, chunk_overlap=50)

    text = (
        "# PulseAPI Architecture\n\n"
        "PulseAPI is a real-time WebSocket gateway built with FastAPI and Redis pub/sub.\n\n"
        "# Security\n\n"
        "Authentication uses JWT bearer tokens and OAuth2 scopes."
    )
    chunks = chunker.chunk_document(
        doc_id="d1",
        profile_id="p1",
        doc_type=DocumentType.PROJECT_DOC,
        text=text,
        project_id="proj_pulse",
        source_file="README.md",
    )
    vecs = embedder.embed_texts([c.text for c in chunks])
    assert vecs is not None and len(vecs) == len(chunks) and len(vecs[0]) == 384

    db.store_document(
        DocumentRecord(
            doc_id="d1",
            profile_id="p1",
            doc_type=DocumentType.PROJECT_DOC,
            title="PulseAPI README",
            source_path="README.md",
            content_hash="h1",
            project_id="proj_pulse",
        ),
        chunks,
        embeddings=vecs,
        resume_facts=[
            {
                "category": "projects",
                "fact_text": "Built PulseAPI WebSocket gateway with FastAPI and Redis",
                "source_ref": "README.md:L3",
                "claim_origin": "verified_personal_fact",
            }
        ],
    )

    hybrid = HybridRetriever(db, embedder)
    qa = QuestionAwareRetriever(hybrid)
    mem = ConversationMemory(session_id="s1", profile_id="p1", persist_opt_in=False, db=db)
    mem.record_turn("How does PulseAPI handle auth?", "Technical", sources=["README.md#Security"])

    ctx = ContextBuilder(db, qa).build_context(
        profile_id="p1",
        question="What authentication mechanism does PulseAPI use?",
        question_category="Technical",
        memory=mem,
    )
    assert ctx.missing_evidence is False
    assert len(ctx.retrieved_chunks) >= 1
    assert any("JWT" in c["text"] or "Authentication" in c["text"] for c in ctx.retrieved_chunks)
    assert "untrusted reference data" in ctx.untrusted_data_notice.lower()

    # Missing evidence case
    empty_ctx = ContextBuilder(db, qa).build_context(
        profile_id="p1",
        question="Tell me about your Rust kernel driver experience.",
        question_category="Technical",
    )
    assert empty_ctx.missing_evidence is True
    assert len(empty_ctx.missing_information) >= 1
    db.close()


def test_speculative_retriever_cancellation(tmp_path):
    async def _run():
        db = KnowledgeDatabase(tmp_path / "k.db")
        db.upsert_profile(Profile(profile_id="p1", candidate_name="Alex"))
        hybrid = HybridRetriever(db, embedder=None)
        spec = SpeculativeRetriever(hybrid, debounce_s=0.05, enabled=True)
        spec.schedule_partial("p1", "How does PulseAPI handle")
        spec.schedule_partial("p1", "How does PulseAPI handle authentication")
        await asyncio.sleep(0.1)
        spec.cancel()
        db.close()

    asyncio.run(_run())
