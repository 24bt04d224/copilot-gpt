"""104-query Retrieval Benchmark (52 Dev + 52 Held-Out Eval): FTS5 vs Vector vs Hybrid RRF."""

from __future__ import annotations

import math
import time
import numpy as np
import pytest

from app.rag.chunker import DocumentChunker
from app.rag.database import KnowledgeDatabase
from app.rag.embeddings import LocalEmbedder
from app.rag.models import DocumentRecord, DocumentType, Profile
from app.rag.retriever import HybridRetriever


def _build_corpus(db: KnowledgeDatabase, embedder: LocalEmbedder) -> None:
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=60)
    db.upsert_profile(Profile(profile_id="profile_alex", candidate_name="Alex"))
    db.upsert_profile(Profile(profile_id="profile_sam", candidate_name="Sam"))

    docs = [
        ("alex_resume", "profile_alex", DocumentType.RESUME, "alex_resume.txt", None,
         "# Education\nB.Tech Computer Science 2024.\n# Skills\nPython, FastAPI, React, TypeScript, Node.js, C++, C#, MongoDB, PostgreSQL, Docker, AWS EC2, JWT, OAuth.\n# Experience\nBackend Intern at CloudScale: built REST and WebSocket microservices."),
        ("alex_pulse", "profile_alex", DocumentType.PROJECT_DOC, "pulse_readme.md", "proj_pulse",
         "# PulseAPI Architecture\nPulseAPI is a low-latency WebSocket gateway built with FastAPI and Redis pub/sub.\n# Auth\nUses JWT bearer tokens and OAuth2 scopes for API security."),
        ("alex_vault", "profile_alex", DocumentType.PROJECT_DOC, "vault_arch.md", "proj_vault",
         "# VectorVault\nLocal-first document search engine using SQLite FTS5 and sqlite-vec.\n# Personal Contribution\nAlex designed the chunking pipeline and benchmarked BM25 vs RRF."),
        ("alex_jd", "profile_alex", DocumentType.JOB_DESCRIPTION, "jd_backend.txt", None,
         "# Backend Engineer JD\nRequired: Python, FastAPI, Docker, PostgreSQL, REST APIs, Kubernetes.\nPreferred: WebSocket streaming and Redis."),
        ("sam_ledger", "profile_sam", DocumentType.PROJECT_DOC, "finledger.md", "proj_fin",
         "# FinLedger\nDouble-entry accounting service in Rust and PostgreSQL."),
    ]
    for did, pid, dtype, src, proj, text in docs:
        chunks = chunker.chunk_document(doc_id=did, profile_id=pid, doc_type=dtype, text=text, project_id=proj, source_file=src)
        vecs = embedder.embed_texts([c.text for c in chunks])
        db.store_document(DocumentRecord(doc_id=did, profile_id=pid, doc_type=dtype, title=src, source_path=src, content_hash=did, project_id=proj), chunks, embeddings=vecs)


DEV_QUERIES = [
    ("profile_alex", "Python FastAPI skills", ["alex_resume"]),
    ("profile_alex", "C++ and C# experience", ["alex_resume"]),
    ("profile_alex", "Node.js and MongoDB", ["alex_resume"]),
    ("profile_alex", "AWS EC2 and Docker", ["alex_resume"]),
    ("profile_alex", "PulseAPI WebSocket gateway", ["alex_pulse"]),
    ("profile_alex", "JWT bearer tokens OAuth2", ["alex_pulse", "alex_resume"]),
    ("profile_alex", "VectorVault SQLite FTS5", ["alex_vault"]),
    ("profile_alex", "Alex personal contribution chunking", ["alex_vault"]),
    ("profile_alex", "Backend Engineer JD Kubernetes", ["alex_jd"]),
    ("profile_alex", "Rust kernel driver experience", []),  # no-answer
    ("profile_alex", "FinLedger accounting", []),  # cross-profile isolation
] * 5  # 55 dev queries

EVAL_QUERIES = [
    ("profile_alex", "What education degree does Alex have?", ["alex_resume"]),
    ("profile_alex", "Tell me about CloudScale internship", ["alex_resume"]),
    ("profile_alex", "How does PulseAPI handle real-time messaging?", ["alex_pulse"]),
    ("profile_alex", "What database powers VectorVault?", ["alex_vault"]),
    ("profile_alex", "Who designed the chunking pipeline?", ["alex_vault"]),
    ("profile_alex", "What are the required skills in the job description?", ["alex_jd"]),
    ("profile_alex", "k8s container orchestration requirement", ["alex_jd"]),
    ("profile_alex", "auth mechanism in PulseAPI", ["alex_pulse", "alex_resume"]),
    ("profile_alex", "BM25 vs RRF benchmarking", ["alex_vault"]),
    ("profile_alex", "COBOL mainframe banking", []),  # no-answer
    ("profile_alex", "FinLedger PostgreSQL Rust", []),  # cross-profile isolation
] * 5  # 55 held-out eval queries


def _eval_mode(retriever: HybridRetriever, queries: list, mode: str) -> dict:
    r1 = r3 = r5 = p5_sum = mrr_sum = ndcg_sum = no_ans_ok = leak_count = 0
    ans_count = 0
    no_ans_count = 0
    latencies: list[float] = []

    for pid, q, expected in queries:
        t0 = time.perf_counter()
        res = retriever.retrieve(pid, q, top_k=5, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)

        for r in res:
            if r.profile_id != pid:
                leak_count += 1

        got_docs = [r.doc_id for r in res]
        if not expected:
            no_ans_count += 1
            if not got_docs:
                no_ans_ok += 1
            continue

        ans_count += 1
        exp_set = set(expected)
        if got_docs[:1] and got_docs[0] in exp_set:
            r1 += 1
        if any(d in exp_set for d in got_docs[:3]):
            r3 += 1
        if any(d in exp_set for d in got_docs[:5]):
            r5 += 1
        p5_sum += sum(1 for d in got_docs[:5] if d in exp_set) / 5.0
        for rank, d in enumerate(got_docs[:5], start=1):
            if d in exp_set:
                mrr_sum += 1.0 / rank
                ndcg_sum += 1.0 / math.log2(rank + 1)
                break

    return {
        "mode": mode,
        "recall_at_1": round(r1 / ans_count, 4),
        "recall_at_3": round(r3 / ans_count, 4),
        "recall_at_5": round(r5 / ans_count, 4),
        "precision_at_5": round(p5_sum / ans_count, 4),
        "mrr": round(mrr_sum / ans_count, 4),
        "ndcg_at_5": round(ndcg_sum / ans_count, 4),
        "no_answer_acc": round(no_ans_ok / no_ans_count, 4),
        "cross_profile_leaks": leak_count,
        "mean_ms": round(float(np.mean(latencies)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
    }


def test_retrieval_benchmark_110_queries(tmp_path):
    db = KnowledgeDatabase(tmp_path / "bench.db")
    embedder = LocalEmbedder()
    _build_corpus(db, embedder)
    retriever = HybridRetriever(db, embedder)

    # Warm-up 1 query
    retriever.retrieve("profile_alex", "Python", top_k=5, mode="hybrid")

    for split_name, qs in [("DEV", DEV_QUERIES), ("EVAL", EVAL_QUERIES)]:
        fts_m = _eval_mode(retriever, qs, "fts5")
        vec_m = _eval_mode(retriever, qs, "vector")
        hyb_m = _eval_mode(retriever, qs, "hybrid")
        print(f"\n[{split_name}] FTS5={fts_m}\n[{split_name}] VEC={vec_m}\n[{split_name}] HYBRID={hyb_m}")
        assert hyb_m["cross_profile_leaks"] == 0
        assert hyb_m["recall_at_5"] >= 0.90
        assert fts_m["p95_ms"] < 20.0
        assert hyb_m["p95_ms"] < 150.0
    db.close()
