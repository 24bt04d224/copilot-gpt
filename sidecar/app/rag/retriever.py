"""Hybrid RRF Retrieval (FTS5 + sqlite-vec), Question-Aware Routing, and Speculative Retrieval.

Attribution:
- SpeculativeRetriever adapted from justQrius/live_interview_agent (MIT, 772ba4e) — speculative.py.
- Lexical scoring & diversity adapted from JWM0203/MeetingCopilot (Apache-2.0, a756ec2) — retrieval.ts.
- NaiveRAG TF fallback adapted from ngoanpv/DeepInterview (Apache-2.0, bd6d136) — backend.py.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import math
import re
import time
from typing import Optional

from app.rag.database import KnowledgeDatabase
from app.rag.embeddings import LocalEmbedder
from app.rag.models import RetrievalResult

_SYNONYMS: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "db": "database",
    "ml": "machine learning",
    "auth": "authentication authorization",
    "pg": "postgres postgresql",
    "mongo": "mongodb",
    "ws": "websocket",
    "ci/cd": "cicd continuous integration deployment",
}

_CATEGORY_DOC_HINTS: dict[str, list[str]] = {
    "Coding": ["source_code", "technical_note", "project_doc"],
    "SystemDesign": ["project_doc", "source_code", "technical_note"],
    "Technical": ["project_doc", "technical_note", "source_code", "resume"],
    "Behavioral": ["resume", "project_doc"],
    "HR": ["resume", "job_description"],
    "FollowUp": ["project_doc", "resume", "source_code", "technical_note"],
    "Clarification": ["project_doc", "resume", "technical_note"],
    "General": [],
}


def expand_query_synonyms(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9+#./-]+", query)
    extra: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _SYNONYMS:
            extra.append(_SYNONYMS[low])
    if not extra:
        return query
    return f"{query} {' '.join(extra)}"


def _naive_tf_score(query_tokens: list[str], text: str) -> float:
    if not query_tokens or not text:
        return 0.0
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return 0.0
    counts = Counter(words)
    score = sum(counts[t] for t in query_tokens if t in counts)
    return score / math.sqrt(len(words))


class HybridRetriever:
    """Combines FTS5 BM25 + sqlite-vec KNN via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, db: KnowledgeDatabase, embedder: Optional[LocalEmbedder] = None, rrf_k: int = 60):
        self.db = db
        self.embedder = embedder
        self.rrf_k = rrf_k

    def retrieve(
        self,
        profile_id: str,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",  # "hybrid", "fts5", "vector"
        doc_types: Optional[list[str]] = None,
        doc_ids: Optional[list[str]] = None,
        min_score: float = 0.005,
        max_per_doc: int = 3,
    ) -> list[RetrievalResult]:
        t0 = time.perf_counter()
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        expanded = expand_query_synonyms(query)

        fts_rows = self.db.search_fts(profile_id, expanded, limit=max(top_k * 3, 12), doc_types=doc_types, doc_ids=doc_ids) if mode in ("hybrid", "fts5") else []

        vec_rows: list[dict] = []
        if mode in ("hybrid", "vector") and self.embedder is not None:
            q_emb = self.embedder.embed_query(query)
            if q_emb is not None:
                vec_rows = self.db.search_vectors(profile_id, q_emb, limit=max(top_k * 3, 12), doc_types=doc_types, doc_ids=doc_ids)

        # Fallback to NaiveRAG TF if both FTS5 and Vector returned empty (e.g. partial token mismatch)
        if not fts_rows and not vec_rows and mode != "vector":
            all_chunks = self.db.list_chunks(profile_id, doc_types=doc_types, doc_ids=doc_ids)
            q_toks = re.findall(r"[a-z0-9]+", expanded.lower())
            scored = []
            for ch in all_chunks:
                sc = _naive_tf_score(q_toks, ch["text"])
                if sc > 0:
                    scored.append((sc, ch))
            scored.sort(key=lambda x: x[0], reverse=True)
            elapsed = round((time.perf_counter() - t0) * 1000, 3)
            return [
                self._to_result(ch, sc, "naive_tf", elapsed)
                for sc, ch in scored[:top_k]
                if sc >= min_score
            ]

        # RRF fusion
        rrf_scores: dict[str, float] = {}
        row_map: dict[str, dict] = {}
        method_tag = "hybrid_rrf" if (fts_rows and vec_rows) else ("fts5" if fts_rows else "vector")

        for rank, row in enumerate(fts_rows, start=1):
            cid = row["chunk_id"]
            row_map[cid] = row
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, row in enumerate(vec_rows, start=1):
            cid = row["chunk_id"]
            row_map[cid] = row
            # Ignore distant vector matches (L2 <= 0.78 on unit vectors ~ cosine >= 0.70)
            if float(row.get("distance", 0.0)) <= 0.78:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        elapsed = round((time.perf_counter() - t0) * 1000, 3)

        # Source diversity + duplicate text suppression
        results: list[RetrievalResult] = []
        per_doc_count: dict[str, int] = {}
        seen_hashes: set[str] = set()
        for cid, score in ranked:
            if score < min_score:
                continue
            row = row_map[cid]
            if row["chunk_hash"] in seen_hashes:
                continue
            did = row["doc_id"]
            if per_doc_count.get(did, 0) >= max_per_doc:
                continue
            seen_hashes.add(row["chunk_hash"])
            per_doc_count[did] = per_doc_count.get(did, 0) + 1
            results.append(self._to_result(row, round(score, 6), method_tag, elapsed))
            if len(results) >= top_k:
                break
        return results

    def _to_result(self, row: dict, score: float, method: str, latency_ms: float) -> RetrievalResult:
        src = row.get("source_file") or row.get("doc_id")
        if row.get("page_number"):
            src = f"{src}#p{row['page_number']}"
        elif row.get("heading"):
            src = f"{src}#{row['heading']}"
        return RetrievalResult(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            profile_id=row["profile_id"],
            project_id=row.get("project_id"),
            text=row["text"],
            source_ref=str(src),
            score=score,
            retrieval_method=method,
            doc_type=row["doc_type"],
            metadata={
                "heading": row.get("heading"),
                "page_number": row.get("page_number"),
                "symbol_name": row.get("symbol_name"),
            },
            latency_ms=latency_ms,
        )


class QuestionAwareRetriever:
    """Uses QuestionClassifier category as a soft routing hint with broad fallback."""

    def __init__(self, hybrid: HybridRetriever):
        self.hybrid = hybrid

    def retrieve_for_question(
        self,
        profile_id: str,
        question: str,
        category: str,
        *,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        hints = _CATEGORY_DOC_HINTS.get(category) or None
        results = self.hybrid.retrieve(profile_id, question, top_k=top_k, doc_types=hints)
        # Soft routing: if hint filter returned too few results, broaden across all profile docs
        if len(results) < 2 and hints:
            broad = self.hybrid.retrieve(profile_id, question, top_k=top_k, doc_types=None)
            seen = {r.chunk_id for r in results}
            for item in broad:
                if item.chunk_id not in seen:
                    results.append(item)
                    if len(results) >= top_k:
                        break
        return results


class SpeculativeRetriever:
    """Optional debounced partial-transcript pre-fetcher that cancels stale tasks."""

    def __init__(self, retriever: HybridRetriever, debounce_s: float = 0.25, enabled: bool = True):
        self.retriever = retriever
        self.debounce_s = debounce_s
        self.enabled = enabled
        self._task: Optional[asyncio.Task] = None
        self._cached_query: str = ""
        self._cached_results: list[RetrievalResult] = []

    def cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None

    def schedule_partial(self, profile_id: str, partial_text: str, *, top_k: int = 5) -> None:
        if not self.enabled or len(partial_text.strip()) < 15:
            return
        norm = partial_text.strip().lower()
        if norm == self._cached_query:
            return
        self.cancel()

        async def _run() -> None:
            await asyncio.sleep(self.debounce_s)
            res = await asyncio.to_thread(self.retriever.retrieve, profile_id, partial_text, top_k=top_k)
            self._cached_query = norm
            self._cached_results = res

        self._task = asyncio.create_task(_run())

    def get_revalidated(self, final_question: str) -> Optional[list[RetrievalResult]]:
        if not self._cached_results or not self._cached_query:
            return None
        final_low = final_question.strip().lower()
        if self._cached_query in final_low or final_low in self._cached_query:
            return self._cached_results
        return None
