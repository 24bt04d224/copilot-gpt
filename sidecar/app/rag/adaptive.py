"""Adaptive RAG Router wrapping HybridRetriever.

Routes queries based on question classification, lexical/technical specificity,
and conversation context to avoid unnecessary embedding calls while preserving
recall on paraphrases, synonyms, and follow-up questions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
import time
from typing import Optional

from app.classification.question_classifier import QuestionClassifier
from app.rag.models import RetrievalResult
from app.rag.retriever import HybridRetriever


_EXACT_TECH_RE = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9]*|C\+\+|C#|Node\.js|OAuth2|sqlite-vec)\b"
)
_RESUME_FACT_RE = re.compile(
    r"\b(?:education|degree|university|college|gpa|skills?|internship|experience|company|employer|worked\s+at|certifications?)\b",
    re.IGNORECASE,
)
_PERSONAL_QUERY_RE = re.compile(
    r"\b(?:your|you|yours|resume|cv|experience|project|projects|worked|built|designed|internship|education|degree|skills?|certifications?|company)\b",
    re.IGNORECASE,
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:what\s+about|how\s+about|why\s+did\s+you|and\s+that|tell\s+me\s+more|elaborate|in\s+that\s+project|that\s+one|there)\b",
    re.IGNORECASE,
)


@dataclass
class AdaptiveRetrievalResponse:
    """Structured response from AdaptiveRetriever including routing & telemetry."""

    results: list[RetrievalResult]
    route: str
    missing_information: bool
    embedding_calls_avoided: int
    latency_ms: float
    category: str
    conversation_context_used: bool = False


class AdaptiveRetriever:
    """Routes queries between FTS5-first, Hybrid RRF, Follow-up, General, and Unsupported paths."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        *,
        fts_min_score: float = 0.015,
        fts_min_hits: int = 1,
        general_min_score: float = 0.025,
    ):
        self.hybrid = hybrid
        self.fts_min_score = fts_min_score
        self.fts_min_hits = fts_min_hits
        self.general_min_score = general_min_score

        self.total_queries: int = 0
        self.embedding_calls_avoided: int = 0
        self.embedding_calls_made: int = 0
        self.latencies_ms: list[float] = []
        self.route_counts: Counter[str] = Counter()

    def _record(self, route: str, avoided: int, latency_ms: float) -> None:
        self.total_queries += 1
        self.embedding_calls_avoided += avoided
        self.embedding_calls_made += 1 - avoided
        self.latencies_ms.append(latency_ms)
        self.route_counts[route] += 1

    @staticmethod
    def _is_exact_or_resume_fact(query: str) -> bool:
        return bool(_EXACT_TECH_RE.search(query) or _RESUME_FACT_RE.search(query))

    @staticmethod
    def _is_personal_query(query: str, category: str) -> bool:
        if category in ("Behavioral", "HR"):
            return True
        return bool(_PERSONAL_QUERY_RE.search(query))

    @staticmethod
    def _is_followup(query: str, category: str, conversation_history: Optional[list[dict[str, str]]]) -> bool:
        if not conversation_history:
            return False
        if category == "FollowUp":
            return True
        return bool(_FOLLOWUP_RE.search(query))

    @staticmethod
    def _augment_with_history(query: str, conversation_history: list[dict[str, str]]) -> str:
        recent = [
            turn.get("content", "").strip()
            for turn in conversation_history[-2:]
            if turn.get("content", "").strip()
        ]
        if not recent:
            return query
        return f"{' '.join(recent)} {query}"

    def retrieve(
        self,
        profile_id: str,
        query: str,
        *,
        top_k: int = 5,
        category: Optional[str] = None,
        conversation_history: Optional[list[dict[str, str]]] = None,
        doc_types: Optional[list[str]] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> AdaptiveRetrievalResponse:
        t0 = time.perf_counter()
        resolved_cat = category or QuestionClassifier.classify(query).category.value

        # 1. Follow-up questions -> conversation context + hybrid retrieval
        if conversation_history and self._is_followup(query, resolved_cat, conversation_history):
            augmented = self._augment_with_history(query, conversation_history)
            res = self.hybrid.retrieve(profile_id, augmented, top_k=top_k, mode="hybrid", doc_types=doc_types, doc_ids=doc_ids)
            elapsed = round((time.perf_counter() - t0) * 1000, 3)
            self._record("followup_context", 0, elapsed)
            return AdaptiveRetrievalResponse(
                results=res,
                route="followup_context",
                missing_information=len(res) == 0,
                embedding_calls_avoided=0,
                latency_ms=elapsed,
                category=resolved_cat,
                conversation_context_used=True,
            )

        # 2. Exact technical terminology, project names, or direct resume facts -> FTS5 first
        if self._is_exact_or_resume_fact(query):
            fts_res = self.hybrid.retrieve(profile_id, query, top_k=top_k, mode="fts5", doc_types=doc_types, doc_ids=doc_ids)
            if len(fts_res) >= self.fts_min_hits and fts_res[0].score >= self.fts_min_score:
                elapsed = round((time.perf_counter() - t0) * 1000, 3)
                self._record("fts5_direct", 1, elapsed)
                return AdaptiveRetrievalResponse(
                    results=fts_res,
                    route="fts5_direct",
                    missing_information=False,
                    embedding_calls_avoided=1,
                    latency_ms=elapsed,
                    category=resolved_cat,
                )

            # Weak keyword relevance -> fall back to Hybrid retrieval
            hyb_res = self.hybrid.retrieve(profile_id, query, top_k=top_k, mode="hybrid", doc_types=doc_types, doc_ids=doc_ids)
            elapsed = round((time.perf_counter() - t0) * 1000, 3)
            missing = len(hyb_res) == 0 and self._is_personal_query(query, resolved_cat)
            route = "unsupported_personal" if missing else "fts5_fallback_hybrid"
            self._record(route, 0, elapsed)
            return AdaptiveRetrievalResponse(
                results=hyb_res,
                route=route,
                missing_information=missing,
                embedding_calls_avoided=0,
                latency_ms=elapsed,
                category=resolved_cat,
            )

        # 3. General technical questions -> retrieve personal context only when relevant
        if resolved_cat in ("Technical", "Coding", "SystemDesign") and not self._is_personal_query(query, resolved_cat):
            hyb_res = self.hybrid.retrieve(profile_id, query, top_k=top_k, mode="hybrid", doc_types=doc_types, doc_ids=doc_ids)
            relevant = [r for r in hyb_res if r.score >= self.general_min_score]
            elapsed = round((time.perf_counter() - t0) * 1000, 3)
            route = "general_technical_retrieved" if relevant else "general_technical_skipped"
            self._record(route, 0, elapsed)
            return AdaptiveRetrievalResponse(
                results=relevant,
                route=route,
                missing_information=False,
                embedding_calls_avoided=0,
                latency_ms=elapsed,
                category=resolved_cat,
            )

        # 4. Ambiguous / paraphrased / personal questions -> Hybrid retrieval
        hyb_res = self.hybrid.retrieve(profile_id, query, top_k=top_k, mode="hybrid", doc_types=doc_types)
        elapsed = round((time.perf_counter() - t0) * 1000, 3)
        if not hyb_res and self._is_personal_query(query, resolved_cat):
            self._record("unsupported_personal", 0, elapsed)
            return AdaptiveRetrievalResponse(
                results=[],
                route="unsupported_personal",
                missing_information=True,
                embedding_calls_avoided=0,
                latency_ms=elapsed,
                category=resolved_cat,
            )

        self._record("hybrid", 0, elapsed)
        return AdaptiveRetrievalResponse(
            results=hyb_res,
            route="hybrid",
            missing_information=False,
            embedding_calls_avoided=0,
            latency_ms=elapsed,
            category=resolved_cat,
        )
