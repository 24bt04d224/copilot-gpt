"""Grounded Context Package Builder for P03 Multi-AI Answer Generation."""

from __future__ import annotations

from typing import Optional

from app.rag.database import KnowledgeDatabase
from app.rag.memory import ConversationMemory
from app.rag.models import ClaimOrigin, GroundedContextPackage, RetrievalResult
from app.rag.retriever import QuestionAwareRetriever


class ContextBuilder:
    """Assembles a bounded, source-attributed GroundedContextPackage for P03."""

    def __init__(self, db: KnowledgeDatabase, retriever: QuestionAwareRetriever):
        self.db = db
        self.retriever = retriever

    def build_context(
        self,
        *,
        profile_id: str,
        question: str,
        question_category: str,
        memory: Optional[ConversationMemory] = None,
        char_budget: int = 6000,
        top_k: int = 5,
    ) -> GroundedContextPackage:
        results: list[RetrievalResult] = self.retriever.retrieve_for_question(
            profile_id, question, question_category, top_k=top_k
        )
        facts = self.db.list_resume_facts(profile_id)
        jd = self.db.get_latest_job_description(profile_id)

        resume_facts: list[dict] = []
        project_facts: list[dict] = []
        for f in facts[:15]:
            entry = {
                "category": f["category"],
                "text": f["fact_text"],
                "source_ref": f["source_ref"],
                "claim_origin": f["claim_origin"],
            }
            if f["category"] == "projects":
                project_facts.append(entry)
            else:
                resume_facts.append(entry)

        retrieved_chunks: list[dict] = []
        source_refs: list[str] = []
        used_chars = 0
        for r in results:
            if used_chars + len(r.text) > char_budget and retrieved_chunks:
                break
            origin = (
                ClaimOrigin.SOURCE_CODE_EVIDENCE.value
                if r.doc_type == "source_code"
                else ClaimOrigin.VERIFIED_PERSONAL_FACT.value
            )
            retrieved_chunks.append(
                {
                    "chunk_id": r.chunk_id,
                    "doc_id": r.doc_id,
                    "project_id": r.project_id,
                    "doc_type": r.doc_type,
                    "text": r.text,
                    "source_ref": r.source_ref,
                    "score": r.score,
                    "retrieval_method": r.retrieval_method,
                    "claim_origin": origin,
                }
            )
            if r.source_ref not in source_refs:
                source_refs.append(r.source_ref)
            used_chars += len(r.text)

        missing_info: list[str] = []
        if not retrieved_chunks:
            missing_info.append("No matching personal, project, or technical chunks found in local knowledge base.")
        if question_category in ("HR", "Behavioral") and not resume_facts:
            missing_info.append("No structured resume facts found for this profile.")
        if not jd:
            missing_info.append("No job description configured for target role alignment.")

        avg_rel = round(sum(r.score for r in results) / len(results), 4) if results else 0.0
        conv_ctx = memory.get_recent_turns() if memory else []

        return GroundedContextPackage(
            question=question,
            question_category=question_category,
            profile_id=profile_id,
            conversation_context=conv_ctx,
            resume_facts=resume_facts[:8],
            project_facts=project_facts[:8],
            job_description_context=jd["extracted"] if jd else {},
            retrieved_chunks=retrieved_chunks,
            source_references=source_refs,
            context_relevance=avg_rel,
            missing_information=missing_info,
            missing_evidence=len(retrieved_chunks) == 0,
            char_budget=char_budget,
            used_chars=used_chars,
        )
