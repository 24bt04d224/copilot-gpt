"""FastAPI router for P03 answer generation, streaming, credential sync, quota, and cache."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.rag.adaptive import AdaptiveRetriever
from app.rag.database import KnowledgeDatabase
from app.rag.embeddings import LocalEmbedder
from app.rag.retriever import HybridRetriever
from .cerebras import CerebrasProvider
from .gemini import GeminiProvider
from .groq import GroqProvider
from .models import AnswerLength, AnswerMode, LLMRequest, ProviderError
from .openai_compat import OpenAICompatProvider
from .pipeline import AnswerPipeline

router = APIRouter(prefix="/api/answer", tags=["answer"])

_providers = {
    "groq": GroqProvider(),
    "cerebras": CerebrasProvider(),
    "gemini": GeminiProvider(),
    "openai_compat": OpenAICompatProvider(),
}
_pipeline = AnswerPipeline(providers=_providers)

_rag_db: KnowledgeDatabase | None = None
_rag_embedder: LocalEmbedder | None = None
_adaptive_retriever: AdaptiveRetriever | None = None

_LLM_PROVIDER_MAP = {
    "groq": "groq",
    "cerebras": "cerebras",
    "gemini": "gemini",
    "openai": "openai_compat",
    "openai_compat": "openai_compat",
}


def get_pipeline() -> AnswerPipeline:
    return _pipeline


def sync_llm_credentials(credentials: dict[str, str], *, replace: bool = True) -> None:
    """Propagate in-memory credentials from Credential Manager sync to LLM providers."""
    normalized: dict[str, str] = {}
    for raw_name, raw_key in credentials.items():
        if not isinstance(raw_name, str) or not isinstance(raw_key, str):
            continue
        mapped = _LLM_PROVIDER_MAP.get(raw_name.strip().lower())
        cleaned = raw_key.strip()
        if mapped and cleaned:
            normalized[mapped] = cleaned

    for pid, prov in _providers.items():
        if pid in normalized:
            prov.set_api_key(normalized[pid])
        elif replace:
            prov.set_api_key(None)


def remove_llm_credential(provider: str) -> None:
    mapped = _LLM_PROVIDER_MAP.get(provider.strip().lower())
    if mapped and mapped in _providers:
        _providers[mapped].set_api_key(None)


def clear_llm_credentials() -> None:
    for prov in _providers.values():
        prov.set_api_key(None)


def _get_adaptive_retriever() -> AdaptiveRetriever:
    global _rag_db, _rag_embedder, _adaptive_retriever
    if _adaptive_retriever is None:
        _rag_db = KnowledgeDatabase()
        _rag_embedder = LocalEmbedder()
        _adaptive_retriever = AdaptiveRetriever(HybridRetriever(_rag_db, _rag_embedder))
    return _adaptive_retriever


class GenerateRequest(BaseModel):
    session_id: str = "default"
    question: str
    mode: AnswerMode = AnswerMode.GENERAL
    length: AnswerLength = AnswerLength.STANDARD
    profile_id: str | None = None
    doc_ids: list[str] | None = None
    preferred_provider: str | None = None
    personal_context: str = ""
    conversation_context: str = ""
    missing_information: bool = False


class PreferencesRequest(BaseModel):
    cerebras_enabled: bool | None = None
    gemini_personal_data_approved: bool | None = None


def _resolve_rag_context(req: GenerateRequest) -> tuple[str, list[dict[str, Any]], float, bool]:
    if req.personal_context.strip() or not req.profile_id:
        return req.personal_context, [], 0.0, req.missing_information
    if req.doc_ids is not None and len(req.doc_ids) == 0:
        return "", [], 0.0, req.missing_information
    try:
        retriever = _get_adaptive_retriever()
        docs = _rag_db.list_documents(req.profile_id)
        if req.doc_ids is not None:
            allowed = set(req.doc_ids)
            target_docs = [d for d in docs if d.doc_id in allowed]
        else:
            target_docs = docs
        target_ids = [d.doc_id for d in target_docs]

        res = retriever.retrieve(
            req.profile_id,
            req.question,
            top_k=max(4, len(target_ids) * 2),
            doc_ids=target_ids if req.doc_ids is not None else None,
        )
        results: list[Any] = []
        seen_cids: set[str] = set()

        # Put resume chunks first so candidate skills, experience, and projects
        # are never truncated by large project documents.
        for doc in target_docs:
            if doc.doc_type.value == "resume":
                raw_chunks = _rag_db.list_chunks(req.profile_id, doc_ids=[doc.doc_id])
                for ch in raw_chunks[:25]:
                    cid = ch["chunk_id"]
                    if cid in seen_cids:
                        continue
                    seen_cids.add(cid)
                    src = ch.get("source_file") or doc.source_path or doc.doc_id
                    if ch.get("page_number"):
                        src = f"{src}#p{ch['page_number']}"
                    item = retriever.hybrid._to_result(ch, 0.01, "resume_full", 0.0)
                    item.source_ref = src
                    results.append(item)

        for item in res.results:
            if item.chunk_id not in seen_cids:
                seen_cids.add(item.chunk_id)
                results.append(item)

        covered_docs = {r.doc_id for r in results}
        for doc in target_docs:
            if doc.doc_type.value == "resume" or doc.doc_id in covered_docs:
                continue
            per_doc = retriever.hybrid.retrieve(
                req.profile_id,
                req.question,
                top_k=2,
                mode="hybrid",
                doc_ids=[doc.doc_id],
                min_score=0.0,
                max_per_doc=2,
            )
            if not per_doc:
                raw_chunks = _rag_db.list_chunks(req.profile_id, doc_ids=[doc.doc_id])
                for ch in raw_chunks[:2]:
                    src = ch.get("source_file") or doc.source_path or doc.doc_id
                    if ch.get("page_number"):
                        src = f"{src}#p{ch['page_number']}"
                    per_doc.append(
                        retriever.hybrid._to_result(ch, 0.001, "doc_summary", 0.0)
                    )
                    per_doc[-1].source_ref = src
            for item in per_doc:
                if item.chunk_id not in seen_cids:
                    seen_cids.add(item.chunk_id)
                    results.append(item)

        chunks_text = "\n\n".join(
            f"[{r.source_ref}] {r.text}" for r in results
        )
        sources = [
            {
                "title": r.source_ref,
                "source": r.retrieval_method,
                "snippet": r.text[:160],
                "score": round(r.score, 4),
            }
            for r in results
        ]
        missing = req.missing_information or (res.missing_information and len(results) == 0)
        return chunks_text, sources, res.latency_ms, missing
    except Exception:
        return req.personal_context, [], 0.0, req.missing_information


@router.get("/providers")
async def list_providers() -> dict[str, Any]:
    return {
        "providers": [p.health_status() for p in _providers.values()],
        "quota": {pid: _pipeline.quota.snapshot(pid) for pid in _providers},
        "cache": _pipeline.cache.stats(),
        "preferences": {
            "cerebras_enabled": _pipeline.router.cerebras_enabled,
            "gemini_personal_data_approved": _pipeline.router.gemini_personal_data_approved,
        },
    }


@router.post("/preferences")
async def update_preferences(req: PreferencesRequest) -> dict[str, bool]:
    if req.cerebras_enabled is not None:
        _pipeline.router.cerebras_enabled = req.cerebras_enabled
    if req.gemini_personal_data_approved is not None:
        _pipeline.router.gemini_personal_data_approved = req.gemini_personal_data_approved
    return {
        "cerebras_enabled": _pipeline.router.cerebras_enabled,
        "gemini_personal_data_approved": _pipeline.router.gemini_personal_data_approved,
    }


@router.post("/test/{provider}")
async def test_provider_connection(provider: str) -> dict[str, Any]:
    mapped = _LLM_PROVIDER_MAP.get(provider.strip().lower(), provider.strip().lower())
    prov = _providers.get(mapped)
    if prov is None:
        raise HTTPException(status_code=404, detail=f"Unknown LLM provider: {provider}")
    if not prov.is_configured:
        raise HTTPException(status_code=400, detail=f"{mapped} API key is not configured")
    try:
        resp = await prov.generate(
            LLMRequest(
                session_id="conn-test",
                question_id="conn-test",
                answer_id="conn-test",
                question="Reply with OK",
                system_prompt="Reply strictly with the single word OK.",
                user_prompt="Reply strictly with OK.",
                max_tokens=8,
                temperature=0.0,
                timeout_s=10.0,
            )
        )
        return {
            "ok": True,
            "provider": mapped,
            "model": resp.model,
            "ttft_ms": round(resp.ttft_ms or 0.0, 2),
            "total_ms": round(resp.total_ms, 2),
        }
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/generate")
async def generate_answer(req: GenerateRequest) -> dict[str, Any]:
    events: list[dict[str, Any]] = []

    async def _collect(ev: dict[str, Any]) -> None:
        events.append(ev)

    ctx_text, sources, retrieval_ms, missing_info = _resolve_rag_context(req)
    try:
        result = await _pipeline.generate_answer(
            session_id=req.session_id,
            question=req.question,
            emit=_collect,
            mode=req.mode,
            length=req.length,
            profile_id=req.profile_id,
            personal_context=ctx_text,
            conversation_context=req.conversation_context,
            missing_information=missing_info,
            preferred_provider=req.preferred_provider,
            sources=sources,
            retrieval_ms=retrieval_ms,
        )
        result["sources"] = sources
        result["retrieval_ms"] = retrieval_ms
        return {"result": result, "events": events}
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/stream")
async def stream_answer(req: GenerateRequest) -> StreamingResponse:
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def _emit(ev: dict[str, Any]) -> None:
        await queue.put(ev)

    async def _runner() -> None:
        ctx_text, sources, retrieval_ms, missing_info = _resolve_rag_context(req)
        try:
            await _pipeline.generate_answer(
                session_id=req.session_id,
                question=req.question,
                emit=_emit,
                mode=req.mode,
                length=req.length,
                profile_id=req.profile_id,
                personal_context=ctx_text,
                conversation_context=req.conversation_context,
                missing_information=missing_info,
                preferred_provider=req.preferred_provider,
                sources=sources,
                retrieval_ms=retrieval_ms,
            )
        except ProviderError as exc:
            await queue.put({"type": "answer_error", "message": str(exc)})
        except Exception as exc:
            await queue.put({"type": "answer_error", "message": str(exc)})
        finally:
            await queue.put(None)

    task = asyncio.create_task(_runner())

    async def _sse():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(_sse(), media_type="text/event-stream")


@router.post("/cancel/{session_id}")
async def cancel_answer(session_id: str) -> dict[str, bool]:
    cancelled = await _pipeline.cancel(session_id)
    return {"cancelled": cancelled}


@router.post("/cache/clear")
async def clear_cache() -> dict[str, str]:
    _pipeline.cache.clear()
    return {"status": "cleared"}
