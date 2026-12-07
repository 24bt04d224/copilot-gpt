"""FastAPI router for P03 answer generation, provider status, quota, and cache."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .cerebras import CerebrasProvider
from .gemini import GeminiProvider
from .groq import GroqProvider
from .models import AnswerLength, AnswerMode, ProviderError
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


def get_pipeline() -> AnswerPipeline:
    return _pipeline


class GenerateRequest(BaseModel):
    session_id: str = "default"
    question: str
    mode: AnswerMode = AnswerMode.GENERAL
    length: AnswerLength = AnswerLength.STANDARD
    profile_id: str | None = None
    preferred_provider: str | None = None
    personal_context: str = ""
    conversation_context: str = ""
    missing_information: bool = False


@router.get("/providers")
async def list_providers() -> dict[str, Any]:
    return {
        "providers": [p.health_status() for p in _providers.values()],
        "quota": {pid: _pipeline.quota.snapshot(pid) for pid in _providers},
        "cache": _pipeline.cache.stats(),
    }


@router.post("/generate")
async def generate_answer(req: GenerateRequest) -> dict[str, Any]:
    events: list[dict[str, Any]] = []

    async def _collect(ev: dict[str, Any]) -> None:
        events.append(ev)

    try:
        result = await _pipeline.generate_answer(
            session_id=req.session_id,
            question=req.question,
            emit=_collect,
            mode=req.mode,
            length=req.length,
            profile_id=req.profile_id,
            personal_context=req.personal_context,
            conversation_context=req.conversation_context,
            missing_information=req.missing_information,
            preferred_provider=req.preferred_provider,
        )
        return {"result": result, "events": events}
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/cancel/{session_id}")
async def cancel_answer(session_id: str) -> dict[str, bool]:
    cancelled = await _pipeline.cancel(session_id)
    return {"cancelled": cancelled}


@router.post("/cache/clear")
async def clear_cache() -> dict[str, str]:
    _pipeline.cache.clear()
    return {"status": "cleared"}
