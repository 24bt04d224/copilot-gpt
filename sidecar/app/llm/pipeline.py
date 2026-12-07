"""End-to-end streaming answer pipeline with cancellation, fallback, and cache."""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from typing import Any, Awaitable, Callable

from .base import BaseLLMProvider
from .cache import ResponseCache
from .models import (
    AnswerLength,
    AnswerMode,
    LLMRequest,
    ProviderError,
    ProviderErrorKind,
    UsageStats,
)
from .prompts import build_prompts
from .quota import QuotaManager
from .router import ProviderRouter

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]


class AnswerPipeline:
    """Orchestrates Adaptive RAG -> Prompt -> Router -> Streaming LLM -> Events."""

    def __init__(
        self,
        providers: dict[str, BaseLLMProvider],
        quota: QuotaManager | None = None,
        cache: ResponseCache | None = None,
        router: ProviderRouter | None = None,
    ) -> None:
        self.providers = providers
        self.quota = quota or QuotaManager()
        self.cache = cache or ResponseCache()
        self.router = router or ProviderRouter(providers=providers, quota=self.quota)
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._recent_questions: dict[str, str] = {}

    async def cancel(self, session_id: str) -> bool:
        task = self._active_tasks.pop(session_id, None)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return True
        return False

    async def shutdown(self) -> None:
        for sid in list(self._active_tasks.keys()):
            await self.cancel(sid)
        for prov in self.providers.values():
            await prov.shutdown()

    async def generate_answer(
        self,
        session_id: str,
        question: str,
        emit: EventEmitter,
        mode: AnswerMode = AnswerMode.GENERAL,
        length: AnswerLength = AnswerLength.STANDARD,
        profile_id: str | None = None,
        knowledge_version: str = "v1",
        personal_context: str = "",
        conversation_context: str = "",
        missing_information: bool = False,
        preferred_provider: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        retrieval_ms: float = 0.0,
    ) -> dict[str, Any]:
        # Cancel any prior in-flight generation for this session
        await self.cancel(session_id)

        question_id = str(uuid.uuid4())[:8]
        answer_id = str(uuid.uuid4())[:8]
        t_start = time.perf_counter()

        async def _emit(event_type: str, **extra: Any) -> None:
            payload = {
                "type": event_type,
                "session_id": session_id,
                "question_id": question_id,
                "answer_id": answer_id,
                "timestamp": time.time(),
                **extra,
            }
            await emit(payload)

        await _emit("answer_requested", question=question, mode=mode.value, length=length.value)
        await _emit("context_ready", retrieval_ms=retrieval_ms, sources=sources or [], missing_information=missing_information)

        decision = self.router.select(
            mode=mode,
            has_personal_context=bool(personal_context.strip()),
            preferred_provider=preferred_provider,
        )
        await _emit("provider_selected", provider_id=decision.provider_id, model_id=decision.model, reason=decision.reason)

        ctx_hash = hashlib.sha256(personal_context.encode("utf-8")).hexdigest()[:12] if personal_context else ""
        cache_key = self.cache.make_key(
            question=question,
            profile_id=profile_id,
            knowledge_version=knowledge_version,
            mode=mode.value,
            length=length.value,
            model=decision.model,
            context_hash=ctx_hash,
        )
        if not personal_context:
            cached = self.cache.get(cache_key)
            if cached is not None:
                await _emit("generation_started", provider_id=cached.provider, model_id=cached.model, cached=True)
                await _emit("answer_delta", sequence=1, delta=cached.text, provider_id=cached.provider, model_id=cached.model)
                await _emit("answer_completed", text=cached.text, provider_id=cached.provider, model_id=cached.model, cached=True, total_ms=0.0)
                return {"answer_id": answer_id, "text": cached.text, "provider": cached.provider, "model": cached.model, "cached": True}

        sys_prompt, user_prompt = build_prompts(
            question=question,
            mode=mode,
            length=length,
            personal_context=personal_context,
            conversation_context=conversation_context,
            missing_information=missing_information,
        )

        candidates = [decision.provider_id] + decision.fallback_candidates
        last_error: ProviderError | None = None
        for idx, pid in enumerate(candidates):
            prov = self.providers[pid]
            model = prov.default_model if idx > 0 else decision.model
            if idx > 0:
                await _emit("provider_fallback", from_provider=candidates[idx - 1], to_provider=pid, reason=str(last_error))

            req = LLMRequest(
                session_id=session_id,
                question_id=question_id,
                answer_id=answer_id,
                question=question,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                model=model,
            )
            parts: list[str] = []
            usage = UsageStats()
            ttft_ms: float | None = None
            started_streaming = False
            try:
                await _emit("generation_started", provider_id=pid, model_id=model, cached=False)
                async for chunk in prov.stream_generate(req):
                    if chunk.delta:
                        if not started_streaming:
                            started_streaming = True
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        parts.append(chunk.delta)
                        await _emit(
                            "answer_delta",
                            sequence=chunk.sequence,
                            delta=chunk.delta,
                            provider_id=pid,
                            model_id=model,
                        )
                    if chunk.usage:
                        usage = chunk.usage

                full_text = "".join(parts).strip()
                total_ms = (time.perf_counter() - t_start) * 1000.0
                self.quota.record_usage(pid, usage.input_tokens, usage.output_tokens)
                await _emit(
                    "usage_updated",
                    provider_id=pid,
                    model_id=model,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                )
                await _emit(
                    "answer_completed",
                    text=full_text,
                    provider_id=pid,
                    model_id=model,
                    ttft_ms=ttft_ms,
                    total_ms=total_ms,
                    cached=False,
                    sources=sources or [],
                )
                return {
                    "answer_id": answer_id,
                    "text": full_text,
                    "provider": pid,
                    "model": model,
                    "ttft_ms": ttft_ms,
                    "total_ms": total_ms,
                    "cached": False,
                }
            except asyncio.CancelledError:
                await _emit("answer_cancelled", provider_id=pid, model_id=model)
                raise
            except ProviderError as exc:
                last_error = exc
                if started_streaming or not exc.retryable or idx == len(candidates) - 1:
                    await _emit("answer_error", provider_id=pid, error_kind=exc.kind.value, message=exc.message)
                    raise
        raise last_error or ProviderError("pipeline", ProviderErrorKind.UNKNOWN, "Generation failed")
