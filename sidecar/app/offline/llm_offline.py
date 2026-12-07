"""Offline LLM provider (localhost-bound Ollama / llama.cpp) implementing BaseLLMProvider."""

from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx

from app.llm.base import BaseLLMProvider
from app.llm.models import (
    LLMRequest,
    LLMResponse,
    LLMStreamChunk,
    ProviderError,
    ProviderErrorKind,
    UsageStats,
)
from .guardrails import check_offline_admission


class OfflineLLMProvider(BaseLLMProvider):
    provider_id = "offline_llm"
    default_model = "qwen2.5:0.5b"
    available_models = ("qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b")

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        # Enforce localhost-only binding for offline inference
        if not (base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
            raise ValueError("Offline LLM endpoint must be bound to localhost (127.0.0.1 / localhost).")
        super().__init__(api_key="local", base_url=base_url.rstrip("/"))
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=2.0))

    async def shutdown(self) -> None:
        await super().shutdown()
        if not self._external_client:
            await self._client.aclose()

    async def check_runtime_health(self) -> bool:
        try:
            resp = await self._client.get(f"{self._base_url}/api/tags", timeout=1.5)
            self._healthy = resp.status_code == 200
        except Exception:
            self._healthy = False
        return self._healthy

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        model = request.model or self.default_model
        adm = check_offline_admission(stt_model=None, llm_model=model)
        if not adm.admitted:
            raise ProviderError(self.provider_id, ProviderErrorKind.QUOTA_EXHAUSTED, adm.reason, retryable=False)

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "stream": True,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
        }
        seq = 0
        try:
            async with self._client.stream("POST", f"{self._base_url}/api/chat", json=payload, timeout=request.timeout_s) as resp:
                if resp.status_code >= 400:
                    raise ProviderError(self.provider_id, ProviderErrorKind.SERVER, f"Local runtime HTTP {resp.status_code}")
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    delta = ((obj.get("message") or {}).get("content")) or ""
                    done = bool(obj.get("done", False))
                    if delta or done:
                        seq += 1
                        yield LLMStreamChunk(delta=delta, sequence=seq, provider=self.provider_id, model=model, done=done)
                    if done:
                        break
        except httpx.TimeoutException as exc:
            raise ProviderError(self.provider_id, ProviderErrorKind.TIMEOUT, str(exc), retryable=True) from exc
        except httpx.RequestError as exc:
            raise ProviderError(self.provider_id, ProviderErrorKind.NETWORK, str(exc), retryable=False) from exc

    async def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        parts: list[str] = []
        ttft_ms: float | None = None
        async for chunk in self.stream_generate(request):
            if chunk.delta and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if chunk.delta:
                parts.append(chunk.delta)
        return LLMResponse(
            text="".join(parts).strip(),
            provider=self.provider_id,
            model=request.model or self.default_model,
            usage=UsageStats(),
            ttft_ms=ttft_ms,
            total_ms=(time.perf_counter() - t0) * 1000.0,
        )
