"""Google Gemini reasoning provider (opt-in for personal data)."""

from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx

from .base import BaseLLMProvider
from .models import (
    LLMRequest,
    LLMResponse,
    LLMStreamChunk,
    ProviderError,
    ProviderErrorKind,
    UsageStats,
)
from .openai_compat import _classify_http_error


class GeminiProvider(BaseLLMProvider):
    provider_id = "gemini"
    default_model = "gemini-2.5-flash"
    available_models = (
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    )
    requires_opt_in = True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url.rstrip("/"))
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            timeout=httpx.Timeout(25.0, connect=5.0),
        )

    async def shutdown(self) -> None:
        await super().shutdown()
        if not self._external_client:
            await self._client.aclose()

    def _payload(self, request: LLMRequest) -> dict[str, object]:
        return {
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        if not self.is_configured:
            raise ProviderError(self.provider_id, ProviderErrorKind.AUTH, "Gemini API key not configured")
        model = request.model or self.default_model
        url = f"{self._base_url}/models/{model}:streamGenerateContent?alt=sse&key={self._api_key}"
        seq = 0
        try:
            async with self._client.stream(
                "POST",
                url,
                headers={"Content-Type": "application/json"},
                json=self._payload(request),
                timeout=request.timeout_s,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _classify_http_error(self.provider_id, resp.status_code, body)

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    candidates = obj.get("candidates") or []
                    text = ""
                    if candidates:
                        parts = (candidates[0].get("content") or {}).get("parts") or []
                        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                    usage_meta = obj.get("usageMetadata") or {}
                    usage = None
                    if usage_meta:
                        usage = UsageStats(
                            input_tokens=int(usage_meta.get("promptTokenCount", 0) or 0),
                            output_tokens=int(usage_meta.get("candidatesTokenCount", 0) or 0),
                            total_tokens=int(usage_meta.get("totalTokenCount", 0) or 0),
                        )
                    if text or usage:
                        seq += 1
                        yield LLMStreamChunk(
                            delta=text,
                            sequence=seq,
                            provider=self.provider_id,
                            model=model,
                            done=False,
                            usage=usage,
                        )
            yield LLMStreamChunk(delta="", sequence=seq + 1, provider=self.provider_id, model=model, done=True)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.provider_id, ProviderErrorKind.TIMEOUT, str(exc), retryable=True) from exc
        except httpx.RequestError as exc:
            raise ProviderError(self.provider_id, ProviderErrorKind.NETWORK, str(exc), retryable=True) from exc

    async def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        parts: list[str] = []
        usage = UsageStats()
        ttft_ms: float | None = None
        async for chunk in self.stream_generate(request):
            if chunk.delta and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if chunk.delta:
                parts.append(chunk.delta)
            if chunk.usage:
                usage = chunk.usage
        return LLMResponse(
            text="".join(parts).strip(),
            provider=self.provider_id,
            model=request.model or self.default_model,
            usage=usage,
            ttft_ms=ttft_ms,
            total_ms=(time.perf_counter() - t0) * 1000.0,
        )
