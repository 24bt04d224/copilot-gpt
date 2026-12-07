"""OpenAI-compatible SSE streaming client.

Provenance:
- SSE delta parsing & reasoning_content/<thinking> stripping adapted from:
  ericwang915/interview-copilot (MIT, commit 81528e22361dc2802155472ffea27a1b1eee6f31, src/main/openaiCompat.js)
  justQrius/live_interview_agent (MIT, commit 772ba4e4d651eaeed5e0c477af0942b0cfbe8822, AnswerDisplay.tsx)
"""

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


def parse_sse_delta(raw_data: str) -> tuple[str, bool, UsageStats | None]:
    """Parse a single SSE `data:` payload into (delta_text, is_done, usage)."""
    data = raw_data.strip()
    if not data:
        return "", False, None
    if data == "[DONE]":
        return "", True, None
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return "", False, None

    usage_obj = obj.get("usage")
    usage: UsageStats | None = None
    if isinstance(usage_obj, dict):
        usage = UsageStats(
            input_tokens=int(usage_obj.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_obj.get("completion_tokens", 0) or 0),
            total_tokens=int(usage_obj.get("total_tokens", 0) or 0),
        )

    choices = obj.get("choices") or []
    if not choices:
        return "", False, usage

    delta = choices[0].get("delta") or {}
    content = delta.get("content") or ""
    # Strip reasoning_content / <thinking> tags if present
    if "<thinking>" in content or "</thinking>" in content:
        content = content.replace("<thinking>", "").replace("</thinking>", "")
    return content, False, usage


def _classify_http_error(provider: str, status: int, body: str) -> ProviderError:
    if status in (401, 403):
        return ProviderError(provider, ProviderErrorKind.AUTH, f"Authentication failed ({status})", status, False)
    if status == 429:
        return ProviderError(provider, ProviderErrorKind.RATE_LIMIT, f"Rate limit exceeded ({status})", status, True)
    if status >= 500:
        return ProviderError(provider, ProviderErrorKind.SERVER, f"Provider server error ({status})", status, True)
    return ProviderError(provider, ProviderErrorKind.INVALID_REQUEST, f"HTTP {status}: {body[:200]}", status, False)


class OpenAICompatProvider(BaseLLMProvider):
    provider_id = "openai_compat"
    default_model = "gpt-4o-mini"
    available_models = ("gpt-4o-mini",)

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url.rstrip("/"))
        self._external_client = client is not None
        self._client = client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            timeout=httpx.Timeout(20.0, connect=5.0),
        )

    async def shutdown(self) -> None:
        await super().shutdown()
        if not self._external_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        if not self.is_configured:
            raise ProviderError(self.provider_id, ProviderErrorKind.AUTH, "API key not configured")
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, request: LLMRequest, stream: bool) -> dict[str, object]:
        return {
            "model": request.model or self.default_model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": stream,
        }

    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        model = request.model or self.default_model
        url = f"{self._base_url}/chat/completions"
        seq = 0
        in_thinking = False
        try:
            async with self._client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=self._payload(request, stream=True),
                timeout=request.timeout_s,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _classify_http_error(self.provider_id, resp.status_code, body)

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    delta, done, usage = parse_sse_delta(raw)
                    if "<thinking>" in delta:
                        in_thinking = True
                        delta = delta.split("<thinking>", 1)[0]
                    if "</thinking>" in delta:
                        in_thinking = False
                        delta = delta.split("</thinking>", 1)[-1]
                    if in_thinking:
                        continue
                    if delta or done or usage:
                        seq += 1
                        yield LLMStreamChunk(
                            delta=delta,
                            sequence=seq,
                            provider=self.provider_id,
                            model=model,
                            done=done,
                            usage=usage,
                        )
                    if done:
                        break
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
        total_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text="".join(parts).strip(),
            provider=self.provider_id,
            model=request.model or self.default_model,
            usage=usage,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
        )
