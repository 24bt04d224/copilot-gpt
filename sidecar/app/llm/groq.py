"""Groq primary fast answer provider (OpenAI-compatible endpoint)."""

from __future__ import annotations

import httpx

from .openai_compat import OpenAICompatProvider


class GroqProvider(OpenAICompatProvider):
    provider_id = "groq"
    default_model = "llama-3.1-8b-instant"
    available_models = (
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
    )

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, client=client)
