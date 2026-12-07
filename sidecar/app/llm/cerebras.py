"""Cerebras alternative fast inference provider (opt-in, OpenAI-compatible)."""

from __future__ import annotations

import httpx

from .openai_compat import OpenAICompatProvider


class CerebrasProvider(OpenAICompatProvider):
    provider_id = "cerebras"
    default_model = "llama3.1-8b"
    available_models = (
        "llama3.1-8b",
        "llama-3.3-70b",
        "qwen-3-32b",
    )
    requires_opt_in = True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.cerebras.ai/v1",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, client=client)
