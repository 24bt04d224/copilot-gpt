"""Base interface for all P03 LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from .models import LLMRequest, LLMResponse, LLMStreamChunk


class BaseLLMProvider(ABC):
    provider_id: str
    default_model: str
    available_models: tuple[str, ...] = ()
    requires_opt_in: bool = False

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._initialized = False
        self._healthy = True

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    def set_api_key(self, api_key: str | None) -> None:
        self._api_key = api_key

    async def initialize(self) -> None:
        self._initialized = True

    async def shutdown(self) -> None:
        self._initialized = False

    def health_status(self) -> dict[str, object]:
        return {
            "provider": self.provider_id,
            "configured": self.is_configured,
            "healthy": self._healthy,
            "default_model": self.default_model,
            "requires_opt_in": self.requires_opt_in,
        }

    @abstractmethod
    async def stream_generate(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        """Yield normalized streaming chunks."""
        raise NotImplementedError

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Non-streaming generation."""
        raise NotImplementedError
