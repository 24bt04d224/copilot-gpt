"""Shared typed contracts for P03 multi-provider LLM answer generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProviderId(str, Enum):
    GROQ = "groq"
    CEREBRAS = "cerebras"
    GEMINI = "gemini"
    OPENAI_COMPAT = "openai_compat"


class AnswerMode(str, Enum):
    TECHNICAL = "technical"
    CODING = "coding"
    HR = "hr"
    BEHAVIORAL = "behavioral"
    SYSTEM_DESIGN = "system_design"
    FOLLOW_UP = "follow_up"
    CLARIFICATION = "clarification"
    GENERAL = "general"


class AnswerLength(str, Enum):
    QUICK = "quick"        # ~20-40 words
    STANDARD = "standard"  # ~60-100 words
    DETAILED = "detailed"  # ~120-200 words


class ProviderErrorKind(str, Enum):
    AUTH = "auth_error"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network_error"
    SERVER = "server_error"
    QUOTA_EXHAUSTED = "quota_exhausted"
    CANCELLED = "cancelled"
    INVALID_REQUEST = "invalid_request"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class ProviderError(Exception):
    provider: str
    kind: ProviderErrorKind
    message: str
    status_code: int | None = None
    retryable: bool = False

    def __str__(self) -> str:
        return f"[{self.provider}:{self.kind.value}] {self.message}"


@dataclass(slots=True)
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass(slots=True)
class LLMRequest:
    session_id: str
    question_id: str
    answer_id: str
    question: str
    system_prompt: str
    user_prompt: str
    model: str | None = None
    temperature: float = 0.3
    max_tokens: int = 512
    stream: bool = True
    timeout_s: float = 20.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMStreamChunk:
    delta: str
    sequence: int
    provider: str
    model: str
    done: bool = False
    usage: UsageStats | None = None


@dataclass(slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: UsageStats
    ttft_ms: float | None = None
    total_ms: float = 0.0
    cached: bool = False
    fallback_used: bool = False
