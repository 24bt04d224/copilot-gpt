"""Unified STT event contracts and abstract provider interface for P01-D."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import AsyncIterator, Optional
import uuid


class STTEventType(str, Enum):
    SESSION_STARTED = "session_started"
    SPEECH_STARTED = "speech_started"
    TRANSCRIPT_PARTIAL = "transcript_partial"
    TRANSCRIPT_FINAL = "transcript_final"
    SPEECH_ENDED = "speech_ended"
    QUESTION_DETECTED = "question_detected"
    QUESTION_CLASSIFIED = "question_classified"
    PROVIDER_DISCONNECTED = "provider_disconnected"
    PROVIDER_RECONNECTING = "provider_reconnecting"
    PROVIDER_ERROR = "provider_error"
    SESSION_STOPPED = "session_stopped"


@dataclass
class NormalizedSTTEvent:
    session_id: str
    audio_source: str
    provider: str
    event_type: STTEventType
    transcript_text: str = ""
    is_final: bool = False
    confidence: Optional[float] = None
    question_category: Optional[str] = None
    latency_ms: Optional[float] = None
    error_code: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "event_id": self.event_id,
            "audio_source": self.audio_source,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "event_type": self.event_type.value,
            "transcript_text": self.transcript_text,
            "is_final": self.is_final,
            "confidence": self.confidence,
            "question_category": self.question_category,
            "latency_ms": self.latency_ms,
            "error_code": self.error_code,
        }


@dataclass
class ProviderUsage:
    provider: str
    audio_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    session_duration_s: float = 0.0
    is_estimate: bool = True


class STTProvider(ABC):
    """Unified streaming STT provider abstraction."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None: ...

    @abstractmethod
    async def send_audio(self, pcm_int16_bytes: bytes) -> None: ...

    @abstractmethod
    def receive_events(self) -> AsyncIterator[NormalizedSTTEvent]: ...

    @abstractmethod
    def get_status(self) -> str: ...

    @abstractmethod
    def get_usage(self) -> ProviderUsage: ...

    @abstractmethod
    async def disconnect(self) -> None: ...
