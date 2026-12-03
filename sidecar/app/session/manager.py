"""Strict session lifecycle manager, usage limiter, and question pipeline."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from enum import Enum
import logging
import re
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set
import uuid

from app.classification import (
    CompleteUtterance,
    QuestionClassifier,
    QuestionDetector,
    UtteranceAccumulator,
)
from app.stt.events import NormalizedSTTEvent, STTEventType, STTProvider
from app.stt.fallback_router import FallbackRouter

logger = logging.getLogger(__name__)


class SessionState(str, Enum):
    IDLE = "Idle"
    STARTING = "Starting"
    LISTENING = "Listening"
    RECONNECTING = "Reconnecting"
    STOPPING = "Stopping"
    STOPPED = "Stopped"
    ERROR = "Error"


ALLOWED_TRANSITIONS: Dict[SessionState, Set[SessionState]] = {
    SessionState.IDLE: {SessionState.STARTING},
    SessionState.STOPPED: {SessionState.STARTING},
    SessionState.ERROR: {SessionState.STARTING},
    SessionState.STARTING: {
        SessionState.LISTENING,
        SessionState.STOPPING,
        SessionState.ERROR,
    },
    SessionState.LISTENING: {
        SessionState.RECONNECTING,
        SessionState.STOPPING,
        SessionState.ERROR,
    },
    SessionState.RECONNECTING: {
        SessionState.LISTENING,
        SessionState.STOPPING,
        SessionState.ERROR,
    },
    SessionState.STOPPING: {SessionState.STOPPED, SessionState.ERROR},
}

ACTIVE_STATES: Set[SessionState] = {
    SessionState.STARTING,
    SessionState.LISTENING,
    SessionState.RECONNECTING,
    SessionState.STOPPING,
}


class SessionManagerError(RuntimeError):
    """Base error for session lifecycle operations."""


class DuplicateSessionError(SessionManagerError):
    """Raised when attempting to start a session while one is already active."""


class InvalidSessionTransitionError(SessionManagerError):
    """Raised on an illegal state machine transition."""


class ConsentRequiredError(SessionManagerError):
    """Raised when starting a session without explicit user consent."""


@dataclass
class SessionConfig:
    audio_source: str = "system_loopback"
    fallback_authorized: bool = False
    max_duration_s: float = 3600.0
    max_estimated_cost_usd: float = 2.0
    consent_granted: bool = True
    max_context_turns: int = 20
    max_recent_questions: int = 32
    limit_check_interval_s: float = 0.25


class SessionManager:
    """
    Coordinates STT streaming, fallback routing, usage limits, consent,
    and deterministic Question Intelligence event emission.
    """

    def __init__(
        self,
        provider_factories: Optional[Dict[str, Callable[[], STTProvider]]] = None,
    ) -> None:
        self._provider_factories = provider_factories or {}
        self._state: SessionState = SessionState.IDLE
        self._lock = asyncio.Lock()

        # In-memory credential store only; never logged or serialized.
        self._credentials: Dict[str, str] = {}

        self._session_id: Optional[str] = None
        self._config: SessionConfig = SessionConfig()
        self._routers: Dict[str, FallbackRouter] = {}

        self._audio_enabled: bool = False
        self._consent_granted: bool = False
        self._started_monotonic: Optional[float] = None
        self._stopped_monotonic: Optional[float] = None
        self._last_error: Optional[str] = None
        self._stop_reason: Optional[str] = None

        self._accumulator = UtteranceAccumulator()
        self._detector = QuestionDetector()
        self._context_history: Deque[Dict[str, str]] = deque(maxlen=20)
        self._recent_questions: Deque[str] = deque(maxlen=32)

        self._subscribers: Set[asyncio.Queue[dict]] = set()
        self._event_pump_tasks: Dict[str, asyncio.Task] = {}
        self._limit_watch_task: Optional[asyncio.Task] = None

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def audio_enabled(self) -> bool:
        return self._audio_enabled

    def set_credentials(
        self, credentials: Dict[str, str], *, replace: bool = True
    ) -> List[str]:
        """
        Store provider API keys in memory only; return configured provider names.

        When `replace=True` (default for full Credential Manager sync), any omitted
        or empty provider keys are removed from memory.
        """
        if replace:
            updated: Dict[str, str] = {}
            for provider, key in credentials.items():
                if not isinstance(provider, str) or not isinstance(key, str):
                    continue
                name = provider.strip().lower()
                cleaned = key.strip()
                if name and cleaned:
                    updated[name] = cleaned
            self._credentials = updated
        else:
            for provider, key in credentials.items():
                if not isinstance(provider, str) or not isinstance(key, str):
                    continue
                name = provider.strip().lower()
                if not name:
                    continue
                cleaned = key.strip()
                if cleaned:
                    self._credentials[name] = cleaned
                else:
                    self._credentials.pop(name, None)
        return sorted(self._credentials.keys())

    def remove_credential(self, provider: str) -> List[str]:
        """Remove a single provider key from in-memory credentials."""
        name = provider.strip().lower()
        if name:
            self._credentials.pop(name, None)
        return sorted(self._credentials.keys())

    def clear_credentials(self) -> None:
        """Erase all in-memory credentials."""
        self._credentials.clear()

    def subscribe(self) -> asyncio.Queue[dict]:
        """Register an async queue to receive normalized session events."""
        q: asyncio.Queue[dict] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict]) -> None:
        self._subscribers.discard(q)

    def _emit_dict(self, payload: dict) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _emit_event(self, event: NormalizedSTTEvent) -> None:
        self._emit_dict(event.to_dict())

    def _transition(self, target: SessionState) -> None:
        allowed = ALLOWED_TRANSITIONS.get(self._state, set())
        if target not in allowed:
            raise InvalidSessionTransitionError(
                f"Illegal session transition: {self._state.value} -> {target.value}"
            )
        self._state = target

    def elapsed_duration_s(self) -> float:
        if self._started_monotonic is None:
            return 0.0
        end = (
            self._stopped_monotonic
            if self._stopped_monotonic is not None
            else time.monotonic()
        )
        return round(max(0.0, end - self._started_monotonic), 3)

    def estimated_cost_usd(self) -> float:
        if not self._routers:
            return 0.0
        return round(
            sum(r.get_usage().estimated_cost_usd for r in self._routers.values()),
            6,
        )

    @staticmethod
    def _resolve_active_sources(audio_source: str) -> List[str]:
        normalized = (audio_source or "").strip().lower()
        if normalized == "both":
            # Keep mic and system audio on completely separate STT streams.
            return ["system", "mic"]
        return [audio_source or "system_loopback"]

    @staticmethod
    def _normalize_stream_key(audio_source: str) -> str:
        lower = (audio_source or "").strip().lower()
        if lower in ("mic", "mic_only", "candidate", "user"):
            return "mic"
        if lower in ("system", "system_only", "system_loopback", "interviewer"):
            return "system"
        return lower

    async def start_session(self, config: Optional[SessionConfig] = None) -> dict:
        """Start a new STT session, enforcing single-session and consent guardrails."""
        async with self._lock:
            if self._state in ACTIVE_STATES:
                raise DuplicateSessionError(
                    f"Session already active in state {self._state.value}"
                )

            cfg = config or SessionConfig()
            if not cfg.consent_granted:
                raise ConsentRequiredError(
                    "Explicit user consent is required to start audio transcription."
                )

            self._config = cfg
            self._session_id = uuid.uuid4().hex[:16]
            self._last_error = None
            self._stop_reason = None
            self._audio_enabled = False
            self._consent_granted = True
            self._started_monotonic = None
            self._stopped_monotonic = None

            self._accumulator.reset()
            self._context_history = deque(maxlen=max(1, cfg.max_context_turns))
            self._recent_questions = deque(maxlen=max(1, cfg.max_recent_questions))

            self._transition(SessionState.STARTING)

            active_sources = self._resolve_active_sources(cfg.audio_source)
            self._routers = {
                source: FallbackRouter(
                    session_id=self._session_id,
                    audio_source=source,
                    api_keys=dict(self._credentials),
                    fallback_authorized=cfg.fallback_authorized,
                    provider_factories=self._provider_factories,
                )
                for source in active_sources
            }

            started_providers: Dict[str, str] = {}
            try:
                for source, router in self._routers.items():
                    started_providers[source] = await router.start()
            except Exception as exc:
                self._last_error = str(exc)
                self._audio_enabled = False
                for router in self._routers.values():
                    await router.close()
                self._transition(SessionState.ERROR)
                first_source = active_sources[0]
                self._emit_event(
                    NormalizedSTTEvent(
                        session_id=self._session_id,
                        audio_source=first_source,
                        provider=self._routers[first_source].primary_provider,
                        event_type=STTEventType.PROVIDER_ERROR,
                        error_code=type(exc).__name__,
                    )
                )
                raise

            self._started_monotonic = time.monotonic()
            self._audio_enabled = True
            self._transition(SessionState.LISTENING)

            for source, active_provider in started_providers.items():
                self._emit_event(
                    NormalizedSTTEvent(
                        session_id=self._session_id,
                        audio_source=source,
                        provider=active_provider,
                        event_type=STTEventType.SESSION_STARTED,
                    )
                )

            self._event_pump_tasks = {
                source: asyncio.create_task(self._run_event_pump(source, router))
                for source, router in self._routers.items()
            }
            self._limit_watch_task = asyncio.create_task(self._watch_limits())
            return self.get_status()

    async def stop_session(
        self,
        reason: str = "user_requested",
        revoke_consent: bool = False,
    ) -> dict:
        """Stop the active session and terminate audio transmission immediately."""
        # Terminate audio transmission immediately before awaiting any async cleanup.
        self._audio_enabled = False
        if revoke_consent:
            self._consent_granted = False

        async with self._lock:
            if self._state in (SessionState.IDLE, SessionState.STOPPED):
                return self.get_status()

            if self._state == SessionState.ERROR:
                for router in self._routers.values():
                    await router.close()
                return self.get_status()

            self._stop_reason = reason
            if self._state in (
                SessionState.STARTING,
                SessionState.LISTENING,
                SessionState.RECONNECTING,
            ):
                self._transition(SessionState.STOPPING)

            current_task = asyncio.current_task()
            tasks_to_cancel = [self._limit_watch_task, *self._event_pump_tasks.values()]
            for task in tasks_to_cancel:
                if task is not None and task is not current_task and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            self._limit_watch_task = None
            self._event_pump_tasks = {}

            first_router = next(iter(self._routers.values()), None)
            provider_name = (
                first_router.active_provider_name
                if first_router is not None and first_router.active_provider_name
                else "deepgram"
            )
            for router in self._routers.values():
                await router.close()

            if self._started_monotonic is not None and self._stopped_monotonic is None:
                self._stopped_monotonic = time.monotonic()

            if self._state == SessionState.STOPPING:
                self._transition(SessionState.STOPPED)

            self._emit_event(
                NormalizedSTTEvent(
                    session_id=self._session_id or "",
                    audio_source=self._config.audio_source,
                    provider=provider_name,
                    event_type=STTEventType.SESSION_STOPPED,
                    error_code=reason if reason != "user_requested" else None,
                )
            )
            return self.get_status()

    async def revoke_consent(self) -> dict:
        """Immediately revoke user consent and halt audio & session."""
        return await self.stop_session(reason="consent_revoked", revoke_consent=True)

    async def send_audio(
        self, pcm_int16_bytes: bytes, audio_source: Optional[str] = None
    ) -> bool:
        """
        Send PCM audio if session is listening and within usage limits.

        In `"both"` mode, `audio_source` (`"mic"` or `"system"`) is required so
        microphone and system audio are routed to their own dedicated STT
        streams and are never interleaved into a single mono stream.
        """
        if (
            not self._audio_enabled
            or not self._consent_granted
            or self._state != SessionState.LISTENING
            or not self._routers
        ):
            return False

        if len(self._routers) > 1:
            if not audio_source:
                raise ValueError(
                    "audio_source ('mic' or 'system') is required when audio_source='both'"
                )
            key = self._normalize_stream_key(audio_source)
            target_router = self._routers.get(key)
            if target_router is None:
                raise ValueError(
                    f"Unknown audio_source '{audio_source}' for active streams {list(self._routers.keys())}"
                )
        else:
            only_source, target_router = next(iter(self._routers.items()))
            if audio_source is not None:
                req_key = self._normalize_stream_key(audio_source)
                only_key = self._normalize_stream_key(only_source)
                if req_key != only_key:
                    raise ValueError(
                        f"Audio source '{audio_source}' does not match active stream '{only_source}'"
                    )

        if await self._enforce_usage_limits():
            return False

        await target_router.send_audio(pcm_int16_bytes)
        return True

    async def _enforce_usage_limits(self) -> bool:
        """Check duration and cost caps; auto-stop if either limit is reached."""
        if self._state not in (SessionState.LISTENING, SessionState.RECONNECTING):
            return False

        duration = self.elapsed_duration_s()
        if self._config.max_duration_s > 0 and duration >= self._config.max_duration_s:
            self._audio_enabled = False
            await self.stop_session(reason="max_duration_reached")
            return True

        cost = self.estimated_cost_usd()
        if (
            self._config.max_estimated_cost_usd > 0
            and cost >= self._config.max_estimated_cost_usd
        ):
            self._audio_enabled = False
            await self.stop_session(reason="max_cost_reached")
            return True

        return False

    async def _watch_limits(self) -> None:
        interval = max(0.05, self._config.limit_check_interval_s)
        try:
            while self._state in (SessionState.LISTENING, SessionState.RECONNECTING):
                await asyncio.sleep(interval)
                if await self._enforce_usage_limits():
                    return
        except asyncio.CancelledError:
            return

    async def _run_event_pump(self, source: str, router: FallbackRouter) -> None:
        """Consume events from a dedicated STT stream and handle disconnects/fallbacks."""
        try:
            while self._state in (SessionState.LISTENING, SessionState.RECONNECTING):
                if router.active_provider is None:
                    return
                provider = router.active_provider
                failed_code: Optional[str] = None
                try:
                    async for event in provider.receive_events():
                        if self._state not in (
                            SessionState.LISTENING,
                            SessionState.RECONNECTING,
                        ):
                            return
                        if event.event_type in (
                            STTEventType.PROVIDER_DISCONNECTED,
                            STTEventType.PROVIDER_ERROR,
                        ):
                            failed_code = event.error_code or event.event_type.value
                            self._emit_event(event)
                            break
                        await self.process_stt_event(event)
                        if await self._enforce_usage_limits():
                            return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    failed_code = type(exc).__name__

                if self._state not in (
                    SessionState.LISTENING,
                    SessionState.RECONNECTING,
                ):
                    return

                if failed_code is None:
                    # Clean end of stream without error
                    return

                # Attempt bounded recovery / authorized fallback
                if self._state == SessionState.LISTENING:
                    self._transition(SessionState.RECONNECTING)
                self._emit_event(
                    NormalizedSTTEvent(
                        session_id=self._session_id or "",
                        audio_source=source,
                        provider=provider.name,
                        event_type=STTEventType.PROVIDER_RECONNECTING,
                        error_code=failed_code,
                    )
                )

                recovered_provider = await router.handle_provider_failure(
                    error_code=failed_code
                )
                if recovered_provider is not None:
                    if self._state == SessionState.RECONNECTING:
                        self._transition(SessionState.LISTENING)
                    continue

                # Exhausted / unauthorized fallback -> Error state & stop audio
                self._audio_enabled = False
                self._last_error = f"STT provider failed ({failed_code}); offline_stt_available=False"
                if self._started_monotonic is not None and self._stopped_monotonic is None:
                    self._stopped_monotonic = time.monotonic()
                for r in self._routers.values():
                    await r.close()
                if self._state != SessionState.ERROR:
                    self._transition(SessionState.ERROR)
                self._emit_event(
                    NormalizedSTTEvent(
                        session_id=self._session_id or "",
                        audio_source=source,
                        provider=provider.name,
                        event_type=STTEventType.PROVIDER_ERROR,
                        error_code="fallback_exhausted",
                    )
                )
                return
        except asyncio.CancelledError:
            return

    def _router_for_event(self, event: NormalizedSTTEvent) -> Optional[FallbackRouter]:
        if not self._routers:
            return None
        if event.audio_source in self._routers:
            return self._routers[event.audio_source]
        norm = self._normalize_stream_key(event.audio_source)
        if norm in self._routers:
            return self._routers[norm]
        if len(self._routers) == 1:
            return next(iter(self._routers.values()))
        return None

    async def process_stt_event(self, event: NormalizedSTTEvent) -> List[NormalizedSTTEvent]:
        """
        Filter duplicate transcripts, emit normalized STT events, and run
        UtteranceAccumulator -> QuestionDetector -> QuestionClassifier.
        """
        router = self._router_for_event(event)
        if router is not None:
            filtered = router.filter_event(event)
            if filtered is None:
                return []
            event = filtered

        emitted: List[NormalizedSTTEvent] = [event]
        self._emit_event(event)

        if event.event_type in (
            STTEventType.TRANSCRIPT_PARTIAL,
            STTEventType.TRANSCRIPT_FINAL,
        ):
            speaker = self._map_speaker_role(event.audio_source)
            completed = self._accumulator.add_segment(
                text=event.transcript_text,
                speaker=speaker,
                timestamp=event.timestamp,
                is_final=event.is_final,
            )
            utterances: List[CompleteUtterance] = self._accumulator.drain_completed()
            if completed is not None:
                utterances.append(completed)

            for uttr in utterances:
                q_events = self._handle_complete_utterance(
                    uttr, audio_source=event.audio_source, provider=event.provider
                )
                emitted.extend(q_events)

        return emitted

    @staticmethod
    def _map_speaker_role(audio_source: str) -> str:
        lower = audio_source.lower()
        if "mic" in lower or "candidate" in lower or "user" in lower:
            return "candidate"
        return "interviewer"

    @staticmethod
    def _normalize_question(text: str) -> str:
        return re.sub(r"[^\w\s]", "", text.lower()).strip()

    def _handle_complete_utterance(
        self,
        utterance: CompleteUtterance,
        audio_source: str,
        provider: str,
    ) -> List[NormalizedSTTEvent]:
        self._context_history.append(
            {"speaker": utterance.speaker, "text": utterance.text}
        )

        # Only detect/classify interviewer questions, not candidate speech.
        if utterance.speaker == "candidate":
            return []

        is_actionable, det_conf, _det_type = self._detector.is_actionable_question(
            utterance.text,
            conversation_history=list(self._context_history),
        )
        if not is_actionable:
            return []

        norm_q = self._normalize_question(utterance.text)
        if not norm_q or norm_q in self._recent_questions:
            return []
        self._recent_questions.append(norm_q)

        sid = self._session_id or ""
        detected_evt = NormalizedSTTEvent(
            session_id=sid,
            audio_source=audio_source,
            provider=provider,
            event_type=STTEventType.QUESTION_DETECTED,
            transcript_text=utterance.text,
            is_final=True,
            confidence=det_conf,
        )
        classification = QuestionClassifier.classify(utterance.text)
        classified_evt = NormalizedSTTEvent(
            session_id=sid,
            audio_source=audio_source,
            provider=provider,
            event_type=STTEventType.QUESTION_CLASSIFIED,
            transcript_text=utterance.text,
            is_final=True,
            confidence=classification.confidence,
            question_category=classification.category.value,
        )

        self._emit_event(detected_evt)
        self._emit_event(classified_evt)
        return [detected_evt, classified_evt]

    def get_status(self) -> dict:
        """Return safe session status (never exposes API keys)."""
        default_router_status = {
            "active_provider": None,
            "provider_status": "disconnected",
            "fallback_authorized": self._config.fallback_authorized,
            "fallback_triggered": False,
            "fallback_reason": None,
            "backup_configured": "assemblyai" in self._credentials,
            "offline_stt_available": False,
            "attempted_providers": [],
        }
        routers_status = {
            source: router.get_status() for source, router in self._routers.items()
        }
        primary_router = (
            self._routers.get("system")
            or next(iter(self._routers.values()), None)
        )
        router_status = (
            primary_router.get_status()
            if primary_router is not None
            else default_router_status
        )
        return {
            "session_id": self._session_id,
            "state": self._state.value,
            "audio_source": self._config.audio_source,
            "active_streams": list(self._routers.keys()),
            "audio_enabled": self._audio_enabled,
            "consent_granted": self._consent_granted,
            "duration_s": self.elapsed_duration_s(),
            "estimated_cost_usd": self.estimated_cost_usd(),
            "limits": {
                "max_duration_s": self._config.max_duration_s,
                "max_estimated_cost_usd": self._config.max_estimated_cost_usd,
            },
            "configured_providers": sorted(self._credentials.keys()),
            "router": router_status,
            "routers": routers_status,
            "context_turn_count": len(self._context_history),
            "recent_question_count": len(self._recent_questions),
            "stop_reason": self._stop_reason,
            "error": self._last_error,
        }
