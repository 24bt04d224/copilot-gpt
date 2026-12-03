"""Deterministic STT Fallback Router with strict authorization & anti-loop guardrails."""

from __future__ import annotations

from collections import deque
import logging
from typing import Callable, Deque, Dict, List, Optional, Tuple

from app.stt.events import NormalizedSTTEvent, ProviderUsage, STTEventType, STTProvider

logger = logging.getLogger(__name__)


class FallbackRouterError(RuntimeError):
    """Base exception for STT fallback routing errors."""


class ProviderNotConfiguredError(FallbackRouterError):
    """Raised when no authorized STT provider has valid credentials."""


class FallbackExhaustedError(FallbackRouterError):
    """Raised when all authorized STT providers have failed."""


def _default_provider_factory(provider_name: str) -> STTProvider:
    """Lazily resolve built-in STT provider implementations when available."""
    if provider_name == "deepgram":
        try:
            from app.stt.deepgram import DeepgramProvider  # type: ignore

            return DeepgramProvider()
        except ImportError as exc:
            raise ProviderNotConfiguredError(
                "Deepgram provider implementation is not available."
            ) from exc
    if provider_name == "assemblyai":
        try:
            from app.stt.assemblyai import AssemblyAIProvider  # type: ignore

            return AssemblyAIProvider()
        except ImportError as exc:
            raise ProviderNotConfiguredError(
                "AssemblyAI provider implementation is not available."
            ) from exc
    raise ProviderNotConfiguredError(f"Unknown STT provider: {provider_name}")


class FallbackRouter:
    """
    Manages streaming STT provider lifecycle and bounded fallback transitions.

    Preference order:
      1. Deepgram (primary)
      2. AssemblyAI (backup) — ONLY when AssemblyAI key is configured AND
         `fallback_authorized=True`. Never activated silently.
      3. Offline STT status — `offline_stt_available: False` (deferred to P04).
    """

    OFFLINE_STT_AVAILABLE: bool = False

    def __init__(
        self,
        session_id: str,
        audio_source: str,
        api_keys: Dict[str, str],
        fallback_authorized: bool = False,
        primary_provider: str = "deepgram",
        backup_provider: str = "assemblyai",
        max_primary_retries: int = 1,
        max_backup_retries: int = 0,
        provider_factories: Optional[Dict[str, Callable[[], STTProvider]]] = None,
    ) -> None:
        self.session_id = session_id
        self.audio_source = audio_source
        # Keep keys in memory only; never expose in logs or status payloads.
        self._api_keys: Dict[str, str] = {
            k: v.strip() for k, v in api_keys.items() if isinstance(v, str) and v.strip()
        }
        self.fallback_authorized = bool(fallback_authorized)
        self.primary_provider = primary_provider
        self.backup_provider = backup_provider
        self.max_primary_retries = max(0, max_primary_retries)
        self.max_backup_retries = max(0, max_backup_retries)
        self._provider_factories = provider_factories or {}

        self._active_provider: Optional[STTProvider] = None
        self._active_provider_name: Optional[str] = None
        self._attempts: Dict[str, int] = {}
        self._attempted_providers: List[str] = []
        self._fallback_triggered: bool = False
        self._fallback_reason: Optional[str] = None
        self._closed: bool = False

        # Accumulated usage across closed providers in this session.
        self._accumulated_audio_seconds: float = 0.0
        self._accumulated_cost_usd: float = 0.0

        # Bounded deduplication caches to prevent duplicate transcripts across reconnects.
        self._recent_finals: Deque[Tuple[str, str]] = deque(maxlen=128)
        self._last_partial_by_source: Dict[str, str] = {}

    @property
    def active_provider(self) -> Optional[STTProvider]:
        return self._active_provider

    @property
    def active_provider_name(self) -> Optional[str]:
        return self._active_provider_name

    @property
    def fallback_triggered(self) -> bool:
        return self._fallback_triggered

    @property
    def fallback_reason(self) -> Optional[str]:
        return self._fallback_reason

    @property
    def offline_stt_available(self) -> bool:
        return self.OFFLINE_STT_AVAILABLE

    def _has_key(self, provider_name: str) -> bool:
        return bool(self._api_keys.get(provider_name))

    def _create_provider(self, provider_name: str) -> STTProvider:
        factory = self._provider_factories.get(provider_name)
        if factory is not None:
            return factory()
        return _default_provider_factory(provider_name)

    async def _close_active_provider(self) -> None:
        """Close the current provider and snapshot its usage before any switch."""
        provider = self._active_provider
        self._active_provider = None
        if provider is None:
            return
        try:
            usage = provider.get_usage()
            self._accumulated_audio_seconds += max(0.0, float(usage.audio_seconds))
            self._accumulated_cost_usd += max(0.0, float(usage.estimated_cost_usd))
        except Exception:
            pass
        try:
            await provider.disconnect()
        except Exception as exc:
            logger.warning("Error disconnecting STT provider: %s", type(exc).__name__)

    async def _activate_provider(self, provider_name: str) -> None:
        """Close any previous provider, instantiate, and connect the target provider."""
        await self._close_active_provider()
        if self._closed:
            raise FallbackRouterError("FallbackRouter is closed.")

        api_key = self._api_keys.get(provider_name)
        if not api_key:
            raise ProviderNotConfiguredError(
                f"API key for STT provider '{provider_name}' is not configured."
            )

        self._attempts[provider_name] = self._attempts.get(provider_name, 0) + 1
        if provider_name not in self._attempted_providers:
            self._attempted_providers.append(provider_name)

        provider = self._create_provider(provider_name)
        try:
            await provider.connect(self.session_id, self.audio_source, api_key)
        except Exception:
            try:
                await provider.disconnect()
            except Exception:
                pass
            raise

        self._active_provider = provider
        self._active_provider_name = provider_name

    async def start(self) -> str:
        """Connect the primary STT provider (never silently activates paid backup)."""
        if self._closed:
            raise FallbackRouterError("Cannot start a closed FallbackRouter.")
        if not self._has_key(self.primary_provider):
            raise ProviderNotConfiguredError(
                f"Primary STT provider '{self.primary_provider}' is not configured."
            )
        try:
            await self._activate_provider(self.primary_provider)
            return self.primary_provider
        except Exception as exc:
            switched = await self.handle_provider_failure(
                error_code="primary_connect_failed",
                reason=type(exc).__name__,
            )
            if switched is not None:
                return switched
            raise FallbackExhaustedError(
                f"Primary STT provider '{self.primary_provider}' failed and no authorized fallback is available."
            ) from exc

    async def handle_provider_failure(
        self,
        error_code: str = "provider_error",
        reason: str = "",
    ) -> Optional[str]:
        """
        Handle a provider disconnect/error with bounded retries and strict backup gating.

        Closes the previous provider before activating any retry or backup.
        Returns the active provider name after recovery, or None if exhausted/unauthorized.
        """
        await self._close_active_provider()
        if self._closed:
            return None

        current = self._active_provider_name or self.primary_provider

        # 1. If currently on primary, allow bounded primary retries first.
        if current == self.primary_provider:
            primary_limit = 1 + self.max_primary_retries
            while self._attempts.get(self.primary_provider, 0) < primary_limit:
                try:
                    await self._activate_provider(self.primary_provider)
                    return self.primary_provider
                except Exception as exc:
                    logger.warning(
                        "Primary STT retry failed (%s)", type(exc).__name__
                    )
                    await self._close_active_provider()

            # 2. Primary exhausted: check strict backup authorization & key presence.
            if not self.fallback_authorized or not self._has_key(self.backup_provider):
                return None

            backup_limit = 1 + self.max_backup_retries
            while self._attempts.get(self.backup_provider, 0) < backup_limit:
                try:
                    await self._activate_provider(self.backup_provider)
                    self._fallback_triggered = True
                    self._fallback_reason = error_code or reason or "primary_failed"
                    return self.backup_provider
                except Exception as exc:
                    logger.warning(
                        "Backup STT activation failed (%s)", type(exc).__name__
                    )
                    await self._close_active_provider()
            return None

        # 3. Already on backup: allow only bounded backup retries, never loop back to primary.
        if current == self.backup_provider:
            backup_limit = 1 + self.max_backup_retries
            while self._attempts.get(self.backup_provider, 0) < backup_limit:
                try:
                    await self._activate_provider(self.backup_provider)
                    return self.backup_provider
                except Exception:
                    await self._close_active_provider()
            return None

        return None

    async def send_audio(self, pcm_int16_bytes: bytes) -> None:
        """Forward PCM audio to the active STT provider if connected."""
        if self._closed or self._active_provider is None:
            return
        await self._active_provider.send_audio(pcm_int16_bytes)

    def filter_event(self, event: NormalizedSTTEvent) -> Optional[NormalizedSTTEvent]:
        """Suppress duplicate transcripts across provider reconnects/fallbacks."""
        if event.event_type == STTEventType.TRANSCRIPT_FINAL:
            norm = " ".join(event.transcript_text.strip().lower().split())
            if not norm:
                return None
            key = (event.audio_source, norm)
            if key in self._recent_finals:
                return None
            self._recent_finals.append(key)
            self._last_partial_by_source.pop(event.audio_source, None)
            return event

        if event.event_type == STTEventType.TRANSCRIPT_PARTIAL:
            norm = " ".join(event.transcript_text.strip().lower().split())
            if not norm:
                return None
            if self._last_partial_by_source.get(event.audio_source) == norm:
                return None
            self._last_partial_by_source[event.audio_source] = norm
            return event

        return event

    async def close(self) -> None:
        """Permanently close the router and disconnect any active provider."""
        self._closed = True
        await self._close_active_provider()
        self._api_keys.clear()

    def get_usage(self) -> ProviderUsage:
        """Return aggregated audio seconds and estimated cost across providers."""
        audio_s = self._accumulated_audio_seconds
        cost_usd = self._accumulated_cost_usd
        if self._active_provider is not None:
            try:
                cur = self._active_provider.get_usage()
                audio_s += max(0.0, float(cur.audio_seconds))
                cost_usd += max(0.0, float(cur.estimated_cost_usd))
            except Exception:
                pass
        return ProviderUsage(
            provider=self._active_provider_name or self.primary_provider,
            audio_seconds=round(audio_s, 3),
            estimated_cost_usd=round(cost_usd, 6),
            is_estimate=True,
        )

    def get_status(self) -> dict:
        """Return non-sensitive router status (never includes API keys)."""
        provider_status = "disconnected"
        if self._active_provider is not None:
            try:
                provider_status = self._active_provider.get_status()
            except Exception:
                provider_status = "unknown"
        return {
            "active_provider": self._active_provider_name,
            "provider_status": provider_status,
            "fallback_authorized": self.fallback_authorized,
            "fallback_triggered": self._fallback_triggered,
            "fallback_reason": self._fallback_reason,
            "backup_configured": self._has_key(self.backup_provider),
            "offline_stt_available": self.OFFLINE_STT_AVAILABLE,
            "attempted_providers": list(self._attempted_providers),
        }
