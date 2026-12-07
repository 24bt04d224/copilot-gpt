"""Intelligent local provider router with privacy controls and bounded fallback.

Provenance:
- Transient error fallback pattern adapted from:
  ericwang915/interview-copilot (MIT, commit 81528e22361dc2802155472ffea27a1b1eee6f31, src/main/llm.js)
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import BaseLLMProvider
from .models import AnswerMode, ProviderError, ProviderErrorKind
from .quota import QuotaManager


@dataclass(slots=True)
class RoutingDecision:
    provider_id: str
    model: str
    reason: str
    fallback_candidates: list[str]


class ProviderRouter:
    """Selects the best authorized provider locally without an extra LLM call."""

    def __init__(
        self,
        providers: dict[str, BaseLLMProvider],
        quota: QuotaManager,
        gemini_personal_data_approved: bool = False,
        cerebras_enabled: bool = False,
    ) -> None:
        self._providers = providers
        self._quota = quota
        self.gemini_personal_data_approved = gemini_personal_data_approved
        self.cerebras_enabled = cerebras_enabled

    def _is_eligible(self, pid: str, has_personal_context: bool) -> tuple[bool, str | None]:
        prov = self._providers.get(pid)
        if prov is None or not prov.is_configured or not prov.is_healthy:
            return False, "not configured or unhealthy"
        if pid == "cerebras" and not self.cerebras_enabled:
            return False, "cerebras opt-in disabled"
        if pid == "gemini" and has_personal_context and not self.gemini_personal_data_approved:
            return False, "gemini personal data sharing not approved"
        ok, reason = self._quota.can_use(pid)
        if not ok:
            return False, reason
        return True, None

    def select(
        self,
        mode: AnswerMode,
        has_personal_context: bool = False,
        preferred_provider: str | None = None,
    ) -> RoutingDecision:
        if preferred_provider:
            ok, reason = self._is_eligible(preferred_provider, has_personal_context)
            if ok:
                prov = self._providers[preferred_provider]
                return RoutingDecision(
                    provider_id=preferred_provider,
                    model=prov.default_model,
                    reason=f"manual_selection:{preferred_provider}",
                    fallback_candidates=[],
                )
            raise ProviderError(
                preferred_provider,
                ProviderErrorKind.AUTH if "configured" in (reason or "") else ProviderErrorKind.QUOTA_EXHAUSTED,
                f"Preferred provider unavailable: {reason}",
            )

        if mode in (AnswerMode.SYSTEM_DESIGN, AnswerMode.CODING):
            order = ["gemini", "groq", "cerebras", "openai_compat"]
        else:
            order = ["groq", "cerebras", "gemini", "openai_compat"]

        eligible: list[str] = []
        for pid in order:
            ok, _ = self._is_eligible(pid, has_personal_context)
            if ok:
                eligible.append(pid)

        if not eligible:
            raise ProviderError(
                "router",
                ProviderErrorKind.AUTH,
                "No authorized LLM provider is configured and within quota.",
            )

        primary = eligible[0]
        return RoutingDecision(
            provider_id=primary,
            model=self._providers[primary].default_model,
            reason=f"auto_route:{mode.value}",
            fallback_candidates=eligible[1:2],  # bounded to at most 1 fallback
        )
