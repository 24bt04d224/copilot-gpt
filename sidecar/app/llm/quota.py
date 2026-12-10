"""Free-first quota and usage accounting for P03 LLM providers."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class ProviderQuotaConfig:
    rpm_limit: int = 30
    tpm_limit: int = 8_000
    daily_request_limit: int = 1000
    daily_token_limit: int = 500_000
    tier: str = "free_tier"


@dataclass
class ProviderUsageState:
    day_key: str = ""
    daily_requests: int = 0
    daily_input_tokens: int = 0
    daily_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    recent_timestamps: deque[float] = field(default_factory=deque)
    recent_tokens: deque[tuple[float, int]] = field(default_factory=deque)


class QuotaManager:
    """Tracks RPM, TPM, daily requests, and token budgets per provider."""

    def __init__(self, configs: dict[str, ProviderQuotaConfig] | None = None) -> None:
        self._configs: dict[str, ProviderQuotaConfig] = configs or {
            "groq": ProviderQuotaConfig(rpm_limit=30, tpm_limit=8_000, daily_request_limit=1000, daily_token_limit=500_000, tier="free_tier"),
            "cerebras": ProviderQuotaConfig(rpm_limit=30, tpm_limit=60_000, daily_request_limit=1000, daily_token_limit=500_000, tier="free_tier"),
            "gemini": ProviderQuotaConfig(rpm_limit=15, tpm_limit=250_000, daily_request_limit=1500, daily_token_limit=1_000_000, tier="free_tier"),
            "openai_compat": ProviderQuotaConfig(rpm_limit=30, tpm_limit=60_000, daily_request_limit=1000, daily_token_limit=500_000, tier="opt_in"),
        }
        self._state: dict[str, ProviderUsageState] = {}

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def _get_state(self, provider: str) -> ProviderUsageState:
        today = self._today()
        st = self._state.setdefault(provider, ProviderUsageState(day_key=today))
        if st.day_key != today:
            st.day_key = today
            st.daily_requests = 0
            st.daily_input_tokens = 0
            st.daily_output_tokens = 0
            st.estimated_cost_usd = 0.0
        now = time.monotonic()
        while st.recent_timestamps and now - st.recent_timestamps[0] > 60.0:
            st.recent_timestamps.popleft()
        while st.recent_tokens and now - st.recent_tokens[0][0] > 60.0:
            st.recent_tokens.popleft()
        return st

    def can_use(self, provider: str) -> tuple[bool, str | None]:
        cfg = self._configs.get(provider, ProviderQuotaConfig())
        st = self._get_state(provider)
        if len(st.recent_timestamps) >= cfg.rpm_limit:
            return False, f"{provider} RPM limit ({cfg.rpm_limit}) reached"
        tpm_used = sum(tok for _, tok in st.recent_tokens)
        if cfg.tpm_limit > 0 and tpm_used >= cfg.tpm_limit:
            return False, f"{provider} TPM limit ({cfg.tpm_limit}) reached"
        if st.daily_requests >= cfg.daily_request_limit:
            return False, f"{provider} daily request limit ({cfg.daily_request_limit}) reached"
        if (st.daily_input_tokens + st.daily_output_tokens) >= cfg.daily_token_limit:
            return False, f"{provider} daily token limit ({cfg.daily_token_limit}) reached"
        return True, None

    def record_usage(self, provider: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        st = self._get_state(provider)
        now = time.monotonic()
        st.recent_timestamps.append(now)
        in_tok = max(0, input_tokens)
        out_tok = max(0, output_tokens)
        if (in_tok + out_tok) > 0:
            st.recent_tokens.append((now, in_tok + out_tok))
        st.daily_requests += 1
        st.daily_input_tokens += in_tok
        st.daily_output_tokens += out_tok

    def snapshot(self, provider: str) -> dict[str, object]:
        cfg = self._configs.get(provider, ProviderQuotaConfig())
        st = self._get_state(provider)
        allowed, reason = self.can_use(provider)
        return {
            "provider": provider,
            "tier": cfg.tier,
            "rpm_used": len(st.recent_timestamps),
            "rpm_limit": cfg.rpm_limit,
            "daily_requests": st.daily_requests,
            "daily_request_limit": cfg.daily_request_limit,
            "daily_tokens": st.daily_input_tokens + st.daily_output_tokens,
            "daily_token_limit": cfg.daily_token_limit,
            "estimated_cost_usd": st.estimated_cost_usd,
            "available": allowed,
            "reason": reason,
        }
