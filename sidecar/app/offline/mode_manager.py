"""Cloud / Hybrid / Offline operating mode manager."""

from __future__ import annotations

from enum import Enum

from .guardrails import check_offline_admission
from .llm_offline import OfflineLLMProvider
from .stt_offline import OfflineWhisperProvider


class OperatingMode(str, Enum):
    CLOUD = "cloud"
    HYBRID = "hybrid"
    OFFLINE = "offline"


class ModeManager:
    def __init__(
        self,
        stt_offline: OfflineWhisperProvider | None = None,
        llm_offline: OfflineLLMProvider | None = None,
    ) -> None:
        self.mode = OperatingMode.CLOUD
        self.stt_offline = stt_offline or OfflineWhisperProvider()
        self.llm_offline = llm_offline or OfflineLLMProvider()

    def set_mode(self, mode: OperatingMode) -> dict[str, object]:
        self.mode = mode
        return self.status()

    def status(self) -> dict[str, object]:
        adm = check_offline_admission(self.stt_offline.model_size, self.llm_offline.default_model)
        offline_ready = self.stt_offline.is_model_cached and adm.admitted
        return {
            "mode": self.mode.value,
            "offline_ready": offline_ready,
            "admission": {
                "admitted": adm.admitted,
                "available_ram_mb": adm.available_ram_mb,
                "required_ram_mb": adm.required_ram_mb,
                "reason": adm.reason,
                "degradation_actions": adm.degradation_actions,
            },
            "stt_offline": self.stt_offline.status(),
            "llm_offline": self.llm_offline.health_status(),
        }
