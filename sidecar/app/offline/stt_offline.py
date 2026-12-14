"""Offline Whisper STT provider (Faster-Whisper / CTranslate2 INT8)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

from app.runtime_paths import get_default_offline_whisper_dir
from .guardrails import check_offline_admission

DEFAULT_MODEL_DIR = get_default_offline_whisper_dir()


@dataclass(slots=True)
class OfflineTranscriptResult:
    text: str
    language: str
    duration_s: float
    processing_ms: float
    model_size: str


class OfflineWhisperProvider:
    """CPU INT8 Faster-Whisper wrapper with admission control and lazy loading."""

    def __init__(self, model_size: str = "tiny", model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        self.model_size = model_size
        self.model_dir = model_dir
        self._model = None

    @property
    def is_runtime_installed(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    @property
    def is_model_cached(self) -> bool:
        return (self.model_dir / self.model_size).exists()

    def status(self) -> dict[str, object]:
        return {
            "provider": "offline_whisper",
            "model_size": self.model_size,
            "compute_type": "int8",
            "runtime_installed": self.is_runtime_installed,
            "model_cached": self.is_model_cached,
            "loaded": self._model is not None,
            "model_dir": str(self.model_dir),
        }

    def load(self, available_ram_mb_override: float | None = None) -> None:
        if not self.is_runtime_installed:
            raise RuntimeError("faster-whisper is not installed; offline STT unavailable.")
        adm = check_offline_admission(
            stt_model=self.model_size,
            llm_model=None,
            available_ram_mb_override=available_ram_mb_override,
        )
        if not adm.admitted:
            raise MemoryError(adm.reason)
        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(self.model_dir),
            local_files_only=True,
        )

    def unload(self) -> None:
        self._model = None
