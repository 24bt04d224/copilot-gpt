"""Hardware-aware admission control for P04-C offline AI workloads."""

from __future__ import annotations

from dataclasses import dataclass

import psutil

# Estimated memory footprints (MB) on CPU/INT8/Q4
STT_MEMORY_MB: dict[str, float] = {
    "tiny": 150.0,
    "base": 290.0,
    "small": 550.0,
}

LLM_MEMORY_MB: dict[str, float] = {
    "qwen2.5:0.5b": 450.0,
    "qwen2.5:1.5b": 1100.0,
    "qwen2.5:3b": 2200.0,
}

EMBEDDING_MEMORY_MB = 120.0
AUDIO_BUFFER_MB = 64.0
OS_HEADROOM_MB = 1200.0
SAFETY_MARGIN_MB = 512.0


@dataclass(slots=True)
class AdmissionResult:
    admitted: bool
    available_ram_mb: float
    required_ram_mb: float
    reason: str
    degradation_actions: list[str]


def check_offline_admission(
    stt_model: str | None = "tiny",
    llm_model: str | None = "qwen2.5:0.5b",
    embeddings_loaded: bool = True,
    available_ram_mb_override: float | None = None,
) -> AdmissionResult:
    """Check whether available physical RAM safely admits the combined offline workload."""
    avail_mb = (
        available_ram_mb_override
        if available_ram_mb_override is not None
        else psutil.virtual_memory().available / (1024.0 * 1024.0)
    )

    required = AUDIO_BUFFER_MB + OS_HEADROOM_MB + SAFETY_MARGIN_MB
    if stt_model:
        required += STT_MEMORY_MB.get(stt_model, 300.0)
    if llm_model:
        required += LLM_MEMORY_MB.get(llm_model, 1100.0)
    if not embeddings_loaded:
        required += EMBEDDING_MEMORY_MB

    if avail_mb >= required:
        return AdmissionResult(
            admitted=True,
            available_ram_mb=round(avail_mb, 1),
            required_ram_mb=round(required, 1),
            reason="ok",
            degradation_actions=[],
        )

    actions = [
        "use_lexical_fts5_only",
        "reduce_context_length",
        "unload_unused_models",
        "offer_authorized_cloud_fallback",
    ]
    return AdmissionResult(
        admitted=False,
        available_ram_mb=round(avail_mb, 1),
        required_ram_mb=round(required, 1),
        reason=f"Insufficient RAM: {avail_mb:.0f} MB available < {required:.0f} MB required",
        degradation_actions=actions,
    )
