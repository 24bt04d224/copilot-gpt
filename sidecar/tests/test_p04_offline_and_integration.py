"""P04-C & P04-D tests for hardware-aware offline AI, mode switching, and admission control."""

from __future__ import annotations

import pytest

from app.offline.guardrails import check_offline_admission
from app.offline.llm_offline import OfflineLLMProvider
from app.offline.mode_manager import ModeManager, OperatingMode
from app.offline.stt_offline import OfflineWhisperProvider


def test_offline_admission_accepts_sufficient_ram():
    res = check_offline_admission(
        stt_model="tiny",
        llm_model="qwen2.5:0.5b",
        embeddings_loaded=True,
        available_ram_mb_override=4096.0,
    )
    assert res.admitted is True
    assert res.degradation_actions == []


def test_offline_admission_blocks_unsafe_workload_and_suggests_degradation():
    res = check_offline_admission(
        stt_model="small",
        llm_model="qwen2.5:3b",
        embeddings_loaded=False,
        available_ram_mb_override=1500.0,
    )
    assert res.admitted is False
    assert "use_lexical_fts5_only" in res.degradation_actions
    assert "offer_authorized_cloud_fallback" in res.degradation_actions


def test_offline_llm_rejects_non_localhost_endpoint():
    with pytest.raises(ValueError, match="localhost"):
        OfflineLLMProvider(base_url="http://192.168.1.50:11434")


def test_offline_whisper_and_mode_manager_honest_readiness():
    stt = OfflineWhisperProvider(model_size="tiny")
    llm = OfflineLLMProvider()
    mm = ModeManager(stt_offline=stt, llm_offline=llm)
    st = mm.set_mode(OperatingMode.OFFLINE)
    assert st["mode"] == "offline"
    # Models are not downloaded in P04 without approval, so offline_ready must be False
    assert st["offline_ready"] is False
