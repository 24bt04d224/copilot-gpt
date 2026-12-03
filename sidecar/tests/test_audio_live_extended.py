"""P01-D1 Agent 4: Extended 2-second live WASAPI capture & RNNoise diagnostic tests."""

from __future__ import annotations

import threading
import time

import pytest

from app.audio.capture import (
    AudioDeviceInfo,
    AudioFrame,
    DualAudioCapture,
    get_default_devices,
    list_wasapi_devices,
)
from app.audio.quality import (
    DEFAULT_SILERO_MODEL_PATH,
    diagnose_rnnoise_fast_cadence,
    run_quality_benchmark,
    summarize_rnnoise_recommendation,
)


def _find_wasapi_device(
    devices: list[AudioDeviceInfo],
    *,
    name_substring: str,
    is_loopback: bool,
) -> AudioDeviceInfo | None:
    for d in devices:
        if d.is_loopback == is_loopback and name_substring.lower() in d.name.lower():
            return d
    return None


def _assert_no_orphan_streams(dual: DualAudioCapture) -> None:
    assert not dual.is_running
    assert not dual.mic.is_running
    assert not dual.system.is_running
    assert dual.mic._stream is None
    assert dual.mic._pa is None
    assert dual.system._stream is None
    assert dual.system._pa is None
    assert dual.mic._monitor_thread is None or not dual.mic._monitor_thread.is_alive()
    assert dual.system._monitor_thread is None or not dual.system._monitor_thread.is_alive()


def test_rnnoise_fast_cadence_diagnosis_and_disabled_by_default():
    """Verify RNNoise remains optional/disabled by default and document fast_cadence root cause."""
    assert DEFAULT_SILERO_MODEL_PATH.exists(), f"Missing Silero VAD model: {DEFAULT_SILERO_MODEL_PATH}"
    diag = diagnose_rnnoise_fast_cadence(vad_model_path=DEFAULT_SILERO_MODEL_PATH)
    assert diag["rnnoise_available"] is True
    assert diag["frame_vs_whole_identical"] is True
    assert float(diag["rms_attenuation_ratio"]) > 2.0
    assert float(diag["pyrnnoise_mean_prob"]) < 0.25
    assert float(diag["silero_rnnoise_truth_median_prob"]) < float(diag["vad_threshold"])

    results = run_quality_benchmark(vad_model_path=DEFAULT_SILERO_MODEL_PATH)
    rec = summarize_rnnoise_recommendation(results)
    assert rec["rnnoise_optional"] is True
    assert rec["rnnoise_enabled_by_default"] is False
    assert "fast_cadence_finding" in rec


def test_live_2s_mic_only_microphone_array():
    """Run a 2-second authorized live WASAPI capture on Microphone Array (mic_only)."""
    devices = list_wasapi_devices()
    defaults = get_default_devices()
    if not devices or defaults.mic is None:
        pytest.skip("No WASAPI microphone device available")

    mic_dev = _find_wasapi_device(devices, name_substring="Microphone Array", is_loopback=False) or defaults.mic
    max_frames = 120
    dual = DualAudioCapture(
        mode="mic_only",
        mic_device_index=mic_dev.index,
        sample_rate=int(mic_dev.default_sample_rate),
        channels=mic_dev.max_input_channels,
        frames_per_buffer=480,
        max_frames=max_frames,
        consent_granted=False,
    )
    dual.start(consent_granted=True)
    collected: list[AudioFrame] = []
    try:
        assert dual.mic.is_running
        assert not dual.system.is_running
        assert dual.mic._last_error is None
        for _ in range(8):
            time.sleep(0.25)
            assert dual.mic.queued_frames <= max_frames
            collected.extend(dual.drain_frames("mic"))
    finally:
        dual.stop()

    _assert_no_orphan_streams(dual)
    # 2.0s @ 48 kHz / 480 samples ~= 200 frames; require >= 50 to tolerate host scheduling jitter
    assert len(collected) >= 50, f"Expected >= 50 mic frames in 2s, got {len(collected)}"
    assert all(f.audio_source == "mic" and f.timestamp > 0 for f in collected)
    assert all(-96.0 <= f.rms_db <= 0.0 for f in collected)
    assert dual.system.total_frames == 0


@pytest.mark.parametrize(
    "device_substring",
    [
        "Headphones (Realtek(R) Audio) [Loopback]",
        "Speakers (Realtek(R) Audio) [Loopback]",
    ],
)
def test_live_2s_system_only_loopback_devices(device_substring: str):
    """Run 2-second authorized live WASAPI captures on Headphones and Speakers loopback."""
    devices = list_wasapi_devices()
    lb_dev = _find_wasapi_device(devices, name_substring=device_substring, is_loopback=True)
    if lb_dev is None:
        pytest.skip(f"WASAPI loopback device not found: {device_substring}")

    max_frames = 120
    dual = DualAudioCapture(
        mode="system_only",
        system_device_index=lb_dev.index,
        sample_rate=int(lb_dev.default_sample_rate),
        channels=lb_dev.max_input_channels,
        frames_per_buffer=480,
        max_frames=max_frames,
        consent_granted=False,
    )
    dual.start(consent_granted=True)
    collected: list[AudioFrame] = []
    try:
        assert not dual.mic.is_running
        assert dual.system.is_running
        assert dual.system._stream is not None
        assert dual.system._last_error is None
        for _ in range(8):
            time.sleep(0.25)
            assert dual.system.queued_frames <= max_frames
            collected.extend(dual.drain_frames("system"))
    finally:
        dual.stop()

    _assert_no_orphan_streams(dual)
    assert dual.mic.total_frames == 0
    # WASAPI loopback may emit 0 frames if endpoint is silent; any emitted frames must be valid.
    assert all(f.audio_source == "system" and f.timestamp > 0 for f in collected)
    assert all(-96.0 <= f.rms_db <= 0.0 for f in collected)


def test_live_2s_both_mode_separate_sources_and_bounded_queues():
    """Run 2-second authorized live capture in 'both' mode with separate source tags."""
    devices = list_wasapi_devices()
    defaults = get_default_devices()
    if not devices or defaults.mic is None or defaults.system is None:
        pytest.skip("Missing default WASAPI mic or loopback device")

    mic_dev = _find_wasapi_device(devices, name_substring="Microphone Array", is_loopback=False) or defaults.mic
    sys_dev = _find_wasapi_device(
        devices, name_substring="Speakers (Realtek(R) Audio) [Loopback]", is_loopback=True
    ) or defaults.system

    max_frames = 80
    dual = DualAudioCapture(
        mode="both",
        mic_device_index=mic_dev.index,
        system_device_index=sys_dev.index,
        sample_rate=int(mic_dev.default_sample_rate),
        channels=mic_dev.max_input_channels,
        frames_per_buffer=480,
        max_frames=max_frames,
        consent_granted=False,
    )
    dual.start(consent_granted=True)
    mic_frames: list[AudioFrame] = []
    sys_frames: list[AudioFrame] = []
    try:
        assert dual.mic.is_running and dual.system.is_running
        for _ in range(8):
            time.sleep(0.25)
            st = dual.stats()
            assert int(st["mic"]["queued_frames"]) <= max_frames
            assert int(st["system"]["queued_frames"]) <= max_frames
            batch = dual.drain_frames()
            mic_frames.extend(f for f in batch if f.audio_source == "mic")
            sys_frames.extend(f for f in batch if f.audio_source == "system")
    finally:
        dual.stop()

    _assert_no_orphan_streams(dual)
    assert len(mic_frames) >= 50, f"Expected >= 50 mic frames in 2s both-mode, got {len(mic_frames)}"
    assert all(f.audio_source == "mic" and f.timestamp > 0 for f in mic_frames)
    assert all(f.audio_source == "system" and f.timestamp > 0 for f in sys_frames)


def test_live_device_switching_and_three_start_stop_cycles():
    """Switch loopback devices mid-stream and run 3 start/stop cycles with 0 orphan streams."""
    devices = list_wasapi_devices()
    defaults = get_default_devices()
    if not devices or defaults.mic is None:
        pytest.skip("No WASAPI devices available")

    mic_dev = _find_wasapi_device(devices, name_substring="Microphone Array", is_loopback=False) or defaults.mic
    hp_lb = _find_wasapi_device(devices, name_substring="Headphones (Realtek(R) Audio) [Loopback]", is_loopback=True)
    spk_lb = _find_wasapi_device(devices, name_substring="Speakers (Realtek(R) Audio) [Loopback]", is_loopback=True)
    if hp_lb is None or spk_lb is None:
        pytest.skip("Need both Headphones and Speakers WASAPI loopback devices for live switch test")

    baseline_threads = threading.active_count()
    dual = DualAudioCapture(
        mode="both",
        mic_device_index=mic_dev.index,
        system_device_index=hp_lb.index,
        sample_rate=int(mic_dev.default_sample_rate),
        channels=mic_dev.max_input_channels,
        frames_per_buffer=480,
        max_frames=100,
        consent_granted=False,
    )

    try:
        # 1) Live device switching between Headphones [Loopback] and Speakers [Loopback]
        dual.start(consent_granted=True)
        time.sleep(0.2)
        assert dual.system.device_index == hp_lb.index
        dual.switch_device(
            "system",
            spk_lb.index,
            sample_rate=int(spk_lb.default_sample_rate),
            channels=spk_lb.max_input_channels,
        )
        time.sleep(0.2)
        assert dual.system.device_index == spk_lb.index
        assert dual.system.is_running
        assert dual.system._last_error is None
        dual.stop()
        _assert_no_orphan_streams(dual)

        # 2) Three repeated start/stop cycles across modes
        for cycle, mode in enumerate(("mic_only", "system_only", "both"), start=1):
            dual.set_mode(mode)  # type: ignore[arg-type]
            dual.start(consent_granted=True)
            time.sleep(0.2)
            frames = dual.drain_frames()
            if mode in ("mic_only", "both"):
                assert any(f.audio_source == "mic" for f in frames), f"Cycle {cycle} ({mode}) produced no mic frames"
            dual.stop()
            _assert_no_orphan_streams(dual)
    finally:
        dual.stop()

    _assert_no_orphan_streams(dual)
    # Allow daemon/portaudio threads a brief moment to wind down; verify no thread leak across cycles
    time.sleep(0.1)
    assert threading.active_count() <= baseline_threads + 1
