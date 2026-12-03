"""P01-D Agent 2 tests: 3-mode WASAPI capture, device switching, live 0.5s capture, and quality pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from app.audio.capture import (
    AudioCapture,
    AudioFrame,
    DualAudioCapture,
    compute_rms_db,
    get_default_devices,
    list_wasapi_devices,
)
from app.audio.quality import (
    DEFAULT_SILERO_MODEL_PATH,
    run_quality_benchmark,
    summarize_rnnoise_recommendation,
)


class _FakeStream:
    def __init__(self):
        self.active = True
        self.closed = False

    def start_stream(self):
        self.active = True

    def is_active(self):
        return self.active

    def stop_stream(self):
        self.active = False

    def close(self):
        self.closed = True


class _FakePyAudio:
    def __init__(self, devices: list[dict] | None = None):
        self.streams: list[_FakeStream] = []
        self.open_kwargs: list[dict] = []
        self.terminated = False
        self._devices = devices or [
            {
                "index": 12,
                "name": "Microphone Array (Intel)",
                "hostApi": 2,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000.0,
                "isLoopbackDevice": False,
            },
            {
                "index": 14,
                "name": "Speakers (Realtek(R) Audio) [Loopback]",
                "hostApi": 2,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000.0,
                "isLoopbackDevice": True,
            },
        ]

    def get_host_api_info_by_type(self, _host_api_type):
        return {"index": 2, "defaultInputDevice": 12, "defaultOutputDevice": 10}

    def get_device_count(self):
        return len(self._devices)

    def get_device_info_by_index(self, idx: int):
        for d in self._devices:
            if d["index"] == idx:
                return d
        return self._devices[0]

    def get_default_wasapi_loopback(self):
        return self._devices[-1]

    def open(self, **kwargs):
        s = _FakeStream()
        self.streams.append(s)
        self.open_kwargs.append(kwargs)
        return s

    def terminate(self):
        self.terminated = True


def test_consent_required_and_no_auto_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pa = _FakePyAudio()
    dual = DualAudioCapture(mode="both", consent_granted=False, pyaudio_factory=lambda: pa)
    assert not dual.is_running
    assert len(pa.streams) == 0

    with pytest.raises(PermissionError):
        dual.start()
    assert not dual.is_running
    assert list(tmp_path.iterdir()) == []


def test_three_capture_modes_and_separate_sources():
    pa = _FakePyAudio()
    dual = DualAudioCapture(
        mode="mic_only",
        mic_device_index=12,
        system_device_index=14,
        max_frames=3,
        pyaudio_factory=lambda: pa,
    )
    dual.start(consent_granted=True)
    assert dual.mic.is_running
    assert not dual.system.is_running

    # Switch to system_only
    dual.set_mode("system_only")
    assert not dual.mic.is_running
    assert dual.system.is_running

    # Switch to both
    dual.set_mode("both")
    assert dual.mic.is_running
    assert dual.system.is_running

    # Push frames to each source and verify separate audio_source, timestamps, rms_db, and overflow
    t_sig = (0.25 * 32767.0 * np.sin(np.linspace(0, 20, 480))).astype(np.int16)
    for _ in range(4):
        dual.mic.push_frame(t_sig)
    dual.system.push_frame(np.zeros(480, dtype=np.int16))

    assert dual.mic.queued_frames == 3
    assert dual.mic.dropped_frames == 1
    assert dual.system.queued_frames == 1

    frames = dual.drain_frames()
    assert len(frames) == 4
    assert all(isinstance(f, AudioFrame) for f in frames)
    mic_frames = [f for f in frames if f.audio_source == "mic"]
    sys_frames = [f for f in frames if f.audio_source == "system"]
    assert len(mic_frames) == 3
    assert len(sys_frames) == 1
    assert all(f.timestamp > 0 for f in frames)
    assert mic_frames[0].rms_db > -30.0
    assert sys_frames[0].rms_db == -96.0

    dual.stop()
    assert not dual.is_running
    assert all(s.closed for s in pa.streams)

    with pytest.raises(ValueError):
        dual.set_mode("invalid_mode")  # type: ignore[arg-type]


def test_default_device_detection_and_device_switching():
    pa = _FakePyAudio()
    defaults = get_default_devices(pyaudio_factory=lambda: pa)
    assert defaults.mic is not None
    assert defaults.mic.index == 12
    assert not defaults.mic.is_loopback
    assert defaults.system is not None
    assert defaults.system.index == 14
    assert defaults.system.is_loopback
    assert pa.terminated

    dual = DualAudioCapture(
        mode="both",
        mic_device_index=12,
        system_device_index=14,
        pyaudio_factory=lambda: pa,
    )
    dual.start(consent_granted=True)
    dual.switch_device("mic", 99, sample_rate=44100, channels=1)
    assert dual.mic.device_index == 99
    assert dual.mic.sample_rate == 44100
    assert dual.mic.channels == 1
    assert dual.mic.is_running
    assert pa.streams[0].closed
    assert pa.open_kwargs[-1]["input_device_index"] == 99

    dual.stop()
    assert not dual.is_running


def test_compute_rms_db():
    silence = np.zeros(480, dtype=np.int16)
    assert compute_rms_db(silence) == -96.0
    full_scale = np.full(480, 32767, dtype=np.int16)
    assert -0.1 <= compute_rms_db(full_scale) <= 0.0


def test_live_wasapi_mic_and_loopback_capture():
    """Real 0.5 s authorized Windows WASAPI capture on Microphone Array + Speakers [Loopback]."""
    devices = list_wasapi_devices()
    defaults = get_default_devices()
    if not devices or defaults.mic is None or defaults.system is None:
        pytest.skip("No WASAPI devices available on host")

    mic_dev = next((d for d in devices if not d.is_loopback and "Microphone Array" in d.name), defaults.mic)
    spk_loopback = next(
        (d for d in devices if d.is_loopback and "Speakers (Realtek(R) Audio) [Loopback]" in d.name),
        defaults.system,
    )

    # 1. Verify Microphone Array + Speakers [Loopback] open, active state, and clean close
    dual_spk = DualAudioCapture(
        mode="both",
        mic_device_index=mic_dev.index,
        system_device_index=spk_loopback.index,
        sample_rate=int(mic_dev.default_sample_rate),
        channels=mic_dev.max_input_channels,
        frames_per_buffer=480,
        max_frames=200,
        consent_granted=False,
    )
    dual_spk.start(consent_granted=True)
    assert dual_spk.mic.is_running
    assert dual_spk.system.is_running
    time.sleep(0.5)
    mic_frames = dual_spk.drain_frames("mic")
    _ = dual_spk.drain_frames("system")
    assert len(mic_frames) >= 10, f"Expected >=10 mic frames in 0.5s, got {len(mic_frames)}"
    assert all(f.audio_source == "mic" and f.timestamp > 0 for f in mic_frames)
    assert all(-96.0 <= f.rms_db <= 0.0 for f in mic_frames)
    dual_spk.stop()
    assert not dual_spk.is_running
    assert dual_spk.mic._stream is None and dual_spk.system._stream is None

    # 2. If default loopback differs from Speakers loopback, also verify non-blocking read on active default loopback
    if defaults.system.index != spk_loopback.index:
        cap_lb = AudioCapture(
            device_index=defaults.system.index,
            sample_rate=int(defaults.system.default_sample_rate),
            channels=defaults.system.max_input_channels,
            frames_per_buffer=480,
            max_frames=200,
            consent_granted=True,
            audio_source="system",
        )
        cap_lb.start(consent_granted=True)
        time.sleep(0.25)
        lb_frames = cap_lb.drain_audio_frames()
        cap_lb.stop()
        assert not cap_lb.is_running
        assert cap_lb._stream is None
        assert all(f.audio_source == "system" and f.timestamp > 0 for f in lb_frames)


def test_quality_pipeline_raw_vs_rnnoise_vs_silero_vad():
    assert DEFAULT_SILERO_MODEL_PATH.exists(), f"Missing Silero VAD model: {DEFAULT_SILERO_MODEL_PATH}"
    results = run_quality_benchmark(vad_model_path=DEFAULT_SILERO_MODEL_PATH)
    assert len(results) == 12  # 6 scenarios x 2 modes

    rec = summarize_rnnoise_recommendation(results)
    assert rec["rnnoise_optional"] is True

    by_key = {(r.scenario, r.mode): r for r in results}
    # RNNoise should improve SNR on stationary fan noise
    assert by_key[("fan_noise", "rnnoise")].output_snr_db > by_key[("fan_noise", "raw")].output_snr_db
    # Per-frame latency must remain well under real-time 32 ms Silero frame budget
    assert all(r.avg_frame_latency_ms < 20.0 for r in results)
