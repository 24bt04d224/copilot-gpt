"""P01-C Agent 3 tests: CircularBuffer, AudioCapture consent/bounds/recovery, DSP, RNNoise, and SileroVADOnnx."""

from pathlib import Path
import numpy as np
import pytest

from app.audio.capture import AudioCapture, CircularBuffer
from app.audio.dsp import RNNoiseDenoiser, SileroVADOnnx, SpeechSegment, to_mono_16k_float32

SILERO_MODEL_PATH = Path(r"E:\DevTools\AIModels\silero_vad.onnx")


class _FakeStream:
    def __init__(self, fail_active: bool = False):
        self.active = True
        self.closed = False
        self.fail_active = fail_active

    def start_stream(self):
        self.active = True

    def is_active(self):
        if self.fail_active:
            raise OSError("Device disconnected")
        return self.active

    def stop_stream(self):
        self.active = False

    def close(self):
        self.closed = True


class _FakePyAudio:
    def __init__(self, stream: _FakeStream | None = None, fail_open: bool = False):
        self.stream = stream or _FakeStream()
        self.fail_open = fail_open
        self.terminated = False
        self.open_calls = 0

    def open(self, **kwargs):
        self.open_calls += 1
        if self.fail_open:
            raise OSError("Device unavailable")
        return self.stream

    def terminate(self):
        self.terminated = True


def test_circular_buffer_overflow_and_bounded_memory():
    buf = CircularBuffer(capacity_samples=100)
    # Write 70 samples
    buf.write(np.arange(70, dtype=np.int16))
    assert buf.size == 70
    assert buf.dropped_samples == 0

    # Write 60 more -> total 130, 30 dropped, capacity stays 100
    buf.write(np.arange(70, 130, dtype=np.int16))
    assert buf.size == 100
    assert buf.total_written == 130
    assert buf.dropped_samples == 30
    latest = buf.read_latest(100)
    assert len(latest) == 100
    assert latest[0] == 30
    assert latest[-1] == 129

    # Write larger than capacity -> keeps last 100
    buf.write(np.arange(250, dtype=np.int16))
    assert buf.size == 100
    assert buf.dropped_samples == 30 + 250
    latest_big = buf.read_latest(10)
    assert np.array_equal(latest_big, np.arange(240, 250, dtype=np.int16))


def test_audio_capture_consent_gate_and_bounded_queue():
    fake_pa = _FakePyAudio()
    cap = AudioCapture(
        max_frames=3,
        consent_granted=False,
        pyaudio_factory=lambda: fake_pa,
    )

    with pytest.raises(PermissionError):
        cap.start()
    assert not cap.is_running
    assert fake_pa.open_calls == 0

    # Grant consent explicitly
    cap.start(consent_granted=True)
    assert cap.is_running
    assert fake_pa.open_calls == 1

    # Push 5 frames into max_frames=3 queue -> 2 dropped
    frame = np.ones(960, dtype=np.int16)
    for _ in range(5):
        cap.push_frame(frame)
    assert cap.queued_frames == 3
    assert cap.total_frames == 5
    assert cap.dropped_frames == 2

    drained = cap.drain_frames()
    assert len(drained) == 3
    assert cap.queued_frames == 0

    cap.stop()
    cap.stop()  # idempotent
    assert not cap.is_running
    assert fake_pa.stream.closed
    assert fake_pa.terminated


def test_audio_capture_device_error_recovery():
    streams = [_FakeStream(), _FakeStream()]
    idx = {"i": 0}

    def factory():
        s = streams[min(idx["i"], len(streams) - 1)]
        idx["i"] += 1
        return _FakePyAudio(stream=s)

    cap = AudioCapture(
        max_frames=10,
        consent_granted=True,
        auto_recover=True,
        max_reconnect_attempts=2,
        pyaudio_factory=factory,
    )
    cap.start()
    assert cap.is_running

    recovered = cap.handle_device_error(OSError("USB unplugged"))
    assert recovered is True
    assert cap.is_running
    assert cap.reconnect_attempts == 1
    assert cap.last_error is None
    assert streams[0].closed

    cap.stop()
    assert not cap.is_running


def test_resampling_48k_stereo_to_16k_mono():
    # 100 ms @ 48 kHz stereo = 4800 frames * 2 channels
    t = np.arange(4800, dtype=np.float32) / 48000.0
    mono_48k = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    stereo_i16 = np.column_stack((mono_48k, mono_48k)) * 32767.0
    interleaved = stereo_i16.astype(np.int16).ravel()

    out = to_mono_16k_float32(interleaved, src_rate=48000, channels=2)
    assert out.dtype == np.float32
    assert len(out) == 1600
    assert -1.0 <= float(out.min()) <= float(out.max()) <= 1.0
    assert float(np.sqrt(np.mean(out**2))) > 0.25


def test_pyrnnoise_10ms_frame_denoising():
    denoiser = RNNoiseDenoiser(sample_rate=48000)
    assert denoiser.is_available

    rng = np.random.default_rng(123)
    noise = np.clip(rng.normal(0, 0.05, 480 * 30) * 32767, -32768, 32767).astype(np.int16)
    in_rms = float(np.sqrt(np.mean((noise.astype(np.float32) / 32768.0) ** 2)))

    out_frames = []
    for i in range(30):
        frame = noise[i * 480 : (i + 1) * 480]
        denoised, prob = denoiser.process_frame_10ms(frame)
        assert denoised.dtype == np.int16
        assert len(denoised) == 480
        assert 0.0 <= prob <= 1.0
        out_frames.append(denoised)

    out_all = np.concatenate(out_frames)
    out_rms = float(np.sqrt(np.mean((out_all.astype(np.float32) / 32768.0) ** 2)))
    assert out_rms < in_rms * 0.25
    denoiser.reset()


def test_silero_vad_onnx_real_inference_and_segmentation():
    assert SILERO_MODEL_PATH.exists(), f"Missing model at {SILERO_MODEL_PATH}"
    vad = SileroVADOnnx(model_path=SILERO_MODEL_PATH, threshold=0.02, min_speech_frames=2, min_silence_frames=3)
    assert vad.session is not None
    assert vad.state.shape == (2, 1, 128)
    assert vad.state.dtype == np.float32

    # 1. Silence should produce low probability
    silence = np.zeros(512, dtype=np.float32)
    _, sil_prob = vad.is_speech(silence)
    assert 0.0 <= sil_prob < 0.05
    assert vad.state.shape == (2, 1, 128)
    assert vad.last_inference_ms > 0.0

    # 2. Reset state restores zeros
    vad.reset_state()
    assert np.all(vad.state == 0.0)

    # 3. Synthetic speech-like modulated formant signal
    t = np.arange(16000, dtype=np.float32) / 16000.0
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t))
    sig = (
        env
        * (
            0.25 * np.sin(2 * np.pi * 150 * t)
            + 0.20 * np.sin(2 * np.pi * 350 * t)
            + 0.15 * np.sin(2 * np.pi * 700 * t)
            + 0.10 * np.sin(2 * np.pi * 1200 * t)
        )
    ).astype(np.float32)

    vad.reset_state()
    probs = []
    segments: list[SpeechSegment] = []
    for i in range(0, len(sig) - 512 + 1, 512):
        seg = vad.process_frame(sig[i : i + 512])
        if seg is not None:
            segments.append(seg)
        probs.append(seg.max_prob if seg is not None else 0.0)

    # Feed trailing silence to trigger segment emission
    for _ in range(5):
        seg = vad.process_frame(silence)
        if seg is not None:
            segments.append(seg)

    flushed = vad.flush()
    if flushed is not None:
        segments.append(flushed)

    assert len(segments) >= 1
    assert segments[0].duration_ms > 0.0
    assert segments[0].max_prob > sil_prob
