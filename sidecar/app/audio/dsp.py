"""Low-latency audio DSP: 48->16 kHz resampling, RNNoise, and ONNX Silero VAD."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

try:
    import pyrnnoise
except ImportError:  # pragma: no cover
    pyrnnoise = None


def to_mono_16k_float32(pcm_int16: np.ndarray, src_rate: int = 48000, channels: int = 2) -> np.ndarray:
    """Convert interleaved int16 PCM to mono 16 kHz float32 [-1.0, 1.0]."""
    arr = np.asarray(pcm_int16, dtype=np.float32) / 32768.0
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if channels > 1 and arr.ndim == 1 and len(arr) >= channels:
        usable = (len(arr) // channels) * channels
        arr = arr[:usable].reshape(-1, channels).mean(axis=1)
    elif arr.ndim == 2:
        arr = arr.mean(axis=1)
    if src_rate == 48000:
        return resample_poly(arr, 1, 3).astype(np.float32, copy=False)
    if src_rate == 16000:
        return arr.astype(np.float32, copy=False)

    g = gcd(16000, src_rate)
    return resample_poly(arr, 16000 // g, src_rate // g).astype(np.float32, copy=False)


class RNNoiseDenoiser:
    """48 kHz 10 ms (480-sample) denoiser backed by pyrnnoise."""

    FRAME_SAMPLES = 480
    SAMPLE_RATE = 48000

    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = sample_rate
        self._rn = pyrnnoise.RNNoise(sample_rate=sample_rate) if pyrnnoise is not None else None
        self.last_process_ms: float = 0.0

    @property
    def is_available(self) -> bool:
        return self._rn is not None

    def reset(self) -> None:
        if self._rn is not None:
            self._rn.reset()

    def process_chunk(self, pcm_int16: np.ndarray, partial: bool = False) -> tuple[np.ndarray, list[float]]:
        """Denoise an arbitrary-length 1D int16 PCM chunk at self.sample_rate."""
        arr = np.asarray(pcm_int16, dtype=np.int16).ravel()
        if arr.size == 0:
            return np.empty(0, dtype=np.int16), []
        if self._rn is None:
            return arr.copy(), []

        t0 = time.perf_counter()
        out_frames: list[np.ndarray] = []
        probs: list[float] = []
        for prob, frame in self._rn.denoise_chunk(arr, partial=partial):
            out_frames.append(np.asarray(frame, dtype=np.int16).ravel())
            probs.append(float(np.mean(prob)))
        self.last_process_ms = (time.perf_counter() - t0) * 1000.0
        if not out_frames:
            return np.empty(0, dtype=np.int16), probs
        return np.concatenate(out_frames), probs

    def process_frame_10ms(self, frame_480: np.ndarray) -> tuple[np.ndarray, float]:
        """Denoise a single 10 ms (480-sample @ 48 kHz) mono int16 frame."""
        arr = np.asarray(frame_480, dtype=np.int16).ravel()
        if len(arr) != self.FRAME_SAMPLES:
            raise ValueError(f"Expected {self.FRAME_SAMPLES} samples for 10 ms @ 48 kHz, got {len(arr)}")
        denoised, probs = self.process_chunk(arr, partial=False)
        prob = probs[0] if probs else 0.0
        return denoised, prob


@dataclass
class SpeechSegment:
    """Buffered speech utterance emitted by SileroVADOnnx segmenter."""

    start_sample: int
    end_sample: int
    audio: np.ndarray
    max_prob: float
    mean_prob: float

    @property
    def duration_ms(self) -> float:
        return (len(self.audio) / SileroVADOnnx.SAMPLE_RATE) * 1000.0


class SileroVADOnnx:
    """Direct ONNX Runtime wrapper for Silero VAD (avoids 126.7 MB PyTorch dependency)."""

    FRAME_SAMPLES = 512
    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_path: Path | None = None,
        threshold: float = 0.5,
        min_speech_frames: int = 2,
        min_silence_frames: int = 10,
        pre_roll_frames: int = 2,
        intra_op_num_threads: int = 2,
    ):
        self.threshold = threshold
        self.min_speech_frames = min_speech_frames
        self.min_silence_frames = min_silence_frames
        self.pre_roll_frames = pre_roll_frames
        self.session = None
        self.last_inference_ms: float = 0.0
        self._sr_tensor = np.array(self.SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

        self._sample_cursor = 0
        self._in_speech = False
        self._speech_frames: list[np.ndarray] = []
        self._speech_probs: list[float] = []
        self._silence_count = 0
        self._segment_start_sample = 0
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(0, pre_roll_frames))

        if model_path and Path(model_path).exists() and ort is not None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra_op_num_threads
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

    @property
    def state(self) -> np.ndarray:
        return self._state

    def reset_state(self) -> None:
        """Reset LSTM/GRU hidden state and speech segmenter buffers."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._sample_cursor = 0
        self._in_speech = False
        self._speech_frames.clear()
        self._speech_probs.clear()
        self._silence_count = 0
        self._segment_start_sample = 0
        self._pre_roll.clear()

    def _prepare_chunk(self, frame_16k_f32: np.ndarray) -> np.ndarray:
        chunk = np.asarray(frame_16k_f32, dtype=np.float32).ravel()[: self.FRAME_SAMPLES]
        if len(chunk) < self.FRAME_SAMPLES:
            chunk = np.pad(chunk, (0, self.FRAME_SAMPLES - len(chunk)))
        return chunk

    def is_speech(self, frame_16k_f32: np.ndarray) -> tuple[bool, float]:
        """Return (is_speech, confidence). Falls back to RMS energy if ONNX model absent."""
        chunk = self._prepare_chunk(frame_16k_f32)
        if self.session is None:
            rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
            prob = min(1.0, rms * 12.0)
            return prob >= self.threshold, prob

        t0 = time.perf_counter()
        out, new_state = self.session.run(
            None,
            {
                "input": chunk[np.newaxis, :],
                "state": self._state,
                "sr": self._sr_tensor,
            },
        )
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        self._state = new_state
        prob = float(out[0][0])
        return prob >= self.threshold, prob

    def _emit_segment(self) -> SpeechSegment | None:
        if len(self._speech_frames) < self.min_speech_frames:
            self._speech_frames.clear()
            self._speech_probs.clear()
            self._in_speech = False
            self._silence_count = 0
            return None

        audio = np.concatenate(self._speech_frames).astype(np.float32, copy=False)
        probs = self._speech_probs
        seg = SpeechSegment(
            start_sample=self._segment_start_sample,
            end_sample=self._segment_start_sample + len(audio),
            audio=audio,
            max_prob=max(probs) if probs else 0.0,
            mean_prob=float(sum(probs) / len(probs)) if probs else 0.0,
        )
        self._speech_frames.clear()
        self._speech_probs.clear()
        self._in_speech = False
        self._silence_count = 0
        return seg

    def process_frame(self, frame_16k_f32: np.ndarray) -> SpeechSegment | None:
        """Feed one 512-sample 16 kHz float32 frame and emit a SpeechSegment when speech ends."""
        chunk = self._prepare_chunk(frame_16k_f32)
        speech, prob = self.is_speech(chunk)

        if not self._in_speech:
            if speech:
                self._in_speech = True
                pre = list(self._pre_roll)
                self._segment_start_sample = max(0, self._sample_cursor - len(pre) * self.FRAME_SAMPLES)
                self._speech_frames = pre + [chunk]
                self._speech_probs = [prob]
                self._silence_count = 0
                self._pre_roll.clear()
            else:
                self._pre_roll.append(chunk)
        else:
            self._speech_frames.append(chunk)
            self._speech_probs.append(prob)
            if speech:
                self._silence_count = 0
            else:
                self._silence_count += 1
                if self._silence_count >= self.min_silence_frames:
                    self._sample_cursor += self.FRAME_SAMPLES
                    return self._emit_segment()

        self._sample_cursor += self.FRAME_SAMPLES
        return None

    def flush(self) -> SpeechSegment | None:
        """Flush any in-progress speech segment."""
        if not self._in_speech:
            return None
        return self._emit_segment()
