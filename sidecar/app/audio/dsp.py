"""Low-latency audio DSP: 48->16 kHz resampling, RNNoise, and ONNX Silero VAD."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.signal import resample_poly

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


def to_mono_16k_float32(pcm_int16: np.ndarray, src_rate: int = 48000, channels: int = 2) -> np.ndarray:
    """Convert interleaved int16 PCM to mono 16 kHz float32 [-1.0, 1.0]."""
    arr = np.asarray(pcm_int16, dtype=np.float32) / 32768.0
    if channels > 1 and arr.ndim == 1 and len(arr) >= channels:
        arr = arr.reshape(-1, channels).mean(axis=1)
    elif arr.ndim == 2:
        arr = arr.mean(axis=1)
    if src_rate == 48000:
        return resample_poly(arr, 1, 3).astype(np.float32, copy=False)
    if src_rate == 16000:
        return arr.astype(np.float32, copy=False)
    from math import gcd

    g = gcd(16000, src_rate)
    return resample_poly(arr, 16000 // g, src_rate // g).astype(np.float32, copy=False)


class SileroVADOnnx:
    """Direct ONNX Runtime wrapper for Silero VAD (avoids 126.7 MB PyTorch dependency)."""

    def __init__(self, model_path: Path | None = None, threshold: float = 0.5):
        self.threshold = threshold
        self.session = None
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        if model_path and model_path.exists() and ort is not None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def is_speech(self, frame_16k_f32: np.ndarray) -> tuple[bool, float]:
        """Return (is_speech, confidence). Falls back to RMS energy if ONNX model absent."""
        if self.session is None:
            rms = float(np.sqrt(np.mean(np.square(frame_16k_f32)))) if len(frame_16k_f32) else 0.0
            prob = min(1.0, rms * 12.0)
            return prob >= self.threshold, prob

        chunk = frame_16k_f32[:512]
        if len(chunk) < 512:
            chunk = np.pad(chunk, (0, 512 - len(chunk)))
        out, self._state = self.session.run(
            None,
            {
                "input": chunk[np.newaxis, :],
                "state": self._state,
                "sr": np.array(16000, dtype=np.int64),
            },
        )
        prob = float(out[0][0])
        return prob >= self.threshold, prob
