"""Windows WASAPI loopback + microphone capture.

Attribution: Adapted from justQrius/live_interview_agent (MIT, commit 772ba4e,
Copyright (c) 2026 Live Interview Agent) — sidecar/src/audio/capture.py.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover
    pyaudio = None


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    default_sample_rate: float
    is_loopback: bool


class CircularBuffer:
    """Thread-safe fixed-capacity ring buffer for int16 PCM audio samples."""

    def __init__(self, capacity_samples: int = 16000 * 30):
        self._buf = np.zeros(capacity_samples, dtype=np.int16)
        self._capacity = capacity_samples
        self._write_pos = 0
        self._size = 0
        self._lock = threading.Lock()

    def write(self, data: np.ndarray) -> None:
        flat = np.asarray(data, dtype=np.int16).ravel()
        n = len(flat)
        if n == 0:
            return
        with self._lock:
            if n >= self._capacity:
                self._buf[:] = flat[-self._capacity :]
                self._write_pos = 0
                self._size = self._capacity
                return
            end = self._write_pos + n
            if end <= self._capacity:
                self._buf[self._write_pos : end] = flat
            else:
                first = self._capacity - self._write_pos
                self._buf[self._write_pos :] = flat[:first]
                self._buf[: n - first] = flat[first:]
            self._write_pos = end % self._capacity
            self._size = min(self._size + n, self._capacity)

    def read_latest(self, num_samples: int) -> np.ndarray:
        with self._lock:
            count = min(num_samples, self._size)
            if count == 0:
                return np.empty(0, dtype=np.int16)
            start = (self._write_pos - count) % self._capacity
            if start < self._write_pos:
                return self._buf[start : self._write_pos].copy()
            return np.concatenate((self._buf[start:], self._buf[: self._write_pos]))


def list_wasapi_devices() -> list[AudioDeviceInfo]:
    """Enumerate Windows WASAPI microphone and loopback devices without virtual cables."""
    if pyaudio is None:
        return []
    p = pyaudio.PyAudio()
    devices: list[AudioDeviceInfo] = []
    try:
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_idx = wasapi_info["index"]
        except OSError:
            wasapi_idx = None

        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if wasapi_idx is not None and info.get("hostApi") != wasapi_idx:
                continue
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            devices.append(
                AudioDeviceInfo(
                    index=i,
                    name=str(info.get("name", f"Device {i}")),
                    max_input_channels=int(info["maxInputChannels"]),
                    default_sample_rate=float(info.get("defaultSampleRate", 48000.0)),
                    is_loopback=bool(info.get("isLoopbackDevice", False)),
                )
            )
    finally:
        p.terminate()
    return devices
