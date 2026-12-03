"""Windows WASAPI loopback + microphone capture.

Attribution: Adapted from justQrius/live_interview_agent (MIT, commit 772ba4e,
Copyright (c) 2026 Live Interview Agent) — sidecar/src/audio/capture.py.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover
    pyaudio = None

logger = logging.getLogger(__name__)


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
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self._buf = np.zeros(capacity_samples, dtype=np.int16)
        self._capacity = capacity_samples
        self._write_pos = 0
        self._size = 0
        self._total_written = 0
        self._dropped_samples = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        with self._lock:
            return self._size

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total_written

    @property
    def dropped_samples(self) -> int:
        with self._lock:
            return self._dropped_samples

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0)
            self._write_pos = 0
            self._size = 0

    def write(self, data: np.ndarray) -> None:
        flat = np.asarray(data, dtype=np.int16).ravel()
        n = len(flat)
        if n == 0:
            return
        with self._lock:
            self._total_written += n
            overflow = (self._size + n) - self._capacity
            if overflow > 0:
                self._dropped_samples += overflow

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
        if num_samples <= 0:
            return np.empty(0, dtype=np.int16)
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


class AudioCapture:
    """Thread-safe bounded-queue audio capture with explicit consent gate and recovery."""

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int = 48000,
        channels: int = 2,
        frames_per_buffer: int = 480,
        max_frames: int = 200,
        consent_granted: bool = False,
        ring_buffer: CircularBuffer | None = None,
        auto_recover: bool = True,
        max_reconnect_attempts: int = 3,
        pyaudio_factory: Callable[[], object] | None = None,
    ):
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if frames_per_buffer <= 0:
            raise ValueError("frames_per_buffer must be positive")

        self.device_index = device_index
        self.sample_rate = sample_rate
        self.channels = channels
        self.frames_per_buffer = frames_per_buffer
        self.max_frames = max_frames
        self.consent_granted = bool(consent_granted)
        self.ring_buffer = ring_buffer
        self.auto_recover = auto_recover
        self.max_reconnect_attempts = max_reconnect_attempts
        self._pyaudio_factory = pyaudio_factory or (pyaudio.PyAudio if pyaudio is not None else None)

        self._lock = threading.RLock()
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_frames)
        self._dropped_frames = 0
        self._total_frames = 0
        self._reconnect_attempts = 0
        self._last_error: str | None = None
        self._running = False
        self._pa = None
        self._stream = None
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped_frames

    @property
    def total_frames(self) -> int:
        with self._lock:
            return self._total_frames

    @property
    def queued_frames(self) -> int:
        return self._queue.qsize()

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def reconnect_attempts(self) -> int:
        with self._lock:
            return self._reconnect_attempts

    def push_frame(self, pcm: np.ndarray) -> bool:
        """Enqueue a captured PCM frame, dropping oldest/incoming on overflow."""
        arr = np.asarray(pcm, dtype=np.int16).ravel()
        if self.ring_buffer is not None and len(arr) > 0:
            self.ring_buffer.write(arr)
        with self._lock:
            self._total_frames += 1
        try:
            self._queue.put_nowait(arr)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_frames += 1
            return False

    def read_frame(self, timeout: float = 0.05) -> np.ndarray | None:
        """Pop the next queued PCM frame, or None on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain_frames(self) -> list[np.ndarray]:
        """Drain all currently queued frames without blocking."""
        frames: list[np.ndarray] = []
        while True:
            try:
                frames.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return frames

    def _open_stream(self) -> None:
        if self._pyaudio_factory is None:
            raise RuntimeError("pyaudiowpatch is not installed")
        pa = self._pyaudio_factory()
        pa_format = pyaudio.paInt16 if pyaudio is not None else 8
        try:
            stream = pa.open(
                format=pa_format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.frames_per_buffer,
                stream_callback=self._on_audio_callback,
            )
            if hasattr(stream, "start_stream"):
                stream.start_stream()
        except Exception:
            try:
                pa.terminate()
            except Exception:
                pass
            raise
        self._pa = pa
        self._stream = stream

    def _close_stream_handles(self) -> None:
        stream = self._stream
        pa = self._pa
        self._stream = None
        self._pa = None
        if stream is not None:
            try:
                if hasattr(stream, "is_active") and stream.is_active():
                    stream.stop_stream()
            except Exception as exc:
                logger.debug("Error stopping stream: %s", exc)
            try:
                stream.close()
            except Exception as exc:
                logger.debug("Error closing stream: %s", exc)
        if pa is not None:
            try:
                pa.terminate()
            except Exception as exc:
                logger.debug("Error terminating PyAudio: %s", exc)

    def _on_audio_callback(self, in_data, frame_count, time_info, status_flags):
        pa_continue = pyaudio.paContinue if pyaudio is not None else 0
        pa_abort = pyaudio.paAbort if pyaudio is not None else 2
        if self._stop_event.is_set():
            return (None, pa_abort)
        if status_flags:
            logger.warning("Audio stream status flags: %s", status_flags)
        if in_data:
            samples = np.frombuffer(in_data, dtype=np.int16).copy()
            self.push_frame(samples)
        return (None, pa_continue)

    def handle_device_error(self, error: Exception | str) -> bool:
        """Handle stream disconnection/error and attempt bounded recovery if enabled."""
        with self._lock:
            self._last_error = str(error)
            self._close_stream_handles()
            if not self._running or self._stop_event.is_set():
                return False
            if not self.auto_recover or self._reconnect_attempts >= self.max_reconnect_attempts:
                self._running = False
                return False
            self._reconnect_attempts += 1
            try:
                self._open_stream()
                self._last_error = None
                return True
            except Exception as exc:
                self._last_error = str(exc)
                self._running = False
                return False

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(0.25):
            with self._lock:
                if not self._running:
                    break
                stream = self._stream
            if stream is None:
                continue
            try:
                if hasattr(stream, "is_active") and not stream.is_active():
                    self.handle_device_error("Audio stream became inactive")
            except OSError as exc:
                self.handle_device_error(exc)
            except Exception as exc:
                self.handle_device_error(exc)

    def start(self, consent_granted: bool | None = None) -> None:
        """Start audio capture. Raises PermissionError unless explicit consent is granted."""
        with self._lock:
            effective_consent = self.consent_granted if consent_granted is None else bool(consent_granted)
            if not effective_consent:
                raise PermissionError("Audio capture refused: explicit consent_granted=True is required.")
            self.consent_granted = True
            if self._running:
                return
            self._stop_event.clear()
            self._last_error = None
            self._reconnect_attempts = 0
            try:
                self._open_stream()
            except Exception as exc:
                self._last_error = str(exc)
                self._running = False
                raise
            self._running = True
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                name="audio-capture-monitor",
                daemon=True,
            )
            self._monitor_thread.start()

    def stop(self) -> None:
        """Idempotently stop capture, close stream handles, and join monitor thread."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            self._close_stream_handles()
            thread = self._monitor_thread
            self._monitor_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
