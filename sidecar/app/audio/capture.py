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
from typing import Callable, Literal

import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover
    pyaudio = None

logger = logging.getLogger(__name__)

CaptureMode = Literal["mic_only", "system_only", "both"]
AudioSource = Literal["mic", "system"]
VALID_CAPTURE_MODES: tuple[CaptureMode, ...] = ("mic_only", "system_only", "both")


def compute_rms_db(pcm: np.ndarray, floor_db: float = -96.0) -> float:
    """Compute RMS input level in dBFS for int16 or float32 PCM samples."""
    arr = np.asarray(pcm)
    if arr.size == 0:
        return floor_db
    if np.issubdtype(arr.dtype, np.integer):
        samples = arr.astype(np.float32) / 32768.0
    else:
        samples = arr.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms <= 1e-10:
        return floor_db
    return max(floor_db, float(20.0 * np.log10(rms)))


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    default_sample_rate: float
    is_loopback: bool


@dataclass(frozen=True)
class DefaultDevices:
    """Detected default WASAPI microphone and system loopback devices."""

    mic: AudioDeviceInfo | None
    system: AudioDeviceInfo | None


@dataclass(frozen=True)
class AudioFrame:
    """Timestamped PCM audio frame with source identity and RMS level."""

    samples: np.ndarray
    timestamp: float
    audio_source: AudioSource
    sample_rate: int
    channels: int
    rms_db: float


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


def _info_to_device(index: int, info: dict) -> AudioDeviceInfo:
    return AudioDeviceInfo(
        index=index,
        name=str(info.get("name", f"Device {index}")),
        max_input_channels=int(info["maxInputChannels"]),
        default_sample_rate=float(info.get("defaultSampleRate", 48000.0)),
        is_loopback=bool(info.get("isLoopbackDevice", False)),
    )


def list_wasapi_devices(pyaudio_factory: Callable[[], object] | None = None) -> list[AudioDeviceInfo]:
    """Enumerate Windows WASAPI microphone and loopback devices without virtual cables."""
    factory = pyaudio_factory or (pyaudio.PyAudio if pyaudio is not None else None)
    if factory is None:
        return []
    p = factory()
    devices: list[AudioDeviceInfo] = []
    try:
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI if pyaudio is not None else 13)
            wasapi_idx = wasapi_info["index"]
        except OSError:
            wasapi_idx = None

        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if wasapi_idx is not None and info.get("hostApi") != wasapi_idx:
                continue
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            devices.append(_info_to_device(int(info.get("index", i)), info))
    finally:
        p.terminate()
    return devices


def get_default_devices(pyaudio_factory: Callable[[], object] | None = None) -> DefaultDevices:
    """Detect default Windows WASAPI microphone and system loopback devices."""
    factory = pyaudio_factory or (pyaudio.PyAudio if pyaudio is not None else None)
    if factory is None:
        return DefaultDevices(mic=None, system=None)

    p = factory()
    try:
        wasapi_idx = None
        default_in_idx = None
        default_out_idx = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI if pyaudio is not None else 13)
            wasapi_idx = wasapi_info.get("index")
            default_in_idx = wasapi_info.get("defaultInputDevice")
            default_out_idx = wasapi_info.get("defaultOutputDevice")
        except OSError:
            pass

        devices: list[AudioDeviceInfo] = []
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if wasapi_idx is not None and info.get("hostApi") != wasapi_idx:
                continue
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            devices.append(_info_to_device(int(info.get("index", i)), info))

        mics = [d for d in devices if not d.is_loopback]
        loopbacks = [d for d in devices if d.is_loopback]

        default_mic = next((d for d in mics if d.index == default_in_idx), None)
        if default_mic is None and mics:
            default_mic = mics[0]

        default_sys: AudioDeviceInfo | None = None
        if hasattr(p, "get_default_wasapi_loopback"):
            try:
                lb_info = p.get_default_wasapi_loopback()
                if lb_info is not None:
                    lb_idx = int(lb_info["index"])
                    default_sys = next((d for d in loopbacks if d.index == lb_idx), None)
                    if default_sys is None and int(lb_info.get("maxInputChannels", 0)) > 0:
                        default_sys = _info_to_device(lb_idx, lb_info)
            except OSError:
                pass

        if default_sys is None and default_out_idx is not None and default_out_idx >= 0:
            try:
                out_info = p.get_device_info_by_index(int(default_out_idx))
                out_name = str(out_info.get("name", ""))
                default_sys = next((d for d in loopbacks if out_name and out_name in d.name), None)
            except OSError:
                pass

        if default_sys is None and loopbacks:
            default_sys = loopbacks[0]

        return DefaultDevices(mic=default_mic, system=default_sys)
    finally:
        p.terminate()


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
        audio_source: AudioSource = "mic",
    ):
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if frames_per_buffer <= 0:
            raise ValueError("frames_per_buffer must be positive")
        if audio_source not in ("mic", "system"):
            raise ValueError(f"audio_source must be 'mic' or 'system', got {audio_source!r}")

        self.device_index = device_index
        self.sample_rate = sample_rate
        self.channels = channels
        self.frames_per_buffer = frames_per_buffer
        self.max_frames = max_frames
        self.consent_granted = bool(consent_granted)
        self.ring_buffer = ring_buffer
        self.auto_recover = auto_recover
        self.max_reconnect_attempts = max_reconnect_attempts
        self.audio_source: AudioSource = audio_source
        self._pyaudio_factory = pyaudio_factory or (pyaudio.PyAudio if pyaudio is not None else None)

        self._lock = threading.RLock()
        self._queue: queue.Queue[AudioFrame] = queue.Queue(maxsize=max_frames)
        self._dropped_frames = 0
        self._total_frames = 0
        self._reconnect_attempts = 0
        self._last_error: str | None = None
        self._latest_rms_db: float = -96.0
        self._last_timestamp: float = 0.0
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

    @property
    def latest_rms_db(self) -> float:
        with self._lock:
            return self._latest_rms_db

    @property
    def last_timestamp(self) -> float:
        with self._lock:
            return self._last_timestamp

    def push_frame(self, pcm: np.ndarray, timestamp: float | None = None) -> bool:
        """Enqueue a timestamped PCM frame, dropping incoming on overflow."""
        arr = np.asarray(pcm, dtype=np.int16).ravel()
        ts = time.time() if timestamp is None else float(timestamp)
        rms_db = compute_rms_db(arr)
        frame = AudioFrame(
            samples=arr,
            timestamp=ts,
            audio_source=self.audio_source,
            sample_rate=self.sample_rate,
            channels=self.channels,
            rms_db=rms_db,
        )
        if self.ring_buffer is not None and len(arr) > 0:
            self.ring_buffer.write(arr)
        with self._lock:
            self._total_frames += 1
            self._latest_rms_db = rms_db
            self._last_timestamp = ts
        try:
            self._queue.put_nowait(frame)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_frames += 1
            return False

    def read_audio_frame(self, timeout: float = 0.05) -> AudioFrame | None:
        """Pop the next queued AudioFrame (with timestamp, source, rms_db), or None on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain_audio_frames(self) -> list[AudioFrame]:
        """Drain all currently queued AudioFrames without blocking."""
        frames: list[AudioFrame] = []
        while True:
            try:
                frames.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return frames

    def read_frame(self, timeout: float = 0.05) -> np.ndarray | None:
        """Pop the next queued PCM sample array, or None on timeout."""
        frame = self.read_audio_frame(timeout=timeout)
        return frame.samples if frame is not None else None

    def drain_frames(self) -> list[np.ndarray]:
        """Drain all currently queued PCM sample arrays without blocking."""
        return [f.samples for f in self.drain_audio_frames()]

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
            logger.warning("Audio stream status flags (%s): %s", self.audio_source, status_flags)
        if in_data:
            samples = np.frombuffer(in_data, dtype=np.int16).copy()
            self.push_frame(samples, timestamp=time.time())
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

    def switch_device(
        self,
        device_index: int | None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> None:
        """Switch capture device cleanly, reopening the stream if currently running."""
        with self._lock:
            was_running = self._running
            if was_running:
                self._close_stream_handles()
            self.device_index = device_index
            if sample_rate is not None:
                self.sample_rate = sample_rate
            if channels is not None:
                self.channels = channels
            if was_running:
                if not self.consent_granted:
                    self._running = False
                    raise PermissionError("Audio capture refused: explicit consent_granted=True is required.")
                self._last_error = None
                self._reconnect_attempts = 0
                try:
                    self._open_stream()
                except Exception as exc:
                    self._last_error = str(exc)
                    self._running = False
                    raise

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
                name=f"audio-capture-monitor-{self.audio_source}",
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


class DualAudioCapture:
    """Dual-stream WASAPI coordinator supporting mic_only, system_only, and both modes.

    Never auto-captures on startup (requires explicit consent_granted=True) and does not
    persist raw audio to disk. Preserves separate audio_source ('mic' vs 'system') tags.
    """

    def __init__(
        self,
        mode: CaptureMode = "both",
        mic_device_index: int | None = None,
        system_device_index: int | None = None,
        sample_rate: int = 48000,
        channels: int = 2,
        frames_per_buffer: int = 480,
        max_frames: int = 200,
        consent_granted: bool = False,
        auto_recover: bool = True,
        pyaudio_factory: Callable[[], object] | None = None,
    ):
        if mode not in VALID_CAPTURE_MODES:
            raise ValueError(f"Unsupported capture mode: {mode!r}. Expected one of {VALID_CAPTURE_MODES}.")

        self._mode: CaptureMode = mode
        self.consent_granted = bool(consent_granted)
        self._pyaudio_factory = pyaudio_factory
        self._lock = threading.RLock()

        self.mic = AudioCapture(
            device_index=mic_device_index,
            sample_rate=sample_rate,
            channels=channels,
            frames_per_buffer=frames_per_buffer,
            max_frames=max_frames,
            consent_granted=self.consent_granted,
            auto_recover=auto_recover,
            pyaudio_factory=pyaudio_factory,
            audio_source="mic",
        )
        self.system = AudioCapture(
            device_index=system_device_index,
            sample_rate=sample_rate,
            channels=channels,
            frames_per_buffer=frames_per_buffer,
            max_frames=max_frames,
            consent_granted=self.consent_granted,
            auto_recover=auto_recover,
            pyaudio_factory=pyaudio_factory,
            audio_source="system",
        )

    @property
    def mode(self) -> CaptureMode:
        with self._lock:
            return self._mode

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self.mic.is_running or self.system.is_running

    def _want_mic(self, mode: CaptureMode | None = None) -> bool:
        m = self._mode if mode is None else mode
        return m in ("mic_only", "both")

    def _want_system(self, mode: CaptureMode | None = None) -> bool:
        m = self._mode if mode is None else mode
        return m in ("system_only", "both")

    def _resolve_default_devices(self) -> None:
        if self._pyaudio_factory is not None:
            return
        if (self._want_mic() and self.mic.device_index is None) or (
            self._want_system() and self.system.device_index is None
        ):
            defaults = get_default_devices()
            if self._want_mic() and self.mic.device_index is None and defaults.mic is not None:
                self.mic.device_index = defaults.mic.index
                self.mic.sample_rate = int(defaults.mic.default_sample_rate)
                self.mic.channels = defaults.mic.max_input_channels
            if self._want_system() and self.system.device_index is None and defaults.system is not None:
                self.system.device_index = defaults.system.index
                self.system.sample_rate = int(defaults.system.default_sample_rate)
                self.system.channels = defaults.system.max_input_channels

    def set_mode(self, mode: CaptureMode) -> None:
        """Switch capture mode ('mic_only', 'system_only', 'both'), updating active streams."""
        if mode not in VALID_CAPTURE_MODES:
            raise ValueError(f"Unsupported capture mode: {mode!r}. Expected one of {VALID_CAPTURE_MODES}.")
        with self._lock:
            was_running = self.is_running
            self._mode = mode
            if not was_running:
                return
            self._resolve_default_devices()
            if self._want_mic(mode):
                self.mic.start(consent_granted=self.consent_granted)
            else:
                self.mic.stop()

            if self._want_system(mode):
                self.system.start(consent_granted=self.consent_granted)
            else:
                self.system.stop()

    def switch_device(
        self,
        source: AudioSource,
        device_index: int | None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> None:
        """Switch device for 'mic' or 'system' stream."""
        with self._lock:
            target = self.mic if source == "mic" else self.system if source == "system" else None
            if target is None:
                raise ValueError(f"Unknown audio_source {source!r}")
            target.switch_device(device_index, sample_rate=sample_rate, channels=channels)

    def start(self, consent_granted: bool | None = None) -> None:
        """Start capture for the active mode. Requires explicit consent_granted=True."""
        with self._lock:
            effective = self.consent_granted if consent_granted is None else bool(consent_granted)
            if not effective:
                raise PermissionError("Audio capture refused: explicit consent_granted=True is required.")
            self.consent_granted = True
            self.mic.consent_granted = True
            self.system.consent_granted = True
            self._resolve_default_devices()

            try:
                if self._want_mic():
                    self.mic.start(consent_granted=True)
                if self._want_system():
                    self.system.start(consent_granted=True)
            except Exception:
                self.stop()
                raise

    def stop(self) -> None:
        """Gracefully stop all active capture streams."""
        with self._lock:
            self.mic.stop()
            self.system.stop()

    def read_frame(self, source: AudioSource | None = None, timeout: float = 0.05) -> AudioFrame | None:
        """Read a single AudioFrame from the requested source (or whichever active source has data)."""
        if source == "mic":
            return self.mic.read_audio_frame(timeout=timeout)
        if source == "system":
            return self.system.read_audio_frame(timeout=timeout)
        if self._want_mic() and self.mic.queued_frames > 0:
            return self.mic.read_audio_frame(timeout=0.0)
        if self._want_system() and self.system.queued_frames > 0:
            return self.system.read_audio_frame(timeout=0.0)
        if self._want_mic():
            return self.mic.read_audio_frame(timeout=timeout)
        if self._want_system():
            return self.system.read_audio_frame(timeout=timeout)
        return None

    def drain_frames(self, source: AudioSource | None = None) -> list[AudioFrame]:
        """Drain queued AudioFrames, preserving audio_source ('mic' vs 'system')."""
        if source == "mic":
            return self.mic.drain_audio_frames()
        if source == "system":
            return self.system.drain_audio_frames()
        frames = self.mic.drain_audio_frames() + self.system.drain_audio_frames()
        frames.sort(key=lambda f: f.timestamp)
        return frames

    def stats(self) -> dict[str, dict[str, object]]:
        """Return per-source status, RMS dB levels, and overflow counters."""
        return {
            "mic": {
                "active": self.mic.is_running,
                "device_index": self.mic.device_index,
                "rms_db": self.mic.latest_rms_db,
                "total_frames": self.mic.total_frames,
                "dropped_frames": self.mic.dropped_frames,
                "queued_frames": self.mic.queued_frames,
                "last_timestamp": self.mic.last_timestamp,
            },
            "system": {
                "active": self.system.is_running,
                "device_index": self.system.device_index,
                "rms_db": self.system.latest_rms_db,
                "total_frames": self.system.total_frames,
                "dropped_frames": self.system.dropped_frames,
                "queued_frames": self.system.queued_frames,
                "last_timestamp": self.system.last_timestamp,
            },
        }
