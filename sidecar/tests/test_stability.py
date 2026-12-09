"""P01-D1 Agent 4: Accelerated 5/15/30-min replay stability & 10s live WASAPI resource tests."""

from __future__ import annotations

import asyncio
import gc
import os
import threading
import time
from typing import AsyncIterator, Optional

import numpy as np
import psutil
import pytest

from app.audio.capture import (
    CircularBuffer,
    DualAudioCapture,
    get_default_devices,
    list_wasapi_devices,
)
from app.audio.dsp import SileroVADOnnx, to_mono_16k_float32
from app.audio.quality import DEFAULT_SILERO_MODEL_PATH
from app.classification import QuestionClassifier, QuestionDetector, UtteranceAccumulator
from app.session.manager import SessionConfig, SessionManager, SessionState
from app.stt.events import NormalizedSTTEvent, ProviderUsage, STTEventType, STTProvider


class _CountingMockSTTProvider(STTProvider):
    """In-memory STTProvider that counts frames/bytes without retaining unbounded audio."""

    def __init__(self) -> None:
        self.connected = False
        self.disconnected = False
        self.sent_frames = 0
        self.sent_bytes = 0
        self._closed_event = asyncio.Event()

    @property
    def name(self) -> str:
        return "deepgram"

    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None:
        self.connected = True
        self.disconnected = False
        self._closed_event.clear()

    async def send_audio(self, pcm_int16_bytes: bytes) -> None:
        self.sent_frames += 1
        self.sent_bytes += len(pcm_int16_bytes)

    async def receive_events(self) -> AsyncIterator[NormalizedSTTEvent]:
        await self._closed_event.wait()
        if False:  # pragma: no cover
            yield  # type: ignore[misc]

    def get_status(self) -> str:
        return "connected" if self.connected and not self.disconnected else "disconnected"

    def get_usage(self) -> ProviderUsage:
        return ProviderUsage(
            provider=self.name,
            audio_seconds=self.sent_frames * 0.032,
            estimated_cost_usd=0.0,
            is_estimate=True,
        )

    async def disconnect(self) -> None:
        self.disconnected = True
        self.connected = False
        self._closed_event.set()


def _rss_mb() -> float:
    gc.collect()
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


@pytest.mark.parametrize(
    "label,frame_count",
    [
        ("5min_equiv", 9000),
        ("15min_equiv", 27000),
        ("30min_equiv", 54000),
    ],
)
def test_accelerated_replay_stability_and_bounded_resources(label: str, frame_count: int):
    """Run accelerated 5/15/30-min replay through CircularBuffer, SileroVADOnnx,
    UtteranceAccumulator, QuestionDetector, QuestionClassifier, and SessionManager.
    """
    vad_model = DEFAULT_SILERO_MODEL_PATH if DEFAULT_SILERO_MODEL_PATH.exists() else None
    proc = psutil.Process(os.getpid())

    # Pre-build deterministic speech-like and silence 16 kHz 512-sample frames
    t = np.arange(SileroVADOnnx.FRAME_SAMPLES, dtype=np.float32) / SileroVADOnnx.SAMPLE_RATE
    speech_f32 = (0.25 * np.sin(2.0 * np.pi * 180.0 * t) + 0.15 * np.sin(2.0 * np.pi * 420.0 * t)).astype(np.float32)
    silence_f32 = np.zeros(SileroVADOnnx.FRAME_SAMPLES, dtype=np.float32)
    frame_i16 = (speech_f32 * 32767.0).astype(np.int16)
    frame_bytes = frame_i16.tobytes()

    sample_questions = [
        "Can you walk me through how you designed that distributed cache?",
        "Tell me about a time you resolved a production outage under pressure.",
        "How would you scale a WebSocket service to one hundred thousand users?",
        "What is the time complexity of your approach and how would you optimize it?",
    ]

    async def _run_session() -> dict[str, object]:
        provider = _CountingMockSTTProvider()
        mgr = SessionManager(provider_factories={"deepgram": lambda: provider})
        mgr.set_credentials({"deepgram": "test-stability-key"})
        sub_q = mgr.subscribe()

        ring = CircularBuffer(capacity_samples=16000 * 10)  # bounded 10s ring buffer
        vad = SileroVADOnnx(model_path=vad_model, threshold=0.5)
        acc = UtteranceAccumulator()
        detector = QuestionDetector()
        classifier = QuestionClassifier()

        rss_start = _rss_mb()
        threads_start = threading.active_count()
        cpu_start = proc.cpu_times()
        t_wall_start = time.perf_counter()

        await mgr.start_session(
            SessionConfig(
                audio_source="both",
                consent_granted=True,
                max_duration_s=7200.0,
                max_estimated_cost_usd=100.0,
            )
        )
        assert mgr.state == SessionState.LISTENING
        ws_count = len(mgr._subscribers)

        seen_event_ids: set[str] = set()
        duplicate_events = 0
        max_sub_queue_depth = 0
        detected_questions = 0
        vad_segments = 0

        for idx in range(frame_count):
            is_speech_window = (idx % 60) < 35
            f_f32 = speech_f32 if is_speech_window else silence_f32
            ring.write(frame_i16 if is_speech_window else np.zeros(512, dtype=np.int16))
            seg = vad.process_frame(f_f32)
            if seg is not None:
                vad_segments += 1

            # Every 150 frames (~4.8s), send frames through SessionManager & process a transcript turn
            if idx % 150 == 0:
                ok_sys = await mgr.send_audio(frame_bytes, audio_source="system")
                ok_mic = await mgr.send_audio(frame_bytes, audio_source="mic")
                assert ok_sys is True and ok_mic is True
                q_text = sample_questions[(idx // 150) % len(sample_questions)]
                ts = 1.0 + idx * 0.032

                uttr = acc.add_segment(q_text, "Interviewer", ts, is_final=True)
                if uttr is not None:
                    d_res = detector.is_actionable_question(uttr.text)
                    c_res = classifier.classify(uttr.text)
                    assert c_res.category is not None
                    if bool(d_res[0]):
                        detected_questions += 1

                evts = await mgr.process_stt_event(
                    NormalizedSTTEvent(
                        session_id=mgr.session_id or "",
                        audio_source="system",
                        provider="deepgram",
                        event_type=STTEventType.TRANSCRIPT_FINAL,
                        transcript_text=f"{q_text} (turn {idx // 150})",
                        is_final=True,
                        confidence=0.95,
                    )
                )
                assert len(evts) >= 1

                max_sub_queue_depth = max(max_sub_queue_depth, sub_q.qsize())
                while not sub_q.empty():
                    payload = sub_q.get_nowait()
                    eid = payload.get("event_id")
                    if eid in seen_event_ids:
                        duplicate_events += 1
                    elif eid:
                        seen_event_ids.add(eid)

        # Stop session and verify zero transmission after stop()
        await mgr.stop_session(reason="stability_test_complete")
        assert mgr.state == SessionState.STOPPED
        sent_at_stop = provider.sent_frames

        post_stop_ok = await mgr.send_audio(frame_bytes, audio_source="system")
        assert post_stop_ok is False
        assert provider.sent_frames == sent_at_stop, "Zero transmission after stop() violated"

        # Drain remaining events
        while not sub_q.empty():
            payload = sub_q.get_nowait()
            eid = payload.get("event_id")
            if eid in seen_event_ids:
                duplicate_events += 1
            elif eid:
                seen_event_ids.add(eid)

        mgr.unsubscribe(sub_q)
        wall_s = time.perf_counter() - t_wall_start
        cpu_end = proc.cpu_times()
        cpu_s = (cpu_end.user - cpu_start.user) + (cpu_end.system - cpu_start.system)
        rss_end = _rss_mb()
        threads_end = threading.active_count()

        return {
            "label": label,
            "frames": frame_count,
            "wall_s": round(wall_s, 3),
            "cpu_s": round(cpu_s, 3),
            "rss_start_mb": round(rss_start, 2),
            "rss_end_mb": round(rss_end, 2),
            "rss_delta_mb": round(rss_end - rss_start, 2),
            "ring_size": ring.size,
            "ring_capacity": ring.capacity,
            "ring_dropped_samples": ring.dropped_samples,
            "max_sub_queue_depth": max_sub_queue_depth,
            "ws_count": ws_count,
            "threads_start": threads_start,
            "threads_end": threads_end,
            "duplicate_events": duplicate_events,
            "detected_questions": detected_questions,
            "vad_segments": vad_segments,
            "sent_frames_at_stop": sent_at_stop,
            "post_stop_sent_ok": post_stop_ok,
        }

    metrics = asyncio.run(_run_session())
    print(f"STABILITY_METRICS {label}: {metrics}")
    assert metrics["rss_delta_mb"] < 64.0, f"{label} RSS grew too much: {metrics}"
    assert metrics["ring_size"] <= metrics["ring_capacity"]
    assert metrics["max_sub_queue_depth"] <= 256
    assert metrics["ws_count"] == 1
    assert metrics["duplicate_events"] == 0
    assert metrics["post_stop_sent_ok"] is False
    assert metrics["threads_end"] <= metrics["threads_start"] + 1


def test_real_10s_live_wasapi_wall_clock_stability():
    """Run a real 10-second wall-clock live WASAPI capture and verify bounded memory,
    bounded queues, thread cleanup, and zero frames after stop().
    """
    devices = list_wasapi_devices()
    defaults = get_default_devices()
    if not devices or defaults.mic is None or defaults.system is None:
        pytest.skip("No WASAPI devices available on host")

    mic_dev = next((d for d in devices if not d.is_loopback and "Microphone Array" in d.name), defaults.mic)
    sys_dev = defaults.system or next(
        (d for d in devices if d.is_loopback and "Speakers (Realtek(R) Audio) [Loopback]" in d.name),
        defaults.system,
    )

    vad_model = DEFAULT_SILERO_MODEL_PATH if DEFAULT_SILERO_MODEL_PATH.exists() else None
    vad = SileroVADOnnx(model_path=vad_model, threshold=0.5)
    ring = CircularBuffer(capacity_samples=16000 * 10)

    proc = psutil.Process(os.getpid())
    rss_start = _rss_mb()
    threads_start = threading.active_count()
    cpu_start = proc.cpu_times()

    max_frames = 150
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

    max_mic_q = 0
    max_sys_q = 0
    total_mic = 0
    total_sys = 0
    t0 = time.monotonic()

    dual.start(consent_granted=True)
    try:
        while (time.monotonic() - t0) < 10.0:
            time.sleep(0.25)
            st = dual.stats()
            max_mic_q = max(max_mic_q, int(st["mic"]["queued_frames"]))
            max_sys_q = max(max_sys_q, int(st["system"]["queued_frames"]))
            batch = dual.drain_frames()
            for f in batch:
                if f.audio_source == "mic":
                    total_mic += 1
                    mono_16k = to_mono_16k_float32(f.samples, src_rate=f.sample_rate, channels=f.channels)
                    ring.write((mono_16k * 32767.0).astype(np.int16))
                    if len(mono_16k) >= SileroVADOnnx.FRAME_SAMPLES:
                        vad.process_frame(mono_16k[: SileroVADOnnx.FRAME_SAMPLES])
                else:
                    total_sys += 1
    finally:
        dual.stop()

    # Verify zero transmission / frame emission after stop()
    _ = dual.drain_frames()
    time.sleep(0.2)
    post_stop_frames = dual.drain_frames()
    assert post_stop_frames == []
    assert not dual.is_running
    assert dual.mic._stream is None and dual.system._stream is None

    cpu_end = proc.cpu_times()
    cpu_s = (cpu_end.user - cpu_start.user) + (cpu_end.system - cpu_start.system)
    rss_end = _rss_mb()
    threads_end = threading.active_count()
    print(
        f"LIVE_10S_METRICS: total_mic={total_mic} total_sys={total_sys} "
        f"max_mic_q={max_mic_q} max_sys_q={max_sys_q} "
        f"dropped_mic={dual.mic.dropped_frames} dropped_sys={dual.system.dropped_frames} "
        f"rss_start_mb={rss_start:.2f} rss_end_mb={rss_end:.2f} rss_delta_mb={rss_end - rss_start:.2f} "
        f"cpu_s={cpu_s:.3f} threads_start={threads_start} threads_end={threads_end}"
    )

    assert total_mic >= 500, f"Expected >= 500 mic frames in 10s, got {total_mic}"
    assert max_mic_q <= max_frames
    assert max_sys_q <= max_frames
    assert ring.size <= ring.capacity
    assert (rss_end - rss_start) < 64.0
    assert threads_end <= threads_start + 1
    assert cpu_s >= 0.0
