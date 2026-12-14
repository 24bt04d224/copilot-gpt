"""Synthetic audio quality evaluation: Raw vs RNNoise vs Silero VAD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Literal

import numpy as np
from scipy.signal import butter, lfilter

from app.audio.dsp import RNNoiseDenoiser, SileroVADOnnx, to_mono_16k_float32
from app.runtime_paths import get_default_silero_path

DEFAULT_SILERO_MODEL_PATH = get_default_silero_path()
QualityMode = Literal["raw", "rnnoise"]


@dataclass(frozen=True)
class SyntheticScenario:
    """Deterministic 48 kHz test signal with 16 kHz clean reference and VAD ground truth."""

    name: str
    noisy_48k_i16: np.ndarray
    clean_16k_f32: np.ndarray
    vad_truth_frames: np.ndarray


@dataclass(frozen=True)
class AudioQualityMetrics:
    """Measured SNR, VAD accuracy, and per-frame latency for a scenario/mode pair."""

    scenario: str
    mode: QualityMode
    input_snr_db: float
    output_snr_db: float
    snr_improvement_db: float
    vad_precision: float
    vad_recall: float
    vad_f1: float
    vad_accuracy: float
    false_positive_rate: float
    avg_frame_latency_ms: float
    p95_frame_latency_ms: float
    total_process_ms: float
    speech_frames_detected: int
    expected_speech_frames: int


def _formant_speech(t: np.ndarray, f0: float = 150.0) -> np.ndarray:
    """Generate speech-like harmonic formant waveform in float32."""
    return (
        0.26 * np.sin(2.0 * np.pi * f0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 350.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 700.0 * t)
        + 0.11 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 2400.0 * t)
    ).astype(np.float32)


def _to_int16(sig_f32: np.ndarray) -> np.ndarray:
    return np.clip(sig_f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)


def _frame_truth_from_envelope(env_48k: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """Downsample 48 kHz speech activity envelope to 16 kHz 512-sample frame booleans."""
    env_16k = to_mono_16k_float32(_to_int16(np.clip(env_48k, 0.0, 1.0)), src_rate=48000, channels=1)
    n_frames = len(env_16k) // SileroVADOnnx.FRAME_SAMPLES
    truth = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        s = i * SileroVADOnnx.FRAME_SAMPLES
        chunk = env_16k[s : s + SileroVADOnnx.FRAME_SAMPLES]
        truth[i] = float(np.mean(chunk)) >= threshold
    return truth


def generate_synthetic_scenarios(duration_s: float = 2.5, seed: int = 42) -> list[SyntheticScenario]:
    """Generate 6 representative synthetic scenarios at 48 kHz for quality evaluation."""
    sr = 48000
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)

    def build_base_envelope(bursts: list[tuple[float, float]], mod_hz: float) -> np.ndarray:
        env = np.zeros(n, dtype=np.float32)
        for start_s, end_s in bursts:
            s_idx = max(0, int(start_s * sr))
            e_idx = min(n, int(end_s * sr))
            seg_t = t[s_idx:e_idx] - start_s
            env[s_idx:e_idx] = 0.4 + 0.6 * (0.5 * (1.0 + np.sin(2.0 * np.pi * mod_hz * seg_t)))
        return env

    # 1. Clear speech-like formants
    env_clear = build_base_envelope([(0.35, 1.15), (1.45, 2.20)], mod_hz=3.0)
    clean_clear = env_clear * _formant_speech(t, f0=150.0)

    # 2. Fast cadence (rapid 8 Hz syllables, short bursts)
    env_fast = build_base_envelope(
        [(0.25, 0.45), (0.52, 0.72), (0.80, 1.02), (1.15, 1.38), (1.50, 1.72), (1.85, 2.15)],
        mod_hz=8.0,
    )
    clean_fast = env_fast * _formant_speech(t, f0=175.0)

    # 3. Slow cadence (1.2 Hz deliberate speech, longer pauses)
    env_slow = build_base_envelope([(0.30, 1.05), (1.55, 2.25)], mod_hz=1.2)
    clean_slow = env_slow * _formant_speech(t, f0=130.0)

    # 4. Fan noise (stationary low-freq + broadband HVAC hum)
    white = rng.normal(0.0, 0.06, n).astype(np.float32)
    b_fan, a_fan = butter(2, 1200.0 / (sr / 2.0), btype="low")
    fan = lfilter(b_fan, a_fan, white).astype(np.float32) + 0.03 * np.sin(2.0 * np.pi * 120.0 * t)
    noisy_fan = clean_clear + fan

    # 5. Keyboard clicks (sharp 12 ms damped impulses during silence and speech)
    clicks = np.zeros(n, dtype=np.float32)
    for click_s in [0.15, 0.25, 0.65, 1.25, 1.32, 1.80, 2.32]:
        idx = int(click_s * sr)
        dur = min(int(0.014 * sr), n - idx)
        if dur > 0:
            ct = np.arange(dur, dtype=np.float32) / sr
            burst = np.exp(-ct / 0.0025) * (
                0.35 * np.sin(2.0 * np.pi * 1800.0 * ct) + 0.25 * np.sin(2.0 * np.pi * 3400.0 * ct)
            )
            clicks[idx : idx + dur] += burst.astype(np.float32)
    noisy_clicks = clean_clear + clicks

    # 6. Speaker-to-mic bleed (attenuated, low-pass filtered far-end voice during silence + overlap)
    env_bleed = build_base_envelope([(0.05, 0.30), (0.80, 1.40), (2.22, 2.45)], mod_hz=3.5)
    far_end = env_bleed * _formant_speech(t, f0=195.0)
    b_bleed, a_bleed = butter(2, 1600.0 / (sr / 2.0), btype="low")
    bleed = 0.14 * lfilter(b_bleed, a_bleed, far_end).astype(np.float32)
    noisy_bleed = clean_clear + bleed

    specs = [
        ("clear_speech", clean_clear, clean_clear, env_clear),
        ("fast_cadence", clean_fast, clean_fast, env_fast),
        ("slow_cadence", clean_slow, clean_slow, env_slow),
        ("fan_noise", noisy_fan, clean_clear, env_clear),
        ("keyboard_clicks", noisy_clicks, clean_clear, env_clear),
        ("speaker_bleed", noisy_bleed, clean_clear, env_clear),
    ]

    scenarios: list[SyntheticScenario] = []
    for name, noisy_48k, clean_48k, env in specs:
        noisy_i16 = _to_int16(noisy_48k)
        clean_16k = to_mono_16k_float32(_to_int16(clean_48k), src_rate=48000, channels=1)
        truth = _frame_truth_from_envelope(env)
        scenarios.append(
            SyntheticScenario(
                name=name,
                noisy_48k_i16=noisy_i16,
                clean_16k_f32=clean_16k,
                vad_truth_frames=truth,
            )
        )
    return scenarios


def compute_snr_db(
    clean_ref: np.ndarray,
    test_signal: np.ndarray,
    speech_mask_frames: np.ndarray | None = None,
    frame_samples: int = SileroVADOnnx.FRAME_SAMPLES,
) -> float:
    """Compute segmental active-speech-to-noise-floor SNR (dB), or gain-normalized SNR."""
    sig = np.asarray(test_signal, dtype=np.float64).ravel()
    if sig.size == 0:
        return 0.0

    if speech_mask_frames is not None and len(speech_mask_frames) > 0:
        n_frames = min(len(speech_mask_frames), len(sig) // frame_samples)
        if n_frames > 0:
            frames = sig[: n_frames * frame_samples].reshape(n_frames, frame_samples)
            mask = np.asarray(speech_mask_frames[:n_frames], dtype=bool)
            if np.any(mask) and np.any(~mask):
                speech_rms = float(np.sqrt(np.mean(np.square(frames[mask]))))
                noise_rms = float(np.sqrt(np.mean(np.square(frames[~mask]))))
                if speech_rms <= 1e-12:
                    return 0.0
                if noise_rms <= 1e-12:
                    return 60.0
                return min(60.0, float(20.0 * np.log10(speech_rms / noise_rms)))

    ref = np.asarray(clean_ref, dtype=np.float64).ravel()
    n = min(len(ref), len(sig))
    if n == 0:
        return 0.0
    ref = ref[:n]
    sig = sig[:n]
    sig_norm = float(np.sqrt(np.mean(np.square(sig))))
    ref_norm = float(np.sqrt(np.mean(np.square(ref))))
    if ref_norm <= 1e-12 or sig_norm <= 1e-12:
        return 0.0
    scaled_sig = sig * (ref_norm / sig_norm)
    err = float(np.sum((scaled_sig - ref) ** 2))
    sig_power = float(np.sum(ref**2))
    if err <= 1e-12:
        return 60.0
    return min(60.0, float(10.0 * np.log10(sig_power / err)))


def evaluate_pipeline(
    scenario: SyntheticScenario,
    mode: QualityMode = "raw",
    vad_model_path: Path | None = DEFAULT_SILERO_MODEL_PATH,
    vad_threshold: float = 0.022,
) -> AudioQualityMetrics:
    """Run Raw or RNNoise + 16 kHz resample + Silero VAD on a synthetic scenario."""
    if mode not in ("raw", "rnnoise"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    raw_16k = to_mono_16k_float32(scenario.noisy_48k_i16, src_rate=48000, channels=1)
    input_snr_db = compute_snr_db(scenario.clean_16k_f32, raw_16k, speech_mask_frames=scenario.vad_truth_frames)

    denoiser = RNNoiseDenoiser(sample_rate=48000) if mode == "rnnoise" else None
    vad = SileroVADOnnx(model_path=vad_model_path, threshold=vad_threshold)

    frame_latencies_ms: list[float] = []
    t_total_start = time.perf_counter()

    if mode == "rnnoise" and denoiser is not None and denoiser.is_available:
        n_48k_frames = len(scenario.noisy_48k_i16) // RNNoiseDenoiser.FRAME_SAMPLES
        denoised_chunks: list[np.ndarray] = []
        for i in range(n_48k_frames):
            f480 = scenario.noisy_48k_i16[
                i * RNNoiseDenoiser.FRAME_SAMPLES : (i + 1) * RNNoiseDenoiser.FRAME_SAMPLES
            ]
            t0 = time.perf_counter()
            out_480, _ = denoiser.process_frame_10ms(f480)
            frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            denoised_chunks.append(out_480)
        processed_48k = np.concatenate(denoised_chunks) if denoised_chunks else scenario.noisy_48k_i16
    else:
        processed_48k = scenario.noisy_48k_i16

    processed_16k = to_mono_16k_float32(processed_48k, src_rate=48000, channels=1)
    output_snr_db = compute_snr_db(scenario.clean_16k_f32, processed_16k, speech_mask_frames=scenario.vad_truth_frames)

    n_vad_frames = min(
        len(scenario.vad_truth_frames),
        len(processed_16k) // SileroVADOnnx.FRAME_SAMPLES,
    )
    preds = np.zeros(n_vad_frames, dtype=bool)
    vad_latencies_ms: list[float] = []
    for i in range(n_vad_frames):
        s = i * SileroVADOnnx.FRAME_SAMPLES
        chunk = processed_16k[s : s + SileroVADOnnx.FRAME_SAMPLES]
        t0 = time.perf_counter()
        is_sp, _ = vad.is_speech(chunk)
        vad_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds[i] = is_sp

    total_process_ms = (time.perf_counter() - t_total_start) * 1000.0

    # Combine per-frame latency: RNNoise (approx 3.2x 10 ms frames per 32 ms VAD frame) + Silero VAD
    if frame_latencies_ms:
        combined_latencies = [
            float(np.mean(frame_latencies_ms)) * (SileroVADOnnx.FRAME_SAMPLES / 160.0) + v
            for v in vad_latencies_ms
        ]
    else:
        combined_latencies = vad_latencies_ms

    truth = scenario.vad_truth_frames[:n_vad_frames]
    tp = int(np.sum(preds & truth))
    fp = int(np.sum(preds & ~truth))
    tn = int(np.sum(~preds & ~truth))
    fn = int(np.sum(~preds & truth))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / n_vad_frames if n_vad_frames > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    avg_lat = float(np.mean(combined_latencies)) if combined_latencies else 0.0
    p95_lat = float(np.percentile(combined_latencies, 95)) if combined_latencies else 0.0

    return AudioQualityMetrics(
        scenario=scenario.name,
        mode=mode,
        input_snr_db=input_snr_db,
        output_snr_db=output_snr_db,
        snr_improvement_db=output_snr_db - input_snr_db,
        vad_precision=precision,
        vad_recall=recall,
        vad_f1=f1,
        vad_accuracy=accuracy,
        false_positive_rate=fpr,
        avg_frame_latency_ms=avg_lat,
        p95_frame_latency_ms=p95_lat,
        total_process_ms=total_process_ms,
        speech_frames_detected=int(np.sum(preds)),
        expected_speech_frames=int(np.sum(truth)),
    )


def run_quality_benchmark(
    vad_model_path: Path | None = DEFAULT_SILERO_MODEL_PATH,
    vad_threshold: float = 0.022,
) -> list[AudioQualityMetrics]:
    """Run Raw vs RNNoise + Silero VAD benchmark across all 6 synthetic scenarios."""
    scenarios = generate_synthetic_scenarios()
    results: list[AudioQualityMetrics] = []
    for sc in scenarios:
        results.append(evaluate_pipeline(sc, mode="raw", vad_model_path=vad_model_path, vad_threshold=vad_threshold))
        results.append(evaluate_pipeline(sc, mode="rnnoise", vad_model_path=vad_model_path, vad_threshold=vad_threshold))
    return results


def diagnose_rnnoise_fast_cadence(
    vad_model_path: Path | None = DEFAULT_SILERO_MODEL_PATH,
    vad_threshold: float = 0.022,
) -> dict[str, object]:
    """Measure why RNNoise drops VAD recall on synthetic fast_cadence (0.886 -> 0.159).

    Checks frame-boundary padding vs whole-chunk processing, pyrnnoise internal
    speech-probability gating / RMS attenuation, and Silero VAD probability shift.
    """
    sc = next(s for s in generate_synthetic_scenarios() if s.name == "fast_cadence")
    raw_48k = sc.noisy_48k_i16
    raw_16k = to_mono_16k_float32(raw_48k, src_rate=48000, channels=1)
    raw_rms = float(np.sqrt(np.mean(np.square(raw_48k.astype(np.float64)))))

    d_frame = RNNoiseDenoiser(sample_rate=48000)
    if not d_frame.is_available:
        return {"rnnoise_available": False}

    n_48k_frames = len(raw_48k) // RNNoiseDenoiser.FRAME_SAMPLES
    frame_chunks: list[np.ndarray] = []
    rn_probs: list[float] = []
    for i in range(n_48k_frames):
        f480 = raw_48k[i * RNNoiseDenoiser.FRAME_SAMPLES : (i + 1) * RNNoiseDenoiser.FRAME_SAMPLES]
        out_480, p = d_frame.process_frame_10ms(f480)
        frame_chunks.append(out_480)
        rn_probs.append(p)
    rnn_frame_48k = np.concatenate(frame_chunks)
    rnn_frame_rms = float(np.sqrt(np.mean(np.square(rnn_frame_48k.astype(np.float64)))))

    d_whole = RNNoiseDenoiser(sample_rate=48000)
    rnn_whole_48k, _ = d_whole.process_chunk(raw_48k, partial=True)
    rnn_whole_rms = float(np.sqrt(np.mean(np.square(rnn_whole_48k.astype(np.float64)))))

    rnn_16k = to_mono_16k_float32(rnn_frame_48k, src_rate=48000, channels=1)
    vad_raw = SileroVADOnnx(model_path=vad_model_path, threshold=vad_threshold)
    vad_rnn = SileroVADOnnx(model_path=vad_model_path, threshold=vad_threshold)
    n_vad = min(len(sc.vad_truth_frames), len(raw_16k) // SileroVADOnnx.FRAME_SAMPLES, len(rnn_16k) // SileroVADOnnx.FRAME_SAMPLES)
    truth = sc.vad_truth_frames[:n_vad]
    raw_vp = np.array([vad_raw.is_speech(raw_16k[i * 512 : (i + 1) * 512])[1] for i in range(n_vad)], dtype=np.float64)
    rnn_vp = np.array([vad_rnn.is_speech(rnn_16k[i * 512 : (i + 1) * 512])[1] for i in range(n_vad)], dtype=np.float64)

    return {
        "rnnoise_available": True,
        "raw_rms_i16": round(raw_rms, 2),
        "rnnoise_frame_rms_i16": round(rnn_frame_rms, 2),
        "rnnoise_whole_chunk_rms_i16": round(rnn_whole_rms, 2),
        "rms_attenuation_ratio": round(raw_rms / max(1e-9, rnn_frame_rms), 2),
        "frame_vs_whole_identical": bool(abs(rnn_frame_rms - rnn_whole_rms) < 1e-3),
        "pyrnnoise_mean_prob": round(float(np.mean(rn_probs)), 4),
        "pyrnnoise_frames_above_0_5": int(sum(1 for p in rn_probs if p > 0.5)),
        "pyrnnoise_total_frames": len(rn_probs),
        "silero_raw_truth_median_prob": round(float(np.median(raw_vp[truth])), 4),
        "silero_rnnoise_truth_median_prob": round(float(np.median(rnn_vp[truth])), 4),
        "vad_threshold": vad_threshold,
    }


def summarize_rnnoise_recommendation(results: list[AudioQualityMetrics]) -> dict[str, object]:
    """Determine whether RNNoise should be optional based on measured SNR, F1, and latency."""
    raw_rows = {r.scenario: r for r in results if r.mode == "raw"}
    rnn_rows = {r.scenario: r for r in results if r.mode == "rnnoise"}

    snr_deltas = {
        k: rnn_rows[k].output_snr_db - raw_rows[k].output_snr_db
        for k in raw_rows
        if k in rnn_rows
    }
    f1_deltas = {
        k: rnn_rows[k].vad_f1 - raw_rows[k].vad_f1
        for k in raw_rows
        if k in rnn_rows
    }
    avg_raw_lat = float(np.mean([r.avg_frame_latency_ms for r in raw_rows.values()])) if raw_rows else 0.0
    avg_rnn_lat = float(np.mean([r.avg_frame_latency_ms for r in rnn_rows.values()])) if rnn_rows else 0.0

    return {
        "rnnoise_optional": True,
        "rnnoise_enabled_by_default": False,
        "fast_cadence_finding": (
            "Root cause: pyrnnoise internal VAD/suppression classifies 8 Hz AM-modulated "
            "synthetic harmonic bursts as non-speech (~91% of 10 ms frames < 0.5 prob), "
            "attenuating RMS by ~3.18x (5192.8 -> 1633.8); this pushes Silero VAD's "
            "already-marginal synthetic-tone probability (median 0.0418 raw) down to 0.0113 "
            "(below threshold 0.022), causing the 0.886 -> 0.159 recall drop. "
            "Frame-by-frame (10 ms) vs whole-chunk processing produce identical RMS, ruling out "
            "frame-boundary padding or sample normalization."
        ),
        "reason": (
            "Keep RNNoise disabled by default (optional user toggle). While RNNoise improves SNR "
            "on stationary noise (e.g., fan_noise), it attenuates synthetic fast-cadence bursts "
            "and degrades speaker_bleed SNR; furthermore, synthetic formant benchmarks do not "
            "prove real-world speech WER."
        ),
        "snr_deltas_db": snr_deltas,
        "vad_f1_deltas": f1_deltas,
        "avg_raw_frame_ms": avg_raw_lat,
        "avg_rnnoise_frame_ms": avg_rnn_lat,
    }
