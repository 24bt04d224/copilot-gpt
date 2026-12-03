"""P01-B verification tests for auth, WASAPI enumeration, DSP, and resource guardrails."""

import os
import sqlite3
import numpy as np
import sqlite_vec
from fastapi.testclient import TestClient

from app.main import create_app
from app.audio.capture import CircularBuffer, list_wasapi_devices
from app.audio.dsp import SileroVADOnnx, to_mono_16k_float32
from app.system.resources import get_resource_status


def test_bearer_auth_rejects_unauthenticated():
    os.environ["P00_SIDECAR_TOKEN"] = "test-secret-token-256bit"
    client = TestClient(create_app())
    r_unauth = client.get("/health")
    assert r_unauth.status_code == 401

    r_bad = client.get("/health", headers={"Authorization": "Bearer wrong"})
    assert r_bad.status_code == 401

    r_ok = client.get("/health", headers={"Authorization": "Bearer test-secret-token-256bit"})
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "ok"


def test_wasapi_device_enumeration():
    devices = list_wasapi_devices()
    assert isinstance(devices, list)
    assert len(devices) >= 1
    assert any(d.is_loopback for d in devices)


def test_circular_buffer_and_dsp_pipeline():
    buf = CircularBuffer(capacity_samples=1600)
    samples = np.arange(1000, dtype=np.int16)
    buf.write(samples)
    latest = buf.read_latest(400)
    assert len(latest) == 400
    assert latest[-1] == 999

    stereo_48k = np.zeros(480 * 2 * 3, dtype=np.int16)  # 30ms @ 48kHz stereo
    mono_16k = to_mono_16k_float32(stereo_48k, src_rate=48000, channels=2)
    assert len(mono_16k) == 480
    vad = SileroVADOnnx(model_path=None)
    is_speech, prob = vad.is_speech(mono_16k)
    assert is_speech is False
    assert prob == 0.0


def test_sqlite_vec_and_resource_guardrail():
    conn = sqlite3.connect(":memory:")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    version = conn.execute("SELECT vec_version()").fetchone()[0]
    assert version.startswith("v0.1")

    res = get_resource_status()
    assert res["total_ram_mb"] > 0
    assert res["admission_tier"] in {"full_offline_allowed", "single_offline_only", "cloud_only"}
