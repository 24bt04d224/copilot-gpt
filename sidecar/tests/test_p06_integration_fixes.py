"""P06 integration defect regression tests."""

from __future__ import annotations

import os
from fastapi.testclient import TestClient

from app.llm.api import _providers, clear_llm_credentials, sync_llm_credentials
from app.main import app
from app.stt.fallback_router import _default_provider_factory


def test_default_stt_provider_factories_resolve_without_import_error():
    dg = _default_provider_factory("deepgram")
    aai = _default_provider_factory("assemblyai")
    assert dg.name == "deepgram"
    assert aai.name == "assemblyai"


def test_internal_credentials_sync_and_delete_propagate_to_llm_providers():
    os.environ["P00_SIDECAR_TOKEN"] = "test-p06-token"
    try:
        client = TestClient(app)
        headers = {"Authorization": "Bearer test-p06-token", "Origin": "http://localhost:1420"}
        r = client.post(
            "/internal/credentials",
            headers=headers,
            json={"credentials": {"groq": "gsk_dummy123", "deepgram": "dg_dummy123", "openai": "sk_dummy123"}},
        )
        assert r.status_code == 200
        assert _providers["groq"].is_configured is True
        assert _providers["openai_compat"].is_configured is True

        r_del = client.delete("/internal/credentials/groq", headers=headers)
        assert r_del.status_code == 200
        assert _providers["groq"].is_configured is False
        assert _providers["openai_compat"].is_configured is True

        r_clear = client.delete("/internal/credentials", headers=headers)
        assert r_clear.status_code == 200
        assert _providers["openai_compat"].is_configured is False
    finally:
        clear_llm_credentials()


def test_session_start_accepts_full_frontend_payload_in_mock_mode():
    os.environ["P00_SIDECAR_TOKEN"] = "test-p06-token"
    client = TestClient(app)
    headers = {"Authorization": "Bearer test-p06-token", "Origin": "http://localhost:1420"}
    r = client.post(
        "/session/start",
        headers=headers,
        json={
            "mode": "Technical",
            "audio_source": "both",
            "mic_device_index": None,
            "loopback_device_index": None,
            "stt_provider": "deepgram_nova3",
            "approved_fallback": True,
            "rnnoise_enabled": False,
            "mock_mode": True,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["state"] == "Listening"
    assert data["mock_mode"] is True

    r_stop = client.post("/session/stop", headers=headers)
    assert r_stop.status_code == 200
    assert r_stop.json()["state"] == "Stopped"
