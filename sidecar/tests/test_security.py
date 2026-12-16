"""P01-C security verification & P01-B closure tests."""

from types import SimpleNamespace
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from app.system.resources import OS_SAFETY_HEADROOM_MB, get_resource_status

TEST_TOKEN = "p01c-security-test-token-256bit-hex"

VALID_ORIGINS = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("P00_SIDECAR_TOKEN", TEST_TOKEN)
    return TestClient(create_app())


def test_http_missing_and_invalid_bearer_token_returns_401(client):
    r_missing = client.get("/health")
    assert r_missing.status_code == 401

    r_bad_scheme = client.get("/health", headers={"Authorization": f"Basic {TEST_TOKEN}"})
    assert r_bad_scheme.status_code == 401

    r_wrong = client.get("/health", headers={"Authorization": "Bearer wrong-token"})
    assert r_wrong.status_code == 401


def test_ws_missing_and_invalid_bearer_token_closes_4401(client):
    with pytest.raises(WebSocketDisconnect) as exc_missing:
        with client.websocket_connect("/ws/stream"):
            pass
    assert exc_missing.value.code == 4401

    with pytest.raises(WebSocketDisconnect) as exc_wrong:
        with client.websocket_connect("/ws/stream?token=wrong-token"):
            pass
    assert exc_wrong.value.code == 4401


def test_ws_valid_token_connects_and_responds_to_ping(client):
    with client.websocket_connect(f"/ws/stream?token={TEST_TOKEN}") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


@pytest.mark.parametrize(
    "bad_origin",
    [
        "https://evil.example.com",
        "http://localhost:3000",
        "http://127.0.0.1:8080",
        "null",
        "",
    ],
)
def test_http_invalid_origin_returns_403(client, bad_origin):
    r = client.get(
        "/health",
        headers={
            "Authorization": f"Bearer {TEST_TOKEN}",
            "Origin": bad_origin,
        },
    )
    assert r.status_code == 403


def test_ws_invalid_origin_closes_4403(client):
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(
            f"/ws/stream?token={TEST_TOKEN}",
            headers={"Origin": "https://evil.example.com"},
        ):
            pass
    assert exc.value.code == 4403


@pytest.mark.parametrize("origin", VALID_ORIGINS)
def test_http_valid_origins_return_200(client, origin):
    r = client.get(
        "/health",
        headers={
            "Authorization": f"Bearer {TEST_TOKEN}",
            "Origin": origin,
        },
    )
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_http_missing_origin_native_client_returns_200(client):
    r = client.get("/health", headers={"Authorization": f"Bearer {TEST_TOKEN}"})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "available_mb,expected_tier,expected_stt,expected_llm",
    [
        # usable_budget = available_mb - 1500.0
        (4500.0, "full_offline_allowed", True, True),   # usable == 3000.0 (exact lower bound)
        (6000.0, "full_offline_allowed", True, True),   # usable == 4500.0
        (4499.0, "single_offline_only", True, False),   # usable == 2999.0 (just below 3000)
        (2700.0, "single_offline_only", True, False),   # usable == 1200.0 (exact lower bound)
        (2699.0, "cloud_only", False, False),           # usable == 1199.0 (just below 1200)
        (1000.0, "cloud_only", False, False),           # usable == -500.0
    ],
)
def test_psutil_hardware_guardrail_boundaries(
    available_mb, expected_tier, expected_stt, expected_llm
):
    fake_vm = SimpleNamespace(
        total=int(16384 * 1024 * 1024),
        available=int(available_mb * 1024 * 1024),
    )
    with (
        patch("app.system.resources.psutil.virtual_memory", return_value=fake_vm),
        patch("app.system.resources.psutil.cpu_percent", return_value=12.5),
    ):
        status = get_resource_status()

    assert status["os_headroom_mb"] == OS_SAFETY_HEADROOM_MB
    assert status["usable_budget_mb"] == round(available_mb - OS_SAFETY_HEADROOM_MB, 1)
    assert status["admission_tier"] == expected_tier
    assert status["offline_stt_allowed"] is expected_stt
    assert status["offline_llm_allowed"] is expected_llm


@pytest.mark.parametrize("origin", VALID_ORIGINS)
def test_cors_preflight_and_headers_allowed_for_tauri_origins(client, origin):
    pre = client.options(
        "/api/answer/stream",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert pre.status_code == 200
    assert pre.headers.get("access-control-allow-origin") == origin

    get_r = client.get("/health", headers={"Origin": origin, "Authorization": f"Bearer {TEST_TOKEN}"})
    assert get_r.status_code == 200
    assert get_r.headers.get("access-control-allow-origin") == origin


def test_cors_preflight_rejected_for_untrusted_origin(client):
    pre = client.options(
        "/api/answer/stream",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert pre.status_code == 400
    assert "access-control-allow-origin" not in pre.headers
