"""Tests for FallbackRouter, SessionManager, Sidecar API, and E2E STT->Question pipeline."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, List, Optional
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.session.manager import (
    ConsentRequiredError,
    DuplicateSessionError,
    InvalidSessionTransitionError,
    SessionConfig,
    SessionManager,
    SessionState,
)
from app.stt.events import NormalizedSTTEvent, ProviderUsage, STTEventType, STTProvider
from app.stt.fallback_router import (
    FallbackExhaustedError,
    FallbackRouter,
    ProviderNotConfiguredError,
)

TEST_TOKEN = "p01d-session-fallback-test-token"


class FakeSTTProvider(STTProvider):
    """Deterministic in-memory STTProvider for unit and E2E tests."""

    def __init__(
        self,
        provider_name: str,
        *,
        fail_on_connect: bool = False,
        events: Optional[List[NormalizedSTTEvent]] = None,
        cost_usd: float = 0.0,
        audio_seconds: float = 0.0,
        lifecycle_log: Optional[List[str]] = None,
    ) -> None:
        self._name = provider_name
        self.fail_on_connect = fail_on_connect
        self._events = list(events or [])
        self._cost_usd = cost_usd
        self._audio_seconds = audio_seconds
        self._lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self.connected = False
        self.disconnected = False
        self.received_audio: List[bytes] = []
        self.api_key_seen: Optional[str] = None

    @property
    def name(self) -> str:
        return self._name

    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None:
        self._lifecycle_log.append(f"connect:{self._name}")
        self.api_key_seen = api_key
        if self.fail_on_connect:
            raise ConnectionError(f"{self._name} simulated connect failure")
        self.connected = True

    async def send_audio(self, pcm_int16_bytes: bytes) -> None:
        self.received_audio.append(pcm_int16_bytes)

    async def receive_events(self) -> AsyncIterator[NormalizedSTTEvent]:
        for evt in self._events:
            await asyncio.sleep(0)
            yield evt

    def get_status(self) -> str:
        return "connected" if self.connected and not self.disconnected else "disconnected"

    def get_usage(self) -> ProviderUsage:
        return ProviderUsage(
            provider=self._name,
            audio_seconds=self._audio_seconds,
            estimated_cost_usd=self._cost_usd,
            is_estimate=True,
        )

    async def disconnect(self) -> None:
        if not self.disconnected:
            self._lifecycle_log.append(f"disconnect:{self._name}")
        self.disconnected = True
        self.connected = False


def test_fallback_router_never_activates_backup_without_authorization():
    async def _run():
        lifecycle: List[str] = []
        dg = FakeSTTProvider("deepgram", fail_on_connect=True, lifecycle_log=lifecycle)
        aai = FakeSTTProvider("assemblyai", lifecycle_log=lifecycle)

        router = FallbackRouter(
            session_id="s1",
            audio_source="system_loopback",
            api_keys={"deepgram": "dg-key", "assemblyai": "aai-key"},
            fallback_authorized=False,
            max_primary_retries=1,
            provider_factories={"deepgram": lambda: dg, "assemblyai": lambda: aai},
        )

        with pytest.raises(FallbackExhaustedError):
            await router.start()

        assert "connect:assemblyai" not in lifecycle
        assert router.fallback_triggered is False
        assert router.offline_stt_available is False
        assert router.get_status()["offline_stt_available"] is False

    asyncio.run(_run())


def test_fallback_router_closes_previous_before_activating_authorized_backup():
    async def _run():
        lifecycle: List[str] = []
        dg_attempts = {"count": 0}

        def make_dg() -> FakeSTTProvider:
            dg_attempts["count"] += 1
            return FakeSTTProvider(
                "deepgram",
                fail_on_connect=(dg_attempts["count"] > 1),
                lifecycle_log=lifecycle,
            )

        aai = FakeSTTProvider("assemblyai", lifecycle_log=lifecycle)
        router = FallbackRouter(
            session_id="s2",
            audio_source="system_loopback",
            api_keys={"deepgram": "dg-key", "assemblyai": "aai-key"},
            fallback_authorized=True,
            max_primary_retries=0,
            provider_factories={"deepgram": make_dg, "assemblyai": lambda: aai},
        )

        active = await router.start()
        assert active == "deepgram"

        switched = await router.handle_provider_failure("ws_closed", "drop")
        assert switched == "assemblyai"
        assert router.fallback_triggered is True
        assert router.active_provider_name == "assemblyai"

        # Previous provider must be disconnected BEFORE backup is connected.
        assert lifecycle.index("disconnect:deepgram") < lifecycle.index("connect:assemblyai")

        # No infinite retry loop: once backup fails, router returns None and does not loop to deepgram.
        exhausted = await router.handle_provider_failure("ws_closed", "backup_drop")
        assert exhausted is None
        assert dg_attempts["count"] == 1

    asyncio.run(_run())


def test_fallback_router_deduplicates_replayed_transcripts():
    router = FallbackRouter(
        session_id="s3",
        audio_source="system_loopback",
        api_keys={"deepgram": "dg-key"},
    )
    e1 = NormalizedSTTEvent(
        session_id="s3",
        audio_source="system_loopback",
        provider="deepgram",
        event_type=STTEventType.TRANSCRIPT_FINAL,
        transcript_text="Tell me about yourself.",
        is_final=True,
    )
    e2 = NormalizedSTTEvent(
        session_id="s3",
        audio_source="system_loopback",
        provider="assemblyai",
        event_type=STTEventType.TRANSCRIPT_FINAL,
        transcript_text="  tell me about yourself. ",
        is_final=True,
    )
    assert router.filter_event(e1) is not None
    assert router.filter_event(e2) is None


def test_session_manager_state_machine_and_duplicate_prevention():
    async def _run():
        dg = FakeSTTProvider("deepgram")
        manager = SessionManager(provider_factories={"deepgram": lambda: dg})
        manager.set_credentials({"deepgram": "dg-secret"})

        assert manager.state == SessionState.IDLE
        with pytest.raises(InvalidSessionTransitionError):
            manager._transition(SessionState.LISTENING)

        status = await manager.start_session(SessionConfig())
        assert status["state"] == SessionState.LISTENING.value
        assert manager.audio_enabled is True

        with pytest.raises(DuplicateSessionError):
            await manager.start_session(SessionConfig())

        sent = await manager.send_audio(b"\x01\x02" * 160)
        assert sent is True
        assert len(dg.received_audio) == 1

        stopped = await manager.stop_session()
        assert stopped["state"] == SessionState.STOPPED.value
        assert manager.audio_enabled is False
        assert await manager.send_audio(b"\x03\x04" * 160) is False

    asyncio.run(_run())


def test_session_manager_auto_stops_on_duration_and_cost_limits():
    async def _run():
        dg_duration = FakeSTTProvider("deepgram")
        m_dur = SessionManager(provider_factories={"deepgram": lambda: dg_duration})
        m_dur.set_credentials({"deepgram": "dg-secret"})
        q = m_dur.subscribe()

        await m_dur.start_session(
            SessionConfig(max_duration_s=0.05, limit_check_interval_s=0.02)
        )
        await asyncio.sleep(0.15)
        assert m_dur.state == SessionState.STOPPED
        assert m_dur.audio_enabled is False
        assert m_dur.get_status()["stop_reason"] == "max_duration_reached"

        events = []
        while not q.empty():
            events.append(q.get_nowait())
        assert any(
            e["event_type"] == STTEventType.SESSION_STOPPED.value
            and e["error_code"] == "max_duration_reached"
            for e in events
        )

        # Cost limit auto-stop
        dg_cost = FakeSTTProvider("deepgram", cost_usd=1.50, audio_seconds=120.0)
        m_cost = SessionManager(provider_factories={"deepgram": lambda: dg_cost})
        m_cost.set_credentials({"deepgram": "dg-secret"})
        await m_cost.start_session(
            SessionConfig(max_estimated_cost_usd=1.00, limit_check_interval_s=0.5)
        )
        sent = await m_cost.send_audio(b"\x00\x01" * 100)
        assert sent is False
        assert m_cost.state == SessionState.STOPPED
        assert m_cost.get_status()["stop_reason"] == "max_cost_reached"

    asyncio.run(_run())


def test_session_manager_consent_required_and_revocation():
    async def _run():
        dg = FakeSTTProvider("deepgram")
        manager = SessionManager(provider_factories={"deepgram": lambda: dg})
        manager.set_credentials({"deepgram": "dg-secret"})

        with pytest.raises(ConsentRequiredError):
            await manager.start_session(SessionConfig(consent_granted=False))

        await manager.start_session(SessionConfig(consent_granted=True))
        assert manager.audio_enabled is True

        revoked = await manager.revoke_consent()
        assert revoked["state"] == SessionState.STOPPED.value
        assert revoked["consent_granted"] is False
        assert revoked["stop_reason"] == "consent_revoked"
        assert manager.audio_enabled is False
        assert await manager.send_audio(b"\x01\x02") is False

    asyncio.run(_run())


def test_end_to_end_stt_accumulator_question_and_duplicate_suppression():
    async def _run():
        events = [
            NormalizedSTTEvent(
                session_id="e2e",
                audio_source="system_loopback",
                provider="deepgram",
                event_type=STTEventType.TRANSCRIPT_PARTIAL,
                transcript_text="Tell me about a time",
                is_final=False,
                timestamp=1.0,
            ),
            NormalizedSTTEvent(
                session_id="e2e",
                audio_source="system_loopback",
                provider="deepgram",
                event_type=STTEventType.TRANSCRIPT_FINAL,
                transcript_text="Tell me about a time you handled a production outage?",
                is_final=True,
                timestamp=2.0,
            ),
            # Duplicate question (different punctuation) should be suppressed by SessionManager
            NormalizedSTTEvent(
                session_id="e2e",
                audio_source="system_loopback",
                provider="deepgram",
                event_type=STTEventType.TRANSCRIPT_FINAL,
                transcript_text="Tell me about a time you handled a production outage.",
                is_final=True,
                timestamp=3.0,
            ),
        ]
        dg = FakeSTTProvider("deepgram", events=events)
        manager = SessionManager(provider_factories={"deepgram": lambda: dg})
        manager.set_credentials({"deepgram": "dg-secret"})
        sub = manager.subscribe()

        await manager.start_session(SessionConfig())
        await asyncio.sleep(0.05)

        emitted = []
        while not sub.empty():
            emitted.append(sub.get_nowait())

        detected = [e for e in emitted if e["event_type"] == STTEventType.QUESTION_DETECTED.value]
        classified = [e for e in emitted if e["event_type"] == STTEventType.QUESTION_CLASSIFIED.value]

        assert len(detected) == 1
        assert "production outage" in detected[0]["transcript_text"]
        assert len(classified) == 1
        assert classified[0]["question_category"] == "Behavioral"

        await manager.stop_session()

    asyncio.run(_run())


def test_sidecar_http_and_ws_credential_redaction_and_streaming(monkeypatch):
    monkeypatch.setenv("P00_SIDECAR_TOKEN", TEST_TOKEN)
    dg_secret = "dg-super-secret-value-9999"
    aai_secret = "aai-super-secret-value-8888"

    events = [
        NormalizedSTTEvent(
            session_id="ws-e2e",
            audio_source="system_loopback",
            provider="deepgram",
            event_type=STTEventType.TRANSCRIPT_FINAL,
            transcript_text="How would you design a distributed rate limiter?",
            is_final=True,
            timestamp=10.0,
        ),
    ]
    dg = FakeSTTProvider("deepgram", events=events)
    manager = SessionManager(provider_factories={"deepgram": lambda: dg})
    client = TestClient(create_app(session_manager=manager))
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}

    # Unauthenticated credential push must fail
    r_unauth = client.post("/internal/credentials", json={"credentials": {"deepgram": dg_secret}})
    assert r_unauth.status_code == 401

    # Authenticated credential push stores in memory, never returns keys
    r_creds = client.post(
        "/internal/credentials",
        headers=headers,
        json={"credentials": {"deepgram": dg_secret, "assemblyai": aai_secret}},
    )
    assert r_creds.status_code == 200
    assert r_creds.json() == {"status": "ok", "configured_providers": ["assemblyai", "deepgram"]}
    assert dg_secret not in r_creds.text
    assert aai_secret not in r_creds.text

    with client.websocket_connect(f"/ws/stream?token={TEST_TOKEN}") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        r_start = client.post("/session/start", headers=headers, json={})
        assert r_start.status_code == 200
        assert dg_secret not in r_start.text
        assert aai_secret not in r_start.text

        # Duplicate start returns 409
        r_dup = client.post("/session/start", headers=headers, json={})
        assert r_dup.status_code == 409

        collected = []
        for _ in range(4):
            collected.append(ws.receive_json())

        types = [m["event_type"] for m in collected]
        assert STTEventType.SESSION_STARTED.value in types
        assert STTEventType.QUESTION_DETECTED.value in types
        assert STTEventType.QUESTION_CLASSIFIED.value in types

        classified = next(m for m in collected if m["event_type"] == STTEventType.QUESTION_CLASSIFIED.value)
        assert classified["question_category"] == "SystemDesign"

        r_status = client.get("/session/status", headers=headers)
        assert r_status.status_code == 200
        assert dg_secret not in r_status.text
        assert aai_secret not in r_status.text
        assert r_status.json()["router"]["offline_stt_available"] is False

        r_stop = client.post("/session/stop", headers=headers, json={"reason": "user_requested"})
        assert r_stop.status_code == 200
        assert r_stop.json()["state"] == SessionState.STOPPED.value
