"""Tests for multi-stream separation ('both' mode) and credential clearing/security."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Dict, List, Optional
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.session.manager import SessionConfig, SessionManager, SessionState
from app.stt.events import NormalizedSTTEvent, ProviderUsage, STTEventType, STTProvider

TEST_TOKEN = "p01d1-lifecycle-credentials-test-token"


class StreamTrackingSTTProvider(STTProvider):
    """Records connect audio_source, received audio chunks, and usage per stream."""

    def __init__(
        self,
        provider_name: str,
        *,
        cost_usd: float = 0.0,
        audio_seconds: float = 0.0,
        events: Optional[List[NormalizedSTTEvent]] = None,
    ) -> None:
        self._name = provider_name
        self._cost_usd = cost_usd
        self._audio_seconds = audio_seconds
        self._events = list(events or [])
        self.connected_audio_source: Optional[str] = None
        self.connected_session_id: Optional[str] = None
        self.received_audio: List[bytes] = []
        self.connected = False
        self.disconnected = False

    @property
    def name(self) -> str:
        return self._name

    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None:
        self.connected_session_id = session_id
        self.connected_audio_source = audio_source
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
        self.disconnected = True
        self.connected = False


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("P00_SIDECAR_TOKEN", TEST_TOKEN)
    return TestClient(create_app())


def test_both_mode_uses_separate_stt_streams_and_accounts_combined_usage():
    async def _run():
        created_providers: List[StreamTrackingSTTProvider] = []

        def make_dg() -> StreamTrackingSTTProvider:
            idx = len(created_providers)
            p = StreamTrackingSTTProvider(
                "deepgram",
                cost_usd=0.60 if idx == 0 else 0.50,
                audio_seconds=12.0 if idx == 0 else 10.0,
            )
            created_providers.append(p)
            return p

        manager = SessionManager(provider_factories={"deepgram": make_dg})
        manager.set_credentials({"deepgram": "dg-secret-key"})

        status = await manager.start_session(
            SessionConfig(
                audio_source="both",
                max_estimated_cost_usd=5.0,
                consent_granted=True,
            )
        )

        assert status["state"] == SessionState.LISTENING.value
        assert set(status["active_streams"]) == {"system", "mic"}
        assert set(status["routers"].keys()) == {"system", "mic"}
        assert len(created_providers) == 2

        by_source: Dict[str, StreamTrackingSTTProvider] = {
            p.connected_audio_source: p for p in created_providers
        }
        assert set(by_source.keys()) == {"system", "mic"}
        assert by_source["system"] is not by_source["mic"]

        # Route distinct audio payloads to each stream; verify zero interleaving.
        mic_chunk = b"\x01\x02" * 160
        sys_chunk = b"\x03\x04" * 160
        assert await manager.send_audio(mic_chunk, audio_source="mic") is True
        assert await manager.send_audio(sys_chunk, audio_source="system") is True

        assert by_source["mic"].received_audio == [mic_chunk]
        assert by_source["system"].received_audio == [sys_chunk]

        # Omitting audio_source in 'both' mode must fail loudly rather than mixing streams.
        with pytest.raises(ValueError, match="audio_source"):
            await manager.send_audio(b"\x05\x06")

        # Combined usage across both dedicated streams: 0.60 + 0.50 = 1.10 USD.
        assert manager.estimated_cost_usd() == pytest.approx(1.10, rel=1e-6)
        assert manager.get_status()["estimated_cost_usd"] == pytest.approx(1.10, rel=1e-6)

        await manager.stop_session()
        assert by_source["mic"].disconnected is True
        assert by_source["system"].disconnected is True

    asyncio.run(_run())


def test_both_mode_enforces_combined_cost_cap_and_speaker_role_separation():
    async def _run():
        created_providers: List[StreamTrackingSTTProvider] = []

        def make_dg() -> StreamTrackingSTTProvider:
            p = StreamTrackingSTTProvider("deepgram", cost_usd=0.60, audio_seconds=10.0)
            created_providers.append(p)
            return p

        manager = SessionManager(provider_factories={"deepgram": make_dg})
        manager.set_credentials({"deepgram": "dg-secret-key"})

        await manager.start_session(
            SessionConfig(
                audio_source="both",
                max_estimated_cost_usd=1.00,  # 0.60 + 0.60 = 1.20 >= 1.00
                consent_granted=True,
                limit_check_interval_s=0.05,
            )
        )

        q = manager.subscribe()
        # Mic transcript -> candidate (must NOT trigger question detection)
        mic_events = await manager.process_stt_event(
            NormalizedSTTEvent(
                session_id=manager.session_id or "",
                audio_source="mic",
                provider="deepgram",
                event_type=STTEventType.TRANSCRIPT_FINAL,
                transcript_text="Can you clarify what scale we are targeting?",
                is_final=True,
                confidence=0.95,
            )
        )
        assert [e.event_type for e in mic_events] == [STTEventType.TRANSCRIPT_FINAL]

        # System transcript -> interviewer (MUST trigger question detection)
        sys_events = await manager.process_stt_event(
            NormalizedSTTEvent(
                session_id=manager.session_id or "",
                audio_source="system",
                provider="deepgram",
                event_type=STTEventType.TRANSCRIPT_FINAL,
                transcript_text="How would you design a distributed rate limiter?",
                is_final=True,
                confidence=0.96,
            )
        )
        assert STTEventType.QUESTION_DETECTED in [e.event_type for e in sys_events]

        # Wait briefly for limit watcher to enforce combined cost cap (1.20 >= 1.00)
        await asyncio.sleep(0.15)
        assert manager.state == SessionState.STOPPED
        assert manager.get_status()["stop_reason"] == "max_cost_reached"
        manager.unsubscribe(q)

    asyncio.run(_run())


def test_internal_credentials_replaces_deletes_and_never_exposes_secrets(client):
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    dg_secret = "dg-super-secret-value-1111"
    aai_secret = "aai-super-secret-value-2222"

    # 1. Initial sync of two providers
    r1 = client.post(
        "/internal/credentials",
        headers=headers,
        json={"credentials": {"deepgram": dg_secret, "assemblyai": aai_secret}},
    )
    assert r1.status_code == 200
    assert r1.json()["configured_providers"] == ["assemblyai", "deepgram"]
    assert dg_secret not in r1.text and aai_secret not in r1.text

    # 2. Full sync omitting assemblyai (deleted in Windows Credential Manager) clears it
    r2 = client.post(
        "/internal/credentials",
        headers=headers,
        json={"credentials": {"deepgram": "dg-rotated-3333"}},
    )
    assert r2.status_code == 200
    assert r2.json()["configured_providers"] == ["deepgram"]
    assert "dg-rotated-3333" not in r2.text

    # 3. GET /internal/credentials must NOT exist (cannot read back secrets)
    r_get = client.get("/internal/credentials", headers=headers)
    assert r_get.status_code == 405
    assert "dg-rotated-3333" not in r_get.text

    # 4. DELETE single provider and DELETE all
    r_del_one = client.delete("/internal/credentials/deepgram", headers=headers)
    assert r_del_one.status_code == 200
    assert r_del_one.json()["configured_providers"] == []

    # Re-seed then clear all via DELETE /internal/credentials
    client.post(
        "/internal/credentials",
        headers=headers,
        json={"credentials": {"deepgram": dg_secret, "openai": "oa-secret-4444"}},
    )
    r_del_all = client.delete("/internal/credentials", headers=headers)
    assert r_del_all.status_code == 200
    assert r_del_all.json()["configured_providers"] == []

    # 5. Status never exposes raw keys
    r_status = client.get("/session/status", headers=headers)
    assert r_status.status_code == 200
    assert r_status.json()["configured_providers"] == []
    assert dg_secret not in r_status.text


def test_internal_credentials_rejects_unauthenticated_and_bad_origin(client):
    r_no_auth = client.post(
        "/internal/credentials",
        json={"credentials": {"deepgram": "secret"}},
    )
    assert r_no_auth.status_code == 401

    r_del_no_auth = client.delete("/internal/credentials")
    assert r_del_no_auth.status_code == 401

    r_bad_origin = client.post(
        "/internal/credentials",
        headers={
            "Authorization": f"Bearer {TEST_TOKEN}",
            "Origin": "https://evil.example.com",
        },
        json={"credentials": {"deepgram": "secret"}},
    )
    assert r_bad_origin.status_code == 403
