"""Mocked WebSocket server tests for DeepgramProvider and AssemblyAIProvider."""

from __future__ import annotations

import asyncio
from http import HTTPStatus
import json
from urllib.parse import parse_qs, urlparse

import pytest
import websockets

from app.stt.assemblyai_provider import AssemblyAIProvider
from app.stt.deepgram_provider import DeepgramProvider
from app.stt.events import STTEventType


async def _collect_until(
    provider,
    target_count: int,
    timeout_s: float = 3.0,
):
    """Collect up to target_count events from provider.receive_events()."""
    events = []

    async def _drain():
        async for ev in provider.receive_events():
            events.append(ev)
            if len(events) >= target_count:
                break

    await asyncio.wait_for(_drain(), timeout=timeout_s)
    return events


def test_deepgram_nova3_streaming_and_dedup_and_malformed():
    async def run():
        received_headers = {}
        received_path = ""
        received_audio = bytearray()

        async def handler(ws):
            nonlocal received_path
            received_path = ws.request.path
            received_headers.update(dict(ws.request.headers))

            # Wait for audio chunk
            msg = await ws.recv()
            if isinstance(msg, bytes):
                received_audio.extend(msg)

            # Malformed JSON should be ignored without crashing
            await ws.send("{not-valid-json")

            # Partial transcript (no confidence -> must remain None)
            await ws.send(
                json.dumps(
                    {
                        "type": "Results",
                        "is_final": False,
                        "channel": {"alternatives": [{"transcript": "Tell me about"}]},
                    }
                )
            )
            # Duplicate partial -> suppressed
            await ws.send(
                json.dumps(
                    {
                        "type": "Results",
                        "is_final": False,
                        "channel": {"alternatives": [{"transcript": "Tell me about"}]},
                    }
                )
            )
            # Final transcript with confidence
            await ws.send(
                json.dumps(
                    {
                        "type": "Results",
                        "is_final": True,
                        "channel": {
                            "alternatives": [
                                {"transcript": "Tell me about yourself", "confidence": 0.94}
                            ]
                        },
                    }
                )
            )
            # Duplicate final -> suppressed
            await ws.send(
                json.dumps(
                    {
                        "type": "Results",
                        "is_final": True,
                        "channel": {
                            "alternatives": [
                                {"transcript": "Tell me about yourself", "confidence": 0.95}
                            ]
                        },
                    }
                )
            )
            # UtteranceEnd
            await ws.send(json.dumps({"type": "UtteranceEnd", "last_word_end": 1.2}))
            await ws.wait_closed()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            provider = DeepgramProvider(
                model="nova-3",
                keyterms=["Kubernetes", "gRPC"],
                ws_url=f"ws://127.0.0.1:{port}/v1/listen",
            )
            await provider.connect("sess-1", "mic", "dg-secret-key")
            assert provider.get_status() == "connected"

            # Send 1 second of 16kHz int16 mono PCM (32000 bytes)
            await provider.send_audio(b"\x01\x00" * 16000)

            events = await _collect_until(provider, 4)
            await provider.disconnect()

        assert received_headers.get("authorization") == "Token dg-secret-key"
        qs = parse_qs(urlparse(received_path).query)
        assert qs["model"] == ["nova-3"]
        assert qs["encoding"] == ["linear16"]
        assert qs["sample_rate"] == ["16000"]
        assert qs["channels"] == ["1"]
        assert qs["interim_results"] == ["true"]
        assert qs["endpointing"] == ["150"]
        assert qs["utterance_end_ms"] == ["1000"]
        assert qs["mip_opt_out"] == ["true"]
        assert qs["keyterm"] == ["Kubernetes", "gRPC"]
        assert len(received_audio) == 32000

        assert [e.event_type for e in events] == [
            STTEventType.SESSION_STARTED,
            STTEventType.TRANSCRIPT_PARTIAL,
            STTEventType.TRANSCRIPT_FINAL,
            STTEventType.SPEECH_ENDED,
        ]
        assert events[1].transcript_text == "Tell me about"
        assert events[1].confidence is None  # not fabricated
        assert events[1].is_final is False
        assert events[2].transcript_text == "Tell me about yourself"
        assert events[2].confidence == pytest.approx(0.94)
        assert events[2].is_final is True

        usage = provider.get_usage()
        assert usage.provider == "deepgram"
        assert usage.audio_seconds == pytest.approx(1.0)
        assert usage.estimated_cost_usd == pytest.approx(0.0077 / 60.0)
        assert usage.is_estimate is True

    asyncio.run(run())


def test_deepgram_keepalive_sent():
    async def run():
        keepalives = []

        async def handler(ws):
            async for msg in ws:
                if isinstance(msg, str):
                    keepalives.append(json.loads(msg))
                    if len(keepalives) >= 1:
                        break
            await ws.wait_closed()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            provider = DeepgramProvider(
                model="nova-3",
                ws_url=f"ws://127.0.0.1:{port}",
                keepalive_interval_s=0.05,
            )
            await provider.connect("sess-ka", "mic", "dg-key")
            await asyncio.sleep(0.15)
            await provider.disconnect()

        assert any(m == {"type": "KeepAlive"} for m in keepalives)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("http_status", "expected_code"),
    [
        (HTTPStatus.UNAUTHORIZED, "auth_error"),
        (HTTPStatus.TOO_MANY_REQUESTS, "rate_limit"),
    ],
)
def test_deepgram_http_401_and_429_detection(http_status, expected_code):
    async def run():
        def process_request(connection, request):
            return connection.respond(http_status, http_status.phrase)

        async def handler(ws):
            pass

        async with websockets.serve(
            handler, "127.0.0.1", 0, process_request=process_request
        ) as server:
            port = server.sockets[0].getsockname()[1]
            provider = DeepgramProvider(
                model="nova-3",
                ws_url=f"ws://127.0.0.1:{port}",
            )
            await provider.connect("sess-err", "mic", "bad-key")
            assert provider.get_status() == "error"
            events = [e async for e in provider.receive_events()]

        assert len(events) == 1
        assert events[0].event_type == STTEventType.PROVIDER_ERROR
        assert events[0].error_code == expected_code

    asyncio.run(run())


def test_deepgram_disconnect_and_reconnect():
    async def run():
        conn_count = 0

        async def handler(ws):
            nonlocal conn_count
            conn_count += 1
            if conn_count == 1:
                await ws.close(code=1011, reason="transient drop")
                return
            await ws.send(
                json.dumps(
                    {
                        "type": "Results",
                        "is_final": True,
                        "channel": {"alternatives": [{"transcript": "Recovered", "confidence": 0.9}]},
                    }
                )
            )
            await ws.wait_closed()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            provider = DeepgramProvider(
                model="nova-3",
                ws_url=f"ws://127.0.0.1:{port}",
                reconnect_base_delay_s=0.02,
                max_reconnect_attempts=3,
            )
            await provider.connect("sess-rec", "mic", "dg-key")
            events = await _collect_until(provider, 5)
            await provider.disconnect()

        assert conn_count == 2
        types = [e.event_type for e in events]
        assert types == [
            STTEventType.SESSION_STARTED,
            STTEventType.PROVIDER_DISCONNECTED,
            STTEventType.PROVIDER_RECONNECTING,
            STTEventType.SESSION_STARTED,
            STTEventType.TRANSCRIPT_FINAL,
        ]
        assert events[-1].transcript_text == "Recovered"

    asyncio.run(run())


def test_deepgram_flux_turn_events():
    async def run():
        received_path = ""

        async def handler(ws):
            nonlocal received_path
            received_path = ws.request.path
            await ws.send(
                json.dumps(
                    {
                        "type": "TurnInfo",
                        "event": "StartOfTurn",
                        "turn_index": 0,
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "TurnInfo",
                        "event": "EagerEndOfTurn",
                        "turn_index": 0,
                        "transcript": "How does Raft",
                        "end_of_turn_confidence": 0.65,
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "TurnInfo",
                        "event": "EndOfTurn",
                        "turn_index": 0,
                        "transcript": "How does Raft elect a leader?",
                        "end_of_turn_confidence": 0.92,
                    }
                )
            )
            await ws.wait_closed()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            provider = DeepgramProvider(
                model="flux-general-en",
                ws_url=f"ws://127.0.0.1:{port}/v2/listen",
            )
            await provider.connect("sess-flux", "system", "dg-key")
            events = await _collect_until(provider, 5)
            await provider.disconnect()

        qs = parse_qs(urlparse(received_path).query)
        assert qs["model"] == ["flux-general-en"]
        assert qs["encoding"] == ["linear16"]
        assert qs["sample_rate"] == ["16000"]
        assert qs["mip_opt_out"] == ["true"]

        assert [e.event_type for e in events] == [
            STTEventType.SESSION_STARTED,
            STTEventType.SPEECH_STARTED,
            STTEventType.TRANSCRIPT_PARTIAL,
            STTEventType.TRANSCRIPT_FINAL,
            STTEventType.SPEECH_ENDED,
        ]
        assert events[2].transcript_text == "How does Raft"
        assert events[2].confidence == pytest.approx(0.65)
        assert events[3].transcript_text == "How does Raft elect a leader?"
        assert events[3].confidence == pytest.approx(0.92)
        assert events[3].is_final is True

    asyncio.run(run())


def test_assemblyai_v3_streaming_and_termination_and_error():
    async def run():
        received_headers = {}
        received_path = ""

        async def handler(ws):
            nonlocal received_path
            received_path = ws.request.path
            received_headers.update(dict(ws.request.headers))

            await ws.send(json.dumps({"type": "Begin", "id": "aai-1", "expires_at": 999999}))
            await ws.send(
                json.dumps(
                    {
                        "type": "Turn",
                        "transcript": "Explain CAP",
                        "end_of_turn": False,
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "Turn",
                        "transcript": "Explain CAP theorem",
                        "end_of_turn": True,
                        "end_of_turn_confidence": 0.88,
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "Error",
                        "code": "bad_audio",
                        "error": "Sample rate mismatch",
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "Termination",
                        "audio_duration_seconds": 3.6,
                        "session_duration_seconds": 4.0,
                    }
                )
            )
            await ws.wait_closed()

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            provider = AssemblyAIProvider(ws_url=f"ws://127.0.0.1:{port}/v3/ws")
            await provider.connect("sess-aai", "mic", "aai-secret")
            await provider.send_audio(b"\x00\x01" * 16000)

            events = [e async for e in provider.receive_events()]
            await provider.disconnect()

        assert received_headers.get("authorization") == "aai-secret"
        qs = parse_qs(urlparse(received_path).query)
        assert qs["sample_rate"] == ["16000"]
        assert qs["speech_model"] == ["assemblyai-stt-3-7-realtime"]

        assert [e.event_type for e in events] == [
            STTEventType.SESSION_STARTED,
            STTEventType.TRANSCRIPT_PARTIAL,
            STTEventType.TRANSCRIPT_FINAL,
            STTEventType.PROVIDER_ERROR,
            STTEventType.SESSION_STOPPED,
        ]
        assert events[1].transcript_text == "Explain CAP"
        assert events[1].confidence is None
        assert events[1].is_final is False
        assert events[2].transcript_text == "Explain CAP theorem"
        assert events[2].confidence == pytest.approx(0.88)
        assert events[2].is_final is True
        assert events[3].error_code == "bad_audio"
        assert events[3].transcript_text == "Sample rate mismatch"

        usage = provider.get_usage()
        assert usage.provider == "assemblyai"
        assert usage.audio_seconds == pytest.approx(3.6)
        assert usage.estimated_cost_usd == pytest.approx((3.6 / 3600.0) * 0.15)
        assert usage.is_estimate is True

    asyncio.run(run())


def test_deepgram_reconnect_exhaustion():
    async def run():
        conn_count = 0

        async def handler(ws):
            nonlocal conn_count
            conn_count += 1
            await ws.close(code=1011, reason="persistent drop")

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            provider = DeepgramProvider(
                model="nova-3",
                ws_url=f"ws://127.0.0.1:{port}",
                reconnect_base_delay_s=0.01,
                max_reconnect_attempts=3,
            )
            await provider.connect("sess-exh", "mic", "dg-key")
            events = [e async for e in provider.receive_events()]
            await provider.disconnect()

        # 1 initial + 3 reconnect attempts = 4 connections
        assert conn_count == 4
        assert events[-1].event_type == STTEventType.PROVIDER_ERROR
        assert events[-1].error_code == "reconnect_exhausted"

    asyncio.run(run())


def test_assemblyai_401_and_reconnect():
    async def run():
        def process_request(connection, request):
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized")

        async def handler(ws):
            pass

        async with websockets.serve(
            handler, "127.0.0.1", 0, process_request=process_request
        ) as server:
            port = server.sockets[0].getsockname()[1]
            provider = AssemblyAIProvider(ws_url=f"ws://127.0.0.1:{port}")
            await provider.connect("sess-aai-401", "mic", "bad-key")
            assert provider.get_status() == "error"
            events = [e async for e in provider.receive_events()]

        assert len(events) == 1
        assert events[0].event_type == STTEventType.PROVIDER_ERROR
        assert events[0].error_code == "auth_error"

    asyncio.run(run())
