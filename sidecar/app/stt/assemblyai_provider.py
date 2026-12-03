"""AssemblyAI v3 streaming STT provider."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator, Optional
from urllib.parse import urlencode

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from app.stt.events import NormalizedSTTEvent, ProviderUsage, STTEventType, STTProvider

logger = logging.getLogger(__name__)

_ASSEMBLYAI_V3_URL = "wss://streaming.assemblyai.com/v3/ws"
_ASSEMBLYAI_COST_PER_HOUR_USD = 0.15


def _extract_http_status(exc: Exception) -> Optional[int]:
    """Extract HTTP status code from websockets handshake exceptions across versions."""
    response = getattr(exc, "response", None)
    if response is not None and hasattr(response, "status_code"):
        return int(response.status_code)
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        return int(status_code)
    return None


class AssemblyAIProvider(STTProvider):
    """Streaming STT provider for AssemblyAI Universal-Streaming v3 WebSocket API."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_model: str = "assemblyai-stt-3-7-realtime",
        ws_url: Optional[str] = None,
        max_reconnect_attempts: int = 3,
        reconnect_base_delay_s: float = 0.5,
    ) -> None:
        self._sample_rate = sample_rate
        self._speech_model = speech_model
        self._ws_url = ws_url
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_base_delay_s = reconnect_base_delay_s

        self._session_id: str = ""
        self._audio_source: str = ""
        self._api_key: str = ""
        self._ws: Optional[websockets.ClientConnection] = None
        self._status: str = "idle"
        self._closing: bool = False
        self._terminated: bool = False

        self._event_queue: asyncio.Queue[Optional[NormalizedSTTEvent]] = asyncio.Queue()
        self._receive_task: Optional[asyncio.Task] = None

        self._audio_seconds: float = 0.0
        self._session_start_mono: Optional[float] = None
        self._session_end_mono: Optional[float] = None

        self._last_partial_transcript: str = ""
        self._last_final_transcript: str = ""

    @property
    def name(self) -> str:
        return "assemblyai"

    def _build_ws_url(self) -> str:
        base = self._ws_url or _ASSEMBLYAI_V3_URL
        params = urlencode(
            {
                "sample_rate": str(self._sample_rate),
                "speech_model": self._speech_model,
            }
        )
        separator = "&" if "?" in base else "?"
        return f"{base}{separator}{params}"

    def _make_event(
        self,
        event_type: STTEventType,
        *,
        transcript_text: str = "",
        is_final: bool = False,
        confidence: Optional[float] = None,
        error_code: Optional[str] = None,
    ) -> NormalizedSTTEvent:
        return NormalizedSTTEvent(
            session_id=self._session_id,
            audio_source=self._audio_source,
            provider=self.name,
            event_type=event_type,
            transcript_text=transcript_text,
            is_final=is_final,
            confidence=confidence,
            error_code=error_code,
        )

    async def _open_ws(self) -> websockets.ClientConnection:
        url = self._build_ws_url()
        return await websockets.connect(
            url,
            additional_headers={"Authorization": self._api_key},
        )

    async def _handle_handshake_status(self, status_code: Optional[int], exc: Exception) -> None:
        self._status = "error"
        if status_code == 401:
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text="AssemblyAI authentication failed (HTTP 401)",
                    error_code="auth_error",
                )
            )
        elif status_code == 429:
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text="AssemblyAI rate limit exceeded (HTTP 429)",
                    error_code="rate_limit",
                )
            )
        else:
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text=f"AssemblyAI handshake failed: {exc}",
                    error_code=f"http_{status_code}" if status_code else "handshake_error",
                )
            )
        await self._event_queue.put(None)

    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None:
        self._session_id = session_id
        self._audio_source = audio_source
        self._api_key = api_key
        self._closing = False
        self._terminated = False
        self._event_queue = asyncio.Queue()
        self._last_partial_transcript = ""
        self._last_final_transcript = ""

        try:
            self._ws = await self._open_ws()
        except InvalidStatus as exc:
            await self._handle_handshake_status(_extract_http_status(exc), exc)
            return
        except Exception as exc:
            self._status = "error"
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text=f"AssemblyAI connection failed: {exc}",
                    error_code="connection_error",
                )
            )
            await self._event_queue.put(None)
            return

        self._status = "connected"
        self._session_start_mono = time.monotonic()
        self._session_end_mono = None
        self._receive_task = asyncio.create_task(self._receive_loop())

    async def send_audio(self, pcm_int16_bytes: bytes) -> None:
        if not pcm_int16_bytes:
            return
        if self._ws is None or self._status not in ("connected", "reconnecting"):
            raise RuntimeError("AssemblyAIProvider is not connected")
        if self._status == "connected":
            await self._ws.send(pcm_int16_bytes)
            bytes_per_second = self._sample_rate * 2
            self._audio_seconds += len(pcm_int16_bytes) / bytes_per_second

    async def _receive_loop(self) -> None:
        while not self._closing and not self._terminated:
            ws = self._ws
            if ws is None:
                break
            try:
                async for raw in ws:
                    if self._closing or self._terminated:
                        break
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    await self._process_message(raw)
                    if self._terminated:
                        break
                if self._closing or self._terminated:
                    break
                reconnected = await self._attempt_reconnect()
                if not reconnected:
                    break
            except ConnectionClosed as exc:
                if self._closing or self._terminated:
                    break
                logger.warning("AssemblyAI WebSocket closed unexpectedly: %s", exc)
                reconnected = await self._attempt_reconnect()
                if not reconnected:
                    break
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._closing or self._terminated:
                    break
                logger.exception("Unexpected error in AssemblyAI receive loop: %s", exc)
                await self._event_queue.put(
                    self._make_event(
                        STTEventType.PROVIDER_ERROR,
                        transcript_text=str(exc),
                        error_code="receive_error",
                    )
                )
                break

        if not self._closing and not self._terminated:
            await self._event_queue.put(None)

    async def _attempt_reconnect(self) -> bool:
        self._status = "reconnecting"
        await self._event_queue.put(self._make_event(STTEventType.PROVIDER_DISCONNECTED))

        if not hasattr(self, "_consecutive_reconnects"):
            self._consecutive_reconnects = 0

        while self._consecutive_reconnects < self._max_reconnect_attempts:
            attempt = self._consecutive_reconnects
            self._consecutive_reconnects += 1
            if self._closing:
                return False
            await self._event_queue.put(self._make_event(STTEventType.PROVIDER_RECONNECTING))
            delay = self._reconnect_base_delay_s * (2 ** attempt)
            await asyncio.sleep(delay)
            if self._closing:
                return False
            try:
                self._ws = await self._open_ws()
                self._status = "connected"
                return True
            except InvalidStatus as exc:
                status_code = _extract_http_status(exc)
                if status_code in (401, 429):
                    await self._handle_handshake_status(status_code, exc)
                    return False
                logger.warning("AssemblyAI reconnect attempt %d failed: %s", attempt + 1, exc)
            except Exception as exc:
                logger.warning("AssemblyAI reconnect attempt %d failed: %s", attempt + 1, exc)

        self._status = "disconnected"
        await self._event_queue.put(
            self._make_event(
                STTEventType.PROVIDER_ERROR,
                transcript_text="AssemblyAI reconnection exhausted",
                error_code="reconnect_exhausted",
            )
        )
        return False

    async def _process_message(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed AssemblyAI JSON frame")
            return

        if not isinstance(data, dict):
            return

        self._consecutive_reconnects = 0

        msg_type = data.get("type")

        if msg_type == "Begin":
            await self._event_queue.put(self._make_event(STTEventType.SESSION_STARTED))
        elif msg_type == "Turn":
            transcript = (data.get("transcript") or "").strip()
            if not transcript:
                return
            end_of_turn = bool(data.get("end_of_turn", False))
            raw_conf = data.get("end_of_turn_confidence")
            if raw_conf is None:
                raw_conf = data.get("confidence")
            confidence = float(raw_conf) if raw_conf is not None else None

            if end_of_turn:
                if transcript == self._last_final_transcript:
                    return
                self._last_final_transcript = transcript
                self._last_partial_transcript = ""
                await self._event_queue.put(
                    self._make_event(
                        STTEventType.TRANSCRIPT_FINAL,
                        transcript_text=transcript,
                        is_final=True,
                        confidence=confidence,
                    )
                )
            else:
                if transcript == self._last_partial_transcript:
                    return
                self._last_partial_transcript = transcript
                await self._event_queue.put(
                    self._make_event(
                        STTEventType.TRANSCRIPT_PARTIAL,
                        transcript_text=transcript,
                        is_final=False,
                        confidence=confidence,
                    )
                )
        elif msg_type == "Termination":
            self._terminated = True
            self._status = "stopped"
            self._session_end_mono = time.monotonic()
            audio_dur = data.get("audio_duration_seconds")
            if audio_dur is not None:
                self._audio_seconds = max(self._audio_seconds, float(audio_dur))
            await self._event_queue.put(self._make_event(STTEventType.SESSION_STOPPED))
            await self._event_queue.put(None)
        elif msg_type == "Error" or "error" in data:
            err_msg = str(data.get("error") or data.get("message") or "AssemblyAI error")
            err_code = str(data.get("code") or "assemblyai_error")
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text=err_msg,
                    error_code=err_code,
                )
            )

    async def receive_events(self) -> AsyncIterator[NormalizedSTTEvent]:
        while True:
            event = await self._event_queue.get()
            if event is None:
                break
            yield event

    def get_status(self) -> str:
        return self._status

    def get_usage(self) -> ProviderUsage:
        duration = 0.0
        if self._session_start_mono is not None:
            end = self._session_end_mono if self._session_end_mono is not None else time.monotonic()
            duration = max(0.0, end - self._session_start_mono)
        estimated_cost = (self._audio_seconds / 3600.0) * _ASSEMBLYAI_COST_PER_HOUR_USD
        return ProviderUsage(
            provider=self.name,
            audio_seconds=self._audio_seconds,
            estimated_cost_usd=estimated_cost,
            session_duration_s=duration,
            is_estimate=True,
        )

    async def disconnect(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._session_end_mono = time.monotonic()

        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "Terminate"}))
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        if self._receive_task is not None:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        self._status = "stopped"
        if not self._terminated:
            await self._event_queue.put(self._make_event(STTEventType.SESSION_STOPPED))
            await self._event_queue.put(None)
