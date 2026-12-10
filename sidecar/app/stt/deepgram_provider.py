# Attributed to:
# - live_interview_agent/sidecar/src/providers/stt/deepgram_streaming.py (commit 772ba4e, MIT)
# - live_interview_agent/sidecar/src/providers/stt/deepgram_flux.py (commit 772ba4e, MIT)
# - ericwang915-interview-copilot/src/renderer/deepgram.js (commit 81528e2, MIT)
"""Deepgram streaming STT provider supporting Nova-3 (/v1/listen) and Flux (/v2/listen)."""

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

_DEEPGRAM_V1_URL = "wss://api.deepgram.com/v1/listen"
_DEEPGRAM_V2_URL = "wss://api.deepgram.com/v2/listen"
_DEEPGRAM_COST_PER_MIN_USD = 0.0077


def _extract_http_status(exc: Exception) -> Optional[int]:
    """Extract HTTP status code from websockets handshake exceptions across versions."""
    response = getattr(exc, "response", None)
    if response is not None and hasattr(response, "status_code"):
        return int(response.status_code)
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        return int(status_code)
    return None


class DeepgramProvider(STTProvider):
    """Streaming STT provider for Deepgram Nova-3 and Flux models."""

    def __init__(
        self,
        model: str = "nova-3",
        language: Optional[str] = "en-US",
        sample_rate: int = 16000,
        channels: int = 1,
        keyterms: Optional[list[str]] = None,
        endpointing: int = 300,
        utterance_end_ms: int = 1000,
        eot_threshold: float = 0.7,
        eager_eot_threshold: Optional[float] = None,
        eot_timeout_ms: int = 5000,
        ws_url: Optional[str] = None,
        keepalive_interval_s: float = 3.0,
        max_reconnect_attempts: int = 3,
        reconnect_base_delay_s: float = 0.5,
    ) -> None:
        if model not in ("nova-3", "flux-general-en"):
            raise ValueError(f"Unsupported Deepgram model: {model!r}")
        self._model = model
        self._language = language
        self._sample_rate = sample_rate
        self._channels = channels
        self._keyterms = list(keyterms) if keyterms else []
        self._endpointing = endpointing
        self._utterance_end_ms = utterance_end_ms
        self._eot_threshold = max(0.5, min(0.9, eot_threshold))
        self._eager_eot_threshold = eager_eot_threshold
        self._eot_timeout_ms = eot_timeout_ms
        self._ws_url = ws_url
        self._keepalive_interval_s = keepalive_interval_s
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_base_delay_s = reconnect_base_delay_s

        self._session_id: str = ""
        self._audio_source: str = ""
        self._api_key: str = ""
        self._ws: Optional[websockets.ClientConnection] = None
        self._status: str = "idle"
        self._closing: bool = False

        self._event_queue: asyncio.Queue[Optional[NormalizedSTTEvent]] = asyncio.Queue()
        self._receive_task: Optional[asyncio.Task] = None
        self._keepalive_task: Optional[asyncio.Task] = None

        self._audio_seconds: float = 0.0
        self._session_start_mono: Optional[float] = None
        self._session_end_mono: Optional[float] = None

        self._last_partial_transcript: str = ""
        self._last_final_transcript: str = ""
        self._flux_transcript_buffer: str = ""
        self._consecutive_reconnects: int = 0
        self._consecutive_reconnects: int = 0

    @property
    def name(self) -> str:
        return "deepgram"

    def _build_ws_url(self) -> str:
        params: list[tuple[str, str]]
        if self._model == "flux-general-en":
            base = self._ws_url or _DEEPGRAM_V2_URL
            params = [
                ("model", "flux-general-en"),
                ("encoding", "linear16"),
                ("sample_rate", str(self._sample_rate)),
                ("mip_opt_out", "true"),
                ("eot_threshold", str(self._eot_threshold)),
                ("eot_timeout_ms", str(self._eot_timeout_ms)),
            ]
            if self._eager_eot_threshold is not None:
                params.append(("eager_eot_threshold", str(self._eager_eot_threshold)))
        else:
            base = self._ws_url or _DEEPGRAM_V1_URL
            params = [
                ("model", "nova-3"),
                ("encoding", "linear16"),
                ("sample_rate", str(self._sample_rate)),
                ("channels", str(self._channels)),
                ("interim_results", "true"),
                ("endpointing", str(self._endpointing)),
                ("utterance_end_ms", str(self._utterance_end_ms)),
                ("mip_opt_out", "true"),
                ("smart_format", "true"),
                ("punctuate", "true"),
            ]
            if self._language:
                params.append(("language", self._language))

        for term in self._keyterms:
            params.append(("keyterm", term))

        separator = "&" if "?" in base else "?"
        return f"{base}{separator}{urlencode(params)}"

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
            additional_headers={"Authorization": f"Token {self._api_key}"},
        )

    async def _handle_handshake_status(self, status_code: Optional[int], exc: Exception) -> None:
        self._status = "error"
        if status_code == 401:
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text="Deepgram authentication failed (HTTP 401)",
                    error_code="auth_error",
                )
            )
        elif status_code == 429:
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text="Deepgram rate limit exceeded (HTTP 429)",
                    error_code="rate_limit",
                )
            )
        else:
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text=f"Deepgram handshake failed: {exc}",
                    error_code=f"http_{status_code}" if status_code else "handshake_error",
                )
            )
        await self._event_queue.put(None)

    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None:
        self._session_id = session_id
        self._audio_source = audio_source
        self._api_key = api_key
        self._closing = False
        self._event_queue = asyncio.Queue()
        self._last_partial_transcript = ""
        self._last_final_transcript = ""
        self._flux_transcript_buffer = ""
        self._consecutive_reconnects = 0
        self._consecutive_reconnects = 0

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
                    transcript_text=f"Deepgram connection failed: {exc}",
                    error_code="connection_error",
                )
            )
            await self._event_queue.put(None)
            return

        self._status = "connected"
        self._session_start_mono = time.monotonic()
        self._session_end_mono = None
        await self._event_queue.put(self._make_event(STTEventType.SESSION_STARTED))

        self._receive_task = asyncio.create_task(self._receive_loop())
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())

    async def send_audio(self, pcm_int16_bytes: bytes) -> None:
        if not pcm_int16_bytes:
            return
        if self._ws is None or self._status not in ("connected", "reconnecting"):
            raise RuntimeError("DeepgramProvider is not connected")
        if self._status == "connected":
            await self._ws.send(pcm_int16_bytes)
            bytes_per_second = self._sample_rate * self._channels * 2
            self._audio_seconds += len(pcm_int16_bytes) / bytes_per_second

    async def _keepalive_loop(self) -> None:
        try:
            while not self._closing:
                await asyncio.sleep(self._keepalive_interval_s)
                if self._closing or self._ws is None or self._status != "connected":
                    continue
                try:
                    if self._model == "flux-general-en":
                        # Deepgram /v2/listen rejects JSON {"type": "KeepAlive"} with UNPARSABLE_CLIENT_MESSAGE.
                        await self._ws.ping()
                    else:
                        await self._ws.send(json.dumps({"type": "KeepAlive"}))
                except Exception as exc:
                    logger.debug("Deepgram keepalive send failed: %s", exc)
        except asyncio.CancelledError:
            pass

    async def _receive_loop(self) -> None:
        while not self._closing:
            ws = self._ws
            if ws is None:
                break
            try:
                async for raw in ws:
                    if self._closing:
                        break
                    self._consecutive_reconnects = 0
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    await self._process_message(raw)
                if self._closing:
                    break
                # Clean close from server without disconnect() -> attempt reconnect
                reconnected = await self._attempt_reconnect()
                if not reconnected:
                    break
            except ConnectionClosed as exc:
                if self._closing:
                    break
                logger.warning("Deepgram WebSocket closed unexpectedly: %s", exc)
                reconnected = await self._attempt_reconnect()
                if not reconnected:
                    break
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._closing:
                    break
                logger.exception("Unexpected error in Deepgram receive loop: %s", exc)
                await self._event_queue.put(
                    self._make_event(
                        STTEventType.PROVIDER_ERROR,
                        transcript_text=str(exc),
                        error_code="receive_error",
                    )
                )
                break

        if not self._closing:
            await self._event_queue.put(None)

    async def _attempt_reconnect(self) -> bool:
        self._status = "reconnecting"
        await self._event_queue.put(self._make_event(STTEventType.PROVIDER_DISCONNECTED))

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
                await self._event_queue.put(self._make_event(STTEventType.SESSION_STARTED))
                return True
            except InvalidStatus as exc:
                status_code = _extract_http_status(exc)
                if status_code in (401, 429):
                    await self._handle_handshake_status(status_code, exc)
                    return False
                logger.warning("Deepgram reconnect attempt %d failed: %s", attempt + 1, exc)
            except Exception as exc:
                logger.warning("Deepgram reconnect attempt %d failed: %s", attempt + 1, exc)

        self._status = "disconnected"
        await self._event_queue.put(
            self._make_event(
                STTEventType.PROVIDER_ERROR,
                transcript_text="Deepgram reconnection exhausted",
                error_code="reconnect_exhausted",
            )
        )
        return False

    async def _process_message(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed Deepgram JSON frame")
            return

        if not isinstance(data, dict):
            return

        self._consecutive_reconnects = 0

        if self._model == "flux-general-en":
            await self._handle_flux_message(data)
        else:
            await self._handle_nova_message(data)

    async def _handle_nova_message(self, data: dict) -> None:
        msg_type = data.get("type")

        if msg_type == "UtteranceEnd":
            self._last_partial_transcript = ""
            self._last_final_transcript = ""
            await self._event_queue.put(
                self._make_event(STTEventType.SPEECH_ENDED, is_final=True)
            )
            return
        if msg_type == "SpeechStarted":
            await self._event_queue.put(self._make_event(STTEventType.SPEECH_STARTED))
            return
        if msg_type == "Error":
            err_msg = str(data.get("description") or data.get("message") or "Deepgram error")
            err_code = str(data.get("err_code") or data.get("code") or "deepgram_error")
            await self._event_queue.put(
                self._make_event(
                    STTEventType.PROVIDER_ERROR,
                    transcript_text=err_msg,
                    error_code=err_code,
                )
            )
            return

        if msg_type == "Results" or isinstance(data.get("channel"), dict):
            channel = data.get("channel") or {}
            if not isinstance(channel, dict):
                return
            alternatives = channel.get("alternatives") or []
            if not alternatives:
                return
            alt = alternatives[0]
            transcript = (alt.get("transcript") or "").strip()
            if not transcript:
                return

            raw_conf = alt.get("confidence")
            confidence = float(raw_conf) if raw_conf is not None else None
            is_final = bool(data.get("is_final", False)) or bool(data.get("speech_final", False))

            if is_final:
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

    async def _handle_flux_message(self, data: dict) -> None:
        turn_info = data.get("turn_info")
        if not isinstance(turn_info, dict) and (
            data.get("type") == "TurnInfo" or "event" in data
        ):
            turn_info = data

        if isinstance(turn_info, dict) and "event" in turn_info:
            turn_event = turn_info.get("event")
            raw_conf = turn_info.get("end_of_turn_confidence")
            confidence = float(raw_conf) if raw_conf is not None else None
            transcript = (
                turn_info.get("transcript")
                or data.get("transcript")
                or self._flux_transcript_buffer
                or ""
            ).strip()

            if turn_event == "StartOfTurn":
                self._last_partial_transcript = ""
                self._flux_transcript_buffer = ""
                await self._event_queue.put(self._make_event(STTEventType.SPEECH_STARTED))
            elif turn_event == "EagerEndOfTurn":
                await self._event_queue.put(
                    self._make_event(
                        STTEventType.TRANSCRIPT_PARTIAL,
                        transcript_text=transcript,
                        is_final=False,
                        confidence=confidence,
                    )
                )
            elif turn_event == "EndOfTurn":
                if transcript and transcript != self._last_final_transcript:
                    self._last_final_transcript = transcript
                    await self._event_queue.put(
                        self._make_event(
                            STTEventType.TRANSCRIPT_FINAL,
                            transcript_text=transcript,
                            is_final=True,
                            confidence=confidence,
                        )
                    )
                self._flux_transcript_buffer = ""
                self._last_partial_transcript = ""
                await self._event_queue.put(
                    self._make_event(STTEventType.SPEECH_ENDED, is_final=True)
                )
            return

        # Fallback for Results/Error frames on Flux
        msg_type = data.get("type")
        if msg_type == "Results" or "channel" in data:
            channel = data.get("channel") or {}
            alternatives = channel.get("alternatives") or []
            if alternatives:
                alt = alternatives[0]
                transcript = (alt.get("transcript") or "").strip()
                if transcript:
                    raw_conf = alt.get("confidence")
                    confidence = float(raw_conf) if raw_conf is not None else None
                    is_final = bool(data.get("is_final", False))
                    if is_final:
                        self._flux_transcript_buffer = transcript
                    elif transcript != self._last_partial_transcript:
                        self._last_partial_transcript = transcript
                        await self._event_queue.put(
                            self._make_event(
                                STTEventType.TRANSCRIPT_PARTIAL,
                                transcript_text=transcript,
                                is_final=False,
                                confidence=confidence,
                            )
                        )
        elif msg_type == "Error":
            err_msg = str(data.get("description") or data.get("message") or "Deepgram Flux error")
            err_code = str(data.get("err_code") or data.get("code") or "deepgram_error")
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
        estimated_cost = (self._audio_seconds / 60.0) * _DEEPGRAM_COST_PER_MIN_USD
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

        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            try:
                await self._keepalive_task
            except asyncio.CancelledError:
                pass
            self._keepalive_task = None

        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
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
        await self._event_queue.put(self._make_event(STTEventType.SESSION_STOPPED))
        await self._event_queue.put(None)
