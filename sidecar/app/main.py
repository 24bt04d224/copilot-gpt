"""Modular FastAPI sidecar entrypoint with ephemeral bearer-token authentication."""

import argparse
import asyncio
from dataclasses import asdict
import logging
import os
import sys
import time
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

from app.audio.capture import DualAudioCapture, compute_rms_db, list_wasapi_devices
from app.audio.dsp import RNNoiseDenoiser, to_mono_16k_float32
from app.auth import ALLOWED_ORIGINS, BearerAuthMiddleware, authenticate_websocket
from app.llm.api import (
    clear_llm_credentials,
    remove_llm_credential,
    router as answer_router,
    sync_llm_credentials,
)
from app.offline.router import router as offline_router
from app.rag.router import router as knowledge_router
from app.session.manager import (
    ConsentRequiredError,
    DuplicateSessionError,
    SessionConfig,
    SessionManager,
)
from app.stt.events import NormalizedSTTEvent, ProviderUsage, STTProvider
from app.stt.fallback_router import FallbackExhaustedError, ProviderNotConfiguredError
from app.stt.router import DEFAULT_STT_CHAIN
from app.system.resources import get_resource_status

logger = logging.getLogger(__name__)


class CredentialsPayload(BaseModel):
    credentials: Dict[str, str] = Field(default_factory=dict)
    replace: bool = True


class SessionStartPayload(BaseModel):
    mode: str = "Technical"
    audio_source: str = "system_loopback"
    mic_device_index: Optional[int] = None
    loopback_device_index: Optional[int] = None
    stt_provider: str = "deepgram_nova3"
    approved_fallback: bool = False
    fallback_authorized: Optional[bool] = None
    rnnoise_enabled: bool = False
    mock_mode: bool = False
    max_duration_s: float = 3600.0
    max_estimated_cost_usd: float = 2.0
    consent_granted: bool = True


class SessionStopPayload(BaseModel):
    reason: str = "user_requested"
    revoke_consent: bool = False


class _MockSTTProvider(STTProvider):
    @property
    def name(self) -> str:
        return "mock"

    def __init__(self) -> None:
        self._q: asyncio.Queue = asyncio.Queue()

    async def connect(self, session_id: str, audio_source: str, api_key: str) -> None:
        return None

    async def send_audio(self, pcm_int16_bytes: bytes) -> None:
        return None

    async def receive_events(self):
        while True:
            item = await self._q.get()
            if item is None:
                break
            yield item

    def get_status(self) -> str:
        return "connected"

    def get_usage(self) -> ProviderUsage:
        return ProviderUsage(provider="mock")

    async def disconnect(self) -> None:
        await self._q.put(None)


def create_app(session_manager: Optional[SessionManager] = None) -> FastAPI:
    app = FastAPI(title="AI Interview Copilot Sidecar", version="0.1.0")
    app.add_middleware(BearerAuthMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.include_router(knowledge_router)
    app.include_router(answer_router)
    app.include_router(offline_router)
    manager = session_manager or SessionManager()
    app.state.session_manager = manager

    capture_state: dict[str, object] = {"capture": None, "task": None}

    async def _stop_audio_capture() -> None:
        task = capture_state.get("task")
        capture_state["task"] = None
        if isinstance(task, asyncio.Task) and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        cap = capture_state.get("capture")
        capture_state["capture"] = None
        if isinstance(cap, DualAudioCapture):
            cap.stop()

    @app.get("/health")
    async def health():
        return {"status": "ok", "stt_chain": [asdict(s) for s in DEFAULT_STT_CHAIN]}

    @app.get("/system/resources")
    async def system_resources():
        return get_resource_status()

    @app.get("/audio/devices")
    async def audio_devices():
        return {"devices": [asdict(d) for d in list_wasapi_devices()]}

    @app.post("/internal/credentials")
    async def internal_credentials(payload: CredentialsPayload):
        configured = manager.set_credentials(
            payload.credentials, replace=payload.replace
        )
        sync_llm_credentials(payload.credentials, replace=payload.replace)
        return {"status": "ok", "configured_providers": configured}

    @app.delete("/internal/credentials")
    async def delete_all_internal_credentials():
        manager.clear_credentials()
        clear_llm_credentials()
        return {"status": "ok", "configured_providers": []}

    @app.delete("/internal/credentials/{provider}")
    async def delete_internal_credential(provider: str):
        configured = manager.remove_credential(provider)
        remove_llm_credential(provider)
        return {"status": "ok", "configured_providers": configured}

    @app.post("/session/start")
    async def session_start(payload: Optional[SessionStartPayload] = None):
        cfg_in = payload or SessionStartPayload()
        fallback_auth = (
            cfg_in.fallback_authorized
            if cfg_in.fallback_authorized is not None
            else cfg_in.approved_fallback
        )
        cfg = SessionConfig(
            audio_source=cfg_in.audio_source,
            fallback_authorized=fallback_auth,
            max_duration_s=cfg_in.max_duration_s,
            max_estimated_cost_usd=cfg_in.max_estimated_cost_usd,
            consent_granted=cfg_in.consent_granted,
        )

        # Configure provider factory for selected STT model when using default manager
        if session_manager is None:
            if cfg_in.mock_mode:
                manager._provider_factories = {"deepgram": _MockSTTProvider}
                if "deepgram" not in manager._credentials:
                    manager._credentials["deepgram"] = "mock"
            elif cfg_in.stt_provider == "deepgram_flux":
                from app.stt.deepgram_provider import DeepgramProvider

                manager._provider_factories = {
                    "deepgram": lambda: DeepgramProvider(model="flux-general-en")
                }
            elif cfg_in.stt_provider == "deepgram_nova3":
                from app.stt.deepgram_provider import DeepgramProvider

                manager._provider_factories = {
                    "deepgram": lambda: DeepgramProvider(model="nova-3")
                }
            else:
                manager._provider_factories = {}

        try:
            status = await manager.start_session(cfg)
        except DuplicateSessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ConsentRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ProviderNotConfiguredError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FallbackExhaustedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if session_manager is None and not cfg_in.mock_mode and cfg_in.consent_granted and cfg_in.audio_source in ("mic_only", "system_only", "both"):
            await _stop_audio_capture()
            try:
                cap = DualAudioCapture(
                    mode=cfg_in.audio_source,  # type: ignore[arg-type]
                    mic_device_index=cfg_in.mic_device_index,
                    system_device_index=cfg_in.loopback_device_index,
                    consent_granted=True,
                )
                cap.start(consent_granted=True)
                capture_state["capture"] = cap
                denoiser = RNNoiseDenoiser() if cfg_in.rnnoise_enabled else None

                async def _pump_audio() -> None:
                    last_level_emit = 0.0
                    try:
                        while manager.audio_enabled and cap.is_running:
                            frames = cap.drain_frames()
                            if not frames:
                                await asyncio.sleep(0.02)
                                continue
                            for fr in frames:
                                pcm = fr.samples
                                if denoiser is not None and denoiser.is_available and fr.sample_rate == 48000:
                                    mono48 = pcm.reshape(-1, fr.channels).mean(axis=1).astype(np.int16) if fr.channels > 1 else pcm
                                    pcm, _ = denoiser.process_chunk(mono48, partial=True)
                                    ch = 1
                                else:
                                    ch = fr.channels
                                mono_f32 = to_mono_16k_float32(pcm, src_rate=fr.sample_rate, channels=ch)
                                if mono_f32.size > 0:
                                    int16_16k = np.clip(mono_f32 * 32767.0, -32768, 32767).astype(np.int16)
                                    await manager.send_audio(int16_16k.tobytes(), audio_source=fr.audio_source)
                            now = time.monotonic()
                            if now - last_level_emit >= 0.12 and frames:
                                last_level_emit = now
                                rms = compute_rms_db(frames[-1].samples)
                                level_pct = max(0, min(100, int((rms + 60.0) * (100.0 / 60.0))))
                                manager._emit_dict({"type": "audio_level", "level": level_pct})
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:
                        logger.warning("Audio pump error: %s", exc)

                capture_state["task"] = asyncio.create_task(_pump_audio())
            except Exception as exc:
                logger.warning("Failed to start DualAudioCapture: %s", exc)

        status["mock_mode"] = cfg_in.mock_mode
        return status

    @app.post("/session/stop")
    async def session_stop(payload: Optional[SessionStopPayload] = None):
        await _stop_audio_capture()
        stop_in = payload or SessionStopPayload()
        return await manager.stop_session(
            reason=stop_in.reason,
            revoke_consent=stop_in.revoke_consent,
        )

    @app.get("/session/status")
    async def session_status():
        return manager.get_status()

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket):
        if not await authenticate_websocket(websocket):
            return
        await websocket.accept()
        event_queue = manager.subscribe()

        async def _forward_events() -> None:
            while True:
                event_dict = await event_queue.get()
                await websocket.send_json(event_dict)

        forward_task: Optional[asyncio.Task] = None
        try:
            await websocket.send_json({"type": "ready", "resources": get_resource_status()})
            forward_task = asyncio.create_task(_forward_events())
            while True:
                msg = await websocket.receive_json()
                if msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            return
        finally:
            if forward_task is not None and not forward_task.done():
                forward_task.cancel()
                try:
                    await forward_task
                except asyncio.CancelledError:
                    pass
            manager.unsubscribe(event_queue)

    return app


app = create_app()


def _configure_windowless_stdio() -> None:
    """Ensure sys.stdout/sys.stderr are valid writable streams under --noconsole / pythonw."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        from app.runtime_paths import get_user_data_dir

        log_dir = get_user_data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "sidecar.log", "a", encoding="utf-8", buffering=1)
    except Exception:
        log_file = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log_file
    if sys.stderr is None:
        sys.stderr = log_file


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    _configure_windowless_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host != "127.0.0.1":
        raise SystemExit("Refusing to bind sidecar to non-loopback host; only 127.0.0.1 is permitted.")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", use_colors=False)
