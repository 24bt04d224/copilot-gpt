"""Modular FastAPI sidecar entrypoint with ephemeral bearer-token authentication."""

import argparse
import asyncio
from dataclasses import asdict
from typing import Dict, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
import uvicorn

from app.auth import BearerAuthMiddleware, authenticate_websocket
from app.audio.capture import list_wasapi_devices
from app.rag.router import router as knowledge_router
from app.llm.api import router as answer_router
from app.offline.router import router as offline_router
from app.session.manager import (
    ConsentRequiredError,
    DuplicateSessionError,
    SessionConfig,
    SessionManager,
)
from app.stt.fallback_router import FallbackExhaustedError, ProviderNotConfiguredError
from app.stt.router import DEFAULT_STT_CHAIN
from app.system.resources import get_resource_status


class CredentialsPayload(BaseModel):
    credentials: Dict[str, str] = Field(default_factory=dict)
    replace: bool = True


class SessionStartPayload(BaseModel):
    audio_source: str = "system_loopback"
    fallback_authorized: bool = False
    max_duration_s: float = 3600.0
    max_estimated_cost_usd: float = 2.0
    consent_granted: bool = True


class SessionStopPayload(BaseModel):
    reason: str = "user_requested"
    revoke_consent: bool = False


def create_app(session_manager: Optional[SessionManager] = None) -> FastAPI:
    app = FastAPI(title="AI Interview Copilot Sidecar", version="0.1.0")
    app.add_middleware(BearerAuthMiddleware)
    app.include_router(knowledge_router)
    app.include_router(answer_router)
    app.include_router(offline_router)
    manager = session_manager or SessionManager()
    app.state.session_manager = manager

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
        return {"status": "ok", "configured_providers": configured}

    @app.delete("/internal/credentials")
    async def delete_all_internal_credentials():
        manager.clear_credentials()
        return {"status": "ok", "configured_providers": []}

    @app.delete("/internal/credentials/{provider}")
    async def delete_internal_credential(provider: str):
        configured = manager.remove_credential(provider)
        return {"status": "ok", "configured_providers": configured}

    @app.post("/session/start")
    async def session_start(payload: Optional[SessionStartPayload] = None):
        cfg_in = payload or SessionStartPayload()
        cfg = SessionConfig(
            audio_source=cfg_in.audio_source,
            fallback_authorized=cfg_in.fallback_authorized,
            max_duration_s=cfg_in.max_duration_s,
            max_estimated_cost_usd=cfg_in.max_estimated_cost_usd,
            consent_granted=cfg_in.consent_granted,
        )
        try:
            return await manager.start_session(cfg)
        except DuplicateSessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ConsentRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ProviderNotConfiguredError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FallbackExhaustedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/session/stop")
    async def session_stop(payload: Optional[SessionStopPayload] = None):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host != "127.0.0.1":
        raise SystemExit("Refusing to bind sidecar to non-loopback host; only 127.0.0.1 is permitted.")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
