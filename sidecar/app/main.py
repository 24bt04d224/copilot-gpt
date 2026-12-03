"""Modular FastAPI sidecar entrypoint with ephemeral bearer-token authentication."""

import argparse
from dataclasses import asdict
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from app.auth import BearerAuthMiddleware, authenticate_websocket
from app.audio.capture import list_wasapi_devices
from app.stt.router import DEFAULT_STT_CHAIN
from app.system.resources import get_resource_status


def create_app() -> FastAPI:
    app = FastAPI(title="AI Interview Copilot Sidecar", version="0.1.0")
    app.add_middleware(BearerAuthMiddleware)

    @app.get("/health")
    async def health():
        return {"status": "ok", "stt_chain": [asdict(s) for s in DEFAULT_STT_CHAIN]}

    @app.get("/system/resources")
    async def system_resources():
        return get_resource_status()

    @app.get("/audio/devices")
    async def audio_devices():
        return {"devices": [asdict(d) for d in list_wasapi_devices()]}

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket):
        if not await authenticate_websocket(websocket):
            return
        await websocket.accept()
        try:
            await websocket.send_json({"type": "ready", "resources": get_resource_status()})
            while True:
                msg = await websocket.receive_json()
                if msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            return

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
