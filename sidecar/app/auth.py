"""Ephemeral 256-bit bearer token & Origin validation for localhost HTTP & WebSocket."""

import hmac
import os
from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

ALLOWED_ORIGINS = frozenset(
    {
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
        "http://localhost:1420",
        "http://127.0.0.1:1420",
    }
)


def is_allowed_origin(origin: str | None) -> bool:
    """Allow missing Origin (native/Python clients) or explicit Tauri/dev origins."""
    if origin is None:
        return True
    return origin in ALLOWED_ORIGINS


def get_expected_token() -> str:
    """Read ephemeral sidecar bearer token from environment."""
    return os.environ.get("P00_SIDECAR_TOKEN", "")


def verify_token(candidate: str | None) -> bool:
    """Constant-time comparison against the expected ephemeral token."""
    expected = get_expected_token()
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate, expected)


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Rejects untrusted Origin and unauthenticated HTTP requests to the local sidecar."""

    async def dispatch(self, request: Request, call_next):
        origin = request.headers.get("origin")
        if not is_allowed_origin(origin):
            return JSONResponse(
                status_code=403,
                content={"detail": "Forbidden: untrusted origin"},
            )

        auth_header = request.headers.get("Authorization", "")
        token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else None
        if not verify_token(token):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: invalid sidecar bearer token"},
            )
        return await call_next(request)


async def authenticate_websocket(websocket: WebSocket) -> bool:
    """Validate Origin and bearer token on WebSocket handshake (?token= or Authorization header)."""
    origin = websocket.headers.get("origin")
    if not is_allowed_origin(origin):
        await websocket.close(code=4403, reason="Forbidden: untrusted origin")
        return False

    auth_header = websocket.headers.get("Authorization", "")
    token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else websocket.query_params.get("token")
    if not verify_token(token):
        await websocket.close(code=4401, reason="Unauthorized")
        return False
    return True
