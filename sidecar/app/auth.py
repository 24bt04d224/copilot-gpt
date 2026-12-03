"""Ephemeral 256-bit bearer token authentication for localhost HTTP & WebSocket."""

import hmac
import os
from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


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
    """Rejects unauthenticated HTTP requests to the local sidecar."""

    async def dispatch(self, request: Request, call_next):
        auth_header = request.headers.get("Authorization", "")
        token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else None
        if not verify_token(token):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: invalid sidecar bearer token"},
            )
        return await call_next(request)


async def authenticate_websocket(websocket: WebSocket) -> bool:
    """Validate bearer token on WebSocket handshake (?token= or Authorization header)."""
    auth_header = websocket.headers.get("Authorization", "")
    token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else websocket.query_params.get("token")
    if not verify_token(token):
        await websocket.close(code=4401, reason="Unauthorized")
        return False
    return True
