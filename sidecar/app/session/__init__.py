"""Session lifecycle management for AI Interview Copilot."""

from app.session.manager import (
    ConsentRequiredError,
    DuplicateSessionError,
    InvalidSessionTransitionError,
    SessionConfig,
    SessionManager,
    SessionManagerError,
    SessionState,
)

__all__ = [
    "ConsentRequiredError",
    "DuplicateSessionError",
    "InvalidSessionTransitionError",
    "SessionConfig",
    "SessionManager",
    "SessionManagerError",
    "SessionState",
]
