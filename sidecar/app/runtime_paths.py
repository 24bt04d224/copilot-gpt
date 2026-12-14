"""Portable runtime path resolution for dev, frozen PyInstaller sidecar, and NSIS installs."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

APP_DIR_NAME = "AI Interview Copilot"
_LEGACY_DB_PATH = Path(r"E:\DevTools\AppData\ai-interview-copilot\knowledge.db")
_LEGACY_FASTEMBED_DIR = Path(r"E:\DevTools\AIModels\fastembed")
_LEGACY_SILERO_PATH = Path(r"E:\DevTools\AIModels\silero_vad.onnx")


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return read-only resource root (PyInstaller _MEIPASS, exe parent, or sidecar root)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def get_user_data_dir() -> Path:
    """Return writable per-user application data directory."""
    env_dir = os.environ.get("P00_DATA_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip())
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app and local_app.strip():
        return Path(local_app.strip()) / APP_DIR_NAME
    return Path.home() / "AppData" / "Local" / APP_DIR_NAME


def get_default_db_path() -> Path:
    """Resolve knowledge DB path outside install dir; non-destructively migrate legacy DB once if present."""
    env_path = os.environ.get("P02_KNOWLEDGE_DB_PATH")
    if env_path and env_path.strip():
        return Path(env_path.strip())
    target = get_user_data_dir() / "knowledge.db"
    if not target.exists() and _LEGACY_DB_PATH.exists():
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_LEGACY_DB_PATH, target)
        except Exception:
            pass
    return target


def get_default_fastembed_cache() -> Path:
    """Resolve BGE-small cache: env override -> bundled read-only models -> per-user AppData -> legacy dev cache."""
    env_dir = os.environ.get("P02_EMBEDDING_CACHE_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip())
    bundled = get_bundle_root() / "models" / "fastembed"
    if bundled.exists():
        return bundled
    exe_sibling = Path(sys.executable).resolve().parent / "models" / "fastembed"
    if exe_sibling.exists():
        return exe_sibling
    if _LEGACY_FASTEMBED_DIR.exists():
        return _LEGACY_FASTEMBED_DIR
    return get_user_data_dir() / "models" / "fastembed"


def get_default_silero_path() -> Path:
    """Resolve Silero VAD ONNX path: env override -> bundled models -> per-user AppData -> legacy dev model."""
    env_path = os.environ.get("SILERO_MODEL_PATH")
    if env_path and env_path.strip():
        return Path(env_path.strip())
    for candidate in (
        get_bundle_root() / "models" / "silero_vad.onnx",
        Path(sys.executable).resolve().parent / "models" / "silero_vad.onnx",
        get_user_data_dir() / "models" / "silero_vad.onnx",
        _LEGACY_SILERO_PATH,
    ):
        if candidate.exists():
            return candidate
    return get_user_data_dir() / "models" / "silero_vad.onnx"


def get_default_offline_whisper_dir() -> Path:
    env_dir = os.environ.get("P04_WHISPER_MODEL_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip())
    bundled = get_bundle_root() / "models" / "faster-whisper"
    if bundled.exists():
        return bundled
    return get_user_data_dir() / "models" / "faster-whisper"
