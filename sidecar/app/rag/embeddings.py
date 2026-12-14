"""Lightweight ONNX local embeddings via FastEmbed (BAAI/bge-small-en-v1.5, 384d, MIT).

Zero PyTorch dependency; gated by psutil memory headroom with lexical-only fallback.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Optional

from app.runtime_paths import get_default_fastembed_cache
from app.system.resources import get_resource_status

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL_CACHE = get_default_fastembed_cache()
MIN_USABLE_BUDGET_MB_FOR_EMBEDDINGS = 600.0


class LocalEmbedder:
    """Lazy, hardware-gated FastEmbed wrapper with bounded batching."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: str | Path | None = None,
        batch_size: int = 32,
        threads: int = 2,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else Path(os.environ.get("P02_EMBEDDING_CACHE_DIR", str(DEFAULT_MODEL_CACHE)))
        self.batch_size = batch_size
        self.threads = threads
        self._model = None
        self._lock = threading.Lock()
        self._disabled_reason: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        with self._lock:
            if self._model is not None:
                return True
            res = get_resource_status()
            if res["usable_budget_mb"] < MIN_USABLE_BUDGET_MB_FOR_EMBEDDINGS:
                self._disabled_reason = (
                    f"Lexical-only fallback active (usable_budget_mb={res['usable_budget_mb']} < {MIN_USABLE_BUDGET_MB_FOR_EMBEDDINGS})"
                )
                return False
            try:
                from fastembed import TextEmbedding

                if not self.cache_dir.exists():
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                    threads=self.threads,
                )
                self._disabled_reason = None
                return True
            except Exception as exc:
                self._disabled_reason = f"Embedding model unavailable: {exc}"
                return False

    def embed_texts(self, texts: list[str]) -> Optional[list[list[float]]]:
        if not texts:
            return []
        if not self.ensure_loaded() or self._model is None:
            return None
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            for vec in self._model.embed(batch, batch_size=self.batch_size):
                vectors.append(vec.tolist())
        return vectors

    def embed_query(self, query: str) -> Optional[list[float]]:
        res = self.embed_texts([query])
        return res[0] if res else None

    def get_status(self) -> dict:
        cache_bytes = 0
        if self.cache_dir.exists():
            cache_bytes = sum(f.stat().st_size for f in self.cache_dir.rglob("*") if f.is_file())
        return {
            "model_name": self.model_name,
            "cache_dir": str(self.cache_dir),
            "cache_mb": round(cache_bytes / (1024 * 1024), 2),
            "loaded": self.is_loaded,
            "disabled_reason": self._disabled_reason,
        }
