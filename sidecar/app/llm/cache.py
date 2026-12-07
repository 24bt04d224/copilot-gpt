"""Bounded local response cache with profile isolation and knowledge-version invalidation."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass

from .models import LLMResponse


@dataclass(slots=True)
class CacheEntry:
    response: LLMResponse
    created_at: float
    profile_id: str | None
    knowledge_version: str


class ResponseCache:
    def __init__(self, max_entries: int = 256, ttl_seconds: float = 1800.0) -> None:
        self._max_entries = max(1, max_entries)
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        question: str,
        profile_id: str | None,
        knowledge_version: str,
        mode: str,
        length: str,
        model: str,
        context_hash: str = "",
    ) -> str:
        norm_q = " ".join(question.lower().strip().split())
        raw = f"{norm_q}|{profile_id or 'global'}|{knowledge_version}|{mode}|{length}|{model}|{context_hash}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        if (time.monotonic() - entry.created_at) > self._ttl_seconds:
            del self._store[key]
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return LLMResponse(
            text=entry.response.text,
            provider=entry.response.provider,
            model=entry.response.model,
            usage=entry.response.usage,
            ttft_ms=0.0,
            total_ms=0.0,
            cached=True,
            fallback_used=False,
        )

    def put(self, key: str, response: LLMResponse, profile_id: str | None, knowledge_version: str) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = CacheEntry(
            response=response,
            created_at=time.monotonic(),
            profile_id=profile_id,
            knowledge_version=knowledge_version,
        )
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def invalidate_profile(self, profile_id: str) -> int:
        keys = [k for k, v in self._store.items() if v.profile_id == profile_id]
        for k in keys:
            del self._store[k]
        return len(keys)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> dict[str, int]:
        return {"entries": len(self._store), "hits": self.hits, "misses": self.misses}
