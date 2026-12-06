"""Bounded session conversation memory with opt-in persistence and history clearing.

Attribution: Adapted from justQrius/live_interview_agent (MIT, 772ba4e) — sidecar/src/memory/store.py.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import time
from typing import Optional
import uuid

from app.rag.database import KnowledgeDatabase


@dataclass
class MemoryTurn:
    question: str
    category: str
    sources: list[str] = field(default_factory=list)
    topic: Optional[str] = None
    project_id: Optional[str] = None
    notes: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class ConversationMemory:
    """Bounded per-session context (never mixes sessions or persists without opt-in)."""

    def __init__(
        self,
        session_id: str,
        profile_id: str,
        *,
        max_turns: int = 12,
        persist_opt_in: bool = False,
        db: Optional[KnowledgeDatabase] = None,
    ):
        self.session_id = session_id
        self.profile_id = profile_id
        self.persist_opt_in = persist_opt_in
        self.db = db
        self._turns: deque[MemoryTurn] = deque(maxlen=max_turns)
        self.current_topic: Optional[str] = None
        self.current_project_id: Optional[str] = None

    def record_turn(
        self,
        question: str,
        category: str,
        *,
        sources: Optional[list[str]] = None,
        topic: Optional[str] = None,
        project_id: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> MemoryTurn:
        turn = MemoryTurn(
            question=question,
            category=category,
            sources=sources or [],
            topic=topic or self.current_topic,
            project_id=project_id or self.current_project_id,
            notes=notes,
        )
        self._turns.append(turn)
        if topic:
            self.current_topic = topic
        if project_id:
            self.current_project_id = project_id

        if self.persist_opt_in and self.db is not None:
            with self.db._lock:
                with self.db._conn:
                    self.db._conn.execute(
                        """
                        INSERT INTO session_memory (
                            turn_id, session_id, profile_id, question, category,
                            topic, project_id, sources_json, notes, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uuid.uuid4().hex[:12],
                            self.session_id,
                            self.profile_id,
                            turn.question,
                            turn.category,
                            turn.topic,
                            turn.project_id,
                            json.dumps(turn.sources),
                            turn.notes,
                            turn.created_at,
                        ),
                    )
        return turn

    def get_recent_turns(self, limit: int = 6) -> list[dict[str, str]]:
        recent = list(self._turns)[-limit:]
        return [
            {
                "question": t.question,
                "category": t.category,
                "topic": t.topic or "",
                "project_id": t.project_id or "",
            }
            for t in recent
        ]

    def get_last_category(self) -> Optional[str]:
        return self._turns[-1].category if self._turns else None

    def clear_session(self) -> None:
        self._turns.clear()
        self.current_topic = None
        self.current_project_id = None

    def delete_history(self) -> None:
        self.clear_session()
        if self.db is not None:
            with self.db._lock:
                with self.db._conn:
                    self.db._conn.execute(
                        "DELETE FROM session_memory WHERE session_id = ? AND profile_id = ?",
                        (self.session_id, self.profile_id),
                    )
