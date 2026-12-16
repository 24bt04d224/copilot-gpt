"""SQLite Knowledge Repository with FTS5, sqlite-vec (384d), and WAL crash safety.

Attribution: Schema/pooling patterns adapted from justQrius/live_interview_agent
(MIT, commit 772ba4e, Copyright (c) 2026 Live Interview Agent) — sidecar/src/memory/store.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Optional
import uuid

import numpy as np
import sqlite_vec

from app.rag.models import ChunkRecord, DocumentRecord, DocumentType, Profile
from app.runtime_paths import get_default_db_path

DEFAULT_DB_PATH = get_default_db_path()
EMBEDDING_DIM = 384

_FTS_STOPWORDS = frozenset({"a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or"})


def build_safe_fts_query(raw_query: str) -> str:
    """Build a safe SQLite FTS5 MATCH expression handling C++, C#, Node.js, etc."""
    if not raw_query or not raw_query.strip():
        return ""
    # Extract alphanumeric/tech tokens preserving +, #, . inside words (e.g., C++, C#, Node.js)
    tokens = re.findall(r"[A-Za-z0-9]+(?:[+#.][A-Za-z0-9+#]*)*", raw_query)
    cleaned: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _FTS_STOPWORDS:
            continue
        # Quote every token so FTS5 operators (AND/OR/NOT/NEAR) & punctuation (+, #, .) never cause syntax errors
        escaped = tok.replace('"', '""')
        cleaned.append(f'"{escaped}"')
    if not cleaned:
        return ""
    return " OR ".join(cleaned)


def _pack_vec(vec: list[float] | np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if len(arr) != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}-dim vector, got {len(arr)}")
    return arr.tobytes()


class KnowledgeDatabase:
    """Thread-safe local SQLite + FTS5 + sqlite-vec knowledge repository."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            env_path = os.environ.get("P02_KNOWLEDGE_DB_PATH")
            self.db_path = Path(env_path) if env_path else DEFAULT_DB_PATH
        elif str(db_path) == ":memory:":
            self.db_path = Path(":memory:")
        else:
            self.db_path = Path(db_path)

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)

        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._migrate()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def integrity_check(self) -> bool:
        with self._lock:
            row = self._conn.execute("PRAGMA integrity_check").fetchone()
            return bool(row and row[0] == "ok")

    def _migrate(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at REAL NOT NULL
            )
            """
        )
        cur = self._conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        current_ver = int(cur[0]) if cur and cur[0] is not None else 0
        if current_ver < 1:
            self._apply_v1()
            self._conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (1, time.time()),
            )
            self._conn.commit()

    def _apply_v1(self) -> None:
        self._conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS profiles (
                profile_id TEXT PRIMARY KEY,
                candidate_name TEXT NOT NULL,
                data_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                source_path TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                project_id TEXT NULL,
                doc_type TEXT NOT NULL,
                title TEXT NOT NULL,
                source_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                char_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'indexed',
                warnings_json TEXT NOT NULL DEFAULT '[]',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_versions (
                version_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS resume_facts (
                fact_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                category TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                claim_origin TEXT NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                project_id TEXT NULL,
                doc_type TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_hash TEXT NOT NULL,
                heading TEXT NULL,
                source_file TEXT NULL,
                page_number INTEGER NULL,
                symbol_name TEXT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{{}}'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                profile_id UNINDEXED,
                doc_type UNINDEXED,
                heading,
                text,
                tokenize = 'porter unicode61'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0(
                chunk_id TEXT PRIMARY KEY,
                embedding float[{EMBEDDING_DIM}]
            );

            CREATE TABLE IF NOT EXISTS job_descriptions (
                jd_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                company TEXT NOT NULL,
                role TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                extracted_json TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_memory (
                turn_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                category TEXT NOT NULL,
                topic TEXT NULL,
                project_id TEXT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                notes TEXT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS indexing_status (
                job_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                total_files INTEGER NOT NULL DEFAULT 0,
                processed_files INTEGER NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );
            """
        )

    # --- Profiles ---
    def upsert_profile(self, profile: Profile) -> Profile:
        now = time.time()
        payload = json.dumps(profile.__dict__, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO profiles (profile_id, candidate_name, data_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    candidate_name = excluded.candidate_name,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (profile.profile_id, profile.candidate_name, payload, now),
            )
            self._conn.commit()
        return profile

    def get_profile(self, profile_id: str) -> Optional[Profile]:
        with self._lock:
            row = self._conn.execute(
                "SELECT data_json FROM profiles WHERE profile_id = ?", (profile_id,)
            ).fetchone()
            if not row:
                return None
            return Profile(**json.loads(row["data_json"]))

    def list_profiles(self) -> list[Profile]:
        with self._lock:
            rows = self._conn.execute("SELECT data_json FROM profiles ORDER BY updated_at DESC").fetchall()
            return [Profile(**json.loads(r["data_json"])) for r in rows]

    def delete_profile(self, profile_id: str) -> bool:
        with self._lock:
            chunk_ids = [
                r["chunk_id"]
                for r in self._conn.execute(
                    "SELECT chunk_id FROM chunks WHERE profile_id = ?", (profile_id,)
                ).fetchall()
            ]
            with self._conn:
                for cid in chunk_ids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                    self._conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (cid,))
                cur = self._conn.execute("DELETE FROM profiles WHERE profile_id = ?", (profile_id,))
            return cur.rowcount > 0

    # --- Documents & Chunks ---
    def get_document_by_hash(self, profile_id: str, content_hash: str) -> Optional[DocumentRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE profile_id = ? AND content_hash = ?",
                (profile_id, content_hash),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def list_documents(self, profile_id: str) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE profile_id = ? ORDER BY updated_at DESC",
                (profile_id,),
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def _row_to_doc(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            profile_id=row["profile_id"],
            doc_type=DocumentType(row["doc_type"]),
            title=row["title"],
            source_path=row["source_path"],
            content_hash=row["content_hash"],
            version=int(row["version"]),
            project_id=row["project_id"],
            char_count=int(row["char_count"]),
            chunk_count=int(row["chunk_count"]),
            status=row["status"],
            warnings=json.loads(row["warnings_json"]),
        )

    def store_document(
        self,
        doc: DocumentRecord,
        chunks: list[ChunkRecord],
        embeddings: Optional[list[list[float]]] = None,
        resume_facts: Optional[list[dict[str, Any]]] = None,
    ) -> DocumentRecord:
        """Atomically insert or replace a document, its chunks, FTS5 rows, vectors, and facts."""
        now = time.time()
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings length must match chunks length")

        with self._lock:
            existing = self._conn.execute(
                "SELECT version FROM documents WHERE doc_id = ?", (doc.doc_id,)
            ).fetchone()
            new_version = int(existing["version"]) + 1 if existing else doc.version
            doc.version = new_version
            doc.chunk_count = len(chunks)

            with self._conn:
                # Clean old chunks/FTS/vectors/facts if replacing
                old_cids = [
                    r["chunk_id"]
                    for r in self._conn.execute(
                        "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc.doc_id,)
                    ).fetchall()
                ]
                for cid in old_cids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                    self._conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (cid,))
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
                self._conn.execute("DELETE FROM resume_facts WHERE doc_id = ?", (doc.doc_id,))

                self._conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, profile_id, project_id, doc_type, title, source_path,
                        content_hash, version, char_count, chunk_count, status, warnings_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title = excluded.title,
                        source_path = excluded.source_path,
                        content_hash = excluded.content_hash,
                        version = excluded.version,
                        char_count = excluded.char_count,
                        chunk_count = excluded.chunk_count,
                        status = excluded.status,
                        warnings_json = excluded.warnings_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        doc.doc_id,
                        doc.profile_id,
                        doc.project_id,
                        doc.doc_type.value,
                        doc.title,
                        doc.source_path,
                        doc.content_hash,
                        doc.version,
                        doc.char_count,
                        doc.chunk_count,
                        doc.status,
                        json.dumps(doc.warnings),
                        now,
                        now,
                    ),
                )
                self._conn.execute(
                    "INSERT INTO document_versions (version_id, doc_id, version, content_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (uuid.uuid4().hex[:12], doc.doc_id, doc.version, doc.content_hash, now),
                )

                for idx, ch in enumerate(chunks):
                    self._conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, profile_id, project_id, doc_type, chunk_index,
                            chunk_hash, heading, source_file, page_number, symbol_name, text, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ch.chunk_id,
                            doc.doc_id,
                            doc.profile_id,
                            ch.project_id or doc.project_id,
                            doc.doc_type.value,
                            ch.chunk_index,
                            ch.chunk_hash,
                            ch.heading,
                            ch.source_file,
                            ch.page_number,
                            ch.symbol_name,
                            ch.text,
                            json.dumps(ch.metadata),
                        ),
                    )
                    self._conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, profile_id, doc_type, heading, text) VALUES (?, ?, ?, ?, ?)",
                        (ch.chunk_id, doc.profile_id, doc.doc_type.value, ch.heading or "", ch.text),
                    )
                    if embeddings is not None:
                        self._conn.execute(
                            "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
                            (ch.chunk_id, _pack_vec(embeddings[idx])),
                        )

                if resume_facts:
                    for fact in resume_facts:
                        self._conn.execute(
                            """
                            INSERT INTO resume_facts (
                                fact_id, profile_id, doc_id, category, fact_text,
                                source_ref, claim_origin, needs_review, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                fact.get("fact_id") or uuid.uuid4().hex[:12],
                                doc.profile_id,
                                doc.doc_id,
                                fact["category"],
                                fact["fact_text"],
                                fact["source_ref"],
                                fact.get("claim_origin", "verified_personal_fact"),
                                1 if fact.get("needs_review") else 0,
                                now,
                            ),
                        )
        return doc

    def delete_document(self, profile_id: str, doc_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id FROM documents WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            ).fetchone()
            if not row:
                return False
            cids = [
                r["chunk_id"]
                for r in self._conn.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
            ]
            with self._conn:
                for cid in cids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                    self._conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (cid,))
                self._conn.execute("DELETE FROM documents WHERE doc_id = ? AND profile_id = ?", (doc_id, profile_id))
            return True

    # --- Retrieval ---
    def search_fts(
        self,
        profile_id: str,
        query: str,
        *,
        limit: int = 10,
        doc_types: Optional[list[str]] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        fts_expr = build_safe_fts_query(query)
        if not fts_expr:
            return []
        sql = """
            SELECT c.*, bm25(chunks_fts) AS bm25_score
            FROM chunks_fts f
            JOIN chunks c ON c.chunk_id = f.chunk_id
            WHERE chunks_fts MATCH ? AND c.profile_id = ?
        """
        params: list[Any] = [fts_expr, profile_id]
        if doc_types:
            placeholders = ",".join("?" for _ in doc_types)
            sql += f" AND c.doc_type IN ({placeholders})"
            params.extend(doc_types)
        if doc_ids:
            id_placeholders = ",".join("?" for _ in doc_ids)
            sql += f" AND c.doc_id IN ({id_placeholders})"
            params.extend(doc_ids)
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def search_vectors(
        self,
        profile_id: str,
        query_embedding: list[float] | np.ndarray,
        *,
        limit: int = 10,
        doc_types: Optional[list[str]] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        packed = _pack_vec(query_embedding)
        # Over-fetch from vec0 then filter by profile_id/doc_type for strict profile isolation
        fetch_k = max(limit * 4, 25)
        with self._lock:
            vec_rows = self._conn.execute(
                """
                SELECT chunk_id, distance
                FROM chunk_vectors
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance ASC
                """,
                (packed, fetch_k),
            ).fetchall()
            if not vec_rows:
                return []
            dist_map = {r["chunk_id"]: float(r["distance"]) for r in vec_rows}
            cids = list(dist_map.keys())
            placeholders = ",".join("?" for _ in cids)
            sql = f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders}) AND profile_id = ?"
            params: list[Any] = [*cids, profile_id]
            if doc_types:
                dt_ph = ",".join("?" for _ in doc_types)
                sql += f" AND doc_type IN ({dt_ph})"
                params.extend(doc_types)
            if doc_ids:
                id_ph = ",".join("?" for _ in doc_ids)
                sql += f" AND doc_id IN ({id_ph})"
                params.extend(doc_ids)
            chunk_rows = self._conn.execute(sql, params).fetchall()
            results = []
            for r in chunk_rows:
                d = dict(r)
                d["distance"] = dist_map[d["chunk_id"]]
                results.append(d)
            results.sort(key=lambda x: x["distance"])
            return results[:limit]

    def list_chunks(
        self,
        profile_id: str,
        doc_types: Optional[list[str]] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        sql = "SELECT * FROM chunks WHERE profile_id = ?"
        params: list[Any] = [profile_id]
        if doc_types:
            ph = ",".join("?" for _ in doc_types)
            sql += f" AND doc_type IN ({ph})"
            params.extend(doc_types)
        if doc_ids:
            id_ph = ",".join("?" for _ in doc_ids)
            sql += f" AND doc_id IN ({id_ph})"
            params.extend(doc_ids)
        sql += " ORDER BY doc_id, chunk_index ASC"
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def list_resume_facts(self, profile_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM resume_facts WHERE profile_id = ? ORDER BY created_at DESC",
                    (profile_id,),
                ).fetchall()
            ]

    def save_job_description(
        self,
        profile_id: str,
        company: str,
        role: str,
        raw_text: str,
        extracted: dict[str, Any],
        source_ref: str = "manual",
    ) -> str:
        jd_id = uuid.uuid4().hex[:12]
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO job_descriptions (jd_id, profile_id, company, role, raw_text, extracted_json, source_ref, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (jd_id, profile_id, company, role, raw_text, json.dumps(extracted), source_ref, time.time()),
                )
        return jd_id

    def get_latest_job_description(self, profile_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM job_descriptions WHERE profile_id = ? ORDER BY updated_at DESC LIMIT 1",
                (profile_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["extracted"] = json.loads(d.pop("extracted_json"))
            return d

    def get_storage_stats(self, profile_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            db_bytes = self.db_path.stat().st_size if str(self.db_path) != ":memory:" and self.db_path.exists() else 0
            if profile_id:
                docs = self._conn.execute("SELECT COUNT(*) FROM documents WHERE profile_id = ?", (profile_id,)).fetchone()[0]
                chunks = self._conn.execute("SELECT COUNT(*) FROM chunks WHERE profile_id = ?", (profile_id,)).fetchone()[0]
            else:
                docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return {"db_path": str(self.db_path), "db_bytes": db_bytes, "documents": docs, "chunks": chunks}
