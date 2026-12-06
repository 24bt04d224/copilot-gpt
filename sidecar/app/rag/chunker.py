"""Metadata-aware document chunker with SHA-256 deduplication.

Attribution: chunkHash / deduplication adapted from JWM0203/MeetingCopilot
(Apache-2.0, commit a756ec2) — electron/rag/chunker.ts.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional
import uuid

from app.rag.models import ChunkRecord, DocumentType


def compute_chunk_hash(text: str) -> str:
    """Normalized SHA-256 hash for deterministic chunk deduplication."""
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


class DocumentChunker:
    """Splits text/code into metadata-aware overlapping chunks with deduplication."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 100):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        *,
        doc_id: str,
        profile_id: str,
        doc_type: DocumentType,
        text: str,
        project_id: Optional[str] = None,
        source_file: Optional[str] = None,
        page_map: Optional[list[tuple[int, str]]] = None,
    ) -> list[ChunkRecord]:
        if not text or not text.strip():
            return []

        seen_hashes: set[str] = set()
        results: list[ChunkRecord] = []

        if page_map:
            for page_num, page_text in page_map:
                self._append_sections(
                    results,
                    seen_hashes,
                    doc_id=doc_id,
                    profile_id=profile_id,
                    doc_type=doc_type,
                    text=page_text,
                    project_id=project_id,
                    source_file=source_file,
                    page_number=page_num,
                )
            return results

        self._append_sections(
            results,
            seen_hashes,
            doc_id=doc_id,
            profile_id=profile_id,
            doc_type=doc_type,
            text=text,
            project_id=project_id,
            source_file=source_file,
            page_number=None,
        )
        return results

    def _append_sections(
        self,
        results: list[ChunkRecord],
        seen_hashes: set[str],
        *,
        doc_id: str,
        profile_id: str,
        doc_type: DocumentType,
        text: str,
        project_id: Optional[str],
        source_file: Optional[str],
        page_number: Optional[int],
    ) -> None:
        sections = self._split_by_headings_or_symbols(text, doc_type)
        for heading, symbol_name, body in sections:
            for piece in self._sliding_window(body):
                ch_hash = compute_chunk_hash(piece)
                if ch_hash in seen_hashes:
                    continue
                seen_hashes.add(ch_hash)
                idx = len(results)
                results.append(
                    ChunkRecord(
                        chunk_id=f"{doc_id}_{idx}_{uuid.uuid4().hex[:6]}",
                        doc_id=doc_id,
                        profile_id=profile_id,
                        doc_type=doc_type.value,
                        text=piece,
                        chunk_hash=ch_hash,
                        chunk_index=idx,
                        project_id=project_id,
                        heading=heading,
                        source_file=source_file,
                        page_number=page_number,
                        symbol_name=symbol_name,
                        metadata={
                            "heading": heading or "",
                            "source_file": source_file or "",
                            "page_number": page_number,
                            "symbol_name": symbol_name or "",
                        },
                    )
                )

    def _split_by_headings_or_symbols(
        self, text: str, doc_type: DocumentType
    ) -> list[tuple[Optional[str], Optional[str], str]]:
        lines = text.splitlines()
        sections: list[tuple[Optional[str], Optional[str], str]] = []
        cur_heading: Optional[str] = None
        cur_symbol: Optional[str] = None
        buf: list[str] = []

        md_heading_re = re.compile(r"^(#{1,4})\s+(.+)$")
        code_sym_re = re.compile(r"^\s*(?:async\s+)?(?:def|class|fn|function|export\s+(?:function|class))\s+([A-Za-z_][A-Za-z0-9_]*)")

        for line in lines:
            m_hd = md_heading_re.match(line.strip())
            m_sym = code_sym_re.match(line) if doc_type == DocumentType.SOURCE_CODE else None
            if m_hd:
                if buf:
                    sections.append((cur_heading, cur_symbol, "\n".join(buf).strip()))
                    buf = []
                cur_heading = m_hd.group(2).strip()
            elif m_sym:
                if buf:
                    sections.append((cur_heading, cur_symbol, "\n".join(buf).strip()))
                    buf = []
                cur_symbol = m_sym.group(1)
                buf.append(line)
            else:
                buf.append(line)

        if buf:
            sections.append((cur_heading, cur_symbol, "\n".join(buf).strip()))
        return [(h, s, b) for h, s, b in sections if b]

    def _sliding_window(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        chunks: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self.chunk_size, n)
            if end < n:
                # Prefer paragraph or sentence boundary
                para = text.rfind("\n\n", start + self.chunk_size // 2, end)
                if para > start:
                    end = para
                else:
                    sent = text.rfind(". ", start + self.chunk_size // 2, end)
                    if sent > start:
                        end = sent + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= n:
                break
            start = max(end - self.chunk_overlap, start + 1)
        return chunks
