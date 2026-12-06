"""Secure multi-format document ingestion (PDF, DOCX, TXT, MD, JSON, CSV, HTML, Code, SSRF-guarded URL)."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re
from typing import Optional
import uuid

import docx
import httpx
from pypdf import PdfReader

from app.rag.models import DocumentRecord, DocumentType
from app.security.ssrf import SSRFError, validate_external_url

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_URL_BYTES = 2 * 1024 * 1024  # 2 MB
ALLOWED_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".txt", ".md", ".json", ".csv", ".html", ".htm",
    ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".sql", ".yaml", ".yml", ".toml",
})


class IngestionError(ValueError):
    """Raised when a document fails validation or safe extraction."""


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_html(raw_html: str) -> str:
    no_scripts = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", no_scripts)
    return normalize_text(html.unescape(text))


def extract_text_from_bytes(
    data: bytes,
    filename: str,
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> tuple[str, list[tuple[int, str]], list[str]]:
    """Safely extract text without executing macros, scripts, or embedded instructions."""
    if len(data) > max_bytes:
        raise IngestionError(f"File '{filename}' exceeds max size ({len(data)} > {max_bytes} bytes)")
    if not data:
        raise IngestionError(f"File '{filename}' is empty")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestionError(f"Unsupported file extension '{ext}'")

    warnings: list[str] = []
    page_map: list[tuple[int, str]] = []

    if ext == ".pdf":
        if not data.lstrip().startswith(b"%PDF-"):
            raise IngestionError("Invalid PDF header")
        reader = PdfReader(io.BytesIO(data))
        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = normalize_text(page.extract_text() or "")
            if txt:
                page_map.append((idx, txt))
                pages_text.append(txt)
        full = "\n\n".join(pages_text).strip()
        if not full:
            warnings.append("Scanned PDF detected (no extractable text layer; OCR is not enabled in P02).")
        return full, page_map, warnings

    if ext == ".docx":
        if not data.startswith(b"PK"):
            raise IngestionError("Invalid DOCX archive header")
        doc = docx.Document(io.BytesIO(data))
        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for tbl in doc.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return normalize_text("\n".join(parts)), [], warnings

    # Text-based formats with encoding fallback
    decoded = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise IngestionError(f"Could not decode '{filename}' as text")

    if ext in (".html", ".htm"):
        return _strip_html(decoded), [], warnings
    if ext == ".json":
        obj = json.loads(decoded)
        return json.dumps(obj, indent=2, ensure_ascii=False), [], warnings
    if ext == ".csv":
        reader = csv.reader(io.StringIO(decoded))
        lines = [" | ".join(row) for row in reader if any(cell.strip() for cell in row)]
        return normalize_text("\n".join(lines)), [], warnings

    return normalize_text(decoded), [], warnings


def ingest_file_bytes(
    *,
    profile_id: str,
    doc_type: DocumentType,
    filename: str,
    data: bytes,
    doc_id: Optional[str] = None,
    project_id: Optional[str] = None,
    source_path: Optional[str] = None,
) -> tuple[DocumentRecord, str, list[tuple[int, str]]]:
    text, page_map, warnings = extract_text_from_bytes(data, filename)
    content_hash = compute_sha256(data)
    record = DocumentRecord(
        doc_id=doc_id or f"doc_{uuid.uuid4().hex[:10]}",
        profile_id=profile_id,
        doc_type=doc_type,
        title=Path(filename).name,
        source_path=source_path or filename,
        content_hash=content_hash,
        project_id=project_id,
        char_count=len(text),
        status="warning_scanned" if warnings and not text else "indexed",
        warnings=warnings,
    )
    return record, text, page_map


async def fetch_jd_from_url(url: str, *, timeout_s: float = 8.0) -> str:
    """Optional SSRF-protected job description URL fetcher."""
    safe_url = validate_external_url(url)
    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False) as client:
        current = safe_url
        for _ in range(3):
            resp = await client.get(current, headers={"User-Agent": "AI-Interview-Copilot/0.1"})
            if resp.is_redirect and "location" in resp.headers:
                current = validate_external_url(str(resp.next_request.url))
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if not any(t in ctype for t in ("text/plain", "text/html", "text/markdown", "application/json")):
                raise IngestionError(f"Unsupported content-type '{ctype}'")
            if len(resp.content) > MAX_URL_BYTES:
                raise IngestionError("Remote JD response exceeds 2 MB limit")
            if "html" in ctype:
                return _strip_html(resp.text)
            return normalize_text(resp.text)
    raise SSRFError("Too many redirects")
