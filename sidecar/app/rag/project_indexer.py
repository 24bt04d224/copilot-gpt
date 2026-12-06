"""Safe local source-code & project folder indexer with secret redaction and .gitignore respect."""

from __future__ import annotations

import fnmatch
from pathlib import Path
import re

from app.rag.ingestion import ALLOWED_EXTENSIONS, ingest_file_bytes
from app.rag.models import DocumentRecord, DocumentType

EXCLUDED_DIRS = frozenset({
    ".git", "node_modules", ".venv", "venv", "__pycache__", "target", "dist", "build", ".pytest_cache",
})
EXCLUDED_FILE_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore",
    "*secret*", "*credential*", "*password*", "*.exe", "*.dll", "*.so", "*.dylib",
    "*.db", "*.sqlite", "*.dump", "*.sql.gz", "*.zip", "*.tar*", "*.png", "*.jpg", "*.mp4",
)
_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
)

MAX_PROJECT_FILES = 150
MAX_PROJECT_BYTES = 15 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 512 * 1024
MAX_DEPTH = 5


def redact_secrets(text: str) -> str:
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    return out


def _load_gitignore_patterns(root: Path) -> list[str]:
    gi = root / ".gitignore"
    if not gi.exists():
        return []
    patterns = []
    for line in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            patterns.append(s.rstrip("/"))
    return patterns


def _is_excluded(rel_path: Path, gitignore_patterns: list[str]) -> bool:
    for part in rel_path.parts[:-1]:
        if part in EXCLUDED_DIRS:
            return True
    name = rel_path.name
    for pat in EXCLUDED_FILE_PATTERNS:
        if fnmatch.fnmatch(name.lower(), pat):
            return True
    rel_str = rel_path.as_posix()
    for pat in gitignore_patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_str, pat):
            return True
    return False


def scan_project_directory(
    root_dir: str | Path,
    *,
    profile_id: str,
    project_id: str,
) -> list[tuple[DocumentRecord, str, list[tuple[int, str]]]]:
    """Safely index allowed docs & source files without executing code or reading secrets."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Project directory does not exist: {root}")

    gitignore = _load_gitignore_patterns(root)
    indexed: list[tuple[DocumentRecord, str, list[tuple[int, str]]]] = []
    total_bytes = 0

    for path in sorted(root.rglob("*")):
        if len(indexed) >= MAX_PROJECT_FILES:
            break
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if len(rel.parts) > MAX_DEPTH:
            continue
        if _is_excluded(rel, gitignore):
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        size = path.stat().st_size
        if size == 0 or size > MAX_SINGLE_FILE_BYTES:
            continue
        if total_bytes + size > MAX_PROJECT_BYTES:
            break

        raw_bytes = path.read_bytes()
        is_doc = path.suffix.lower() in {".md", ".txt", ".pdf", ".docx"}
        dtype = DocumentType.PROJECT_DOC if is_doc else DocumentType.SOURCE_CODE
        try:
            rec, text, page_map = ingest_file_bytes(
                profile_id=profile_id,
                doc_type=dtype,
                filename=path.name,
                data=raw_bytes,
                project_id=project_id,
                source_path=rel.as_posix(),
            )
        except Exception:
            continue
        text = redact_secrets(text)
        rec.char_count = len(text)
        total_bytes += size
        indexed.append((rec, text, page_map))

    return indexed
