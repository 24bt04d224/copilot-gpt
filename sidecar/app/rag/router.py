"""FastAPI router for P02 Local Knowledge, Profiles, Ingestion, and Hybrid Retrieval."""

from __future__ import annotations

import base64
from dataclasses import asdict
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.chunker import DocumentChunker
from app.rag.context_builder import ContextBuilder
from app.rag.database import KnowledgeDatabase
from app.rag.embeddings import LocalEmbedder
from app.rag.ingestion import IngestionError, fetch_jd_from_url, ingest_file_bytes
from app.rag.models import DocumentType, Profile
from app.rag.project_indexer import scan_project_directory
from app.rag.resume_parser import extract_jd_context, parse_resume_facts
from app.rag.retriever import HybridRetriever, QuestionAwareRetriever
from app.security.ssrf import SSRFError

router = APIRouter(prefix="/knowledge", tags=["knowledge"])

_db: Optional[KnowledgeDatabase] = None
_embedder: Optional[LocalEmbedder] = None
_chunker = DocumentChunker(chunk_size=700, chunk_overlap=100)


def get_knowledge_db() -> KnowledgeDatabase:
    global _db
    if _db is None:
        _db = KnowledgeDatabase()
    return _db


def get_embedder() -> LocalEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = LocalEmbedder()
    return _embedder


class ProfilePayload(BaseModel):
    profile_id: str
    candidate_name: str
    education: list[str] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    programming_languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    work_experience: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    interview_role: str = ""
    target_company: str = ""


class DocumentUploadPayload(BaseModel):
    profile_id: str
    doc_type: DocumentType
    filename: str
    content_base64: str
    doc_id: Optional[str] = None
    project_id: Optional[str] = None


class ProjectScanPayload(BaseModel):
    profile_id: str
    project_id: str
    directory_path: str


class JDPayload(BaseModel):
    profile_id: str
    company: str = ""
    role: str = ""
    text: Optional[str] = None
    url: Optional[str] = None


class SearchPayload(BaseModel):
    profile_id: str
    query: str
    question_category: str = "General"
    top_k: int = 5
    mode: str = "hybrid"


@router.get("/stats")
async def knowledge_stats(profile_id: Optional[str] = None) -> dict[str, Any]:
    db = get_knowledge_db()
    emb = get_embedder()
    return {
        "storage": db.get_storage_stats(profile_id),
        "embedding": emb.get_status(),
    }


@router.get("/profiles")
async def list_profiles() -> dict[str, Any]:
    db = get_knowledge_db()
    return {"profiles": [asdict(p) for p in db.list_profiles()]}


@router.post("/profiles")
async def upsert_profile(payload: ProfilePayload) -> dict[str, Any]:
    db = get_knowledge_db()
    p = db.upsert_profile(Profile(**payload.model_dump()))
    return {"profile": asdict(p)}


@router.get("/documents")
async def list_documents(profile_id: str) -> dict[str, Any]:
    db = get_knowledge_db()
    docs = [asdict(d) for d in db.list_documents(profile_id)]
    for d in docs:
        d["doc_type"] = d["doc_type"].value if hasattr(d["doc_type"], "value") else str(d["doc_type"])
    return {"documents": docs}


@router.post("/documents/upload")
async def upload_document(payload: DocumentUploadPayload) -> dict[str, Any]:
    db = get_knowledge_db()
    if db.get_profile(payload.profile_id) is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    try:
        raw = base64.b64decode(payload.content_base64)
        rec, text, page_map = ingest_file_bytes(
            profile_id=payload.profile_id,
            doc_type=payload.doc_type,
            filename=payload.filename,
            data=raw,
            doc_id=payload.doc_id,
            project_id=payload.project_id,
        )
    except (IngestionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    dup = db.get_document_by_hash(payload.profile_id, rec.content_hash)
    if dup and dup.doc_id != payload.doc_id:
        return {"duplicate": True, "document": asdict(dup)}

    chunks = _chunker.chunk_document(
        doc_id=rec.doc_id,
        profile_id=payload.profile_id,
        doc_type=payload.doc_type,
        text=text,
        project_id=payload.project_id,
        source_file=payload.filename,
        page_map=page_map or None,
    )
    vecs = get_embedder().embed_texts([c.text for c in chunks]) if chunks else []
    facts = parse_resume_facts(text, payload.filename)["facts"] if payload.doc_type == DocumentType.RESUME else None
    stored = db.store_document(rec, chunks, embeddings=vecs, resume_facts=facts)
    try:
        from app.llm.api import get_pipeline

        get_pipeline().cache.invalidate_profile(payload.profile_id)
    except Exception:
        pass
    out = asdict(stored)
    out["doc_type"] = stored.doc_type.value
    return {"duplicate": False, "document": out}


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, profile_id: str) -> dict[str, Any]:
    db = get_knowledge_db()
    deleted = db.delete_document(profile_id, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        from app.llm.api import get_pipeline

        get_pipeline().cache.invalidate_profile(profile_id)
    except Exception:
        pass
    return {"deleted": True, "doc_id": doc_id}


@router.post("/projects/scan")
async def scan_project(payload: ProjectScanPayload) -> dict[str, Any]:
    db = get_knowledge_db()
    if db.get_profile(payload.profile_id) is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    try:
        items = scan_project_directory(
            payload.directory_path, profile_id=payload.profile_id, project_id=payload.project_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    emb = get_embedder()
    indexed_count = 0
    for rec, text, page_map in items:
        chunks = _chunker.chunk_document(
            doc_id=rec.doc_id,
            profile_id=payload.profile_id,
            doc_type=rec.doc_type,
            text=text,
            project_id=payload.project_id,
            source_file=rec.source_path,
            page_map=page_map or None,
        )
        vecs = emb.embed_texts([c.text for c in chunks]) if chunks else []
        db.store_document(rec, chunks, embeddings=vecs)
        indexed_count += 1
    return {"indexed_files": indexed_count, "project_id": payload.project_id}


@router.post("/jd")
async def save_jd(payload: JDPayload) -> dict[str, Any]:
    db = get_knowledge_db()
    if db.get_profile(payload.profile_id) is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    raw_text = payload.text or ""
    src = "manual"
    if payload.url:
        try:
            raw_text = await fetch_jd_from_url(payload.url)
            src = payload.url
        except (SSRFError, IngestionError, Exception) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="Job description text or URL required")
    extracted = extract_jd_context(raw_text, company=payload.company, role=payload.role)
    jd_id = db.save_job_description(payload.profile_id, payload.company, payload.role, raw_text, extracted, src)
    return {"jd_id": jd_id, "extracted": extracted}


@router.post("/search")
async def search_knowledge(payload: SearchPayload) -> dict[str, Any]:
    db = get_knowledge_db()
    hybrid = HybridRetriever(db, get_embedder())
    results = hybrid.retrieve(payload.profile_id, payload.query, top_k=payload.top_k, mode=payload.mode)
    return {"results": [asdict(r) for r in results]}


@router.post("/context")
async def build_p03_context(payload: SearchPayload) -> dict[str, Any]:
    db = get_knowledge_db()
    qa = QuestionAwareRetriever(HybridRetriever(db, get_embedder()))
    ctx = ContextBuilder(db, qa).build_context(
        profile_id=payload.profile_id,
        question=payload.query,
        question_category=payload.question_category,
        top_k=payload.top_k,
    )
    return {"context": asdict(ctx)}
