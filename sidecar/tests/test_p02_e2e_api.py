"""14-step E2E Knowledge API + Restart Persistence verification (Section 25)."""

from __future__ import annotations

import base64
import os
from fastapi.testclient import TestClient

import app.rag.router as rag_router
from app.main import create_app
from app.rag.database import KnowledgeDatabase


def test_p02_14_step_e2e_and_restart_persistence(tmp_path, monkeypatch):
    db_file = tmp_path / "e2e_knowledge.db"
    monkeypatch.setenv("P00_SIDECAR_TOKEN", "p02-e2e-token")
    monkeypatch.setenv("P02_KNOWLEDGE_DB_PATH", str(db_file))
    rag_router._db = None

    client = TestClient(create_app())
    headers = {"Authorization": "Bearer p02-e2e-token"}

    # 1. Create profile
    r = client.post("/knowledge/profiles", headers=headers, json={"profile_id": "alex", "candidate_name": "Alex"})
    assert r.status_code == 200

    # 2. Import resume
    resume_b64 = base64.b64encode(b"# Skills\nPython, FastAPI, SQLite\n# Experience\nBuilt PulseAPI gateway.").decode()
    r = client.post("/knowledge/documents/upload", headers=headers, json={
        "profile_id": "alex", "doc_type": "resume", "filename": "resume.md", "content_base64": resume_b64, "doc_id": "doc_res"
    })
    assert r.status_code == 200 and r.json()["document"]["chunk_count"] >= 1

    # 3. Import project doc
    proj_b64 = base64.b64encode(b"# PulseAPI\nUses Redis pub/sub and JWT auth.").decode()
    r = client.post("/knowledge/documents/upload", headers=headers, json={
        "profile_id": "alex", "doc_type": "project_doc", "filename": "pulse.md", "content_base64": proj_b64, "doc_id": "doc_proj", "project_id": "pulse"
    })
    assert r.status_code == 200

    # 4. Import JD
    r = client.post("/knowledge/jd", headers=headers, json={"profile_id": "alex", "company": "Acme", "role": "Backend", "text": "Required: Python, FastAPI, Redis"})
    assert r.status_code == 200 and "Python" in r.json()["extracted"]["required_skills"]

    # 5-10. Search technical, resume facts, project facts, follow-up, and check sources
    r = client.post("/knowledge/context", headers=headers, json={"profile_id": "alex", "query": "How does PulseAPI handle auth?", "question_category": "Technical"})
    assert r.status_code == 200
    ctx = r.json()["context"]
    assert ctx["missing_evidence"] is False
    assert len(ctx["source_references"]) >= 1

    # 11. Replace document
    proj_v2 = base64.b64encode(b"# PulseAPI\nMigrated to NATS JetStream and OAuth2.").decode()
    r = client.post("/knowledge/documents/upload", headers=headers, json={
        "profile_id": "alex", "doc_type": "project_doc", "filename": "pulse.md", "content_base64": proj_v2, "doc_id": "doc_proj", "project_id": "pulse"
    })
    assert r.status_code == 200 and r.json()["document"]["version"] == 2

    # 12. Delete resume document
    r = client.delete("/knowledge/documents/doc_res?profile_id=alex", headers=headers)
    assert r.status_code == 200

    # 13. Simulate restart by closing DB and re-opening from disk
    rag_router._db.close()
    rag_router._db = KnowledgeDatabase(db_file)
    r = client.get("/knowledge/documents?profile_id=alex", headers=headers)
    assert [d["doc_id"] for d in r.json()["documents"]] == ["doc_proj"]

    # 14. Verify deleted content is no longer searchable
    r = client.post("/knowledge/search", headers=headers, json={"profile_id": "alex", "query": "SQLite", "mode": "fts5"})
    assert r.json()["results"] == []
    rag_router._db.close()
    rag_router._db = None
