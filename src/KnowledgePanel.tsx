import { useEffect, useState } from "react";
import { Database, FileText, Search, Trash2, Upload } from "lucide-react";

interface KnowledgePanelProps {
  sidecarPort: number;
  sidecarToken: string;
  activeProfileId?: string;
  onProfileChange?: (profileId: string) => void;
  onDocsChanged?: (count: number) => void;
  selectedDocIds?: string[] | null;
  onSelectedDocIdsChange?: (ids: string[] | null) => void;
}

interface KBDoc {
  doc_id: string;
  title: string;
  doc_type: string;
  chunk_count: number;
  status: string;
}

interface KBResult {
  chunk_id: string;
  source_ref: string;
  text: string;
  score: number;
  retrieval_method: string;
}

export default function KnowledgePanel({
  sidecarPort,
  sidecarToken,
  activeProfileId = "default_profile",
  onProfileChange,
  onDocsChanged,
  selectedDocIds = null,
  onSelectedDocIdsChange,
}: KnowledgePanelProps) {
    const [profileId, setProfileId] = useState(activeProfileId);
    const [candidateName, setCandidateName] = useState("Alex");
    const [profiles, setProfiles] = useState<{ profile_id: string; candidate_name: string }[]>([]);
    const [docType, setDocType] = useState("resume");
    const [docs, setDocs] = useState<KBDoc[]>([]);
    const [query, setQuery] = useState("");
    const [results, setResults] = useState<KBResult[]>([]);
    const [jdText, setJdText] = useState("");
    const [status, setStatus] = useState("");

    const base = `http://127.0.0.1:${sidecarPort}/knowledge`;
    const headers = {
      Authorization: `Bearer ${sidecarToken}`,
      "Content-Type": "application/json",
    };

    const refreshProfileData = async (pid: string) => {
      try {
        const pRes = await fetch(`${base}/profiles`, { headers });
        if (pRes.ok) {
          const pData = await pRes.json();
          setProfiles(pData.profiles ?? []);
        }
        const res = await fetch(`${base}/documents?profile_id=${encodeURIComponent(pid)}`, { headers });
        if (res.ok) {
          const list = (await res.json()).documents ?? [];
          setDocs(list);
          onDocsChanged?.(list.length);
        }
      } catch {
        /* ignore */
      }
    };

    useEffect(() => {
      refreshProfileData(profileId);
    }, [sidecarPort, sidecarToken, profileId]);

    const ensureProfile = async () => {
      await fetch(`${base}/profiles`, {
        method: "POST",
        headers,
        body: JSON.stringify({ profile_id: profileId, candidate_name: candidateName }),
      });
      const res = await fetch(`${base}/documents?profile_id=${profileId}`, { headers });
      if (res.ok) {
        const data = await res.json();
        setDocs(data.documents ?? []);
      }
      onProfileChange?.(profileId);
      await refreshProfileData(profileId);
      setStatus("Profile saved");
    };

    const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      await ensureProfile();
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = "";
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      const b64 = btoa(bin);
      const res = await fetch(`${base}/documents/upload`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          profile_id: profileId,
          doc_type: docType,
          filename: file.name,
          content_base64: b64,
        }),
      });
      if (res.ok) {
        const uploaded = await res.json();
        const listRes = await fetch(`${base}/documents?profile_id=${profileId}`, { headers });
        if (listRes.ok) {
          const list = (await listRes.json()).documents ?? [];
          setDocs(list);
          onDocsChanged?.(list.length);
        }
        if (selectedDocIds !== null && uploaded?.doc_id && !selectedDocIds.includes(uploaded.doc_id)) {
          onSelectedDocIdsChange?.([...selectedDocIds, uploaded.doc_id]);
        }
        setStatus(`Indexed ${file.name}`);
      } else {
        setStatus(`Upload error: ${await res.text()}`);
      }
    };

    const handleDeleteDoc = async (docId: string) => {
      await fetch(`${base}/documents/${docId}?profile_id=${profileId}`, { method: "DELETE", headers });
      setDocs((prev) => prev.filter((d) => d.doc_id !== docId));
      setStatus(`Deleted ${docId}`);
    };

    const handleSaveJD = async () => {
      if (!jdText.trim()) return;
      await ensureProfile();
      const res = await fetch(`${base}/jd`, {
        method: "POST",
        headers,
        body: JSON.stringify({ profile_id: profileId, text: jdText }),
      });
      if (res.ok) setStatus("Job description saved");
    };

    const handleSearch = async () => {
      if (!query.trim()) return;
      const res = await fetch(`${base}/search`, {
        method: "POST",
        headers,
        body: JSON.stringify({ profile_id: profileId, query, top_k: 5, mode: "hybrid" }),
      });
      if (res.ok) setResults((await res.json()).results ?? []);
    };

    return (
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8, overflowY: "auto", flex: 1 }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <Database size={14} />
          <strong style={{ fontSize: 13 }}>Local Knowledge & Hybrid RAG</strong>
          <span className="small-note" style={{ marginLeft: "auto" }}>{status}</span>
        </div>

        <div className="key-row">
          <select
            value={profileId}
            onChange={(e) => {
              setProfileId(e.target.value);
              onProfileChange?.(e.target.value);
            }}
          >
            <option value="default_profile">default_profile</option>
            {profiles
              .filter((p) => p.profile_id !== "default_profile")
              .map((p) => (
                <option key={p.profile_id} value={p.profile_id}>
                  {p.profile_id} ({p.candidate_name})
                </option>
              ))}
          </select>
          <input value={candidateName} onChange={(e) => setCandidateName(e.target.value)} placeholder="Candidate name" style={{ flex: 1 }} />
          <button className="active" onClick={ensureProfile}>Save Profile</button>
        </div>

        <div className="key-row" style={{ alignItems: "center" }}>
          <select value={docType} onChange={(e) => setDocType(e.target.value)}>
            <option value="resume">Resume</option>
            <option value="project_doc">Project Doc</option>
            <option value="technical_note">Tech Note</option>
            <option value="job_description">Job Description</option>
          </select>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer", fontSize: 12 }}>
            <Upload size={12} /> Import File
            <input type="file" onChange={handleFileUpload} style={{ display: "none" }} />
          </label>
        </div>

        <div className="key-row">
          <input value={jdText} onChange={(e) => setJdText(e.target.value)} placeholder="Paste Job Description text..." style={{ flex: 1 }} />
          <button onClick={handleSaveJD}>Save JD</button>
        </div>

        {docs.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11, color: "#94a3b8" }}>
              <span>
                Include in Answers ({selectedDocIds === null ? docs.length : docs.filter((d) => selectedDocIds.includes(d.doc_id)).length}/{docs.length})
              </span>
              <span style={{ display: "flex", gap: 6 }}>
                <button type="button" onClick={() => onSelectedDocIdsChange?.(null)} style={{ fontSize: 11, padding: "2px 6px" }}>
                  Select All
                </button>
                <button type="button" onClick={() => onSelectedDocIdsChange?.([])} style={{ fontSize: 11, padding: "2px 6px" }}>
                  None
                </button>
              </span>
            </div>
            {docs.map((d) => {
              const checked = selectedDocIds === null || selectedDocIds.includes(d.doc_id);
              return (
                <div key={d.doc_id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, padding: "4px 6px", background: "#0f172a", borderRadius: 4, gap: 6 }}>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer", flex: 1 }}>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => {
                        const allIds = docs.map((doc) => doc.doc_id);
                        const current = selectedDocIds === null ? allIds : selectedDocIds;
                        const next = checked
                          ? current.filter((id) => id !== d.doc_id)
                          : [...current, d.doc_id];
                        onSelectedDocIdsChange?.(next.length === allIds.length ? null : next);
                      }}
                    />
                    <FileText size={11} />
                    <span>{d.title} ({d.doc_type}, {d.chunk_count} chunks)</span>
                  </label>
                  <button onClick={() => handleDeleteDoc(d.doc_id)}><Trash2 size={11} /></button>
                </div>
              );
            })}
          </div>
        )}

        <div className="key-row">
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search knowledge base..." style={{ flex: 1 }} />
          <button className="active" onClick={handleSearch}><Search size={12} /> Search</button>
        </div>

        {results.map((r) => (
          <div key={r.chunk_id} style={{ fontSize: 12, padding: 6, background: "#0f172a", borderRadius: 4 }}>
            <div className="small-note">{r.source_ref} | {r.retrieval_method} | score={r.score}</div>
            <div>{r.text}</div>
          </div>
        ))}
      </div>
    );
  }
