import React, { useEffect, useRef, useState } from "react";

export interface AnswerSource {
  title?: string;
  source?: string;
  snippet?: string;
  score?: number;
}

export interface AnswerPanelProps {
  sidecarUrl: string;
  authToken: string;
  activeProfileId?: string;
  selectedDocIds?: string[] | null;
  detectedQuestion?: string;
  detectedCategory?: string;
  questionTriggerSeq?: number;
  autoAnswer?: boolean;
}

export const AnswerPanel: React.FC<AnswerPanelProps> = ({
  sidecarUrl,
  authToken,
  activeProfileId = "default_profile",
  selectedDocIds = null,
  detectedQuestion = "",
  detectedCategory = "",
  questionTriggerSeq = 0,
  autoAnswer = true,
}) => {
  const [question, setQuestion] = useState(detectedQuestion);
  const [mode, setMode] = useState<"technical" | "coding" | "hr" | "behavioral" | "system_design">(
    () => (localStorage.getItem("copilot_ans_mode") as "technical") || "technical"
  );
  const [length, setLength] = useState<"quick" | "standard" | "detailed">(
    () => (localStorage.getItem("copilot_ans_len") as "standard") || "standard"
  );
  const [provider, setProvider] = useState<string>(() => localStorage.getItem("copilot_ans_prov") || "auto");
  const [practiceMode, setPracticeMode] = useState(false);
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [showLatencyDetails, setShowLatencyDetails] = useState(false);
  const [meta, setMeta] = useState<{
    provider?: string;
    model?: string;
    ttftMs?: number;
    firstSentenceMs?: number;
    totalMs?: number;
    retrievalMs?: number;
    cached?: boolean;
  }>({});
  const [sources, setSources] = useState<AnswerSource[]>([]);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    localStorage.setItem("copilot_ans_mode", mode);
    localStorage.setItem("copilot_ans_len", length);
    localStorage.setItem("copilot_ans_prov", provider);
  }, [mode, length, provider]);

  useEffect(() => {
    if (!detectedQuestion.trim()) return;
    setQuestion(detectedQuestion);
    const cat = detectedCategory.toLowerCase();
    if (cat === "coding") setMode("coding");
    else if (cat === "behavioral") setMode("behavioral");
    else if (cat === "hr") setMode("hr");
    else if (cat === "systemdesign") setMode("system_design");
    else if (cat) setMode("technical");

    if (autoAnswer && questionTriggerSeq > 0) {
      handleGenerate(detectedQuestion);
    }
  }, [detectedQuestion, detectedCategory, questionTriggerSeq, autoAnswer]);

const handleGenerate = async (overrideQuestion?: string) => {
  const qText = (overrideQuestion ?? question).trim();
  if (!qText) return;
  if (abortRef.current) {
    abortRef.current.abort();
  }
  const ctrl = new AbortController();
  abortRef.current = ctrl;

  setLoading(true);
  setError(null);
  setCopied(false);
  setAnswer("");
  setSources([]);
  const t0 = performance.now();
  let firstSentMs: number | undefined;
  let firstTokMs: number | undefined;
  let accText = "";

  try {
    const resp = await fetch(`${sidecarUrl}/api/answer/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${authToken}`,
      },
      body: JSON.stringify({
        session_id: "desktop",
        question: qText,
        mode,
        length,
        profile_id: activeProfileId || null,
        doc_ids: selectedDocIds,
        preferred_provider: provider === "auto" ? null : provider,
      }),
      signal: ctrl.signal,
    });

    if (!resp.ok || !resp.body) {
      const txt = await resp.text();
      throw new Error(txt || `HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          const ev = JSON.parse(jsonStr);
          if (ev.type === "context_ready") {
            setSources(ev.sources || []);
            setMeta((m) => ({ ...m, retrievalMs: ev.retrieval_ms }));
          } else if (ev.type === "provider_selected") {
            setMeta((m) => ({ ...m, provider: ev.provider_id, model: ev.model_id }));
          } else if (ev.type === "answer_delta" && ev.delta) {
            if (firstTokMs === undefined) {
              firstTokMs = performance.now() - t0;
            }
            accText += String(ev.delta);
            if (firstSentMs === undefined && /[.!?]\s/.test(accText)) {
              firstSentMs = performance.now() - t0;
            }
            setAnswer(accText);
            setMeta((m) => ({
              ...m,
              ttftMs: firstTokMs,
              firstSentenceMs: firstSentMs,
            }));
          } else if (ev.type === "answer_completed") {
            setAnswer(ev.text || accText);
            setMeta((m) => ({
              ...m,
              provider: ev.provider_id || m.provider,
              model: ev.model_id || m.model,
              ttftMs: typeof ev.ttft_ms === "number" ? ev.ttft_ms : firstTokMs,
              firstSentenceMs: firstSentMs,
              totalMs: typeof ev.total_ms === "number" ? ev.total_ms : performance.now() - t0,
              cached: Boolean(ev.cached),
            }));
            if (Array.isArray(ev.sources)) {
              setSources(ev.sources);
            }
          } else if (ev.type === "answer_error") {
            throw new Error(ev.message || "Provider generation failed");
          }
        } catch (parseErr) {
          if (parseErr instanceof Error && parseErr.message !== "Unexpected end of JSON input") {
            throw parseErr;
          }
        }
      }
    }
  } catch (err: unknown) {
    if ((err as { name?: string })?.name === "AbortError") {
      setError("Generation cancelled.");
    } else {
      setError(err instanceof Error ? err.message : String(err));
    }
  } finally {
    setLoading(false);
  }
};

const handleCancel = async () => {
  abortRef.current?.abort();
  try {
    await fetch(`${sidecarUrl}/api/answer/cancel/desktop`, {
      method: "POST",
      headers: { Authorization: `Bearer ${authToken}` },
    });
  } finally {
    setLoading(false);
  }
};

return (
  <section className="card">
    <div className="section-header">
      <strong style={{ fontSize: 13 }}>
        AI Answer Engine {practiceMode ? "(Practice Mode)" : "(Live Assistant)"}
      </strong>
      <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 11, cursor: "pointer" }}>
        <input
          type="checkbox"
          checked={practiceMode}
          onChange={(e) => setPracticeMode(e.target.checked)}
        />
        Practice Session
      </label>
    </div>

    <div className="modes" style={{ marginBottom: 8 }}>
      <select
        aria-label="Answer mode"
        value={mode}
        onChange={(e) => setMode(e.target.value as typeof mode)}
      >
        <option value="technical">Technical</option>
        <option value="coding">Coding</option>
        <option value="behavioral">Behavioral (STAR)</option>
        <option value="hr">HR</option>
        <option value="system_design">System Design</option>
      </select>

      <select
        aria-label="Answer length"
        value={length}
        onChange={(e) => setLength(e.target.value as typeof length)}
      >
        <option value="quick">Quick (20–40w)</option>
        <option value="standard">Standard (60–100w)</option>
        <option value="detailed">Detailed (120–200w)</option>
      </select>

      <select
        aria-label="Provider"
        value={provider}
        onChange={(e) => setProvider(e.target.value)}
      >
        <option value="auto">Auto Router (Groq first)</option>
        <option value="groq">Groq</option>
        <option value="cerebras">Cerebras (Opt-in)</option>
        <option value="gemini">Gemini (Opt-in)</option>
      </select>
    </div>

    <div className="key-row">
      <input
        type="text"
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !loading) handleGenerate();
        }}
        placeholder="Enter or edit interview question (press Enter to generate)..."
        style={{ flex: 1 }}
      />
      {loading ? (
        <button type="button" className="danger" onClick={handleCancel}>
          Cancel
        </button>
      ) : (
        <button type="button" className="active" onClick={() => handleGenerate()}>
          Generate
        </button>
      )}
    </div>

    {error && (
      <div className="banner error" style={{ marginTop: 8 }}>
        <span>{error}</span>
      </div>
    )}

    {answer && (
      <div className="answer-box">
        <div>{answer}</div>
        <div className="answer-footer">
          <span>
            {meta.provider || "-"} / {meta.model || "-"}
            {meta.cached ? " · Cache Hit" : ""}
            {typeof meta.ttftMs === "number" ? ` · TTFT ${meta.ttftMs.toFixed(0)}ms` : ""}
            {typeof meta.totalMs === "number" ? ` · Total ${meta.totalMs.toFixed(0)}ms` : ""}
          </span>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              onClick={() => setShowLatencyDetails((v) => !v)}
            >
              {showLatencyDetails ? "Hide Timing" : "Timing"}
            </button>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(answer);
                setCopied(true);
              }}
            >
              {copied ? "Copied" : "Copy"}
            </button>
            <button type="button" onClick={() => handleGenerate()}>
              Regenerate
            </button>
            <button
              type="button"
              onClick={() => {
                setAnswer("");
                setSources([]);
                setCopied(false);
              }}
            >
              Clear
            </button>
          </div>
        </div>

        {showLatencyDetails && (
          <div className="small-note">
            Retrieval: {typeof meta.retrievalMs === "number" ? `${meta.retrievalMs.toFixed(2)} ms` : "0 ms"} |
            TTFT: {typeof meta.ttftMs === "number" ? `${meta.ttftMs.toFixed(1)} ms` : "-"} |
            1st Sentence: {typeof meta.firstSentenceMs === "number" ? `${meta.firstSentenceMs.toFixed(1)} ms` : "-"} |
            Complete: {typeof meta.totalMs === "number" ? `${meta.totalMs.toFixed(1)} ms` : "-"}
          </div>
        )}

        {sources.length > 0 && (
          <div className="small-note">
            Sources: {sources.map((s, i) => s.title || s.source || `Doc ${i + 1}`).join(" · ")}
          </div>
        )}
      </div>
    )}
  </section>
);
};
