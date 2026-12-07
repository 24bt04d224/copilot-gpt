import React, { useState } from "react";

export interface AnswerSource {
  title?: string;
  source?: string;
  snippet?: string;
}

export interface AnswerPanelProps {
  sidecarUrl: string;
  authToken: string;
  activeProfileId?: string;
  detectedQuestion?: string;
}

export const AnswerPanel: React.FC<AnswerPanelProps> = ({
  sidecarUrl,
  authToken,
  activeProfileId,
  detectedQuestion = "",
}) => {
  const [question, setQuestion] = useState(detectedQuestion);
  const [mode, setMode] = useState<"technical" | "coding" | "hr" | "system_design">("technical");
  const [length, setLength] = useState<"quick" | "standard" | "detailed">("standard");
  const [provider, setProvider] = useState<string>("auto");
  const [practiceMode, setPracticeMode] = useState(false);
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [meta, setMeta] = useState<{
    provider?: string;
    model?: string;
    ttftMs?: number;
    totalMs?: number;
    cached?: boolean;
  }>({});
  const [sources, setSources] = useState<AnswerSource[]>([]);

  const handleGenerate = async () => {
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setAnswer("");
    try {
      const resp = await fetch(`${sidecarUrl}/api/answer/generate`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${authToken}`,
        },
        body: JSON.stringify({
          session_id: "desktop",
          question: question.trim(),
          mode,
          length,
          profile_id: activeProfileId || null,
          preferred_provider: provider === "auto" ? null : provider,
        }),
      });
      if (!resp.ok) {
        const txt = await resp.text();
        throw new Error(txt || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const res = data.result || {};
      setAnswer(res.text || "");
      setMeta({
        provider: res.provider,
        model: res.model,
        ttftMs: res.ttft_ms,
        totalMs: res.total_ms,
        cached: res.cached,
      });
      setSources(res.sources || []);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleCancel = async () => {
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
    <section className="rounded-lg border border-slate-700 bg-slate-900/80 p-4 text-slate-100">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold tracking-wide text-slate-200">
          AI Answer Engine {practiceMode ? "(Practice)" : "(Live)"}
        </h2>
        <label className="flex items-center gap-1.5 text-xs text-slate-300">
          <input
            type="checkbox"
            checked={practiceMode}
            onChange={(e) => setPracticeMode(e.target.checked)}
          />
          Practice Mode
        </label>
      </div>

      <div className="mb-3 flex flex-wrap gap-2">
        <select
          aria-label="Answer mode"
          value={mode}
          onChange={(e) => setMode(e.target.value as typeof mode)}
          className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-xs"
        >
          <option value="technical">Technical</option>
          <option value="coding">Coding</option>
          <option value="hr">HR / Behavioral</option>
          <option value="system_design">System Design</option>
        </select>

        <select
          aria-label="Answer length"
          value={length}
          onChange={(e) => setLength(e.target.value as typeof length)}
          className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-xs"
        >
          <option value="quick">Quick (20-40w)</option>
          <option value="standard">Standard (60-100w)</option>
          <option value="detailed">Detailed (120-200w)</option>
        </select>

        <select
          aria-label="Provider"
          value={provider}
          onChange={(e) => setProvider(e.target.value)}
          className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-xs"
        >
          <option value="auto">Auto Router</option>
          <option value="groq">Groq</option>
          <option value="cerebras">Cerebras (Opt-in)</option>
          <option value="gemini">Gemini (Opt-in)</option>
        </select>
      </div>

      <div className="mb-3 flex gap-2">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Enter or edit interview question..."
          className="flex-1 rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm"
        />
        {loading ? (
          <button
            type="button"
            onClick={handleCancel}
            className="rounded bg-rose-600 px-3 py-1.5 text-xs font-medium text-white"
          >
            Cancel
          </button>
        ) : (
          <button
            type="button"
            onClick={handleGenerate}
            className="rounded bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white"
          >
            Generate
          </button>
        )}
      </div>

      {error && (
        <div className="mb-2 rounded border border-rose-700 bg-rose-950/60 p-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {answer && (
        <div className="rounded border border-slate-700 bg-slate-950 p-3 text-sm leading-relaxed">
          <p className="whitespace-pre-wrap">{answer}</p>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-2 text-[11px] text-slate-400">
            <span>
              {meta.provider || "-"} / {meta.model || "-"}
              {meta.cached ? " (cache hit)" : ""}
              {typeof meta.ttftMs === "number" ? ` · TTFT ${meta.ttftMs.toFixed(0)}ms` : ""}
              {typeof meta.totalMs === "number" ? ` · Total ${meta.totalMs.toFixed(0)}ms` : ""}
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => navigator.clipboard?.writeText(answer)}
                className="rounded bg-slate-800 px-2 py-0.5 hover:bg-slate-700"
              >
                Copy
              </button>
              <button
                type="button"
                onClick={handleGenerate}
                className="rounded bg-slate-800 px-2 py-0.5 hover:bg-slate-700"
              >
                Regenerate
              </button>
              <button
                type="button"
                onClick={() => {
                  setAnswer("");
                  setSources([]);
                }}
                className="rounded bg-slate-800 px-2 py-0.5 hover:bg-slate-700"
              >
                Clear
              </button>
            </div>
          </div>
          {sources.length > 0 && (
            <div className="mt-2 text-[11px] text-slate-400">
              Sources: {sources.map((s, i) => s.title || s.source || `Doc ${i + 1}`).join(", ")}
            </div>
          )}
        </div>
      )}
    </section>
  );
};
