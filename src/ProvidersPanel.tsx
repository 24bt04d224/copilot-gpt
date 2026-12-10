import React, { useEffect, useState } from "react";

interface ProviderMeta {
  id: string;
  name: string;
  purpose: string;
  docsUrl: string;
  isLlm: boolean;
  optInRequired?: boolean;
}

const PROVIDERS: ProviderMeta[] = [
  { id: "deepgram", name: "Deepgram", purpose: "Primary Streaming STT ($200 free credit, no card)", docsUrl: "https://console.deepgram.com/", isLlm: false },
  { id: "assemblyai", name: "AssemblyAI", purpose: "Backup Streaming STT ($50 free credit, no card)", docsUrl: "https://www.assemblyai.com/app/", isLlm: false },
  { id: "groq", name: "Groq", purpose: "Primary Fast Answer LLM (free tier, zero training)", docsUrl: "https://console.groq.com/keys", isLlm: true },
  { id: "cerebras", name: "Cerebras", purpose: "Alternative Fast Inference (requires opt-in)", docsUrl: "https://cloud.cerebras.ai/", isLlm: true, optInRequired: true },
  { id: "gemini", name: "Google Gemini", purpose: "System Design & Complex Reasoning (requires opt-in)", docsUrl: "https://aistudio.google.com/apikey", isLlm: true, optInRequired: true },
];

export interface ProvidersPanelProps {
  sidecarUrl: string;
  authToken: string;
  configuredProviders: { provider: string; configured: boolean; masked_hint: string }[];
  onSaveKey: (provider: string, apiKey: string) => Promise<void>;
  onDeleteKey: (provider: string) => Promise<void>;
}

export const ProvidersPanel: React.FC<ProvidersPanelProps> = ({
  sidecarUrl,
  authToken,
  configuredProviders,
  onSaveKey,
  onDeleteKey,
}) => {
  const [selected, setSelected] = useState("groq");
  const [keyInput, setKeyInput] = useState("");
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<Record<string, string>>({});
  const [cerebrasEnabled, setCerebrasEnabled] = useState(false);
  const [geminiApproved, setGeminiApproved] = useState(false);

  const loadPrefs = async () => {
    try {
      const r = await fetch(`${sidecarUrl}/api/answer/providers`, {
        headers: { Authorization: `Bearer ${authToken}` },
      });
      if (r.ok) {
        const d = await r.json();
        setCerebrasEnabled(Boolean(d.preferences?.cerebras_enabled));
        setGeminiApproved(Boolean(d.preferences?.gemini_personal_data_approved));
      }
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    loadPrefs();
  }, [sidecarUrl, authToken]);

  const updatePref = async (patch: { cerebras_enabled?: boolean; gemini_personal_data_approved?: boolean }) => {
    const r = await fetch(`${sidecarUrl}/api/answer/preferences`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${authToken}`,
      },
      body: JSON.stringify(patch),
    });
    if (r.ok) {
      const d = await r.json();
      setCerebrasEnabled(Boolean(d.cerebras_enabled));
      setGeminiApproved(Boolean(d.gemini_personal_data_approved));
    }
  };

  const handleTest = async (id: string) => {
    setTestResult((prev) => ({ ...prev, [id]: "Testing..." }));
    try {
      const r = await fetch(`${sidecarUrl}/api/answer/test/${id}`, {
        method: "POST",
        headers: { Authorization: `Bearer ${authToken}` },
      });
      const txt = await r.text();
      if (r.ok) {
        const data = JSON.parse(txt);
        setTestResult((prev) => ({
          ...prev,
          [id]: `OK (${data.model}, TTFT ${data.ttft_ms}ms)`,
        }));
      } else {
        setTestResult((prev) => ({ ...prev, [id]: `Error: ${txt}` }));
      }
    } catch (e) {
      setTestResult((prev) => ({ ...prev, [id]: `Failed: ${String(e)}` }));
    }
  };

  const configuredMap = new Map(configuredProviders.map((c) => [c.provider, c]));

  return (
    <section className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div>
        <strong style={{ fontSize: 13 }}>AI &amp; Speech Providers (Windows Credential Manager)</strong>
        <div className="small-note">
          Keys stay in Windows Credential Manager and are synced directly over 127.0.0.1—never stored in JS or Git.
        </div>
      </div>

      <div className="key-row">
        <select value={selected} onChange={(e) => setSelected(e.target.value)} style={{ flex: 1 }}>
          {PROVIDERS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name} — {p.purpose}
            </option>
          ))}
        </select>
        <input
          type="password"
          value={keyInput}
          onChange={(e) => setKeyInput(e.target.value)}
          placeholder="Paste API key..."
          style={{ flex: 1 }}
        />
        <button
          type="button"
          className="active"
          onClick={async () => {
            if (!keyInput.trim()) {
              setSaveMessage("Please paste an API key first.");
              return;
            }
            try {
              setSaveMessage(`Saving ${selected}...`);
              await onSaveKey(selected, keyInput);
              setKeyInput("");
              setSaveMessage(`Saved ${selected} to Windows Credential Manager.`);
            } catch (err) {
              setSaveMessage(`Failed to save ${selected}: ${String(err)}`);
            }
          }}
        >
          Save Key
        </button>
      </div>
      {saveMessage && <div className="small-note">{saveMessage}</div>}

      <div className="toggles-row">
        <button
          type="button"
          className={`toggle-chip ${cerebrasEnabled ? "on" : ""}`}
          onClick={() => updatePref({ cerebras_enabled: !cerebrasEnabled })}
        >
          Cerebras Opt-In: {cerebrasEnabled ? "ENABLED" : "DISABLED"}
        </button>
        <button
          type="button"
          className={`toggle-chip ${geminiApproved ? "on" : ""}`}
          onClick={() => updatePref({ gemini_personal_data_approved: !geminiApproved })}
        >
          Gemini Personal Data Opt-In: {geminiApproved ? "APPROVED" : "BLOCKED"}
        </button>
      </div>

      <div className="grid-cards">
        {PROVIDERS.map((p) => {
          const cfg = configuredMap.get(p.id);
          return (
            <div key={p.id} className="subcard" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ fontSize: 12 }}>{p.name}</strong>
                <span className="small-note" style={{ marginTop: 0 }}>
                  {cfg?.configured ? `Configured (${cfg.masked_hint})` : "Not set"}
                </span>
              </div>
              <div className="small-note" style={{ marginTop: 0 }}>{p.purpose}</div>
              <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
                <a href={p.docsUrl} target="_blank" rel="noreferrer" style={{ fontSize: 11, color: "#60a5fa" }}>
                  Get Key
                </a>
                {p.isLlm && cfg?.configured && (
                  <button type="button" style={{ marginLeft: "auto", padding: "2px 6px" }} onClick={() => handleTest(p.id)}>
                    Test
                  </button>
                )}
                {cfg?.configured && (
                  <button type="button" style={{ padding: "2px 6px" }} onClick={() => onDeleteKey(p.id)}>
                    Delete
                  </button>
                )}
              </div>
              {testResult[p.id] && <div className="small-note">{testResult[p.id]}</div>}
            </div>
          );
        })}
      </div>
    </section>
  );
};
