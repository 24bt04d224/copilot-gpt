import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Mic, Pin, ShieldCheck, KeyRound, Activity } from "lucide-react";

type Mode = "Technical" | "Coding" | "HR" | "Offline";

interface SidecarInfo {
  port: number;
  token: string;
  running: boolean;
  error?: string | null;
}

interface ProviderStatus {
  provider: string;
  configured: boolean;
  masked_hint: string;
}

interface ResourceStatus {
  available_ram_mb: number;
  usable_budget_mb: number;
  admission_tier: string;
}

interface AudioDevice {
  index: number;
  name: string;
  is_loopback: boolean;
  default_sample_rate: number;
}

const PROVIDERS = [
  { id: "deepgram", label: "Deepgram ($200 free, no card; mip_opt_out=true)" },
  { id: "assemblyai", label: "AssemblyAI ($50 free, no card)" },
  { id: "groq", label: "Groq (Permanent free tier, no card, zero training)" },
  { id: "cerebras", label: "Cerebras (Requires credit card; 30-day $5 promo)" },
  { id: "gemini", label: "Gemini (Opt-in: Free tier trains on inputs/outputs)" },
];

export default function App() {
  const [mode, setMode] = useState<Mode>("Technical");
  const [alwaysOnTop, setAlwaysOnTop] = useState(true);
  const [consentGranted, setConsentGranted] = useState(false);
  const [listening, setListening] = useState(false);
  const [showKeys, setShowKeys] = useState(false);
  const [selectedProvider, setSelectedProvider] = useState("groq");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [configured, setConfigured] = useState<ProviderStatus[]>([]);
  const [sidecar, setSidecar] = useState<SidecarInfo | null>(null);
  const [resources, setResources] = useState<ResourceStatus | null>(null);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [statusMsg, setStatusMsg] = useState("Connecting to local sidecar...");

  useEffect(() => {
    (async () => {
      try {
        const info = await invoke<SidecarInfo>("get_sidecar_info");
        setSidecar(info);
        const providers = await invoke<ProviderStatus[]>("list_configured_providers");
        setConfigured(providers);

        if (!info.running && info.error) {
          setStatusMsg(`Sidecar failed to start: ${info.error}`);
          return;
        }

        const headers = { Authorization: `Bearer ${info.token}` };
        const base = `http://127.0.0.1:${info.port}`;
        for (let i = 0; i < 10; i++) {
          try {
            const res = await fetch(`${base}/system/resources`, { headers });
            if (res.ok) {
              setResources(await res.json());
              const devRes = await fetch(`${base}/audio/devices`, { headers });
              if (devRes.ok) {
                const data = await devRes.json();
                setDevices(data.devices ?? []);
              }
              setStatusMsg("Sidecar authenticated & ready");
              return;
            }
          } catch {
            await new Promise((r) => setTimeout(r, 350));
          }
        }
        setStatusMsg("Sidecar started (waiting for HTTP ready)");
      } catch (err) {
        setStatusMsg(`Desktop IPC unavailable: ${String(err)}`);
      }
    })();
  }, []);

  const toggleAlwaysOnTop = async () => {
    const next = !alwaysOnTop;
    setAlwaysOnTop(next);
    try {
      await getCurrentWindow().setAlwaysOnTop(next);
    } catch {
      /* ignore outside Tauri */
    }
  };

  const handleSaveKey = async () => {
    if (!apiKeyInput.trim()) return;
    await invoke("store_api_key", { provider: selectedProvider, apiKey: apiKeyInput });
    setApiKeyInput("");
    setConfigured(await invoke<ProviderStatus[]>("list_configured_providers"));
  };

  const handleDeleteKey = async (provider: string) => {
    await invoke("delete_api_key", { provider });
    setConfigured(await invoke<ProviderStatus[]>("list_configured_providers"));
  };

  return (
    <div className="app-shell">
      <div className="topbar">
        <div className={`badge ${listening ? "listening" : "idle"}`}>
          <Mic size={14} />
          {listening ? "LISTENING (CONSENTED)" : "PAUSED"}
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button onClick={toggleAlwaysOnTop} className={alwaysOnTop ? "active" : ""}>
            <Pin size={12} /> {alwaysOnTop ? "Pinned" : "Unpinned"}
          </button>
          <button onClick={() => setShowKeys((s) => !s)}>
            <KeyRound size={12} /> Keys ({configured.length})
          </button>
        </div>
      </div>

      <div className="card modes">
        {(["Technical", "Coding", "HR", "Offline"] as Mode[]).map((m) => (
          <button key={m} className={mode === m ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
        <button
          style={{ marginLeft: "auto" }}
          className={listening ? "danger" : "active"}
          onClick={() => {
            if (!consentGranted) return;
            setListening((l) => !l);
          }}
          disabled={!consentGranted}
        >
          {listening ? "Stop Capture" : "Start Capture"}
        </button>
      </div>

      {!consentGranted && (
        <div className="card">
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
            <ShieldCheck size={16} color="#4ade80" /> Transparent Audio Consent Required
          </div>
          <p className="small-note">
            This assistant captures local microphone and Windows WASAPI system audio only while
            activated by you, for mock interviews or authorized live interviews. Use headphones to
            prevent speaker-to-mic echo.
          </p>
          <button className="active" onClick={() => setConsentGranted(true)}>
            I Consent — Enable Capture Controls
          </button>
        </div>
      )}

      {showKeys && (
        <div className="card">
          <div style={{ fontWeight: 600, fontSize: 13 }}>Windows Credential Manager (BYOK)</div>
          <div className="key-row">
            <select
              value={selectedProvider}
              onChange={(e) => setSelectedProvider(e.target.value)}
              style={{ flex: 1 }}
            >
              {PROVIDERS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>
          <div className="key-row">
            <input
              type="password"
              placeholder="Paste API key (stored in Windows Credential Manager)"
              value={apiKeyInput}
              onChange={(e) => setApiKeyInput(e.target.value)}
              style={{ flex: 1 }}
            />
            <button className="active" onClick={handleSaveKey}>
              Save
            </button>
          </div>
          {configured.length > 0 && (
            <div className="modes" style={{ marginTop: 8 }}>
              {configured.map((p) => (
                <button key={p.provider} onClick={() => handleDeleteKey(p.provider)}>
                  {p.provider} ({p.masked_hint}) ✕
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="card teleprompter">
        <div style={{ fontWeight: 600, marginBottom: 6 }}>
          {mode} Mode — Teleprompter Ready
        </div>
        <div className="small-note">
          Status: {statusMsg} {sidecar ? `(127.0.0.1:${sidecar.port})` : ""}
        </div>
        {resources && (
          <div className="small-note" style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <Activity size={12} /> RAM Free: {resources.available_ram_mb} MB | Budget:{" "}
            {resources.usable_budget_mb} MB | Tier: {resources.admission_tier}
          </div>
        )}
        <div className="small-note" style={{ marginTop: 8 }}>
          WASAPI Endpoints Detected: {devices.length} (Loopback:{" "}
          {devices.filter((d) => d.is_loopback).map((d) => d.name).join(", ") || "None"})
        </div>
      </div>
    </div>
  );
}
