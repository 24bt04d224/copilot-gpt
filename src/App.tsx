import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Activity,
  AlertTriangle,
  Mic,
  Pin,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import KnowledgePanel from "./KnowledgePanel";
import { AnswerPanel } from "./AnswerPanel";
import { DashboardPanel } from "./DashboardPanel";
import { ProvidersPanel } from "./ProvidersPanel";
import { OnboardingModal } from "./OnboardingModal";

type Mode = "Technical" | "Coding" | "HR" | "Offline";
type AudioSourceMode = "mic_only" | "system_only" | "both";
type STTProviderOption = "deepgram_nova3" | "deepgram_flux" | "assemblyai";
type SessionState =
  | "Idle"
  | "Starting"
  | "Listening"
  | "Reconnecting"
  | "Stopped"
  | "Error";

type QuestionCategory =
  | "Behavioral"
  | "Coding"
  | "SystemDesign"
  | "Technical"
  | "HR"
  | "FollowUp"
  | "Clarification"
  | "General";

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

interface TranscriptEntry {
  id: string;
  text: string;
  audioSource: string;
  provider: string;
  timestamp: number;
  confidence?: number | null;
}

interface DetectedQuestion {
  id: string;
  text: string;
  category: QuestionCategory;
  audioSource: string;
  timestamp: number;
  confidence?: number | null;
}

interface UsageEstimate {
  audioSeconds: number;
  estimatedCostUsd: number;
}

interface StreamPayload {
  type?: string;
  event_type?: string;
  event_id?: string;
  session_id?: string;
  audio_source?: string;
  provider?: string;
  transcript_text?: string;
  is_final?: boolean;
  confidence?: number | null;
  question_category?: string | null;
  latency_ms?: number | null;
  error_code?: string | null;
  message?: string;
  timestamp?: number;
  audio_level?: number;
  level?: number;
  rms?: number;
  audio_seconds?: number;
  estimated_cost_usd?: number;
  mock_mode?: boolean;
  usage?: {
    audio_seconds?: number;
    estimated_cost_usd?: number;
  };
}

const STT_PROVIDERS: { id: STTProviderOption; label: string }[] = [
  { id: "deepgram_nova3", label: "Deepgram Nova-3" },
  { id: "deepgram_flux", label: "Deepgram Flux" },
  { id: "assemblyai", label: "AssemblyAI" },
];

const QUESTION_CATEGORIES: readonly QuestionCategory[] = [
  "Behavioral",
  "Coding",
  "SystemDesign",
  "Technical",
  "HR",
  "FollowUp",
  "Clarification",
  "General",
];

function normalizeCategory(raw?: string | null): QuestionCategory {
  if (!raw) return "General";
  const found = QUESTION_CATEGORIES.find(
    (c) => c.toLowerCase() === raw.toLowerCase()
  );
  return found ?? "General";
}

function formatDuration(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatProviderLabel(id: string): string {
  const match = STT_PROVIDERS.find((p) => p.id === id);
  if (match) return match.label;
  if (id === "deepgram") return "Deepgram";
  if (id === "assemblyai") return "AssemblyAI";
  if (id === "mock") return "Mock / Test";
  return id;
}

export default function App() {
  const [mode, setMode] = useState<Mode>(() => (localStorage.getItem("copilot_mode") as Mode) || "Technical");
  const [alwaysOnTop, setAlwaysOnTop] = useState(true);
  const [consentGranted, setConsentGranted] = useState(false);
  const [activeTab, setActiveTab] = useState<"dashboard" | "practice" | "knowledge" | "providers">("practice");
  const [theme, setTheme] = useState<"dark" | "light">(() => (localStorage.getItem("copilot_theme") === "light" ? "light" : "dark"));
  const [compactMode, setCompactMode] = useState(() => localStorage.getItem("copilot_compact") === "1");
  const [showOnboarding, setShowOnboarding] = useState(() => !localStorage.getItem("copilot_onboarded"));
  const [operatingMode, setOperatingMode] = useState<"cloud" | "hybrid" | "offline">("cloud");
  const [offlineReady, setOfflineReady] = useState(false);
  const [activeProfileId, setActiveProfileId] = useState(() => localStorage.getItem("copilot_profile_id") || "default_profile");
  const [knowledgeDocsCount, setKnowledgeDocsCount] = useState(0);
  const [autoAnswer, setAutoAnswer] = useState(() => localStorage.getItem("copilot_auto_answer") !== "0");
  const [questionTriggerSeq, setQuestionTriggerSeq] = useState(0);
  const [configured, setConfigured] = useState<ProviderStatus[]>([]);
  const [sidecar, setSidecar] = useState<SidecarInfo | null>(null);
  const [resources, setResources] = useState<ResourceStatus | null>(null);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [statusMsg, setStatusMsg] = useState("Connecting to local sidecar...");

  // P01-D audio & STT session controls
  const [audioSource, setAudioSource] = useState<AudioSourceMode>(() => (localStorage.getItem("copilot_audio_src") as AudioSourceMode) || "both");
  const [micDeviceIndex, setMicDeviceIndex] = useState<string>("auto");
  const [loopbackDeviceIndex, setLoopbackDeviceIndex] = useState<string>("auto");
  const [sttProvider, setSttProvider] =
    useState<STTProviderOption>(() => (localStorage.getItem("copilot_stt_prov") as STTProviderOption) || "deepgram_nova3");
  const [approvedFallback, setApprovedFallback] = useState(() => localStorage.getItem("copilot_fallback") !== "0");
  const [rnnoiseEnabled, setRnnoiseEnabled] = useState(() => localStorage.getItem("copilot_rnnoise") === "1");
  const [mockMode, setMockMode] = useState(false);

  // P01-D live session telemetry & transcript state
  const [sessionState, setSessionState] = useState<SessionState>("Idle");
  const [activeProvider, setActiveProvider] = useState<string>("None");
  const [audioLevel, setAudioLevel] = useState<number>(0);
  const [durationSeconds, setDurationSeconds] = useState<number>(0);
  const [usageEstimate, setUsageEstimate] = useState<UsageEstimate>({
    audioSeconds: 0,
    estimatedCostUsd: 0,
  });
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [partialTranscript, setPartialTranscript] = useState<{
    text: string;
    audioSource: string;
  } | null>(null);
  const [finalTranscripts, setFinalTranscripts] = useState<TranscriptEntry[]>(
    []
  );
  const [detectedQuestions, setDetectedQuestions] = useState<
    DetectedQuestion[]
  >([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[] | null>(() => {
    try {
      const raw = localStorage.getItem("copilot_selected_doc_ids");
      return raw ? (JSON.parse(raw) as string[]) : null;
    } catch {
      return null;
    }
  });
  const handleSelectedDocIdsChange = (ids: string[] | null) => {
    setSelectedDocIds(ids);
    try {
      if (ids === null) localStorage.removeItem("copilot_selected_doc_ids");
      else localStorage.setItem("copilot_selected_doc_ids", JSON.stringify(ids));
    } catch {
      /* ignore */
    }
  };
  const [banner, setBanner] = useState<{
    kind: "warning" | "error";
    text: string;
  } | null>(null);

  const wsRef = useRef<WebSocket | null>(null);

  const micDevices = useMemo(
    () => devices.filter((d) => !d.is_loopback),
    [devices]
  );
  const loopbackDevices = useMemo(
    () => devices.filter((d) => d.is_loopback),
    [devices]
  );

  const isSessionActive =
    sessionState === "Starting" ||
    sessionState === "Listening" ||
    sessionState === "Reconnecting";

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("copilot_theme", theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem("copilot_mode", mode);
    localStorage.setItem("copilot_compact", compactMode ? "1" : "0");
    localStorage.setItem("copilot_profile_id", activeProfileId);
    localStorage.setItem("copilot_auto_answer", autoAnswer ? "1" : "0");
    localStorage.setItem("copilot_audio_src", audioSource);
    localStorage.setItem("copilot_stt_prov", sttProvider);
    localStorage.setItem("copilot_fallback", approvedFallback ? "1" : "0");
    localStorage.setItem("copilot_rnnoise", rnnoiseEnabled ? "1" : "0");
  }, [mode, compactMode, activeProfileId, autoAnswer, audioSource, sttProvider, approvedFallback, rnnoiseEnabled]);

  useEffect(() => {
    (async () => {
      try {
        const info = await invoke<SidecarInfo>("get_sidecar_info");
        setSidecar(info);
        const providers = await invoke<ProviderStatus[]>(
          "list_configured_providers"
        );
        setConfigured(providers);

        if (!info.running && info.error) {
          setStatusMsg(`Sidecar failed to start: ${info.error}`);
          return;
        }

        const headers = { Authorization: `Bearer ${info.token}` };
        const base = `http://127.0.0.1:${info.port}`;
        for (let i = 0; i < 150; i++) {
          try {
            const res = await fetch(`${base}/system/resources`, { headers });
            if (res.ok) {
              setResources(await res.json());
              try {
                await invoke("sync_credentials_to_sidecar");
              } catch {
                /* ignore if unavailable */
              }
              const devRes = await fetch(`${base}/audio/devices`, { headers });
              if (devRes.ok) {
                const data = await devRes.json();
                setDevices(data.devices ?? []);
              }
              const offRes = await fetch(`${base}/api/offline/status`, { headers });
              if (offRes.ok) {
                const offData = await offRes.json();
                setOfflineReady(Boolean(offData.offline_ready));
                if (offData.mode === "cloud" || offData.mode === "hybrid" || offData.mode === "offline") {
                  setOperatingMode(offData.mode);
                }
              }
              setStatusMsg("Sidecar authenticated & ready");
              return;
            }
          } catch {
            /* wait for frozen sidecar HTTP server */
          }
          await new Promise((r) => setTimeout(r, 400));
        }
        setStatusMsg("Sidecar started (waiting for HTTP ready)");
      } catch (err) {
        setStatusMsg(`Desktop IPC unavailable: ${String(err)}`);
      }
    })();

    return () => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, []);

  // Live session duration timer while Listening / Reconnecting
  useEffect(() => {
    if (sessionState !== "Listening" && sessionState !== "Reconnecting") {
      return;
    }
    const timer = window.setInterval(() => {
      setDurationSeconds((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [sessionState]);

  const toggleAlwaysOnTop = async () => {
    const next = !alwaysOnTop;
    setAlwaysOnTop(next);
    try {
      await getCurrentWindow().setAlwaysOnTop(next);
    } catch {
      /* ignore outside Tauri */
    }
  };

  const saveAndSyncKey = async (provider: string, apiKey: string) => {
    if (!apiKey.trim()) return;
    await invoke("store_api_key", {
      provider,
      apiKey,
    });
    try {
      await invoke("sync_credentials_to_sidecar");
    } catch {
      /* ignore */
    }
    setConfigured(
      await invoke<ProviderStatus[]>("list_configured_providers")
    );
  };

  const handleDeleteKey = async (provider: string) => {
    await invoke("delete_api_key", { provider });
    try {
      await invoke("sync_credentials_to_sidecar");
    } catch {
      /* ignore */
    }
    setConfigured(
      await invoke<ProviderStatus[]>("list_configured_providers")
    );
  };

  const handleChangeOperatingMode = async (nextMode: "cloud" | "hybrid" | "offline") => {
    setOperatingMode(nextMode);
    if (!sidecar) return;
    try {
      const res = await fetch(`http://127.0.0.1:${sidecar.port}/api/offline/mode`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${sidecar.token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ mode: nextMode }),
      });
      if (res.ok) {
        const data = await res.json();
        setOfflineReady(Boolean(data.offline_ready));
      }
    } catch {
      /* ignore */
    }
  };

  const handleClearTranscript = () => {
    setPartialTranscript(null);
    setFinalTranscripts([]);
    setDetectedQuestions([]);
    setLatencyMs(null);
  };

  const handleStreamMessage = (payload: StreamPayload) => {
    if (typeof payload.mock_mode === "boolean") {
      setMockMode(payload.mock_mode);
    }

    const rawLevel = payload.audio_level ?? payload.level ?? payload.rms;
    if (typeof rawLevel === "number" && Number.isFinite(rawLevel)) {
      const normalized = rawLevel <= 1 ? rawLevel * 100 : rawLevel;
      setAudioLevel(Math.max(0, Math.min(100, Math.round(normalized))));
    }

    if (payload.usage) {
      setUsageEstimate({
        audioSeconds: payload.usage.audio_seconds ?? 0,
        estimatedCostUsd: payload.usage.estimated_cost_usd ?? 0,
      });
    } else if (
      typeof payload.audio_seconds === "number" ||
      typeof payload.estimated_cost_usd === "number"
    ) {
      setUsageEstimate((prev) => ({
        audioSeconds: payload.audio_seconds ?? prev.audioSeconds,
        estimatedCostUsd: payload.estimated_cost_usd ?? prev.estimatedCostUsd,
      }));
    }

    if (typeof payload.latency_ms === "number") {
      setLatencyMs(Math.round(payload.latency_ms));
    }

    if (payload.provider) {
      setActiveProvider(formatProviderLabel(payload.provider));
    }

    const eventType = payload.event_type ?? payload.type;
    switch (eventType) {
      case "session_started":
        setSessionState("Listening");
        setBanner(null);
        break;
      case "transcript_partial":
        if (payload.transcript_text) {
          setPartialTranscript({
            text: payload.transcript_text,
            audioSource: payload.audio_source ?? "audio",
          });
        }
        break;
      case "transcript_final":
        setPartialTranscript(null);
        if (payload.transcript_text?.trim()) {
          const entry: TranscriptEntry = {
            id:
              payload.event_id ??
              `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            text: payload.transcript_text,
            audioSource: payload.audio_source ?? "audio",
            provider: formatProviderLabel(payload.provider ?? sttProvider),
            timestamp: payload.timestamp ?? Date.now() / 1000,
            confidence: payload.confidence,
          };
          setFinalTranscripts((prev) => [...prev.slice(-199), entry]);
        }
        break;
      case "question_detected":
        break;
      case "question_classified":
        if (payload.transcript_text?.trim()) {
          const question: DetectedQuestion = {
            id:
              payload.event_id ??
              `q-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            text: payload.transcript_text,
            category: normalizeCategory(payload.question_category),
            audioSource: payload.audio_source ?? "audio",
            timestamp: payload.timestamp ?? Date.now() / 1000,
            confidence: payload.confidence,
          };
          setDetectedQuestions((prev) => {
            if (prev[0]?.text === question.text) return prev;
            return [question, ...prev.slice(0, 49)];
          });
          setQuestionTriggerSeq((s) => s + 1);
        }
        break;
      case "provider_reconnecting":
        setSessionState("Reconnecting");
        setBanner({
          kind: "warning",
          text: `Provider reconnecting (${formatProviderLabel(
            payload.provider ?? sttProvider
          )})${payload.error_code ? `: ${payload.error_code}` : "..."}`,
        });
        break;
      case "provider_disconnected":
        setBanner({
          kind: "warning",
          text: `Provider disconnected (${formatProviderLabel(
            payload.provider ?? sttProvider
          )})${payload.error_code ? `: ${payload.error_code}` : ""}`,
        });
        break;
      case "provider_error":
        setSessionState("Error");
        setBanner({
          kind: "error",
          text: `Provider error (${formatProviderLabel(
            payload.provider ?? sttProvider
          )}): ${payload.message ?? payload.error_code ?? "Unknown error"}`,
        });
        break;
      case "session_stopped":
        setSessionState("Stopped");
        setAudioLevel(0);
        setPartialTranscript(null);
        break;
      default:
        break;
    }
  };

  const connectStreamSocket = (info: SidecarInfo): Promise<void> => {
    return new Promise((resolve) => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      const ws = new WebSocket(
        `ws://127.0.0.1:${info.port}/ws/stream?token=${encodeURIComponent(
          info.token
        )}`
      );
      wsRef.current = ws;

      const timer = window.setTimeout(() => resolve(), 600);
      ws.onopen = () => {
        window.clearTimeout(timer);
        resolve();
      };
      ws.onmessage = (evt) => {
        try {
          const parsed = JSON.parse(evt.data) as StreamPayload;
          handleStreamMessage(parsed);
        } catch {
          /* ignore non-JSON frames */
        }
      };
      ws.onerror = () => {
        window.clearTimeout(timer);
        setBanner({
          kind: "error",
          text: "WebSocket stream error connecting to local sidecar.",
        });
        resolve();
      };
      ws.onclose = () => {
        setAudioLevel(0);
      };
    });
  };

  const handleStartSession = async () => {
    if (!consentGranted) return;
    if (!sidecar) {
      setSessionState("Error");
      setBanner({
        kind: "error",
        text: "Sidecar connection info is not available.",
      });
      return;
    }

    setBanner(null);
    setSessionState("Starting");
    setDurationSeconds(0);
    setUsageEstimate({ audioSeconds: 0, estimatedCostUsd: 0 });
    setActiveProvider(
      mockMode ? "Mock / Test" : formatProviderLabel(sttProvider)
    );

    try {
      // Sync credentials from Windows Credential Manager to sidecar if command is available.
      try {
        await invoke("sync_credentials_to_sidecar");
      } catch {
        /* ignore if Tauri command is unavailable in this build */
      }

      await connectStreamSocket(sidecar);

      const res = await fetch(`http://127.0.0.1:${sidecar.port}/session/start`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${sidecar.token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          mode,
          audio_source: audioSource,
          mic_device_index:
            micDeviceIndex === "auto" ? null : Number(micDeviceIndex),
          loopback_device_index:
            loopbackDeviceIndex === "auto"
              ? null
              : Number(loopbackDeviceIndex),
          stt_provider: sttProvider,
          approved_fallback: approvedFallback,
          rnnoise_enabled: rnnoiseEnabled,
          mock_mode: mockMode,
        }),
      });

      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`HTTP ${res.status}: ${errText || res.statusText}`);
      }

      const data = await res.json().catch(() => ({}));
      if (data.provider) {
        setActiveProvider(formatProviderLabel(String(data.provider)));
      }
      if (typeof data.mock_mode === "boolean") {
        setMockMode(data.mock_mode);
      }
      setSessionState("Listening");
      setStatusMsg("Authorized listening session active");
    } catch (err) {
      setSessionState("Error");
      setBanner({
        kind: "error",
        text: `Failed to start session: ${String(err)}`,
      });
    }
  };

  const handleStopSession = async () => {
    if (!sidecar) return;
    try {
      const res = await fetch(`http://127.0.0.1:${sidecar.port}/session/stop`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${sidecar.token}`,
          "Content-Type": "application/json",
        },
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`HTTP ${res.status}: ${errText || res.statusText}`);
      }
      setSessionState("Stopped");
      setStatusMsg("Session stopped");
    } catch (err) {
      setSessionState("Error");
      setBanner({
        kind: "error",
        text: `Failed to stop session: ${String(err)}`,
      });
    } finally {
      setAudioLevel(0);
      setPartialTranscript(null);
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    }
  };

  const stateBadgeClass = sessionState.toLowerCase();

  return (
    <div className={`app-shell ${compactMode ? "compact" : ""}`}>
      <OnboardingModal
        open={showOnboarding}
        onClose={() => {
          localStorage.setItem("copilot_onboarded", "1");
          setShowOnboarding(false);
        }}
      />
      <div className="topbar">
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <div className={`badge ${stateBadgeClass}`}>
            <Mic size={14} />
            {sessionState.toUpperCase()}
          </div>
          <div className={`badge ${mockMode ? "mock" : "live"}`}>
            {mockMode ? "MOCK / TEST" : "LIVE PROVIDER"}
          </div>
        </div>
        <div className="nav-tabs">
          <button
            onClick={() => setActiveTab("dashboard")}
            className={activeTab === "dashboard" ? "active" : ""}
          >
            Dashboard
          </button>
          <button
            onClick={() => setActiveTab("practice")}
            className={activeTab === "practice" ? "active" : ""}
          >
            Practice
          </button>
          <button
            onClick={() => setActiveTab("knowledge")}
            className={activeTab === "knowledge" ? "active" : ""}
          >
            Knowledge
          </button>
          <button
            onClick={() => setActiveTab("providers")}
            className={activeTab === "providers" ? "active" : ""}
          >
            Providers ({configured.length})
          </button>
          <button onClick={() => setCompactMode((v) => !v)} className={compactMode ? "active" : ""}>
            {compactMode ? "Normal" : "Compact"}
          </button>
          <button onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}>
            {theme === "dark" ? "Light" : "Dark"}
          </button>
          <button
            onClick={toggleAlwaysOnTop}
            className={alwaysOnTop ? "active" : ""}
          >
            <Pin size={12} /> {alwaysOnTop ? "Pinned" : "Pin"}
          </button>
        </div>
      </div>

      {activeTab === "dashboard" && (
        <DashboardPanel
          operatingMode={operatingMode}
          onChangeMode={handleChangeOperatingMode}
          onQuickStart={() => setActiveTab("practice")}
          onOpenOnboarding={() => setShowOnboarding(true)}
          sidecarReady={Boolean(sidecar?.running)}
          consentGranted={consentGranted}
          offlineReady={offlineReady}
          availableRamMb={resources?.available_ram_mb}
          configuredCount={configured.length}
          knowledgeDocsCount={knowledgeDocsCount}
        />
      )}

      {activeTab === "providers" && sidecar ? (
        <ProvidersPanel
          sidecarUrl={`http://127.0.0.1:${sidecar.port}`}
          authToken={sidecar.token}
          configuredProviders={configured}
          onSaveKey={saveAndSyncKey}
          onDeleteKey={handleDeleteKey}
        />
      ) : null}

      {activeTab === "knowledge" && sidecar ? (
        <KnowledgePanel
          sidecarPort={sidecar.port}
          sidecarToken={sidecar.token}
          activeProfileId={activeProfileId}
          onProfileChange={setActiveProfileId}
          onDocsChanged={setKnowledgeDocsCount}
          selectedDocIds={selectedDocIds}
          onSelectedDocIdsChange={handleSelectedDocIdsChange}
        />
      ) : null}

      {activeTab === "practice" && (
        <>
          <div className="card modes">
            {(["Technical", "Coding", "HR", "Offline"] as Mode[]).map((m) => (
              <button
                key={m}
                className={mode === m ? "active" : ""}
                onClick={() => setMode(m)}
              >
                {m}
              </button>
            ))}
            <button
              style={{ marginLeft: "auto" }}
              className={isSessionActive ? "danger" : "active"}
              onClick={isSessionActive ? handleStopSession : handleStartSession}
              disabled={!consentGranted || sessionState === "Starting"}
            >
              {sessionState === "Starting"
                ? "Starting..."
                : isSessionActive
                  ? "Stop Session"
                  : "Start Authorized Session"}
            </button>
          </div>

          {!consentGranted && (
            <div className="card">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  fontWeight: 600,
                }}
              >
                <ShieldCheck size={16} color="#4ade80" /> Transparent Audio Consent
                Required
              </div>
              <p className="small-note">
                This assistant captures local microphone and Windows WASAPI system
                audio only while activated by you, for mock interviews or authorized
                live interviews. Use headphones to prevent speaker-to-mic echo.
              </p>
              <button className="active" onClick={() => setConsentGranted(true)}>
                I Consent — Enable Capture Controls
              </button>
            </div>
          )}

          {sidecar && (
            <AnswerPanel
              sidecarUrl={`http://127.0.0.1:${sidecar.port}`}
              authToken={sidecar.token}
              activeProfileId={activeProfileId}
              selectedDocIds={selectedDocIds}
              detectedQuestion={detectedQuestions[0]?.text ?? ""}
              detectedCategory={detectedQuestions[0]?.category ?? ""}
              questionTriggerSeq={questionTriggerSeq}
              autoAnswer={autoAnswer}
            />
          )}

          <div className="card">
            <div className="controls-grid">
              <div className="field-group">
                <label className="field-label" htmlFor="audio-source-select">
                  Audio Source
                </label>
                <select
                  id="audio-source-select"
                  value={audioSource}
                  disabled={isSessionActive}
                  onChange={(e) =>
                    setAudioSource(e.target.value as AudioSourceMode)
                  }
                >
                  <option value="mic_only">mic_only (Microphone)</option>
                  <option value="system_only">system_only (System Loopback)</option>
                  <option value="both">both (Mic + System)</option>
                </select>
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="mic-device-select">
                  Microphone Device
                </label>
                <select
                  id="mic-device-select"
                  value={micDeviceIndex}
                  disabled={isSessionActive || audioSource === "system_only"}
                  onChange={(e) => setMicDeviceIndex(e.target.value)}
                >
                  <option value="auto">Default Microphone</option>
                  {micDevices.map((d) => (
                    <option key={d.index} value={String(d.index)}>
                      {d.name} ({Math.round(d.default_sample_rate)} Hz)
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="loopback-device-select">
                  System Loopback Device
                </label>
                <select
                  id="loopback-device-select"
                  value={loopbackDeviceIndex}
                  disabled={isSessionActive || audioSource === "mic_only"}
                  onChange={(e) => setLoopbackDeviceIndex(e.target.value)}
                >
                  <option value="auto">Default Loopback</option>
                  {loopbackDevices.map((d) => (
                    <option key={d.index} value={String(d.index)}>
                      {d.name} ({Math.round(d.default_sample_rate)} Hz)
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="stt-provider-select">
                  Transcription Provider
                </label>
                <select
                  id="stt-provider-select"
                  value={sttProvider}
                  disabled={isSessionActive}
                  onChange={(e) =>
                    setSttProvider(e.target.value as STTProviderOption)
                  }
                >
                  {STT_PROVIDERS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="toggles-row">
              <button
                type="button"
                className={`toggle-chip ${autoAnswer ? "on" : ""}`}
                onClick={() => setAutoAnswer((v) => !v)}
              >
                Auto-Answer: {autoAnswer ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                className={`toggle-chip ${approvedFallback ? "on" : ""}`}
                disabled={isSessionActive}
                onClick={() => setApprovedFallback((v) => !v)}
              >
                Approved Fallback: {approvedFallback ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                className={`toggle-chip ${rnnoiseEnabled ? "on" : ""}`}
                disabled={isSessionActive}
                onClick={() => setRnnoiseEnabled((v) => !v)}
              >
                RNNoise: {rnnoiseEnabled ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                className={`toggle-chip ${mockMode ? "on" : ""}`}
                disabled={isSessionActive}
                onClick={() => setMockMode((v) => !v)}
              >
                Mode: {mockMode ? "Mock/Test" : "Live Provider"}
              </button>
              <button
                type="button"
                style={{ marginLeft: "auto", display: "inline-flex", gap: 4, alignItems: "center" }}
                onClick={handleClearTranscript}
              >
                <Trash2 size={12} /> Clear Transcript
              </button>
            </div>
          </div>

          {banner && (
            <div className={`banner ${banner.kind}`}>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <AlertTriangle size={14} />
                <span>{banner.text}</span>
              </div>
              <button onClick={() => setBanner(null)}>Dismiss</button>
            </div>
          )}

          <div className="card">
            <div className="metrics-row">
              <span>
                State: <strong>{sessionState}</strong>
              </span>
              <span>
                Active Provider: <strong>{activeProvider}</strong>
              </span>
              <span className="meter-wrap">
                Input:
                <span className="meter-bar" title={`Audio level: ${audioLevel}%`}>
                  <span
                    className="meter-fill"
                    style={{ display: "block", width: `${audioLevel}%` }}
                  />
                </span>
              </span>
              <span>
                Duration: <strong>{formatDuration(durationSeconds)}</strong>
              </span>
              <span>
                Est. Usage (Estimate):{" "}
                <strong>
                  ${usageEstimate.estimatedCostUsd.toFixed(4)} /{" "}
                  {usageEstimate.audioSeconds.toFixed(1)}s
                </strong>
              </span>
              <span>
                Latency:{" "}
                <strong>{latencyMs !== null ? `${latencyMs} ms` : "—"}</strong>
              </span>
            </div>
          </div>

          <div className="card teleprompter transcript-section">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <span style={{ fontWeight: 600 }}>
                {mode} Mode — Live Stream & Question Detection
              </span>
              <span className="small-note" style={{ marginTop: 0 }}>
                {statusMsg} {sidecar ? `(127.0.0.1:${sidecar.port})` : ""}
              </span>
            </div>

            <div className="partial-box">
              {partialTranscript ? (
                <>
                  <span style={{ opacity: 0.7, marginRight: 6 }}>
                    [{partialTranscript.audioSource}]
                  </span>
                  {partialTranscript.text}
                </>
              ) : (
                <span style={{ color: "#64748b" }}>
                  {isSessionActive
                    ? "Listening for live partial transcript..."
                    : "No live partial transcript."}
                </span>
              )}
            </div>

            {detectedQuestions.length > 0 && (
              <div className="questions-list">
                <div className="field-label">Detected Questions</div>
                {detectedQuestions.map((q) => (
                  <div key={q.id} className="question-item">
                    <div>
                      <div className="transcript-meta">
                        <span>{q.audioSource}</span>
                        <span>
                          {new Date(q.timestamp * 1000).toLocaleTimeString()}
                        </span>
                      </div>
                      <div>{q.text}</div>
                    </div>
                    <span className={`cat-badge cat-${q.category}`}>
                      {q.category}
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="transcript-list">
              <div className="field-label">Final Transcripts</div>
              {finalTranscripts.length === 0 ? (
                <div className="small-note">
                  No final transcripts yet. Start an authorized session to stream
                  real audio.
                </div>
              ) : (
                finalTranscripts.map((item) => (
                  <div key={item.id} className="transcript-item">
                    <div className="transcript-meta">
                      <span>{item.audioSource}</span>
                      <span>{item.provider}</span>
                      <span>
                        {new Date(item.timestamp * 1000).toLocaleTimeString()}
                      </span>
                      {typeof item.confidence === "number" && (
                        <span>{Math.round(item.confidence * 100)}% conf</span>
                      )}
                    </div>
                    <div>{item.text}</div>
                  </div>
                ))
              )}
            </div>

            {resources && (
              <div
                className="small-note"
                style={{
                  display: "flex",
                  gap: 6,
                  alignItems: "center",
                  marginTop: "auto",
                }}
              >
                <Activity size={12} /> RAM Free: {resources.available_ram_mb} MB |
                Budget: {resources.usable_budget_mb} MB | Tier:{" "}
                {resources.admission_tier} | WASAPI Endpoints: {devices.length}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
