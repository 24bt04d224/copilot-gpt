import React, { useState } from "react";

export interface DashboardPanelProps {
  operatingMode: "cloud" | "hybrid" | "offline";
  onChangeMode: (mode: "cloud" | "hybrid" | "offline") => void;
  onQuickStart: () => void;
  onOpenOnboarding: () => void;
  sidecarReady: boolean;
  consentGranted: boolean;
  offlineReady: boolean;
  availableRamMb?: number;
  configuredCount: number;
  knowledgeDocsCount?: number;
}

export const DashboardPanel: React.FC<DashboardPanelProps> = ({
  operatingMode,
  onChangeMode,
  onQuickStart,
  onOpenOnboarding,
  sidecarReady,
  consentGranted,
  offlineReady,
  availableRamMb,
  configuredCount,
  knowledgeDocsCount = 0,
}) => {
  const [showDiagnostics, setShowDiagnostics] = useState(false);

  return (
    <section className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="section-header">
        <div>
          <strong style={{ fontSize: 14 }}>Workspace Readiness</strong>
          <div className="small-note">
            Local-first interview preparation &amp; authorized live assistance
          </div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" onClick={onOpenOnboarding}>
            Setup Guide
          </button>
          <button type="button" className="active" onClick={onQuickStart}>
            Quick Start Practice
          </button>
        </div>
      </div>

      <div className="grid-cards">
        <div className="subcard">
          <div className="field-label">Backend Sidecar</div>
          <div style={{ marginTop: 4, fontSize: 13, fontWeight: 600 }}>
            {sidecarReady ? "Connected (127.0.0.1)" : "Starting..."}
          </div>
        </div>

        <div className="subcard">
          <div className="field-label">Audio &amp; Privacy</div>
          <div style={{ marginTop: 4, fontSize: 13, fontWeight: 600 }}>
            {consentGranted ? "Consent Authorized" : "Consent Required"}
          </div>
        </div>

        <div className="subcard">
          <div className="field-label">Providers &amp; Knowledge</div>
          <div style={{ marginTop: 4, fontSize: 13, fontWeight: 600 }}>
            {configuredCount} key(s) · {knowledgeDocsCount} doc(s)
          </div>
        </div>

        <div className="subcard">
          <div className="field-label">Operating Mode</div>
          <div style={{ display: "flex", gap: 4, marginTop: 4 }}>
            {(["cloud", "hybrid", "offline"] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={operatingMode === m ? "active" : ""}
                style={{ padding: "3px 7px", textTransform: "capitalize" }}
                onClick={() => onChangeMode(m)}
              >
                {m}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div>
        <button type="button" onClick={() => setShowDiagnostics((v) => !v)}>
          {showDiagnostics ? "Hide Resource Diagnostics" : "Show Resource Diagnostics"}
        </button>
        {showDiagnostics && (
          <div className="subcard" style={{ marginTop: 6 }}>
            <div className="small-note">
              Free RAM: {typeof availableRamMb === "number" ? `${(availableRamMb / 1024).toFixed(2)} GB` : "Checking..."} |
              Offline AI Status: {offlineReady ? "Models Ready" : "Models Not Installed (Cloud/Hybrid Ready)"}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
