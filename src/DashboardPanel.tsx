import React from "react";

export interface DashboardPanelProps {
  operatingMode: "cloud" | "hybrid" | "offline";
  onChangeMode: (mode: "cloud" | "hybrid" | "offline") => void;
  onQuickStart: () => void;
  sidecarReady: boolean;
  consentGranted: boolean;
  offlineReady: boolean;
  availableRamMb?: number;
}

export const DashboardPanel: React.FC<DashboardPanelProps> = ({
  operatingMode,
  onChangeMode,
  onQuickStart,
  sidecarReady,
  consentGranted,
  offlineReady,
  availableRamMb,
}) => {
  return (
    <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5 text-slate-100">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-white">Workspace Readiness</h2>
          <p className="text-xs text-slate-400">
            Local-first interview preparation &amp; authorized live assistance
          </p>
        </div>
        <button
          type="button"
          onClick={onQuickStart}
          className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500"
        >
          Quick Start Practice
        </button>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Backend Sidecar</div>
          <div className="mt-1 text-sm font-medium text-slate-100">
            {sidecarReady ? "Connected (127.0.0.1)" : "Starting..."}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Audio Consent</div>
          <div className="mt-1 text-sm font-medium text-slate-100">
            {consentGranted ? "Authorized" : "Not Granted"}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Operating Mode</div>
          <div className="mt-1 flex gap-1">
            {(["cloud", "hybrid", "offline"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => onChangeMode(m)}
                className={`rounded px-2 py-0.5 text-xs capitalize ${
                  operatingMode === m
                    ? "bg-sky-600 text-white"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Resource Budget</div>
          <div className="mt-1 text-sm font-medium text-slate-100">
            {typeof availableRamMb === "number" ? `${(availableRamMb / 1024).toFixed(2)} GB RAM free` : "Checking..."}
            {" · "}
            <span className="text-xs text-slate-400">{offlineReady ? "Offline Ready" : "Cloud/Hybrid"}</span>
          </div>
        </div>
      </div>
    </section>
  );
};
