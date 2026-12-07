import React, { useState } from "react";

export interface OnboardingModalProps {
  open: boolean;
  onClose: () => void;
}

const STEPS = [
  "1. Choose Practice or Authorized Live mode.",
  "2. Select your microphone or system audio source.",
  "3. Review local-first privacy & explicit audio consent.",
  "4. Select Groq, Cerebras, Gemini, or Offline mode.",
  "5. Configure API credentials in Windows Credential Manager (optional).",
  "6. Import your resume or project docs in Knowledge (optional).",
  "7. Start your first practice session.",
];

export const OnboardingModal: React.FC<OnboardingModalProps> = ({ open, onClose }) => {
  const [step, setStep] = useState(0);
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-5 text-slate-100 shadow-2xl">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white">First-Run Setup ({step + 1}/{STEPS.length})</h3>
          <button type="button" onClick={onClose} className="text-xs text-slate-400 hover:text-white">
            Skip
          </button>
        </div>
        <p className="mt-3 text-sm text-slate-200">{STEPS[step]}</p>
        <div className="mt-5 flex justify-between">
          <button
            type="button"
            disabled={step === 0}
            onClick={() => setStep((s) => Math.max(0, s - 1))}
            className="rounded border border-slate-700 px-3 py-1 text-xs disabled:opacity-40"
          >
            Back
          </button>
          {step < STEPS.length - 1 ? (
            <button
              type="button"
              onClick={() => setStep((s) => s + 1)}
              className="rounded bg-sky-600 px-3 py-1 text-xs font-medium text-white"
            >
              Next
            </button>
          ) : (
            <button
              type="button"
              onClick={onClose}
              className="rounded bg-emerald-600 px-3 py-1 text-xs font-medium text-white"
            >
              Finish
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
