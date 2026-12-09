import React, { useState } from "react";

export interface OnboardingModalProps {
  open: boolean;
  onClose: () => void;
}

const STEPS = [
  "1. Choose Cloud, Hybrid, or Offline mode on your Dashboard.",
  "2. Select your microphone or Windows WASAPI loopback audio source.",
  "3. Grant explicit audio consent before starting any live capture session.",
  "4. Enter your free-tier Deepgram (STT) and Groq (LLM) API keys under Providers.",
  "5. Optionally enable Cerebras or Gemini (opt-in required for personal data).",
  "6. Optionally import your resume & project docs in the Knowledge tab.",
  "7. Start a Practice Session and type or speak an interview question!",
];

export const OnboardingModal: React.FC<OnboardingModalProps> = ({ open, onClose }) => {
  const [step, setStep] = useState(0);
  if (!open) return null;

  return (
    <div className="modal-backdrop">
      <div className="modal-panel">
        <div className="section-header">
          <strong style={{ fontSize: 14 }}>First-Run Setup ({step + 1}/{STEPS.length})</strong>
          <button type="button" onClick={onClose}>
            Skip
          </button>
        </div>
        <p style={{ fontSize: 13, lineHeight: 1.5, margin: "10px 0" }}>{STEPS[step]}</p>
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 14 }}>
          <button
            type="button"
            disabled={step === 0}
            onClick={() => setStep((s) => Math.max(0, s - 1))}
          >
            Back
          </button>
          {step < STEPS.length - 1 ? (
            <button type="button" className="active" onClick={() => setStep((s) => s + 1)}>
              Next
            </button>
          ) : (
            <button type="button" className="active" onClick={onClose}>
              Finish
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
