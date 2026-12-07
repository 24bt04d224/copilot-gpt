import React from "react";

interface ProviderCard {
  id: string;
  name: string;
  purpose: string;
  docsUrl: string;
  optInRequired?: boolean;
}

const PROVIDERS: ProviderCard[] = [
  { id: "deepgram", name: "Deepgram", purpose: "Streaming Speech-to-Text", docsUrl: "https://console.deepgram.com/" },
  { id: "assemblyai", name: "AssemblyAI", purpose: "Streaming Speech-to-Text (Backup)", docsUrl: "https://www.assemblyai.com/app/" },
  { id: "groq", name: "Groq", purpose: "Primary Fast Answer Generation", docsUrl: "https://console.groq.com/keys" },
  { id: "cerebras", name: "Cerebras", purpose: "Alternative Fast Inference", docsUrl: "https://cloud.cerebras.ai/", optInRequired: true },
  { id: "gemini", name: "Google Gemini", purpose: "Complex Reasoning & System Design", docsUrl: "https://aistudio.google.com/apikey", optInRequired: true },
  { id: "offline_llm", name: "Offline Local LLM", purpose: "Localhost Ollama / llama.cpp", docsUrl: "https://ollama.com/" },
];

export const ProvidersPanel: React.FC = () => {
  return (
    <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-5 text-slate-100">
      <div>
        <h2 className="text-base font-semibold text-white">AI &amp; Speech Providers</h2>
        <p className="text-xs text-slate-400">
          Credentials are stored in Windows Credential Manager and never exposed to the UI.
        </p>
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {PROVIDERS.map((p) => (
          <div key={p.id} className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-medium text-white">
                {p.name}
                {p.optInRequired && (
                  <span className="rounded bg-amber-950 px-1.5 py-0.5 text-[10px] text-amber-300">Opt-in</span>
                )}
              </div>
              <div className="text-xs text-slate-400">{p.purpose}</div>
            </div>
            <a
              href={p.docsUrl}
              target="_blank"
              rel="noreferrer"
              className="rounded border border-slate-700 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800"
            >
              Get Key
            </a>
          </div>
        ))}
      </div>
    </section>
  );
};
