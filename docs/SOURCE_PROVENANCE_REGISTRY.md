# Source Provenance Registry

This registry tracks the origin, license, and adaptation status of all code and reference patterns in `ai-interview-copilot`, distinguishing **directly reused**, **adapted**, **independently implemented**, and **external library** components.

## 1. Classification Summary

| Category | Description | Examples |
| :--- | :--- | :--- |
| **Directly Reused** | Verbatim upstream files preserved without functional modification | `licenses/*-LICENSE.txt`, `licenses/DeepInterview-NOTICE.txt` |
| **Adapted** | Ported across languages/runtimes or modified for sidecar architecture with attribution | `sidecar/app/security/ssrf.py`, `sidecar/app/prompts/coach_rules.py` |
| **Independently Implemented** | Original code written for `ai-interview-copilot` (may be informed by architectural patterns) | `sidecar/app/main.py`, `sidecar/app/auth.py`, `sidecar/app/audio/*`, `sidecar/app/stt/*`, `sidecar/app/system/*`, `src-tauri/*`, `src/*` |
| **External Library** | Unmodified third-party packages installed via `pip` / `npm` / `cargo` | FastAPI, Uvicorn, NumPy, ONNX Runtime, `sqlite-vec`, PyAV, `httpx`, `pytest`, Tauri, React |

---

## 2. Adapted Components (Implemented in P01-C)

### 2.1 SSRF IP-Blocklist & URL Validator
- **Target**: `sidecar/app/security/ssrf.py` (`is_blocked_ip`, `validate_external_url`, `SSRFError`)
- **Upstream Source**: `ukez15-interview-copilot` (`4a80d84`, MIT) — `src/backend/src/InterviewCopilot.Infrastructure/Web/BlockedAddresses.cs`
- **Adaptation Notes**:
  - Ported C# `BlockedAddresses.IsBlocked` byte-level IPv4/IPv6 checks to Python `ipaddress` + packed byte inspection.
  - Preserves all blocked IPv4 ranges (`0.0.0.0/8`, `10.0.0.0/8`, `100.64.0.0/10` CGNAT, `127.0.0.0/8` loopback, `169.254.0.0/16` link-local, `172.16.0.0/12`, `192.0.0.0/24`, `192.168.0.0/16`, `198.18.0.0/15`, `224.0.0.0/4` multicast, `240.0.0.0/4` reserved) and IPv6 ranges (`fc00::/7` ULA, `fe80::/10` link-local, `ff00::/8` multicast, `::/96` unspecified/loopback, IPv4-mapped `::ffff:0:0/96`, NAT64 `64:ff9b::/96`, 6to4 `2002::/16`).
  - Added `validate_external_url(url, resolve_dns=False)` enforcing `http`/`https` schemes, rejecting embedded credentials and `localhost` hostnames, checking literal IPs, and optionally resolving DNS with fail-closed validation.

### 2.2 Grounded Coaching Prompt Templates
- **Target**: `sidecar/app/prompts/coach_rules.py` (`COACH_RULES`, `INTERVIEWERS`, `DocText`, `DeliverySignals`, `build_system_prompt`, `format_document`, `format_delivery`, `directive`)
- **Upstream Source**: `interview-prep-coach` (`41433f8`, Apache-2.0) — `lib/prompts.ts`
- **Adaptation Notes**:
  - Ported TypeScript prompt builders and dataclasses to Python `dataclasses` and typed functions, prepared for P03 without making any live LLM calls.
  - Preserves spoken-first constraints (no markdown/bullets/lists, one question per turn), delivery-signal coaching, strict groundedness rules (no invented employers, metrics, projects, or technologies; exact project names; `"Try saying it something like this:"` practice lead-in), and all 6 interviewer personas (`recruiter`, `hiring-manager`, `technical`, `behavioral`, `vc`, `executive`).

---

## 3. Documented Upstream Patterns for Upcoming Phases (Not Yet Implemented)

### 3.1 P02 Readiness — `MeetingCopilot` (`a756ec2`, Apache-2.0)
- **Files Inspected**:
  - `electron/rag/chunker.ts`: `chunkHash`, `normalizeText`, `chunkDocument`
  - `electron/rag/retrieval.ts`: `lexicalSearch`, `denseSearch`, `fuseAndPack`
- **Key Patterns for P02**:
  - **`chunkHash(text)`**: Normalizes CRLF/CR to LF, trims trailing line whitespace, collapses 3+ newlines to `\n\n`, and computes a deterministic SHA-256 hex digest for deduplication and incremental re-indexing.
  - **`lexicalSearch(query, chunks, limit, scope)`**: NFKC-normalizes and lowercases text; extracts Latin/alphanumeric tokens (`[a-z0-9][a-z0-9_.+#/-]*`) alongside CJK character bigrams; caches per-chunk term frequencies; weights longer tokens (`len > 2` -> `2`, else `1`) capped by `min(queryCount, count)`; supports path-prefix `scope` filtering and deterministic tie-breaking by `chunk.id`.
  - **`fuseAndPack(...)`**: Combines lexical and dense candidates while enforcing a character budget (`RAG_CONTEXT_CHAR_BUDGET`) and Jaccard similarity deduplication.

### 3.2 P02 Readiness — `DeepInterview` (`bd6d136`, Apache-2.0)
- **Files Inspected**:
  - `services/lightrag/src/lightrag_service/backend.py`: `NaiveRAG`, `_chunk_text`, `_tokenize`, `_Chunk`
- **Key Patterns for P02**:
  - **`_chunk_text(text, size=500)`**: Deterministic whitespace-boundary chunking (~500 chars) that avoids mid-word splits when whitespace exists in the second half of the window.
  - **`NaiveRAG`**: Per-`user_id` isolated in-memory store with deterministic length-normalized token-overlap TF scoring (`hit / total`) and stable `(-score, index)` sorting, returning `(answer, citations)` with bounded `SNIPPET_CHARS = 240` excerpts. Useful as a zero-dependency offline baseline alongside `sqlite-vec` in P02.

### 3.3 P03 Readiness — `ericwang915-interview-copilot` (`81528e2`, MIT)
- **Files Inspected**:
  - `src/main/openaiCompat.js`: `deltaFromSSEData`, `generateAnswerStream`
  - `src/main/gemini.js`: `generateAnswerStream`
- **Key Patterns for P03**:
  - **`deltaFromSSEData(payload)`**: Safely parses OpenAI-compatible SSE `data:` JSON payloads; returns `""` for empty payloads, `[DONE]` sentinels, malformed/partial JSON, or non-string `choices[0].delta.content`; intentionally ignores `reasoning_content` so chain-of-thought tokens do not leak into live interview answers.
  - **`generateAnswerStream(...)`**: Line-buffered `ReadableStream` SSE parser (`\n` framing with trailing buffer flush) supporting `AbortSignal` cancellation, `onStart` / `onChunk` callbacks, and Gemini `thinkingConfig: { thinkingBudget: 0 }` with automatic HTTP 400 fallback for models that reject `thinkingConfig`.

---

## 4. Architectural Reference & Independently Implemented Code

- **`live_interview_agent` (`772ba4e`, MIT)**: Inspected for desktop + Python sidecar architecture, Silero VAD ONNX packaging, and latency benchmarking methodology. No source code was copied; `sidecar/app/main.py`, `sidecar/app/auth.py`, `sidecar/app/audio/capture.py`, `sidecar/app/audio/dsp.py`, `sidecar/app/stt/router.py`, and `sidecar/app/system/resources.py` were independently implemented in P01-B.
- **External Libraries**: Managed via `sidecar/requirements.txt`, `package.json`, and `src-tauri/Cargo.toml` under their respective open-source licenses.
