# Third-Party Notices

This repository incorporates or adapts code and design patterns from the following open-source projects. Exact upstream license and notice files are preserved in the [`licenses/`](./licenses/) directory.

## Approved Upstream Reference Repositories

| Project | Commit | License | License / Notice File | Usage in This Project |
| :--- | :--- | :--- | :--- | :--- |
| `live_interview_agent` | `772ba4e` | MIT | [`licenses/live_interview_agent-LICENSE.txt`](./licenses/live_interview_agent-LICENSE.txt) | Architectural reference only (sidecar + Silero VAD + latency benchmarking) |
| `ukez15-interview-copilot` | `4a80d84` | MIT | [`licenses/ukez15-interview-copilot-LICENSE.txt`](./licenses/ukez15-interview-copilot-LICENSE.txt) | Adapted SSRF IP-blocklist (`BlockedAddresses.cs` -> `sidecar/app/security/ssrf.py`) |
| `ericwang915-interview-copilot` | `81528e2` | MIT | [`licenses/ericwang915-interview-copilot-LICENSE.txt`](./licenses/ericwang915-interview-copilot-LICENSE.txt) | Documented SSE streaming patterns (`deltaFromSSEData`, `generateAnswerStream`) for P03 |
| `MeetingCopilot` | `a756ec2` | Apache-2.0 | [`licenses/MeetingCopilot-LICENSE.txt`](./licenses/MeetingCopilot-LICENSE.txt) | Documented RAG chunking & lexical retrieval (`chunkHash`, `lexicalSearch`) for P02 |
| `DeepInterview` | `bd6d136` | Apache-2.0 | [`licenses/DeepInterview-LICENSE.txt`](./licenses/DeepInterview-LICENSE.txt)<br>[`licenses/DeepInterview-NOTICE.txt`](./licenses/DeepInterview-NOTICE.txt) | Documented deterministic in-memory RAG (`NaiveRAG`, `_chunk_text`) for P02 |
| `interview-prep-coach` | `41433f8` | Apache-2.0 | [`licenses/interview-prep-coach-LICENSE.txt`](./licenses/interview-prep-coach-LICENSE.txt) | Adapted coaching & groundedness prompt templates (`lib/prompts.ts` -> `sidecar/app/prompts/coach_rules.py`) |

## Apache-2.0 Notice Preservation

Per Apache License 2.0 Section 4(d), the contents of `DeepInterview/NOTICE` are reproduced below and preserved in [`licenses/DeepInterview-NOTICE.txt`](./licenses/DeepInterview-NOTICE.txt):

```text
DeepInterview
Copyright 2026 Pham Van Ngoan and the DeepInterview contributors
```
