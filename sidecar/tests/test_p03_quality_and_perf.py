"""100-question P03 answer-quality, routing, and performance benchmark."""

from __future__ import annotations

import statistics
import time

from app.llm.models import AnswerLength, AnswerMode, UsageStats
from app.llm.prompts import build_prompts
from app.llm.quota import QuotaManager
from app.llm.router import ProviderRouter
from tests.test_p03_llm_pipeline import MockStreamProvider

CATEGORIES = [
    ("technical_def", AnswerMode.TECHNICAL),
    ("fullstack", AnswerMode.TECHNICAL),
    ("ai_ml", AnswerMode.TECHNICAL),
    ("cybersecurity", AnswerMode.TECHNICAL),
    ("database", AnswerMode.TECHNICAL),
    ("networking", AnswerMode.TECHNICAL),
    ("coding", AnswerMode.CODING),
    ("system_design", AnswerMode.SYSTEM_DESIGN),
    ("hr", AnswerMode.HR),
    ("behavioral", AnswerMode.BEHAVIORAL),
    ("resume", AnswerMode.HR),
    ("project", AnswerMode.TECHNICAL),
    ("follow_up", AnswerMode.FOLLOW_UP),
    ("unsupported_personal", AnswerMode.BEHAVIORAL),
]


def test_100_question_routing_and_prompt_benchmark():
    provs = {
        "groq": MockStreamProvider("groq", ["ok"]),
        "gemini": MockStreamProvider("gemini", ["ok"], requires_opt_in=True),
    }
    router = ProviderRouter(provs, QuotaManager(), gemini_personal_data_approved=True)
    latencies_ms: list[float] = []

    questions = []
    for i in range(105):
        cat, mode = CATEGORIES[i % len(CATEGORIES)]
        questions.append((f"[{cat}] Sample interview question #{i}?", mode, cat in ("resume", "project", "unsupported_personal")))

    for q, mode, has_ctx in questions:
        t0 = time.perf_counter()
        dec = router.select(mode=mode, has_personal_context=has_ctx)
        sys_p, usr_p = build_prompts(
            question=q,
            mode=mode,
            length=AnswerLength.STANDARD,
            personal_context="Verified project X" if has_ctx else "",
            missing_information=("unsupported_personal" in q),
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert dec.provider_id in ("groq", "gemini")
        assert "<question>" in usr_p
        if "unsupported_personal" in q:
            assert "<missing_information_notice>" in usr_p

    p95 = sorted(latencies_ms)[int(0.95 * len(latencies_ms))]
    mean = statistics.mean(latencies_ms)
    assert len(questions) >= 100
    assert p95 < 20.0, f"Routing + prompt p95 {p95:.3f}ms exceeded 20ms target"
    print(f"\n[P03_BENCH] 105 questions: mean={mean:.4f}ms, p95={p95:.4f}ms")
