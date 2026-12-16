"""P07 release-readiness regression tests (coding prompt detection & portable runtime paths)."""

from __future__ import annotations

from pathlib import Path

from app.classification import QuestionDetector, UtteranceAccumulator
from app.runtime_paths import get_default_db_path, get_default_fastembed_cache, get_default_silero_path


def test_coding_write_prompts_with_language_qualifier_detected():
    d = QuestionDetector()
    acc = UtteranceAccumulator()
    for prompt in [
        "Write a Python function to reverse a string.",
        "Write a SQL query to find duplicate rows.",
        "Write an async recursive function to traverse a tree.",
    ]:
        ok, conf, dtype = d.is_actionable_question(prompt)
        assert ok is True, f"Expected detection for {prompt!r}, got {ok} ({conf}, {dtype})"
        uttr = acc.add_segment(prompt, speaker="interviewer", timestamp=1.0, is_final=True)
        assert uttr is not None
        acc.reset()


def test_runtime_paths_honor_env_overrides_without_dev_paths(monkeypatch, tmp_path: Path):
    custom_data = tmp_path / "UserData"
    custom_db = tmp_path / "UserData" / "kb.db"
    custom_models = tmp_path / "Models" / "fastembed"
    custom_silero = tmp_path / "Models" / "silero_vad.onnx"

    monkeypatch.setenv("P00_DATA_DIR", str(custom_data))
    monkeypatch.setenv("P02_KNOWLEDGE_DB_PATH", str(custom_db))
    monkeypatch.setenv("P02_EMBEDDING_CACHE_DIR", str(custom_models))
    monkeypatch.setenv("SILERO_MODEL_PATH", str(custom_silero))

    assert get_default_db_path() == custom_db
    assert get_default_fastembed_cache() == custom_models
    assert get_default_silero_path() == custom_silero


def test_unstable_partial_replaced_by_corrected_final_without_concatenation():
    acc = UtteranceAccumulator()
    d = QuestionDetector()
    assert acc.add_segment("Explain dependent", speaker="interviewer", timestamp=1.0, is_final=False) is None
    uttr = acc.add_segment(
        "Explain dependency injection in simple terms.",
        speaker="interviewer",
        timestamp=1.3,
        is_final=True,
    )
    assert uttr is not None
    assert uttr.text == "Explain dependency injection in simple terms."

    # Stale short fragment before >soft_timeout_ms pause must not poison next question
    assert acc.add_segment("Right.", speaker="interviewer", timestamp=2.0, is_final=True) is None
    uttr2 = acc.add_segment(
        "Write a Python function to check if a number is prime.",
        speaker="interviewer",
        timestamp=6.0,
        is_final=True,
    )
    assert uttr2 is not None
    assert uttr2.text == "Write a Python function to check if a number is prime."
    ok, _, _ = d.is_actionable_question(uttr2.text)
    assert ok is True

    # Partial without punctuation followed by final with terminal punctuation preserves '?' / '.'
    assert acc.add_segment("How does TCP work", speaker="interviewer", timestamp=10.0, is_final=False) is None
    uttr3 = acc.add_segment("How does TCP work?", speaker="interviewer", timestamp=10.3, is_final=True)
    assert uttr3 is not None
    assert uttr3.text == "How does TCP work?"
