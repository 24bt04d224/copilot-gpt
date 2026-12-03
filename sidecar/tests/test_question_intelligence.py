"""
Tests for Question Intelligence Foundation:
  - QuestionDetector (Tier 1 & Tier 2 local gating, <2 ms, zero LLM)
  - UtteranceAccumulator (per-speaker buffering, incomplete gating, dedup, bounds)
  - QuestionClassifier (8 categories)
  - Synthetic interview transcript end-to-end pipeline
"""

from __future__ import annotations

import time
import pytest

from app.classification import (
    AccumulatorConfig,
    CompletionReason,
    QuestionCategory,
    QuestionClassifier,
    QuestionDetector,
    UtteranceAccumulator,
)


# ---------------------------------------------------------------------------
# QuestionClassifier: all 8 categories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question,expected_category",
    [
        ("Tell me about a time you resolved a conflict with a teammate.", QuestionCategory.BEHAVIORAL),
        ("What would you do if a production deployment failed on Friday?", QuestionCategory.BEHAVIORAL),
        ("Write a function to reverse a linked list and state its time complexity.", QuestionCategory.CODING),
        ("Can you implement a binary tree level-order traversal?", QuestionCategory.CODING),
        ("How would you design a distributed rate limiter?", QuestionCategory.SYSTEM_DESIGN),
        ("Let's do a system design for a real-time chat service.", QuestionCategory.SYSTEM_DESIGN),
        ("What is the difference between a process and a thread?", QuestionCategory.TECHNICAL),
        ("Explain how TCP congestion control works.", QuestionCategory.TECHNICAL),
        ("Tell me about yourself and walk me through your background.", QuestionCategory.HR),
        ("What are your salary expectations and notice period?", QuestionCategory.HR),
        ("What about the caching layer you mentioned earlier?", QuestionCategory.FOLLOW_UP),
        ("Could you elaborate on that trade-off?", QuestionCategory.FOLLOW_UP),
        ("Sorry, I didn't catch that, could you repeat the question?", QuestionCategory.CLARIFICATION),
        ("What do you mean by eventual consistency here?", QuestionCategory.CLARIFICATION),
        ("Are you ready to get started?", QuestionCategory.GENERAL),
    ],
)
def test_classifier_all_eight_categories(
    question: str, expected_category: QuestionCategory
) -> None:
    result = QuestionClassifier.classify(question)
    assert result.category == expected_category
    assert 0.0 < result.confidence <= 1.0


def test_classifier_empty_and_none() -> None:
    assert QuestionClassifier.classify_or_none("") is None
    assert QuestionClassifier.classify_or_none(None) is None
    fallback = QuestionClassifier.classify("")
    assert fallback.category == QuestionCategory.GENERAL
    assert fallback.confidence == QuestionClassifier.DEFAULT_CONFIDENCE


# ---------------------------------------------------------------------------
# QuestionDetector: direct, implicit, follow-up, incomplete, small talk
# ---------------------------------------------------------------------------


def test_detector_direct_and_implicit_questions() -> None:
    detector = QuestionDetector()

    for text in (
        "What is the time complexity of quicksort?",
        "How do you handle database migrations without downtime?",
        "Tell me about yourself.",
        "Describe a challenging bug you fixed recently.",
        "Walk me through your deployment pipeline.",
        "Design a URL shortener service.",
        "Write a function to detect cycles in a graph.",
    ):
        actionable, conf, kind = detector.is_actionable_question(text)
        assert actionable is True, f"Expected actionable for: {text}"
        assert conf >= 0.80
        assert kind == "interview_question"


def test_detector_incomplete_sentences_gated() -> None:
    detector = QuestionDetector()

    for fragment in (
        "Tell me about...",
        "So when you were working on the micro-",
        "How do you handle",
        "Tell me about",
        "Can you explain why and",
        "Let me think",
    ):
        actionable, conf, kind = detector.is_actionable_question(fragment)
        assert actionable is False, f"Expected non-actionable incomplete for: {fragment}"
        assert kind == "incomplete"
        assert conf >= 0.80


def test_detector_small_talk_acknowledgments_and_fillers() -> None:
    detector = QuestionDetector()

    non_actionable = [
        ("Hello, good morning!", "small_talk"),
        ("Nice weather today, isn't it?", "small_talk"),
        ("Thank you so much for joining.", "small_talk"),
        ("Okay, got it.", "acknowledgment"),
        ("Makes sense.", "acknowledgment"),
        ("Great, that's very helpful.", "acknowledgment"),
        ("Moving on to the next section.", "statement"),
        ("um", "filler"),
        ("   ", "filler"),
    ]
    for text, expected_kind in non_actionable:
        actionable, _, kind = detector.is_actionable_question(text)
        assert actionable is False, f"Expected non-actionable for: {text}"
        assert kind == expected_kind


def test_detector_tier2_context_follow_up_and_acknowledgment() -> None:
    detector = QuestionDetector()
    history = [
        {"speaker": "interviewer", "text": "How did you scale your Redis cluster?"},
        {
            "speaker": "candidate",
            "text": "We partitioned keys using consistent hashing and added read replicas.",
        },
    ]

    # Ambiguous question with pronoun reference after candidate answer -> follow_up
    actionable, conf, kind = detector.is_actionable_question(
        "Did that cause any hot-key issues?", history
    )
    assert actionable is True
    assert kind == "follow_up"
    assert conf >= 0.80

    # Short ambiguous phrase after candidate answer -> acknowledgment
    actionable2, _, kind2 = detector.is_actionable_question("Fair point there.", history)
    assert actionable2 is False
    assert kind2 == "acknowledgment"


def test_detector_latency_under_2ms() -> None:
    detector = QuestionDetector()
    samples = [
        "Tell me about a time you disagreed with your manager.",
        "What about the latency under peak load?",
        "Okay, makes sense.",
        "And then we can...",
        "Design a distributed cache.",
    ]
    start = time.perf_counter()
    iterations = 1000
    for i in range(iterations):
        detector.is_actionable_question(samples[i % len(samples)])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    avg_ms = elapsed_ms / iterations
    assert avg_ms < 2.0, f"Average latency {avg_ms:.3f} ms exceeded 2.0 ms"


# ---------------------------------------------------------------------------
# UtteranceAccumulator: buffering, incomplete, dedup, bounds
# ---------------------------------------------------------------------------


def test_accumulator_buffers_incomplete_until_complete() -> None:
    acc = UtteranceAccumulator()

    # Incomplete fragments should buffer
    assert acc.add_segment("Tell me about", "Interviewer", 1.0) is None
    assert acc.add_segment("a time when you and", "Interviewer", 1.5) is None

    buf = acc.get_buffer("Interviewer")
    assert buf is not None
    assert buf.segment_count == 2

    # Completing segment emits full utterance
    done = acc.add_segment("your team missed a deadline?", "Interviewer", 2.0)
    assert done is not None
    assert done.text == "Tell me about a time when you and your team missed a deadline?"
    assert done.segment_count == 3
    assert done.completion_reason == CompletionReason.PUNCTUATION.value


def test_accumulator_deduplicates_repeated_and_overlapping_fragments() -> None:
    acc = UtteranceAccumulator()

    # Exact duplicate
    assert acc.add_segment("How would you", "Interviewer", 1.0) is None
    assert acc.add_segment("how would you", "Interviewer", 1.2) is None
    assert acc.get_buffer("Interviewer").segment_count == 1

    # Progressive expansion replaces previous segment
    assert acc.add_segment("How would you design", "Interviewer", 1.4) is None
    assert acc.get_buffer("Interviewer").text == "How would you design"

    # Overlapping suffix/prefix words
    done = acc.add_segment("you design a rate limiter?", "Interviewer", 1.8)
    assert done is not None
    assert done.text == "How would you design a rate limiter?"


def test_accumulator_speaker_change_and_bounded_buffer() -> None:
    cfg = AccumulatorConfig(max_characters=60, max_segments=5, max_speakers=2)
    acc = UtteranceAccumulator(cfg)

    # Speaker 1 starts an incomplete utterance
    assert acc.add_segment("Can you explain", "Interviewer", 1.0) is None
    # Speaker 2 starts speaking (incomplete) -> finalizes Speaker 1 immediately
    out = acc.add_segment("Sure, let me", "Candidate", 2.0)
    assert out is not None
    assert out.speaker == "Interviewer"
    assert out.completion_reason == CompletionReason.SPEAKER_CHANGE.value

    # If Speaker 2 finishes in one turn while Speaker 1 had a buffer, drain_completed() has Speaker 1
    acc.reset()
    assert acc.add_segment("What about", "Interviewer", 3.0) is None
    out2 = acc.add_segment("Sure, I can help with that.", "Candidate", 4.0)
    assert out2 is not None and out2.speaker == "Candidate"
    drained = acc.drain_completed()
    assert len(drained) == 1
    assert drained[0].speaker == "Interviewer"
    assert drained[0].completion_reason == CompletionReason.SPEAKER_CHANGE.value

    # Bounded characters test
    acc.reset()
    acc.add_segment("This is a fairly long incomplete segment without", "S1", 10.0)
    limited = acc.add_segment("any punctuation at all to exceed sixty chars", "S1", 11.0)
    assert limited is not None
    assert limited.completion_reason == CompletionReason.LIMIT.value
    assert limited.is_partial is True

    # Bounded speakers eviction
    acc.reset()
    acc.add_segment("Hi", "A", 1.0)
    acc.add_segment("Hi", "B", 2.0)
    acc.add_segment("Hi", "C", 3.0)
    assert len(acc.buffers) <= 2


# ---------------------------------------------------------------------------
# End-to-end synthetic interview transcript
# ---------------------------------------------------------------------------


def test_synthetic_interview_transcript_pipeline() -> None:
    acc = UtteranceAccumulator()
    detector = QuestionDetector()

    transcript = [
        ("Interviewer", 0.5, "Good morning, nice to meet you!"),
        ("Candidate", 2.0, "Thanks, great to meet you too."),
        ("Interviewer", 4.0, "Okay, let's get started."),
        ("Interviewer", 6.0, "Tell me about"),
        ("Interviewer", 6.5, "Tell me about a time you"),
        ("Interviewer", 7.2, "time you resolved a production outage?"),
        ("Candidate", 12.0, "At my previous company we had a Redis failover issue."),
        ("Interviewer", 18.0, "Makes sense."),
        ("Interviewer", 19.5, "What about the monitoring alerts?"),
        ("Interviewer", 24.0, "How would you design a notification service?"),
    ]

    detected_questions = []
    history = []

    for speaker, ts, text in transcript:
        uttr = acc.add_segment(text, speaker, ts)
        if uttr is None:
            continue
        for item in [uttr, *acc.drain_completed()]:
            if item.speaker == "Interviewer":
                actionable, _, kind = detector.is_actionable_question(item.text, history)
                if actionable:
                    cat = QuestionClassifier.classify(item.text).category
                    detected_questions.append((item.text, kind, cat))
            history.append({"speaker": item.speaker.lower(), "text": item.text})

    # Small talk ("Good morning..."), statement ("Okay, let's get started."),
    # and acknowledgment ("Makes sense.") must be filtered out.
    assert len(detected_questions) == 3
    assert detected_questions[0][2] == QuestionCategory.BEHAVIORAL
    assert detected_questions[1][1] == "follow_up"
    assert detected_questions[1][2] == QuestionCategory.FOLLOW_UP
    assert detected_questions[2][2] == QuestionCategory.SYSTEM_DESIGN
