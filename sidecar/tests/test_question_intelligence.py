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
        ("Describe a conflict you had with a teammate and how you resolved it.", QuestionCategory.BEHAVIORAL),
        ("What would you do if a production deployment failed on Friday?", QuestionCategory.BEHAVIORAL),
        ("Write a function to reverse a linked list and state its time complexity.", QuestionCategory.CODING),
        ("Write a function to reverse a string.", QuestionCategory.CODING),
        ("Implement binary search.", QuestionCategory.CODING),
        ("Can you implement a binary tree level-order traversal?", QuestionCategory.CODING),
        ("How would you design a distributed rate limiter?", QuestionCategory.SYSTEM_DESIGN),
        ("Describe your project architecture.", QuestionCategory.SYSTEM_DESIGN),
        ("What about scalability?", QuestionCategory.SYSTEM_DESIGN),
        ("Let's do a system design for a real-time chat service.", QuestionCategory.SYSTEM_DESIGN),
        ("What is the difference between a process and a thread?", QuestionCategory.TECHNICAL),
        ("Explain how TCP congestion control works.", QuestionCategory.TECHNICAL),
        ("Explain dependency injection.", QuestionCategory.TECHNICAL),
        ("Compare SQL and NoSQL.", QuestionCategory.TECHNICAL),
        ("Differentiate TCP and UDP.", QuestionCategory.TECHNICAL),
        ("Tell me about yourself and walk me through your background.", QuestionCategory.HR),
        ("Why do you want to join our engineering team?", QuestionCategory.HR),
        ("What are your salary expectations and notice period?", QuestionCategory.HR),
        ("What about the caching layer you mentioned earlier?", QuestionCategory.FOLLOW_UP),
        ("Could you elaborate on that trade-off?", QuestionCategory.FOLLOW_UP),
        ("Elaborate on that.", QuestionCategory.FOLLOW_UP),
        ("Give me an example.", QuestionCategory.FOLLOW_UP),
        ("Why did you choose MongoDB?", QuestionCategory.FOLLOW_UP),
        ("How would you improve it?", QuestionCategory.FOLLOW_UP),
        ("Sorry, I didn't catch that, could you repeat the question?", QuestionCategory.CLARIFICATION),
        ("Could you repeat that?", QuestionCategory.CLARIFICATION),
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


def test_classifier_context_aware_refinement() -> None:
    # Standalone short/pronoun question without context -> General
    assert QuestionClassifier.classify("How does that work?").category == QuestionCategory.TECHNICAL
    assert QuestionClassifier.classify("Why not?").category == QuestionCategory.GENERAL

    # With previous_category -> FollowUp
    res = QuestionClassifier.classify("Why not?", previous_category=QuestionCategory.TECHNICAL)
    assert res.category == QuestionCategory.FOLLOW_UP

    res2 = QuestionClassifier.classify("How does that work?", previous_category="SystemDesign")
    assert res2.category == QuestionCategory.FOLLOW_UP

    # With conversation_history -> SystemDesign handling vs Behavioral
    sd_history = [
        {"speaker": "interviewer", "text": "How would you design a URL shortener?"},
        {"speaker": "candidate", "text": "I would use a hash service with Redis caching."},
    ]
    res3 = QuestionClassifier.classify(
        "How would you handle a 10x traffic spike?",
        conversation_history=sd_history,
    )
    assert res3.category == QuestionCategory.SYSTEM_DESIGN

    res4 = QuestionClassifier.classify(
        "Any trade-offs?",
        conversation_history=sd_history,
    )
    assert res4.category == QuestionCategory.FOLLOW_UP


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
        "Explain overfitting in machine learning.",
        "Explain dependency injection",
        "Define polymorphism",
        "Compare SQL and NoSQL",
        "Differentiate TCP and UDP",
        "Discuss trade-offs of microservices",
        "Implement binary search",
        "Write a function to reverse a string",
        "Give me an example of polymorphism",
        "How would you design a cache",
    ):
        actionable, conf, kind = detector.is_actionable_question(text)
        assert actionable is True, f"Expected actionable for: {text}"
        assert conf >= 0.80
        assert kind == "interview_question"


def test_detector_stt_variants_indian_english_and_multi_question() -> None:
    detector = QuestionDetector()

    actionable_cases = [
        # Missing/incorrect STT punctuation and capitalization variations
        ("explain overfitting in machine learning", "interview_question"),
        ("EXPLAIN JWT AND K8S", "interview_question"),
        ("What is REST API?.", "interview_question"),
        ("Compare sql and nosql.?", "interview_question"),
        ("Define ML??", "interview_question"),
        # Indian English phrasing
        ("Kindly explain dependency injection.", "interview_question"),
        ("Please tell me about your recent project.", "interview_question"),
        ("What all technologies have you worked on?", "interview_question"),
        ("How do you go about debugging a memory leak?", "interview_question"),
        ("Could you please briefly explain CAP theorem", "interview_question"),
        # Follow-up prompts
        ("Elaborate on that", "follow_up"),
        ("What about scalability?", "follow_up"),
        ("Why did you choose MongoDB?", "follow_up"),
        ("How would you improve it?", "follow_up"),
        # Multiple questions / preamble + question
        ("Good morning! Explain overfitting in machine learning.", "interview_question"),
        ("Okay, got it. Also, how does TCP differ from UDP?", "interview_question"),
        ("Explain REST. Also, how would you version an API?", "interview_question"),
    ]
    for text, expected_kind in actionable_cases:
        actionable, conf, kind = detector.is_actionable_question(text)
        assert actionable is True, f"Expected actionable for: {text}"
        assert conf >= 0.80
        assert kind == expected_kind


def test_detector_ordinary_statements_not_false_positive() -> None:
    detector = QuestionDetector()

    for text in (
        "I went to the store.",
        "We use MongoDB in production.",
        "Our backend runs on K8s and FastAPI.",
        "I can explain that later.",
        "We should compare both options tomorrow.",
        "Let's implement a quick check later.",
    ):
        actionable, _, kind = detector.is_actionable_question(text)
        assert actionable is False, f"False positive on statement: {text}"
        assert kind == "statement"


def test_detector_incomplete_sentences_gated() -> None:
    detector = QuestionDetector()

    for fragment in (
        "Tell me about...",
        "So when you were working on the micro-",
        "How do you handle",
        "Tell me about",
        "Can you explain why and",
        "Let me think",
        "Explain",
        "Compare",
        "Differentiate",
        "Elaborate on",
        "How would you",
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
        "Explain overfitting in machine learning.",
        "Kindly explain REST vs GraphQL and how JWT works.",
        "We use MongoDB in production.",
    ]
    latencies_ms = []
    iterations = 1000
    for i in range(iterations):
        t0 = time.perf_counter()
        detector.is_actionable_question(samples[i % len(samples)])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    p95_ms = latencies_ms[int(0.95 * iterations)]
    avg_ms = sum(latencies_ms) / iterations
    assert avg_ms < 2.0, f"Average latency {avg_ms:.3f} ms exceeded 2.0 ms"
    assert p95_ms < 2.0, f"p95 latency {p95_ms:.3f} ms exceeded 2.0 ms"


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

    # Partial transcript correction (replaces corrected last word)
    assert acc.add_segment("Explain over fitting", "Interviewer", 2.0, is_final=False) is None
    done2 = acc.add_segment("Explain overfitting in machine learning.", "Interviewer", 2.3)
    assert done2 is not None
    assert done2.text == "Explain overfitting in machine learning."


def test_accumulator_imperative_prompts_without_question_mark() -> None:
    acc = UtteranceAccumulator()

    out1 = acc.add_segment("Compare SQL and NoSQL.", "Interviewer", 1.0)
    assert out1 is not None
    assert out1.completion_reason == CompletionReason.PUNCTUATION.value

    out2 = acc.add_segment("Explain overfitting in machine learning", "Interviewer", 2.0)
    assert out2 is not None
    assert out2.completion_reason == CompletionReason.SYNTAX.value

    out3 = acc.add_segment("Implement binary search.", "Interviewer", 3.0)
    assert out3 is not None
    assert out3.completion_reason == CompletionReason.PUNCTUATION.value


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
