"""
Question Classifier - 8-Category Deterministic Interview Question Classifier.

Ported and refined from:
  - ukez15-interview-copilot (commit 4a80d84, MIT License)
    src/backend/src/InterviewCopilot.Application/Copilot/QuestionClassifier.cs

Classifies interview questions into 8 categories with zero LLM calls (<1 ms):
  1. Behavioral
  2. Coding
  3. SystemDesign
  4. Technical
  5. HR
  6. FollowUp
  7. Clarification
  8. General
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Mapping, Optional, Pattern, Sequence, Tuple


class QuestionCategory(str, Enum):
    """Eight canonical interview question categories."""

    BEHAVIORAL = "Behavioral"
    CODING = "Coding"
    SYSTEM_DESIGN = "SystemDesign"
    TECHNICAL = "Technical"
    HR = "HR"
    FOLLOW_UP = "FollowUp"
    CLARIFICATION = "Clarification"
    GENERAL = "General"


@dataclass(frozen=True)
class QuestionClassification:
    """Result of deterministic question classification."""

    category: QuestionCategory
    confidence: float
    matched_phrase: Optional[str] = None


class QuestionClassifier:
    """
    Fast, ordered keyword/phrase classifier for the 8 interview question types.

    Order matters: more specific rules (Clarification, FollowUp, SystemDesign,
    Coding, Behavioral, HR) are evaluated before broader Technical patterns,
    falling back to General when no specific rule matches.
    """

    STRONG_MATCH: float = 0.90
    WEAK_MATCH: float = 0.65
    DEFAULT_CONFIDENCE: float = 0.50

    # Ordered from most specific to most general.
    _RULES: Tuple[Tuple[QuestionCategory, float, Tuple[str, ...]], ...] = (
        (
            QuestionCategory.CLARIFICATION,
            STRONG_MATCH,
            (
                "what do you mean",
                "could you repeat",
                "can you repeat",
                "repeat that",
                "repeat the question",
                "didn't catch",
                "didnt catch",
                "didn't hear",
                "didnt hear",
                "didn't understand",
                "didnt understand",
                "can you rephrase",
                "could you rephrase",
                "can you clarify",
                "could you clarify",
                "what was the question",
                "say that again",
                "come again",
            ),
        ),
        (
            QuestionCategory.BEHAVIORAL,
            STRONG_MATCH,
            (
                "tell me about a time",
                "describe a time",
                "give me an example of a time",
                "give an example of a time",
                "give an example of when",
                "share a situation where",
                "a time when you",
                "conflict with",
                "describe a conflict",
                "handle a conflict",
                "disagreement with",
                "biggest failure",
                "challenging situation",
                "difficult teammate",
                "missed a deadline",
                "what would you do if",
                "how would you handle",
                "imagine that",
                "suppose you",
                "worked under pressure",
            ),
        ),
        (
            QuestionCategory.HR,
            STRONG_MATCH,
            (
                "tell me about yourself",
                "introduce yourself",
                "walk me through your background",
                "walk me through your resume",
                "why do you want to work",
                "why do you want to join",
                "why are you interested in",
                "why this company",
                "why are you leaving",
                "salary expectation",
                "expected salary",
                "compensation",
                "notice period",
                "where do you see yourself",
                "strengths and weaknesses",
                "greatest strength",
                "greatest weakness",
                "work authorization",
                "relocate",
                "relocating",
                "hybrid",
                "remote",
                "on-site",
                "onsite",
                "work from office",
                "joining",
                "join our",
                "career goals",
                "culture fit",
                "company culture",
                "team culture",
                "availability",
                "available to start",
                "ctc",
            ),
        ),
        (
            QuestionCategory.SYSTEM_DESIGN,
            STRONG_MATCH,
            (
                "design a",
                "design an",
                "how would you design",
                "architect a",
                "architect an",
                "how would you scale",
                "system design",
                "high-level architecture",
                "high level architecture",
                "project architecture",
                "system architecture",
                "distributed system",
                "data model for",
                "scalability",
                "high availability",
                "fault tolerance",
                "load balancing",
                "load balancer",
                "database sharding",
                "rate limiter",
                "url shortener",
                "message queue",
                "event-driven architecture",
            ),
        ),
        (
            QuestionCategory.FOLLOW_UP,
            STRONG_MATCH,
            (
                "what about",
                "and what about",
                "can you elaborate",
                "could you elaborate",
                "elaborate on",
                "tell me more",
                "what else",
                "anything else",
                "how about",
                "what happened next",
                "following up on",
                "follow up on",
                "give me an example",
                "give an example",
                "why did you choose",
                "why did you use",
                "why did you pick",
                "how would you improve",
                "how would you optimize it",
                "how would you test it",
            ),
        ),
        (
            QuestionCategory.CODING,
            STRONG_MATCH,
            (
                "write a function",
                "write code",
                "write a method",
                "write a class",
                "write a program",
                "write a query",
                "write a script",
                "write an algorithm",
                "implement a",
                "implement an",
                "implement ",
                "time complexity",
                "space complexity",
                "reverse a",
                "algorithm to",
                "big o",
                "binary tree",
                "binary search",
                "linked list",
                "dynamic programming",
                "sort an array",
                "hash map",
                "hashmap",
                "two pointers",
                "sliding window",
                "lru cache",
                "breadth-first",
                "depth-first",
                "palindrome",
                "anagram",
                "merge sort",
                "quicksort",
                "leetcode",
                "given an array",
                "given a list",
                "given a string",
                "given a tree",
                "given a graph",
                "given a matrix",
                "kth largest",
                "kth smallest",
                "unsorted stream",
            ),
        ),
        (
            QuestionCategory.TECHNICAL,
            WEAK_MATCH,
            (
                "your experience with",
                "have you worked with",
                "have you used",
                "in your last role",
                "in your previous role",
                "how do you approach",
                "how would you approach",
                "how do you go about",
                "what is your approach",
                "what's your process",
                "what is",
                "what are",
                "what's the difference",
                "difference between",
                "explain how",
                "explain what",
                "explain why",
                "explain ",
                "define ",
                "compare ",
                "differentiate ",
                "discuss ",
                "how does",
                "how do ",
                "walk me through",
                "trade-off",
                "tradeoff",
                "trade off",
            ),
        ),
    )

    _PRONOUN_RE: Pattern[str] = re.compile(
        r"\b(?:that|this|it|those|these|them)\b", re.IGNORECASE
    )
    _SHORT_FOLLOWUP_RE: Pattern[str] = re.compile(
        r"^(?:why|why not|how so|and then|what are the edge cases|any trade-offs|any tradeoffs)\s*\??$",
        re.IGNORECASE,
    )
    _SYSTEM_DESIGN_HANDLING_RE: Pattern[str] = re.compile(
        r"\b(?:traffic|load|spike|latency|outage|failover|failure|nodes?|shards?|replicas?|throughput|scale)\b",
        re.IGNORECASE,
    )

    @classmethod
    def classify(
        cls,
        question: Optional[str],
        conversation_history: Optional[Sequence[Mapping[str, str]]] = None,
        previous_category: Optional[QuestionCategory | str] = None,
    ) -> QuestionClassification:
        """
        Classify a question into one of the 8 QuestionCategory values.

        Optionally uses `conversation_history` or `previous_category` to refine
        ambiguous follow-ups and context-dependent questions.
        Always returns a QuestionClassification (falling back to General).
        """
        matched = cls.classify_or_none(
            question,
            conversation_history=conversation_history,
            previous_category=previous_category,
        )
        if matched is not None:
            return matched
        return QuestionClassification(
            category=QuestionCategory.GENERAL,
            confidence=cls.DEFAULT_CONFIDENCE,
            matched_phrase=None,
        )

    @classmethod
    def classify_or_none(
        cls,
        question: Optional[str],
        conversation_history: Optional[Sequence[Mapping[str, str]]] = None,
        previous_category: Optional[QuestionCategory | str] = None,
    ) -> Optional[QuestionClassification]:
        """
        Classify a question using ordered phrase rules and optional context,
        or return None if no specific rule matches.
        """
        if not question or not question.strip():
            return None

        lower = " ".join(question.strip().lower().split())
        resolved_prev = cls._resolve_previous_category(
            conversation_history, previous_category
        )

        base_match: Optional[QuestionClassification] = None
        for category, confidence, phrases in cls._RULES:
            for phrase in phrases:
                if phrase in lower:
                    base_match = QuestionClassification(
                        category=category,
                        confidence=confidence,
                        matched_phrase=phrase,
                    )
                    break
            if base_match is not None:
                break

        if resolved_prev is not None:
            if (
                base_match is not None
                and base_match.category == QuestionCategory.BEHAVIORAL
                and resolved_prev == QuestionCategory.SYSTEM_DESIGN
                and "how would you handle" in lower
                and cls._SYSTEM_DESIGN_HANDLING_RE.search(lower)
            ):
                return QuestionClassification(
                    category=QuestionCategory.SYSTEM_DESIGN,
                    confidence=0.85,
                    matched_phrase="context:system_design_handling",
                )

            if base_match is None or base_match.category == QuestionCategory.TECHNICAL:
                if cls._SHORT_FOLLOWUP_RE.match(lower) or cls._PRONOUN_RE.search(lower):
                    return QuestionClassification(
                        category=QuestionCategory.FOLLOW_UP,
                        confidence=0.85,
                        matched_phrase="context:follow_up",
                    )

        return base_match

    @classmethod
    def _resolve_previous_category(
        cls,
        conversation_history: Optional[Sequence[Mapping[str, str]]],
        previous_category: Optional[QuestionCategory | str],
    ) -> Optional[QuestionCategory]:
        """Resolve previous question category from explicit value or history."""
        if previous_category is not None:
            if isinstance(previous_category, QuestionCategory):
                return previous_category
            try:
                return QuestionCategory(previous_category)
            except ValueError:
                return None

        if not conversation_history:
            return None

        for turn in reversed(conversation_history):
            speaker = (turn.get("speaker") or turn.get("role") or "").lower()
            if "interviewer" in speaker:
                explicit_cat = turn.get("category")
                if explicit_cat:
                    try:
                        return QuestionCategory(explicit_cat)
                    except ValueError:
                        pass
                content = turn.get("text") or turn.get("content") or ""
                if content.strip():
                    prev = cls.classify_or_none(content)
                    if prev is not None:
                        return prev.category
        return None
