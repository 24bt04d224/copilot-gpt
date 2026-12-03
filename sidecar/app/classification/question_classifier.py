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
from typing import Optional, Tuple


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
                "tell me more",
                "what else",
                "anything else",
                "how about",
                "what happened next",
                "following up on",
                "follow up on",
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
                "distributed system",
                "data model for",
            ),
        ),
        (
            QuestionCategory.CODING,
            STRONG_MATCH,
            (
                "write a function",
                "write code",
                "implement a",
                "implement an",
                "time complexity",
                "space complexity",
                "reverse a",
                "algorithm to",
                "big o",
                "binary tree",
                "linked list",
                "dynamic programming",
                "sort an array",
            ),
        ),
        (
            QuestionCategory.BEHAVIORAL,
            STRONG_MATCH,
            (
                "tell me about a time",
                "describe a time",
                "give me an example of a time",
                "give an example of when",
                "share a situation where",
                "a time when you",
                "conflict with",
                "disagreement with",
                "biggest failure",
                "what would you do if",
                "how would you handle",
                "imagine that",
                "suppose you",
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
                "what is your approach",
                "what's your process",
                "what is",
                "what's the difference",
                "difference between",
                "explain how",
                "explain what",
                "how does",
                "trade-off",
                "tradeoff",
            ),
        ),
    )

    @classmethod
    def classify(cls, question: Optional[str]) -> QuestionClassification:
        """
        Classify a question into one of the 8 QuestionCategory values.

        Always returns a QuestionClassification (falling back to General).
        """
        matched = cls.classify_or_none(question)
        if matched is not None:
            return matched
        return QuestionClassification(
            category=QuestionCategory.GENERAL,
            confidence=cls.DEFAULT_CONFIDENCE,
            matched_phrase=None,
        )

    @classmethod
    def classify_or_none(
        cls, question: Optional[str]
    ) -> Optional[QuestionClassification]:
        """
        Classify a question using ordered phrase rules, or return None if no
        specific rule matches (matching QuestionClassifier.cs semantics).
        """
        if not question or not question.strip():
            return None

        lower = question.lower()
        for category, confidence, phrases in cls._RULES:
            for phrase in phrases:
                if phrase in lower:
                    return QuestionClassification(
                        category=category,
                        confidence=confidence,
                        matched_phrase=phrase,
                    )

        return None
