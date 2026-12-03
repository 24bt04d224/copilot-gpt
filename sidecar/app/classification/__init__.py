"""
Question Intelligence Foundation for AI Interview Copilot.

Provides local, deterministic (<2 ms, zero LLM calls) utterance accumulation,
question detection, and 8-category question classification.
"""

from app.classification.question_classifier import (
    QuestionCategory,
    QuestionClassification,
    QuestionClassifier,
)
from app.classification.question_detector import (
    ClassificationResult,
    QuestionDetector,
)
from app.classification.utterance_accumulator import (
    AccumulatorConfig,
    CompleteUtterance,
    CompletionReason,
    SpeakerBuffer,
    UtteranceAccumulator,
)

__all__ = [
    "AccumulatorConfig",
    "ClassificationResult",
    "CompleteUtterance",
    "CompletionReason",
    "QuestionCategory",
    "QuestionClassification",
    "QuestionClassifier",
    "QuestionDetector",
    "SpeakerBuffer",
    "UtteranceAccumulator",
]
