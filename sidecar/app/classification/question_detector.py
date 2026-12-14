"""
Question Detector - Local Deterministic Tier 1 & Tier 2 Classification.

Selectively extracted and refined from:
  - live_interview_agent (commit 772ba4e, MIT License)
    sidecar/src/classification/question_detector.py
    sidecar/src/classification/completeness_detector.py

Implements fast, deterministic, zero-LLM classification of interview utterances
(<2 ms latency) using:
  - Incomplete-sentence / open-clause gating
  - Tier 1: Pre-compiled regex pattern matching
  - Tier 2: Context-aware gating over recent conversation turns

Classification types:
  - interview_question: Direct questions and implicit prompts requiring answers
  - follow_up: Questions referencing previous context ("What about...?")
  - clarification: Requests for repetition or clarification
  - incomplete: Cut-off, trailing conjunction/preposition, or ellipsis fragments
  - small_talk: Social pleasantries not requiring substantive answers
  - acknowledgment: Brief interviewer backchannels (ok, great, I see)
  - statement: Declarative statements or transitions from interviewer
  - filler: Pure vocalized pauses or empty noise (um, uh, hmm)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Pattern, Tuple

# (is_actionable_question, confidence, classification_type)
ClassificationResult = Tuple[bool, float, str]


class QuestionDetector:
    """
    Deterministic, zero-LLM question detector for interview utterances.

    Uses a two-tier local cascade (<2 ms):
      - Incomplete gating: Defers cut-off or open-clause fragments
      - Tier 1: Fast pre-compiled regex patterns
      - Tier 2: Context-aware gating using recent conversation history
    """

    def __init__(self) -> None:
        """Initialize detector with pre-compiled regex patterns."""
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Pre-compile all regex patterns once for <2 ms runtime latency."""
        # Filler/noise patterns - ignored entirely
        self._filler_patterns: List[Pattern[str]] = [
            re.compile(r"^(?:um+|uh+|er+|hmm+|ah+|mhm+)\s*$", re.IGNORECASE),
            re.compile(r"^\s*$"),
        ]

        # Incomplete markers - strong signals that the speaker is not finished
        self._incomplete_patterns: List[Tuple[Pattern[str], str]] = [
            (re.compile(r"(?:\.{2,}|\u2026)$"), "trailing_ellipsis"),
            (re.compile(r"\w+-$"), "mid_word_cutoff"),
            (re.compile(r"\s[a-zA-Z]$"), "word_cutoff"),
            (
                re.compile(
                    r"\b(?:and|but|or|so|because|since|although|if|when|while|which|where|who|what|how|why|with|about|for|to|from|by|in|at|on|of|between|among|into|onto|upon|the|an)\s*$",
                    re.IGNORECASE,
                ),
                "trailing_conjunction_or_preposition",
            ),
            (
                re.compile(
                    r"\b(?:when you were at|if you had|regarding|tell\s+me\s+about|elaborate\s+on|walk\s+me\s+through|give\s+me|what\s+about|how\s+about|(?:a\s+time|situation\s+where)\s+you)\s*$",
                    re.IGNORECASE,
                ),
                "open_clause",
            ),
            (
                re.compile(
                    r"\b(?:i mean|let me rephrase|no wait)\s*$",
                    re.IGNORECASE,
                ),
                "self_correction",
            ),
            (
                re.compile(
                    r"\b(?:handle|describe|explain|design|architect|implement|build|create|solve|approach|define|compare|differentiate|discuss|elaborate|list|name|state)\s*$",
                    re.IGNORECASE,
                ),
                "dangling_transitive_verb",
            ),
            (
                re.compile(
                    r"^(?:what|how|why|when|where|who)\s+(?:is|are|was|were|do|did|would|could|can|should)\s*(?:you|we|they|it|this|that)?\s*$",
                    re.IGNORECASE,
                ),
                "incomplete_wh_clause",
            ),
        ]

        # Non-terminal filler openings when the entire utterance is just the opener
        self._nonterminal_openings: List[Pattern[str]] = [
            re.compile(r"^let\s+me\s+think\b", re.IGNORECASE),
            re.compile(r"^what\s+i\s+mean\s+is\b", re.IGNORECASE),
            re.compile(r"^(?:well|i\s+mean|you\s+know|okay\s+so),?\s*$", re.IGNORECASE),
        ]

        # Small talk patterns - social pleasantries
        self._small_talk_patterns: List[Tuple[Pattern[str], float]] = [
            (re.compile(r"^thank\s*(?:s|you)\b", re.IGNORECASE), 0.95),
            (re.compile(r"^(?:nice|good|great)\s+to\s+meet\b", re.IGNORECASE), 0.95),
            (
                re.compile(
                    r"^(?:how|hope)\s+(?:are|was|is)\s+(?:you|your|the)\s*(?:commute|trip|day|doing|weather)?\b",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            (
                re.compile(
                    r"^hope\s+your\s+(?:commute|trip|day|week|weekend|morning|afternoon|evening)\b",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            (re.compile(r"^nice\s+weather\b", re.IGNORECASE), 0.90),
            (
                re.compile(
                    r"^did\s+you\s+find\s+(?:the\s+)?(?:place|office|building)\b",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            (re.compile(r"^(?:welcome|pleased)\s+to\b", re.IGNORECASE), 0.90),
            (
                re.compile(
                    r"^(?:hello|hi|hey|good\s+(?:morning|afternoon|evening))\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
        ]

        # Clarification request patterns
        self._clarification_patterns: List[Tuple[Pattern[str], float]] = [
            (re.compile(r"^what\s+do\s+you\s+mean\b", re.IGNORECASE), 0.95),
            (re.compile(r"^(?:could|can)\s+you\s+repeat\b", re.IGNORECASE), 0.95),
            (
                re.compile(
                    r"^(?:sorry|pardon),?\s*(?:i\s+)?didn'?t\s+(?:catch|hear|understand)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (re.compile(r"^i'?m\s+not\s+sure\s+i\s+understand\b", re.IGNORECASE), 0.85),
            (
                re.compile(
                    r"^(?:can|could)\s+you\s+(?:rephrase|clarify)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (re.compile(r"^what\s+was\s+the\s+question\b", re.IGNORECASE), 0.95),
        ]

        # Follow-up question patterns - reference previous context
        self._follow_up_patterns: List[Tuple[Pattern[str], float]] = [
            (re.compile(r"^what\s+about\b", re.IGNORECASE), 0.90),
            (
                re.compile(
                    r"^and\s+(?:what|how)\s+(?:about|happened|did|was|were|would)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (re.compile(r"^(?:can|could|would)\s+you\s+(?:please\s+|kindly\s+)?elaborate\b", re.IGNORECASE), 0.90),
            (re.compile(r"^elaborate\s+on\s+\S+", re.IGNORECASE), 0.90),
            (re.compile(r"^tell\s+me\s+more\b", re.IGNORECASE), 0.90),
            (re.compile(r"^what\s+else\b", re.IGNORECASE), 0.85),
            (re.compile(r"^anything\s+else\b", re.IGNORECASE), 0.80),
            (re.compile(r"^how\s+about\b", re.IGNORECASE), 0.85),
            (re.compile(r"^and\s+then\s*\??$", re.IGNORECASE), 0.85),
            (re.compile(r"^what\s+happened\s+next\b", re.IGNORECASE), 0.90),
            (re.compile(r"^(?:go\s+on|please\s+continue)\b", re.IGNORECASE), 0.75),
            (
                re.compile(
                    r"^why\s+did\s+you\s+(?:choose|pick|select|use|go\s+with)\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    r"^how\s+would\s+you\s+(?:improve|optimize|scale|test|extend|debug)\s+(?:it|that|this)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
        ]

        # Interview question & implicit prompt patterns
        _prefix = r"(?:(?:so|okay|ok|and|also|now|alright|well|then|um+|uh+|please|kindly)[,\s]+)*"
        _polite = r"(?:(?:please|kindly|briefly|just)\s+)*"
        self._interview_patterns: List[Tuple[Pattern[str], float]] = [
            # WH-questions
            (
                re.compile(
                    rf"^{_prefix}what\s+(?:is|are|was|were|do|did|would|have|has|can|could|should|all)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}how\s+(?:do|does|did|would|have|has|can|could|should|are|is|was|were|many|much|long|often)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}why\s+(?:do|did|would|have|has|are|is|was|were|not)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(rf"^{_prefix}when\s+(?:do|did|would|have|has|can|could)\b", re.IGNORECASE),
                0.85,
            ),
            (
                re.compile(rf"^{_prefix}where\s+(?:do|did|would|have|has|can|could)\b", re.IGNORECASE),
                0.85,
            ),
            (
                re.compile(
                    rf"^{_prefix}who\s+(?:do|did|would|have|has|can|could|is|was|are|were)\b",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            # Implicit behavioral / technical / coding / design prompts
            (re.compile(rf"^{_prefix}tell\s+me\s+(?:something\s+)?about\s+\S+", re.IGNORECASE), 0.95),
            (
                re.compile(
                    r"\btell\s+me\s+about\s+(?:yourself|a\s+time|your)\b",
                    re.IGNORECASE,
                ),
                0.95,
            ),
            (
                re.compile(
                    rf"^{_prefix}describe\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}explain\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}define\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}compare\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}differentiate\s+(?:between\s+)?\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}discuss\s+\S+",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            (re.compile(rf"^{_prefix}walk\s+me\s+through\s+\S+", re.IGNORECASE), 0.95),
            (
                re.compile(rf"^{_prefix}give\s+(?:me\s+)?an?\s+example\b", re.IGNORECASE),
                0.95,
            ),
            (
                re.compile(
                    rf"^{_prefix}share\s+(?:an?\s+|your\s+)?(?:experience|example|thoughts|situation|time|story|challenge)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}(?:design|architect|implement|solve)\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}let(?:'s|s|\s+us)\s+(?:do|walk\s+through|work\s+on|design|solve)\s+(?:a|an|the)\s+\S+",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}given\s+(?:an?\s+)?(?:array|list|linked\s+list|tree|binary\s+tree|graph|matrix|string|grid|stream|set|map|dict|integer|number|sorted)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}introduce\s+yourself\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}write\s+(?:(?:an?\s+)?(?:\w+\s+){{0,2}})?(?:function|code|algorithm|program|query|script|class|method|solution|implementation)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            # Modal / auxiliary question starters
            (
                re.compile(
                    rf"^{_prefix}(?:can|could|would|will)\s+you\s+{_polite}(?:tell|describe|explain|define|compare|differentiate|discuss|walk|share|give|write|design|architect|implement|elaborate)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    rf"^{_prefix}would\s+you\s+{_polite}mind\b",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            (re.compile(rf"^{_prefix}(?:have|did)\s+you\s+(?:ever\s+)?\S+", re.IGNORECASE), 0.85),
            (
                re.compile(
                    rf"^{_prefix}do\s+you\s+(?:have\s+(?:any\s+)?experience|know\s+(?:what|how|why|about))\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(rf"^{_prefix}are\s+you\s+familiar\s+with\b", re.IGNORECASE),
                0.85,
            ),
            # Terminal question mark fallback
            (re.compile(r"\?$"), 0.75),
        ]

        # Acknowledgment / backchannel patterns
        self._acknowledgment_patterns: List[Tuple[Pattern[str], float]] = [
            (re.compile(r"^(?:okay|ok|alright|all\s+right)\b", re.IGNORECASE), 0.95),
            (re.compile(r"^(?:sure|right|yes|yeah|yep|uh\s*huh)\b", re.IGNORECASE), 0.90),
            (
                re.compile(
                    r"^(?:great|perfect|excellent|good|wonderful|fantastic)(?!\s+(?:to\s+meet|weather|morning|afternoon|evening))\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    r"^nice(?!\s+(?:weather|to\s+meet|day|morning|afternoon|evening))\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(r"^(?:i\s+see|i\s+understand|understood)\b", re.IGNORECASE),
                0.95,
            ),
            (re.compile(r"^(?:got\s+it|gotcha|makes\s+sense)\b", re.IGNORECASE), 0.95),
            (
                re.compile(
                    r"^that(?:'s|\s+is)\s+(?:good|great|interesting|helpful|clear|a\s+great|a\s+good|very\s+helpful)\b",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (re.compile(r"^(?:fair\s+enough|noted)\b", re.IGNORECASE), 0.90),
            (re.compile(r"^mm+\s*(?:hm+)?\b", re.IGNORECASE), 0.85),
        ]

        # Declarative / transition statement patterns
        self._statement_patterns: List[Tuple[Pattern[str], float]] = [
            (re.compile(r"^let(?:'s|\s+me)\b", re.IGNORECASE), 0.90),
            (re.compile(r"^(?:we'll|we\s+will|i'll|i\s+will)\b", re.IGNORECASE), 0.85),
            (re.compile(r"^moving\s+on\b", re.IGNORECASE), 0.95),
            (re.compile(r"^next,?\s*(?:we|i|let)\b", re.IGNORECASE), 0.90),
            (re.compile(r"^now\s+(?:let'?s|we|i)\b", re.IGNORECASE), 0.85),
            (
                re.compile(
                    r"^(?:so\s+basically|in\s+other\s+words|to\s+summarize)\b",
                    re.IGNORECASE,
                ),
                0.85,
            ),
            (re.compile(r"^(?:just\s+to|to)\s+clarify\b", re.IGNORECASE), 0.80),
            (re.compile(r"^(?:before\s+we|after\s+this)\b", re.IGNORECASE), 0.80),
        ]

        self._pronoun_re: Pattern[str] = re.compile(
            r"\b(?:that|this|it|those|these)\b", re.IGNORECASE
        )
        self._sentence_split_re: Pattern[str] = re.compile(r"(?<=[.!?])\s+")
        self._question_word_start_re: Pattern[str] = re.compile(
            rf"^{_prefix}(?:what|how|why|who|when|where|tell|describe|explain|define|compare|differentiate|discuss|elaborate|walk|give|can|could|would|have|do|are|design|architect|write|implement)\b",
            re.IGNORECASE,
        )

    def is_actionable_question(
        self,
        text: Optional[str],
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> ClassificationResult:
        """
        Determine if text is an actionable question requiring a response.

        Tier 1 (regex) runs first; if confidence < 0.80 and history is provided,
        Tier 2 (context-aware gating) refines the classification.
        """
        result = self._rule_based_classification(text)

        if result[2] == "interview_question" and conversation_history:
            recent = conversation_history[-5:]
            if (
                self._was_last_turn_candidate_answer(recent)
                and self._pronoun_re.search(text.strip().lower() if text else "")
            ):
                return (True, max(result[1], 0.85), "follow_up")

        if result[1] >= 0.80 or result[2] in ("incomplete", "filler", "small_talk"):
            return result

        if conversation_history:
            context_result = self._context_aware_classification(
                text, conversation_history, result
            )
            if context_result[1] > result[1]:
                return context_result

        return result

    def _is_incomplete(self, raw_text: str) -> bool:
        """Check whether an utterance has strong incomplete-sentence markers."""
        stripped = raw_text.strip()
        if not stripped:
            return False

        for pattern, _ in self._incomplete_patterns:
            if pattern.search(stripped):
                return True

        word_count = len(stripped.split())
        if word_count <= 5:
            for pattern in self._nonterminal_openings:
                if pattern.match(stripped):
                    return True

        return False

    def _normalize_stt_text(self, text: str) -> str:
        """Clean minor STT artifacts like trailing question-dot combos and extra spaces."""
        cleaned = " ".join(text.strip().split())
        cleaned = re.sub(r"\?\.+$", "?", cleaned)
        cleaned = re.sub(r"\.+\?$", "?", cleaned)
        cleaned = re.sub(r"\?{2,}$", "?", cleaned)
        return cleaned

    def _classify_single_sentence(self, text: str) -> ClassificationResult:
        """Classify a single normalized sentence."""
        for pattern, confidence in self._small_talk_patterns:
            if pattern.search(text):
                return (False, confidence, "small_talk")

        for pattern, confidence in self._clarification_patterns:
            if pattern.search(text):
                return (True, confidence, "clarification")

        for pattern, confidence in self._follow_up_patterns:
            if pattern.search(text):
                return (True, confidence, "follow_up")

        for pattern, confidence in self._interview_patterns:
            if pattern.search(text):
                return (True, confidence, "interview_question")

        for pattern, confidence in self._acknowledgment_patterns:
            if pattern.search(text):
                return (False, confidence, "acknowledgment")

        for pattern, confidence in self._statement_patterns:
            if pattern.search(text):
                return (False, confidence, "statement")

        return (False, 0.55, "statement")

    def _rule_based_classification(self, text: Optional[str]) -> ClassificationResult:
        """Tier 1: Fast deterministic rule-based classification (<2 ms)."""
        if not text:
            return (False, 0.30, "filler")

        normalized = self._normalize_stt_text(text)
        if not normalized:
            return (False, 0.30, "filler")

        for pattern in self._filler_patterns:
            if pattern.match(normalized):
                return (False, 0.90, "filler")

        if self._is_incomplete(normalized):
            return (False, 0.85, "incomplete")

        sentences = [s.strip() for s in self._sentence_split_re.split(normalized) if s.strip()]
        if len(sentences) > 1:
            if self._is_incomplete(sentences[-1]):
                return (False, 0.85, "incomplete")

            best_actionable: Optional[ClassificationResult] = None
            for sent in sentences:
                res = self._classify_single_sentence(sent)
                if res[0]:
                    if best_actionable is None or res[1] > best_actionable[1]:
                        best_actionable = res
            if best_actionable is not None:
                return best_actionable

            return self._classify_single_sentence(sentences[-1])

        return self._classify_single_sentence(normalized)

    def _context_aware_classification(
        self,
        text: Optional[str],
        history: List[Dict[str, str]],
        rule_based_result: ClassificationResult,
    ) -> ClassificationResult:
        """Tier 2: Context-aware gating using recent conversation turns."""
        if not text:
            return rule_based_result

        text_lower = text.strip().lower()
        recent_history = history[-5:]
        last_turn_was_answer = self._was_last_turn_candidate_answer(recent_history)
        has_pronoun_reference = bool(self._pronoun_re.search(text_lower))
        is_short_phrase = len(text_lower.split()) <= 4

        if last_turn_was_answer:
            if is_short_phrase and rule_based_result[2] == "statement":
                return (False, 0.75, "acknowledgment")
            if has_pronoun_reference and rule_based_result[0]:
                return (True, 0.85, "follow_up")

        if self._has_recent_question(recent_history) and has_pronoun_reference:
            if rule_based_result[0]:
                return (True, 0.82, "follow_up")

        return rule_based_result

    def _was_last_turn_candidate_answer(self, history: List[Dict[str, str]]) -> bool:
        """Check if the most recent turn in history was a substantive candidate answer."""
        if not history:
            return False
        last_turn = history[-1]
        speaker = (last_turn.get("speaker") or last_turn.get("role") or "").lower()
        content = last_turn.get("text") or last_turn.get("content") or ""
        return ("candidate" in speaker or "user" in speaker) and len(content) > 20

    def _has_recent_question(self, history: List[Dict[str, str]]) -> bool:
        """Check if there is an interviewer question in recent history."""
        for turn in reversed(history):
            speaker = (turn.get("speaker") or turn.get("role") or "").lower()
            content = turn.get("text") or turn.get("content") or ""
            if "interviewer" in speaker and content:
                if "?" in content or any(
                    q in content.lower()
                    for q in ("tell me", "describe", "explain", "what", "how", "why")
                ):
                    return True
        return False

    def get_pattern_stats(self) -> Dict[str, int]:
        """Return counts of compiled patterns per category."""
        return {
            "interview_patterns": len(self._interview_patterns),
            "follow_up_patterns": len(self._follow_up_patterns),
            "clarification_patterns": len(self._clarification_patterns),
            "acknowledgment_patterns": len(self._acknowledgment_patterns),
            "statement_patterns": len(self._statement_patterns),
            "small_talk_patterns": len(self._small_talk_patterns),
            "incomplete_patterns": len(self._incomplete_patterns),
            "filler_patterns": len(self._filler_patterns),
        }
