"""
Utterance Accumulator - Per-Speaker Segment Buffering & Deduplication.

Selectively extracted and refined from:
  - live_interview_agent (commit 772ba4e, MIT License)
    sidecar/src/classification/utterance_accumulator.py
    sidecar/src/classification/accumulator_models.py
    sidecar/src/classification/completeness_detector.py

Accumulates streaming STT transcription segments per speaker until an utterance
is syntactically/punctually complete or bounded by timeout/size limits.
Includes deterministic incomplete-sentence gating, overlapping/repeated
transcription fragment deduplication, and bounded buffer enforcement.
Zero LLM calls (<2 ms).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from typing import Any, Dict, List, Optional, Pattern, Tuple


class CompletionReason(str, Enum):
    """Reasons why an utterance buffer was finalized."""

    PUNCTUATION = "punctuation"
    SYNTAX = "syntax"
    TIMEOUT = "timeout"
    FORCED = "forced"
    SPEAKER_CHANGE = "speaker_change"
    LIMIT = "limit"


@dataclass
class AccumulatorConfig:
    """Configuration for per-speaker utterance accumulation."""

    merge_gap_ms: int = 750
    soft_timeout_ms: int = 3000
    hard_timeout_ms: int = 8000
    max_characters: int = 2000
    max_segments: int = 50
    max_speakers: int = 16
    enabled: bool = True


@dataclass
class SpeakerBuffer:
    """Bounded per-speaker buffer for ongoing utterance segments."""

    speaker: str
    segments: List[str] = field(default_factory=list)
    first_segment_time: float = 0.0
    last_segment_time: float = 0.0
    total_characters: int = 0
    last_was_partial: bool = False

    @property
    def text(self) -> str:
        """Join accumulated segments with single spaces."""
        return " ".join(self.segments)

    @property
    def duration_s(self) -> float:
        """Return duration from first to last segment in seconds."""
        if self.first_segment_time == 0.0:
            return 0.0
        return max(0.0, self.last_segment_time - self.first_segment_time)

    @property
    def is_empty(self) -> bool:
        """Return True if no segments are buffered."""
        return len(self.segments) == 0

    @property
    def segment_count(self) -> int:
        """Return number of buffered segments."""
        return len(self.segments)

    def append(self, text: str, timestamp: float) -> None:
        """Append a segment and update timestamps and character count."""
        if self.first_segment_time == 0.0:
            self.first_segment_time = timestamp
        self.segments.append(text)
        self.last_segment_time = timestamp
        self.total_characters += len(text)

    def replace_last(self, text: str, timestamp: float) -> None:
        """Replace the last segment (used when STT emits a progressive expansion)."""
        if not self.segments:
            self.append(text, timestamp)
            return
        removed = self.segments.pop()
        self.total_characters -= len(removed)
        self.segments.append(text)
        self.last_segment_time = timestamp
        self.total_characters += len(text)

    def reset(self) -> None:
        """Clear buffer contents while preserving speaker ID."""
        self.segments = []
        self.first_segment_time = 0.0
        self.last_segment_time = 0.0
        self.total_characters = 0
        self.last_was_partial = False


@dataclass
class CompleteUtterance:
    """Finalized utterance ready for question detection and classification."""

    text: str
    speaker: str
    start_time: float
    end_time: float
    segment_count: int
    completion_reason: str
    confidence: float
    is_partial: bool = False

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class UtteranceAccumulator:
    """
    Buffers per-speaker STT segments until complete, deduplicating repeated
    transcription fragments and enforcing bounded memory/time limits.
    """

    def __init__(self, config: Optional[AccumulatorConfig] = None) -> None:
        self.config = config or AccumulatorConfig()
        self.buffers: Dict[str, SpeakerBuffer] = {}
        self._completed_queue: List[CompleteUtterance] = []
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Pre-compile incomplete and complete syntactic patterns."""
        self._incomplete_patterns: List[Pattern[str]] = [
            re.compile(r"(?:\.{2,}|\u2026)$"),
            re.compile(r"\w+-$"),
            re.compile(r"\s[a-zA-Z]$"),
            re.compile(
                r"\b(?:and|but|or|so|because|since|although|if|when|while|that|which|where|who|what|how|why|with|about|for|to|from|by|in|at|on|of|between|among|into|onto|upon|the|an)\s*$",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:when you were at|if you had|regarding|tell\s+me\s+about|elaborate\s+on|walk\s+me\s+through|give\s+me|what\s+about|how\s+about|(?:a\s+time|situation\s+where)\s+you)\s*$",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:i mean|let me rephrase|no wait)\s*$",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:handle|describe|explain|design|architect|implement|build|create|solve|approach|define|compare|differentiate|discuss|elaborate|list|name|state)\s*$",
                re.IGNORECASE,
            ),
        ]
        self._nonterminal_openings: List[Pattern[str]] = [
            re.compile(r"^let\s+me\s+think\b", re.IGNORECASE),
            re.compile(r"^what\s+i\s+mean\s+is\b", re.IGNORECASE),
            re.compile(r"^(?:well|i\s+mean|you\s+know|okay\s+so),?\s*$", re.IGNORECASE),
        ]
        _prefix = r"(?:(?:so|okay|ok|and|also|now|alright|well|please|kindly)[,\s]+)*"
        _polite = r"(?:(?:please|kindly|briefly|just)\s+)*"
        self._complete_syntax_patterns: List[Pattern[str]] = [
            re.compile(
                rf"^{_prefix}tell\s+me\s+about\s+(?:yourself|your|a\s+time)\b",
                re.IGNORECASE,
            ),
            re.compile(
                rf"^{_prefix}(?:tell\s+me\s+about|describe|explain|define|compare|differentiate|discuss|implement|elaborate\s+on|walk\s+me\s+through)\s+.{{10,}}$",
                re.IGNORECASE,
            ),
            re.compile(
                rf"^{_prefix}write\s+(?:(?:an?\s+)?(?:\w+\s+){{0,2}})?(?:function|code|algorithm|method|program|query|script|solution)\s+.{{5,}}$",
                re.IGNORECASE,
            ),
            re.compile(
                rf"^(?:can|could|would)\s+you\s+{_polite}(?:tell|describe|explain|define|compare|differentiate|discuss|implement|share|give)\s+.{{10,}}$",
                re.IGNORECASE,
            ),
        ]
        self._imperative_starters = (
            "tell me",
            "describe",
            "explain",
            "define",
            "compare",
            "differentiate",
            "discuss",
            "implement",
            "write",
            "design",
            "architect",
            "elaborate",
            "walk me through",
            "give me",
            "share",
            "outline",
            "kindly",
            "please",
        )

    def add_segment(
        self,
        text: str,
        speaker: str,
        timestamp: float,
        is_final: bool = True,
    ) -> Optional[CompleteUtterance]:
        """
        Add a transcription segment for `speaker` at `timestamp` (seconds).

        Handles:
          - Speaker changes (finalizes other speakers' non-empty buffers)
          - Repeated / overlapping transcription fragment deduplication
          - Hard timeout and bounded buffer limits
          - Incomplete-sentence gating vs. terminal punctuation / complete syntax
        """
        if not text or not text.strip():
            return None

        cleaned = " ".join(text.strip().split())

        if not self.config.enabled:
            return CompleteUtterance(
                text=cleaned,
                speaker=speaker,
                start_time=timestamp,
                end_time=timestamp,
                segment_count=1,
                completion_reason=CompletionReason.FORCED.value,
                confidence=1.0,
            )

        speaker_change_completed = self._handle_speaker_change(speaker)
        buffer = self._get_or_create_buffer(speaker)

        # Check hard timeout or stale silence gap before appending new segment
        if self._is_hard_timeout(buffer, timestamp) or (
            not buffer.is_empty
            and buffer.last_segment_time > 0.0
            and (timestamp - buffer.last_segment_time) * 1000.0 >= self.config.soft_timeout_ms
        ):
            timed_out = self._finalize_buffer(
                buffer, CompletionReason.TIMEOUT, 0.70, is_partial=buffer.last_was_partial
            )
            buffer.reset()
            buffer.append(cleaned, timestamp)
            buffer.last_was_partial = not is_final
            if speaker_change_completed:
                self._completed_queue.append(speaker_change_completed)
            if is_final:
                is_complete, reason, confidence = self._check_completeness(buffer.text)
                if is_complete:
                    completed = self._finalize_buffer(buffer, reason, confidence)
                    buffer.reset()
                    self._completed_queue.append(timed_out)
                    return completed
            return timed_out

        # Deduplicate repeated or overlapping fragments from streaming STT
        merged = self._append_with_dedup(buffer, cleaned, timestamp, is_final=is_final)
        if not merged and not is_final:
            return speaker_change_completed

        # Enforce bounded buffer limits (characters or segment count)
        if self._is_buffer_limit_exceeded(buffer):
            limited = self._finalize_buffer(
                buffer, CompletionReason.LIMIT, 0.70, is_partial=True
            )
            buffer.reset()
            if speaker_change_completed:
                self._completed_queue.append(speaker_change_completed)
            return limited

        if not is_final:
            return speaker_change_completed

        # Evaluate completeness on accumulated buffer text
        is_complete, reason, confidence = self._check_completeness(buffer.text)
        if is_complete:
            completed = self._finalize_buffer(buffer, reason, confidence)
            buffer.reset()
            if speaker_change_completed:
                self._completed_queue.append(speaker_change_completed)
            return completed

        return speaker_change_completed

    def drain_completed(self) -> List[CompleteUtterance]:
        """Return and clear any queued utterances finalized during speaker changes."""
        items = list(self._completed_queue)
        self._completed_queue.clear()
        return items

    def force_complete(self, speaker: str) -> Optional[CompleteUtterance]:
        """Force immediate completion of a speaker's buffer."""
        buffer = self.buffers.get(speaker)
        if buffer is None or buffer.is_empty:
            return None
        completed = self._finalize_buffer(
            buffer, CompletionReason.FORCED, 0.60, is_partial=True
        )
        buffer.reset()
        return completed

    def get_buffer(self, speaker: str) -> Optional[SpeakerBuffer]:
        """Return the current buffer for a speaker, if any."""
        return self.buffers.get(speaker)

    def get_buffer_preview(self, speaker: str, max_chars: int = 100) -> str:
        """Return a truncated preview of a speaker's current buffer."""
        buffer = self.buffers.get(speaker)
        if buffer is None or buffer.is_empty:
            return ""
        text = buffer.text
        if len(text) <= max_chars:
            return text
        return "..." + text[-(max_chars - 3) :]

    def reset(self, speaker: Optional[str] = None) -> None:
        """Reset one speaker's buffer or clear all buffers."""
        if speaker is not None:
            buf = self.buffers.get(speaker)
            if buf:
                buf.reset()
        else:
            self.buffers.clear()
            self._completed_queue.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Return diagnostic stats for active buffers."""
        return {
            "enabled": self.config.enabled,
            "buffer_count": len(self.buffers),
            "buffers": {
                spk: {
                    "segment_count": buf.segment_count,
                    "total_characters": buf.total_characters,
                    "duration_s": buf.duration_s,
                    "is_empty": buf.is_empty,
                }
                for spk, buf in self.buffers.items()
            },
        }

    def _get_or_create_buffer(self, speaker: str) -> SpeakerBuffer:
        """Get existing speaker buffer or create a bounded new one."""
        if speaker not in self.buffers:
            if len(self.buffers) >= self.config.max_speakers:
                # Evict the oldest inactive (or earliest-updated) speaker buffer
                oldest_speaker = min(
                    self.buffers.keys(),
                    key=lambda s: self.buffers[s].last_segment_time,
                )
                del self.buffers[oldest_speaker]
            self.buffers[speaker] = SpeakerBuffer(speaker=speaker)
        return self.buffers[speaker]

    def _handle_speaker_change(self, new_speaker: str) -> Optional[CompleteUtterance]:
        """Finalize any non-empty buffers belonging to other speakers."""
        completed: Optional[CompleteUtterance] = None
        for spk, buf in list(self.buffers.items()):
            if spk != new_speaker and not buf.is_empty:
                uttr = self._finalize_buffer(buf, CompletionReason.SPEAKER_CHANGE, 0.85)
                buf.reset()
                if completed is None:
                    completed = uttr
                else:
                    self._completed_queue.append(uttr)
        return completed

    def _append_with_dedup(
        self,
        buffer: SpeakerBuffer,
        new_text: str,
        timestamp: float,
        *,
        is_final: bool = True,
    ) -> bool:
        """
        Append `new_text` while deduplicating repeated/overlapping STT fragments.

        Returns True if buffer content changed, False if the segment was a pure duplicate.
        """
        if buffer.is_empty:
            buffer.append(new_text, timestamp)
            buffer.last_was_partial = not is_final
            return True

        last_seg = buffer.segments[-1]
        norm_new = self._norm_for_dedup(new_text)
        norm_last = self._norm_for_dedup(last_seg)

        # 1. Exact duplicate of the last segment -> ignore unless terminal punctuation was added
        if norm_new == norm_last:
            if new_text != last_seg and new_text.strip().endswith((".", "?", "!")):
                buffer.replace_last(new_text, timestamp)
                buffer.last_was_partial = not is_final
                return True
            buffer.last_was_partial = not is_final
            return False

        # 2. New segment is a shorter/identical prefix already contained at end of buffer
        norm_buf = self._norm_for_dedup(buffer.text)
        if norm_new and norm_buf.endswith(norm_new):
            buffer.last_was_partial = not is_final
            return False

        # 3. Progressive expansion or partial transcript correction
        if norm_last and norm_new.startswith(norm_last) and len(new_text) > len(last_seg):
            buffer.replace_last(new_text, timestamp)
            buffer.last_was_partial = not is_final
            return True

        norm_last_compact = norm_last.replace(" ", "")
        norm_new_compact = norm_new.replace(" ", "")
        if (
            len(norm_last_compact) >= 8
            and norm_new_compact.startswith(norm_last_compact)
            and len(new_text) > len(last_seg)
        ):
            buffer.replace_last(new_text, timestamp)
            buffer.last_was_partial = not is_final
            return True

        # 4. Word-level suffix/prefix overlap (e.g., sliding-window STT)
        deduped = self._strip_word_overlap(buffer.text, new_text)
        if not deduped:
            buffer.last_was_partial = not is_final
            return False

        # 5. Unstable interim hypothesis revision (e.g., "Explain dependent" -> "Explain dependency injection.")
        if (
            buffer.last_was_partial
            and deduped == new_text
            and self._is_partial_revision(last_seg, new_text)
        ):
            buffer.replace_last(new_text, timestamp)
            buffer.last_was_partial = not is_final
            return True

        buffer.append(deduped, timestamp)
        buffer.last_was_partial = not is_final
        return True

    @staticmethod
    def _is_partial_revision(last_partial: str, incoming: str) -> bool:
        """Return True when incoming revises an interim hypothesis rather than continuing it."""
        lw = [w for w in re.sub(r"[^\w\s']", " ", last_partial.lower()).split() if w]
        nw = [w for w in re.sub(r"[^\w\s']", " ", incoming.lower()).split() if w]
        if not lw or not nw:
            return False
        if lw[0] == nw[0]:
            return True
        if len(lw[0]) >= 3 and len(nw[0]) >= 3:
            if SequenceMatcher(None, lw[0], nw[0]).ratio() >= 0.70:
                return True
        if len(lw) >= 2:
            prefix_slice = " ".join(nw[: len(lw)])
            if SequenceMatcher(None, " ".join(lw), prefix_slice).ratio() >= 0.65:
                return True
        return False

    @staticmethod
    def _norm_for_dedup(text: str) -> str:
        """Normalize text for duplicate comparison."""
        return re.sub(r"[^\w\s]", "", text.lower()).strip()

    @staticmethod
    def _strip_word_overlap(existing: str, incoming: str) -> str:
        """Remove overlapping prefix words in `incoming` that match suffix of `existing`."""
        existing_words = existing.split()
        incoming_words = incoming.split()
        max_overlap = min(len(existing_words), len(incoming_words), 8)

        for overlap_len in range(max_overlap, 0, -1):
            tail = [w.lower().strip(".,?!") for w in existing_words[-overlap_len:]]
            head = [w.lower().strip(".,?!") for w in incoming_words[:overlap_len]]
            if tail == head:
                remaining = incoming_words[overlap_len:]
                return " ".join(remaining)

        return incoming

    def _check_completeness(
        self, text: str
    ) -> Tuple[bool, CompletionReason, float]:
        """Determine whether accumulated text is complete without LLM calls."""
        stripped = text.strip()
        if not stripped:
            return (False, CompletionReason.SYNTAX, 0.0)

        # Incomplete markers always defer completion
        for pattern in self._incomplete_patterns:
            if pattern.search(stripped):
                return (False, CompletionReason.SYNTAX, 0.30)

        if len(stripped.split()) <= 5:
            for pattern in self._nonterminal_openings:
                if pattern.match(stripped):
                    return (False, CompletionReason.SYNTAX, 0.25)

        # Tier 1: Terminal punctuation
        if stripped.endswith("?"):
            return (True, CompletionReason.PUNCTUATION, 0.90)

        if stripped.endswith("."):
            lower = stripped.lower()
            word_count = len(stripped.split())
            if any(lower.startswith(s) for s in self._imperative_starters) or word_count >= 5:
                return (True, CompletionReason.PUNCTUATION, 0.85)
            return (False, CompletionReason.PUNCTUATION, 0.50)

        if stripped.endswith("!"):
            return (True, CompletionReason.PUNCTUATION, 0.80)

        # Tier 2: Syntactic completeness without punctuation
        for pattern in self._complete_syntax_patterns:
            if pattern.match(stripped):
                return (True, CompletionReason.SYNTAX, 0.85)

        return (False, CompletionReason.SYNTAX, 0.45)

    def _is_hard_timeout(self, buffer: SpeakerBuffer, now: float) -> bool:
        if buffer.is_empty or buffer.first_segment_time == 0.0:
            return False
        return (now - buffer.first_segment_time) * 1000.0 >= self.config.hard_timeout_ms

    def _is_buffer_limit_exceeded(self, buffer: SpeakerBuffer) -> bool:
        return (
            buffer.total_characters >= self.config.max_characters
            or buffer.segment_count >= self.config.max_segments
        )

    @staticmethod
    def _finalize_buffer(
        buffer: SpeakerBuffer,
        reason: CompletionReason,
        confidence: float,
        is_partial: bool = False,
    ) -> CompleteUtterance:
        return CompleteUtterance(
            text=buffer.text,
            speaker=buffer.speaker,
            start_time=buffer.first_segment_time,
            end_time=buffer.last_segment_time,
            segment_count=buffer.segment_count,
            completion_reason=reason.value,
            confidence=confidence,
            is_partial=is_partial,
        )
