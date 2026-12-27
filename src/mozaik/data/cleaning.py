"""Text normalization and quality filters."""

from __future__ import annotations

import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
_GUTENBERG_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
_GUTENBERG_END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", re.I)

# Typical generator prefaces that leak into synthetic data.
_PREFACES = (
    "sure,",
    "sure!",
    "certainly",
    "here is",
    "here's",
    "of course",
    "elbette",
    "tabii ki",
    "işte ",
)


def normalize(text: str) -> str:
    """Unicode NFC, unified newlines, no control characters or trailing spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _TRAILING_SPACE.sub("\n", text)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def strip_gutenberg(text: str) -> str:
    """Remove the Project Gutenberg license header and footer."""
    start = _GUTENBERG_START.search(text)
    if start:
        text = text[start.end() :]
    end = _GUTENBERG_END.search(text)
    if end:
        text = text[: end.start()]
    return text.strip()


def strip_synthetic_preface(text: str) -> str:
    """Drop a first line that looks like a chat-model preface ("Sure, here is ...")."""
    first, _, rest = text.partition("\n")
    if rest and first.strip().lower().startswith(_PREFACES) and len(first) < 200:
        return rest.strip()
    return text


def word_count(text: str) -> int:
    return len(text.split())


def duplicate_line_fraction(text: str) -> float:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return 0.0
    return 1.0 - len(set(lines)) / len(lines)


def top_word_fraction(text: str) -> float:
    """Share of the most frequent word; very high values signal spam or lists."""
    words = text.lower().split()
    if not words:
        return 0.0
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return max(counts.values()) / len(words)


def is_clean(
    text: str,
    min_words: int = 50,
    max_duplicate_lines: float = 0.3,
    max_top_word: float = 0.2,
) -> bool:
    """Heuristic quality gate applied to every pretraining document."""
    if word_count(text) < min_words:
        return False
    if duplicate_line_fraction(text) > max_duplicate_lines:
        return False
    return top_word_fraction(text) <= max_top_word


def clean_document(text: str, *, gutenberg: bool = False, synthetic: bool = False) -> str:
    """Full cleaning pipeline for one document. Returns ``""`` if it should be dropped."""
    text = normalize(text)
    if gutenberg:
        text = strip_gutenberg(text)
    if synthetic:
        text = strip_synthetic_preface(text)
    return text if is_clean(text) else ""
