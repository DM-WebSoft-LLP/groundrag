"""Small, dependency-free text helpers shared across the pipeline."""

from __future__ import annotations

import re
from typing import List, Set

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# A tiny stop-word list. Deliberately small: GroundRAG's mock mode is a lexical
# baseline, and over-pruning hurts recall on short texts.
STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "for",
    "with", "as", "at", "by", "is", "are", "was", "were", "be", "been", "it",
    "this", "that", "these", "those", "from", "into", "than", "then", "so",
    "do", "does", "did", "can", "could", "will", "would", "your", "you", "our",
    "we", "they", "their", "its", "his", "her", "what", "which", "who", "how",
}


def tokenize(text: str, *, drop_stopwords: bool = True) -> List[str]:
    """Lowercase alphanumeric tokens, optionally without stop-words."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> List[str]:
    """Split text into trimmed, non-empty sentences."""
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def overlap_ratio(answer: str, context: str) -> float:
    """Fraction of the answer's content tokens that also appear in the context.

    Used by the grounding check: a faithful answer reuses the vocabulary of the
    documents it is drawn from, so a low ratio signals an ungrounded answer.
    """
    a = set(tokenize(answer))
    if not a:
        return 0.0
    c = set(tokenize(context))
    return len(a & c) / len(a)
