"""Rerankers reorder retrieved chunks by a sharper relevance signal.

Embedding search is cheap but coarse. The usual production pattern is to
*over-fetch* candidates with the embedder, then rerank them with a stronger
(query, passage) scorer and keep only the best few. GroundRAG follows that
pattern.

The default :class:`MockReranker` is a dependency-free lexical cross-encoder
stand-in: it scores how well each passage covers the *query's* terms (not just
shares a common word), rewards adjacent-term matches, and penalises padding.
Swap in a real cross-encoder for production — the interface is one method.
"""

from __future__ import annotations

import math
from typing import List, Protocol

from .text import tokenize
from .types import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, question: str, candidates: List[RetrievedChunk]) -> List[RetrievedChunk]:
        ...


def _bigrams(tokens: List[str]) -> set:
    return set(zip(tokens, tokens[1:]))


class MockReranker:
    """Deterministic lexical reranker.

    Reorders candidates by a joint (query, passage) score; it does not change
    each chunk's stored retrieval score, only the order in which chunks are
    passed on to generation.
    """

    def __init__(self, coverage_weight: float = 1.0, density_weight: float = 0.3,
                 bigram_weight: float = 0.5) -> None:
        self.coverage_weight = coverage_weight
        self.density_weight = density_weight
        self.bigram_weight = bigram_weight

    def score(self, question: str, text: str) -> float:
        q_tokens = tokenize(question)
        q_set = set(q_tokens)
        if not q_set:
            return 0.0
        c_tokens = tokenize(text)
        c_set = set(c_tokens)

        hits = len(q_set & c_set)
        coverage = hits / len(q_set)                       # recall of query terms
        density = hits / math.sqrt(len(c_tokens) + 1)      # precision, length-penalised
        bigram_hits = len(_bigrams(q_tokens) & _bigrams(c_tokens))

        return (
            self.coverage_weight * coverage
            + self.density_weight * density
            + self.bigram_weight * bigram_hits
        )

    def rerank(self, question: str, candidates: List[RetrievedChunk]) -> List[RetrievedChunk]:
        # Stable sort by the joint score; ties keep the embedder's order.
        scored = [(self.score(question, c.chunk.text), i, c) for i, c in enumerate(candidates)]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [c for _, _, c in scored]
