"""Embedders turn text into vectors for similarity search.

The default :class:`MockEmbedder` needs no API key or model download: it is a
signed hashing vectorizer, so cosine similarity reflects shared vocabulary.
That is a *lexical* baseline — perfect for offline demos, tests, and CI. For
semantic retrieval in production, implement :class:`Embedder` over a real model
(sentence-transformers, OpenAI, Voyage, …) and pass it to ``RAG``.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> List[float]:
        ...


def _norm(vec: List[float]) -> List[float]:
    length = math.sqrt(sum(v * v for v in vec))
    if length == 0.0:
        return vec
    return [v / length for v in vec]


class MockEmbedder:
    """Deterministic, dependency-free hashing embedder.

    Each token is hashed to a bucket and a sign; counts accumulate into a fixed
    dimensional vector that is L2-normalized. Identical text always yields an
    identical vector, so tests and demos are reproducible.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _bucket_and_sign(self, token: str) -> "tuple[int, float]":
        digest = hashlib.md5(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return bucket, sign

    def embed(self, text: str) -> List[float]:
        # Local import avoids a cycle (text imports nothing from here).
        from .text import tokenize

        vec = [0.0] * self.dim
        for token in tokenize(text):
            bucket, sign = self._bucket_and_sign(token)
            vec[bucket] += sign
        return _norm(vec)

    def embed_many(self, texts: List[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]
