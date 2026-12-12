"""A minimal in-memory vector store with cosine top-k search."""

from __future__ import annotations

from typing import List, Tuple

from .types import Chunk, RetrievedChunk


def cosine(a: List[float], b: List[float]) -> float:
    """Dot product; vectors from the embedders are already L2-normalized."""
    return sum(x * y for x, y in zip(a, b))


class InMemoryVectorStore:
    """Holds chunk vectors and returns the most similar chunks for a query."""

    def __init__(self) -> None:
        self._items: List[Tuple[Chunk, List[float]]] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, chunk: Chunk, vector: List[float]) -> None:
        self._items.append((chunk, vector))

    def search(self, query_vector: List[float], k: int = 4) -> List[RetrievedChunk]:
        scored = [
            RetrievedChunk(chunk=chunk, score=cosine(query_vector, vector))
            for chunk, vector in self._items
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[: max(0, k)]
