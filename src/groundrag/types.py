"""Core value types for GroundRAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Document:
    """A source document to be indexed."""

    id: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    """A slice of a document, the unit that gets embedded and retrieved."""

    id: int
    doc_id: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """A chunk returned by the vector store, with its similarity score."""

    chunk: Chunk
    score: float


@dataclass
class Citation:
    """A source the answer is grounded in. Every grounded answer carries these."""

    source: str
    snippet: str
    score: float
    chunk_id: int


@dataclass
class Answer:
    """The result of asking a question.

    If ``refused`` is True the pipeline could not ground an answer in the
    documents and declined to guess. Otherwise ``text`` is supported by
    ``citations`` and ``grounded`` is True.
    """

    text: str
    grounded: bool
    refused: bool
    confidence: float
    citations: List[Citation] = field(default_factory=list)
    retrieved: List[RetrievedChunk] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when a grounded, cited answer was produced."""
        return not self.refused and self.grounded and bool(self.citations)

    def to_dict(self) -> Dict[str, object]:
        """A JSON-serializable view of the answer (text, flags, citations)."""
        return {
            "text": self.text,
            "grounded": self.grounded,
            "refused": self.refused,
            "confidence": self.confidence,
            "citations": [
                {"source": c.source, "snippet": c.snippet, "score": c.score,
                 "chunk_id": c.chunk_id}
                for c in self.citations
            ],
        }
