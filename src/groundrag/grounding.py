"""Grounding check: does the answer actually come from the retrieved context?"""

from __future__ import annotations

from typing import List

from .text import overlap_ratio
from .types import RetrievedChunk


def grounding_score(answer_text: str, retrieved: List[RetrievedChunk]) -> float:
    """How much of the answer is supported by the retrieved chunks (0..1).

    A faithful answer reuses the documents' vocabulary; a fabricated one does
    not. This is the signal the pipeline uses to refuse rather than hallucinate.
    """
    if not answer_text or not retrieved:
        return 0.0
    context = " ".join(r.chunk.text for r in retrieved)
    return overlap_ratio(answer_text, context)
