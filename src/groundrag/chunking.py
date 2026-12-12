"""Split documents into retrievable chunks.

Sentence-aware packing: sentences are grouped up to a character budget, with a
one-sentence overlap between neighbours so a fact split across a boundary is
still fully present in at least one chunk.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .text import split_sentences
from .types import Chunk


def chunk_document(
    doc_id: str,
    text: str,
    *,
    max_chars: int = 480,
    overlap_sentences: int = 1,
    start_id: int = 0,
    metadata: Optional[Dict[str, str]] = None,
) -> List[Chunk]:
    metadata = metadata or {}
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    current: List[str] = []
    current_len = 0
    cid = start_id

    def flush() -> None:
        nonlocal current, current_len, cid
        if not current:
            return
        chunks.append(Chunk(id=cid, doc_id=doc_id, text=" ".join(current), metadata=dict(metadata)))
        cid += 1

    for sentence in sentences:
        # +1 for the joining space.
        if current and current_len + len(sentence) + 1 > max_chars:
            flush()
            current = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current_len = sum(len(s) + 1 for s in current)
        current.append(sentence)
        current_len += len(sentence) + 1

    flush()
    return chunks
