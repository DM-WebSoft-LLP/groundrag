"""The GroundRAG pipeline: index documents, then answer questions with
enforced grounding, citations, and refusal.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from .bm25 import BM25Index
from .chunking import chunk_document
from .embeddings import Embedder, MockEmbedder
from .grounding import grounding_score
from .llm import LLM, MockLLM
from .reranking import Reranker
from .store import InMemoryVectorStore
from .types import Answer, Chunk, Citation, RetrievedChunk

REFUSAL = "I couldn't find an answer to that in the provided documents."


class RAG:
    """Retrieval-augmented generation you can trust.

    Defaults run completely offline (mock embedder + extractive mock LLM), so
    ``RAG()`` works with no API key. Swap in real components for production:

        RAG(embedder=MyEmbedder(), llm=ClaudeLLM())

    With ``guardrails=True`` (the default) the pipeline refuses — returns a
    clean "not found" answer — whenever retrieval is too weak, the LLM reports
    the answer is absent, or the answer is not grounded in the retrieved text.
    Set ``guardrails=False`` to see the raw, ungrounded behaviour (useful for
    demonstrating what the eval harness catches).
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        llm: Optional[LLM] = None,
        store: Optional[InMemoryVectorStore] = None,
        *,
        reranker: Optional[Reranker] = None,
        retrieval_k: int = 4,
        rerank_candidates: int = 0,
        hybrid: bool = False,
        hybrid_alpha: float = 0.5,
        min_retrieval_score: float = 0.08,
        min_grounding: float = 0.5,
        max_chars: int = 480,
        guardrails: bool = True,
    ) -> None:
        self.embedder = embedder or MockEmbedder()
        self.llm = llm or MockLLM()
        self.store = store or InMemoryVectorStore()
        self.reranker = reranker
        self.retrieval_k = retrieval_k
        self.rerank_candidates = rerank_candidates
        self.hybrid = hybrid
        self.hybrid_alpha = hybrid_alpha
        self.min_retrieval_score = min_retrieval_score
        self.min_grounding = min_grounding
        self.max_chars = max_chars
        self.guardrails = guardrails
        self._chunks: Dict[int, Chunk] = {}
        self._bm25 = BM25Index()
        self._next_id = 0

    # -- indexing -----------------------------------------------------------

    def add(self, doc_id: str, text: str, metadata: Optional[Dict[str, str]] = None) -> int:
        chunks = chunk_document(
            doc_id, text, max_chars=self.max_chars, start_id=self._next_id, metadata=metadata
        )
        for chunk in chunks:
            self.store.add(chunk, self.embedder.embed(chunk.text))
            self._chunks[chunk.id] = chunk
            self._bm25.add(chunk.id, chunk.text)
        self._next_id += len(chunks)
        return len(chunks)

    def add_many(self, docs: Iterable[Tuple[str, str]]) -> int:
        return sum(self.add(doc_id, text) for doc_id, text in docs)

    # -- querying -----------------------------------------------------------

    def ask(self, question: str) -> Answer:
        query_vector = self.embedder.embed(question)

        # Over-fetch when we will reorder (hybrid or rerank), otherwise take top-k directly.
        over_fetch = self.hybrid or self.reranker is not None
        fetch = (self.rerank_candidates or max(self.retrieval_k * 3, self.retrieval_k)) \
            if over_fetch else self.retrieval_k
        candidates = self.store.search(query_vector, k=fetch)

        # The gate keeps its cosine-scaled meaning: is anything relevant retrieved at all?
        top_score = candidates[0].score if candidates else 0.0
        if self.guardrails and (not candidates or top_score < self.min_retrieval_score):
            return self._refuse(top_score, candidates[: self.retrieval_k])

        if self.hybrid:
            candidates = self._hybrid_order(question, candidates)
        if self.reranker is not None:
            candidates = self.reranker.rerank(question, candidates)
        retrieved = candidates[: self.retrieval_k]

        gen = self.llm.generate(question, retrieved)
        if self.guardrails and not gen.found:
            return self._refuse(top_score, retrieved)

        grounding = grounding_score(gen.text, retrieved)
        grounded = grounding >= self.min_grounding
        if self.guardrails and not grounded:
            return self._refuse(top_score, retrieved)

        return Answer(
            text=gen.text,
            grounded=grounded,
            refused=False,
            confidence=round(top_score, 3),
            citations=self._citations(gen.cited_ids, retrieved),
            retrieved=retrieved,
        )

    # -- helpers ------------------------------------------------------------

    def _hybrid_order(
        self, question: str, candidates: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        """Reorder candidates by blending min-max normalized cosine and BM25 scores."""
        if not candidates:
            return candidates
        cos = [c.score for c in candidates]
        bm = [self._bm25.score(question, c.chunk.id) for c in candidates]

        def _norm(xs: List[float]) -> List[float]:
            lo, hi = min(xs), max(xs)
            span = hi - lo
            return [(x - lo) / span for x in xs] if span > 1e-12 else [0.0 for _ in xs]

        ncos, nbm = _norm(cos), _norm(bm)
        a = self.hybrid_alpha
        blended = [a * ncos[i] + (1 - a) * nbm[i] for i in range(len(candidates))]
        order = sorted(range(len(candidates)), key=lambda i: blended[i], reverse=True)
        return [candidates[i] for i in order]

    def _refuse(self, top_score: float, retrieved: List[RetrievedChunk]) -> Answer:
        return Answer(
            text=REFUSAL,
            grounded=False,
            refused=True,
            confidence=round(top_score, 3),
            citations=[],
            retrieved=retrieved,
        )

    def _citations(self, cited_ids: List[int], retrieved: List[RetrievedChunk]) -> List[Citation]:
        score_by_id = {r.chunk.id: r.score for r in retrieved}
        ids = cited_ids or ([retrieved[0].chunk.id] if retrieved else [])
        citations: List[Citation] = []
        for cid in ids:
            chunk = self._chunks.get(cid)
            if chunk is None:
                continue
            snippet = chunk.text if len(chunk.text) <= 160 else chunk.text[:157] + "..."
            citations.append(
                Citation(
                    source=chunk.doc_id,
                    snippet=snippet,
                    score=round(score_by_id.get(cid, 0.0), 3),
                    chunk_id=cid,
                )
            )
        return citations
