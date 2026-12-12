"""GroundRAG - RAG you can trust.

Grounded answers with enforced citations, refusal when the answer isn't in your
documents, and a built-in faithfulness eval. Runs zero-key in mock mode.

    from groundrag import RAG

    rag = RAG()                      # offline: mock embedder + extractive LLM
    rag.add("policy", "Refunds are available within 30 days of purchase.")
    ans = rag.ask("What is the refund window?")
    print(ans.text)                  # -> the grounded sentence
    print(ans.citations)             # -> where it came from
    print(rag.ask("Do you ship to Mars?").refused)  # -> True (not in the docs)

An AI Pod by DMAI / DM WebSoft LLP.
"""

from __future__ import annotations

from .embeddings import Embedder, MockEmbedder
from .eval import EvalCase, EvalReport, evaluate
from .grounding import grounding_score
from .llm import ClaudeLLM, Generation, MockLLM
from .pipeline import RAG, REFUSAL
from .reranking import MockReranker, Reranker
from .store import InMemoryVectorStore, cosine
from .types import Answer, Chunk, Citation, Document, RetrievedChunk

__version__ = "0.2.1"

__all__ = [
    "RAG",
    "REFUSAL",
    "Answer",
    "Chunk",
    "Citation",
    "ClaudeLLM",
    "Document",
    "Embedder",
    "EvalCase",
    "EvalReport",
    "Generation",
    "InMemoryVectorStore",
    "MockEmbedder",
    "MockLLM",
    "MockReranker",
    "Reranker",
    "RetrievedChunk",
    "__version__",
    "cosine",
    "evaluate",
    "grounding_score",
]
