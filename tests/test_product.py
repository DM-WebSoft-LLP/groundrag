from __future__ import annotations

import pytest

from groundrag import RAG, MockReranker
from groundrag.cli import KNOWLEDGE_BASE
from groundrag.types import Chunk, RetrievedChunk

# -- reranking -------------------------------------------------------------

def test_reranker_scores_relevant_passage_higher():
    rr = MockReranker()
    relevant = "Our refund policy allows returns within 30 days."
    irrelevant = "The mobile app supports offline mode and dark theme."
    assert rr.score("refund policy", relevant) > rr.score("refund policy", irrelevant)


def test_reranker_reorders_above_raw_retrieval():
    # The embedder put the irrelevant chunk first (higher cosine); rerank fixes it.
    candidates = [
        RetrievedChunk(Chunk(id=0, doc_id="a", text="The mobile app supports offline mode."), 0.9),
        RetrievedChunk(
            Chunk(id=1, doc_id="b", text="Our refund policy allows returns within 30 days."), 0.5
        ),
    ]
    reranked = MockReranker().rerank("refund policy", candidates)
    assert reranked[0].chunk.id == 1  # the relevant one is now first


def test_pipeline_with_reranker_still_grounds_and_refuses():
    rag = RAG(reranker=MockReranker())
    rag.add_many(KNOWLEDGE_BASE)
    good = rag.ask("What is the refund window?")
    assert not good.refused and good.grounded and "30" in good.text
    assert rag.ask("Do you have a mobile app?").refused


# -- server ----------------------------------------------------------------

def test_server_api_and_ui():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from groundrag.server import create_app

    client = TestClient(create_app())

    assert client.get("/health").json()["status"] == "ok"
    assert "<html" in client.get("/").text.lower()

    answered = client.post("/ask", json={"question": "What is the refund window?"})
    assert answered.status_code == 200
    data = answered.json()
    assert not data["refused"]
    assert data["citations"]
    assert "30" in data["text"]

    refused = client.post("/ask", json={"question": "Do you have a mobile app?"})
    assert refused.json()["refused"] is True

    added = client.post(
        "/documents", json={"id": "warranty", "text": "The warranty lasts 2 years."}
    )
    assert added.json()["chunks"] >= 1


def test_bm25_scores_keyword_overlap():
    from groundrag.bm25 import BM25Index
    idx = BM25Index()
    idx.add(0, "The refund policy allows returns within 30 days")
    idx.add(1, "Our office is located in Dubai Marina")
    assert idx.score("refund policy", 0) > idx.score("refund policy", 1)


def test_hybrid_retrieval_grounds_and_refuses():
    from groundrag import RAG
    from groundrag.cli import KNOWLEDGE_BASE
    rag = RAG(hybrid=True)
    rag.add_many(KNOWLEDGE_BASE)
    good = rag.ask("What is the refund window?")
    assert not good.refused and good.grounded and "30" in good.text
    assert rag.ask("Do you have a mobile app?").refused


def test_hybrid_plus_reranker_compose():
    from groundrag import RAG, MockReranker
    from groundrag.cli import KNOWLEDGE_BASE
    rag = RAG(hybrid=True, reranker=MockReranker())
    rag.add_many(KNOWLEDGE_BASE)
    assert rag.ask("What is the refund window?").grounded


def test_answer_to_dict_json_serializable():
    import json

    from groundrag import RAG
    from groundrag.cli import KNOWLEDGE_BASE
    rag = RAG()
    rag.add_many(KNOWLEDGE_BASE)
    d = rag.ask("What is the refund window?").to_dict()
    assert d["grounded"] and d["citations"] and "source" in d["citations"][0]
    json.dumps(d)  # must not raise
