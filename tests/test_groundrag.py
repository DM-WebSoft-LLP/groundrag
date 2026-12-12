from __future__ import annotations

import math

from groundrag import (
    RAG,
    EvalCase,
    MockEmbedder,
    MockLLM,
    evaluate,
    grounding_score,
)
from groundrag.chunking import chunk_document
from groundrag.cli import EVAL_CASES, KNOWLEDGE_BASE
from groundrag.store import InMemoryVectorStore

# -- embeddings ------------------------------------------------------------

def test_embedder_is_deterministic_and_normalized():
    emb = MockEmbedder(dim=128)
    v1 = emb.embed("refund policy within thirty days")
    v2 = emb.embed("refund policy within thirty days")
    assert v1 == v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-9)


def test_similar_text_scores_higher_than_unrelated():
    from groundrag.store import cosine

    emb = MockEmbedder()
    q = emb.embed("how do refunds work")
    close = emb.embed("refunds are processed within five days")
    far = emb.embed("the sky is blue today")
    assert cosine(q, close) > cosine(q, far)


# -- chunking --------------------------------------------------------------

def test_chunking_splits_and_ids_are_sequential():
    text = "First sentence here. Second one follows. Third sentence as well. " * 10
    chunks = chunk_document("doc", text, max_chars=120, start_id=5)
    assert len(chunks) > 1
    assert [c.id for c in chunks] == list(range(5, 5 + len(chunks)))
    assert all(c.doc_id == "doc" for c in chunks)


# -- store -----------------------------------------------------------------

def test_store_returns_top_k_in_order():
    emb = MockEmbedder()
    store = InMemoryVectorStore()
    from groundrag.types import Chunk

    for i, t in enumerate(["refund money back", "support hours monday", "uptime sla"]):
        store.add(Chunk(id=i, doc_id="d", text=t), emb.embed(t))
    results = store.search(emb.embed("refund"), k=2)
    assert len(results) == 2
    assert results[0].score >= results[1].score
    assert results[0].chunk.text == "refund money back"


# -- mock llm --------------------------------------------------------------

def test_mock_llm_extracts_grounded_sentence():
    from groundrag.types import Chunk, RetrievedChunk

    chunk = Chunk(id=0, doc_id="d", text="Refunds are available within 30 days. We ship worldwide.")
    gen = MockLLM().generate("refund within how many days", [RetrievedChunk(chunk, 0.9)])
    assert gen.found
    assert "30 days" in gen.text
    assert gen.cited_ids == [0]


def test_mock_llm_reports_not_found_when_nothing_overlaps():
    from groundrag.types import Chunk, RetrievedChunk

    chunk = Chunk(id=0, doc_id="d", text="Refunds are available within 30 days.")
    gen = MockLLM().generate("what is the capital of France", [RetrievedChunk(chunk, 0.1)])
    assert not gen.found


# -- grounding -------------------------------------------------------------

def test_grounding_score_high_for_extracted_low_for_fabricated():
    from groundrag.types import Chunk, RetrievedChunk

    r = [RetrievedChunk(Chunk(id=0, doc_id="d", text="Refunds within 30 days of purchase."), 0.9)]
    assert grounding_score("Refunds within 30 days", r) > 0.8
    assert grounding_score("Bitcoin reached a new all-time high", r) < 0.3


# -- pipeline --------------------------------------------------------------

def _kb_rag(guardrails: bool = True) -> RAG:
    rag = RAG(guardrails=guardrails)
    rag.add_many(KNOWLEDGE_BASE)
    return rag


def test_answerable_question_is_grounded_and_cited():
    ans = _kb_rag().ask("What is the refund window?")
    assert not ans.refused
    assert ans.grounded
    assert ans.ok
    assert "30" in ans.text
    assert ans.citations and ans.citations[0].source == "refund-policy"


def test_unanswerable_question_is_refused_not_hallucinated():
    ans = _kb_rag().ask("Do you have a mobile app?")
    assert ans.refused
    assert ans.citations == []


def test_guardrails_off_does_not_refuse_the_unanswerable():
    ans = _kb_rag(guardrails=False).ask("Do you have a mobile app?")
    assert not ans.refused  # raw behaviour: answers anyway (ungrounded)


# -- eval ------------------------------------------------------------------

def test_eval_with_guardrails_is_perfect_and_better_than_without():
    on = evaluate(_kb_rag(guardrails=True), EVAL_CASES)
    off = evaluate(_kb_rag(guardrails=False), EVAL_CASES)
    assert on.refusal_accuracy == 1.0
    assert on.faithfulness == 1.0
    assert on.citation_rate == 1.0
    assert on.answer_correctness == 1.0
    assert on.retrieval_hit_rate == 1.0
    # Guardrails measurably help on the unanswerable questions.
    assert off.refusal_accuracy < on.refusal_accuracy


def test_eval_report_renders():
    report = evaluate(_kb_rag(), [EvalCase("What is the refund window?", True, "30")])
    text = str(report)
    assert "GroundRAG eval" in text and "faithfulness" in text
