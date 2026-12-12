"""A built-in faithfulness eval harness.

RAG systems fail silently: a confident, well-written answer can still be wrong
or unsupported. This harness scores the behaviour that matters — did we refuse
when we should have, cite our sources, and stay grounded — so you can prove the
guardrails work instead of hoping they do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .pipeline import RAG


@dataclass
class EvalCase:
    question: str
    answerable: bool
    expected_contains: Optional[str] = None


@dataclass
class EvalReport:
    total: int
    refusal_accuracy: float
    faithfulness: float
    citation_rate: float
    answer_correctness: float
    retrieval_hit_rate: float

    def __str__(self) -> str:
        def pct(x: float) -> str:
            return f"{100 * x:5.1f}%"

        return (
            "GroundRAG eval\n"
            "----------------------------------------\n"
            f"  cases              {self.total}\n"
            f"  refusal accuracy   {pct(self.refusal_accuracy)}   (refuse iff unanswerable)\n"
            f"  faithfulness       {pct(self.faithfulness)}   (answers grounded in context)\n"
            f"  citation rate      {pct(self.citation_rate)}   (answers that cite a source)\n"
            f"  answer correctness {pct(self.answer_correctness)}   (expected fact present)\n"
            f"  retrieval hit rate {pct(self.retrieval_hit_rate)}   (right chunk retrieved)"
        )


def evaluate(rag: RAG, cases: List[EvalCase]) -> EvalReport:
    total = len(cases)
    correct_refusal = 0
    answered = 0
    faithful = 0
    cited = 0
    answerable_total = 0
    answer_correct = 0
    retrieval_total = 0
    retrieval_hits = 0

    for case in cases:
        ans = rag.ask(case.question)

        # Refusal decision: refuse iff the question is unanswerable.
        if case.answerable != ans.refused:
            correct_refusal += 1

        if not ans.refused:
            answered += 1
            if ans.grounded:
                faithful += 1
            if ans.citations:
                cited += 1

        if case.answerable:
            answerable_total += 1
            if case.expected_contains is not None:
                needle = case.expected_contains.lower()
                if not ans.refused and needle in ans.text.lower():
                    answer_correct += 1
                retrieval_total += 1
                if any(needle in r.chunk.text.lower() for r in ans.retrieved):
                    retrieval_hits += 1

    def ratio(num: int, den: int) -> float:
        return num / den if den else 1.0

    return EvalReport(
        total=total,
        refusal_accuracy=ratio(correct_refusal, total),
        faithfulness=ratio(faithful, answered),
        citation_rate=ratio(cited, answered),
        answer_correctness=ratio(answer_correct, answerable_total),
        retrieval_hit_rate=ratio(retrieval_hits, retrieval_total),
    )
