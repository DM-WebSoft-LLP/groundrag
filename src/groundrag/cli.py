"""Command line: `groundrag demo` and `groundrag eval` — both zero-key."""

from __future__ import annotations

import argparse
from typing import List, Tuple

from .eval import EvalCase, evaluate
from .pipeline import RAG
from .reranking import MockReranker

# A small fictional knowledge base so the demo is self-contained and offline.
KNOWLEDGE_BASE: List[Tuple[str, str]] = [
    (
        "refund-policy",
        "Nimbus Cloud offers a 30-day money-back guarantee. You can request a full "
        "refund within 30 days of purchase. Refunds are returned to the original "
        "payment method within 5 business days.",
    ),
    (
        "support",
        "Standard support is available Monday to Friday, 9am to 6pm IST. Priority "
        "support with a 1-hour response time is included on the Business and "
        "Enterprise plans.",
    ),
    (
        "data-residency",
        "Customer data is stored in the Mumbai region by default. Enterprise "
        "customers can choose a European data region instead.",
    ),
    (
        "pricing",
        "The Starter plan costs 499 rupees per month. The Business plan costs 1999 "
        "rupees per month. The Enterprise plan uses custom pricing.",
    ),
    (
        "sla",
        "Nimbus Cloud guarantees 99.9% uptime on the Business plan. The Enterprise "
        "plan guarantees 99.95% uptime. Scheduled maintenance is announced 48 "
        "hours in advance.",
    ),
]

EVAL_CASES: List[EvalCase] = [
    EvalCase("What is the refund window?", answerable=True, expected_contains="30"),
    EvalCase("When is standard support available?", answerable=True, expected_contains="Monday"),
    EvalCase("Where is my data stored by default?", answerable=True, expected_contains="Mumbai"),
    EvalCase("How much does the Business plan cost?", answerable=True, expected_contains="1999"),
    EvalCase(
        "What uptime is guaranteed on Enterprise?", answerable=True, expected_contains="99.95"
    ),
    EvalCase("Do you have a mobile app?", answerable=False),
    EvalCase("What is your phone number?", answerable=False),
]


def _build(guardrails: bool = True) -> RAG:
    rag = RAG(guardrails=guardrails, reranker=MockReranker())
    rag.add_many(KNOWLEDGE_BASE)
    return rag


def _demo() -> None:
    rag = _build()
    print("GroundRAG demo - grounded answers with citations (mock engine, offline)")
    print("=" * 72)
    for case in EVAL_CASES:
        ans = rag.ask(case.question)
        print(f"\n> {case.question}")
        if ans.refused:
            print(f"  [refused] {ans.text}  (confidence {ans.confidence})")
        else:
            print(f"  {ans.text}")
            for c in ans.citations:
                print(f"    - [{c.source}] \"{c.snippet}\"  (score {c.score})")
    print("\n" + "-" * 72)
    print("Note the last two questions are refused, not answered - the answer")
    print("isn't in the documents, so GroundRAG declines instead of inventing one.")


def _eval() -> None:
    print(evaluate(_build(guardrails=True), EVAL_CASES))
    print("\nSame questions with guardrails OFF (no refusal, no grounding gate):\n")
    print(evaluate(_build(guardrails=False), EVAL_CASES))
    print("\nGuardrails ON keeps refusal accuracy and faithfulness high by declining")
    print("the unanswerable questions. That gap is exactly what GroundRAG protects.")


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="groundrag", description="Trustworthy RAG, zero-key.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="Answer sample questions with citations and refusal.")
    sub.add_parser("eval", help="Score the pipeline with the built-in eval harness.")
    sub.add_parser("serve", help="Run the web UI + JSON API (needs the 'server' extra).")
    args = parser.parse_args(argv)

    if args.command == "eval":
        _eval()
    elif args.command == "serve":
        from .server import main as serve_main

        return serve_main()
    else:
        _demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
