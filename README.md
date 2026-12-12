# GroundRAG

[![CI](https://github.com/DM-WebSoft-LLP/groundrag/actions/workflows/ci.yml/badge.svg)](https://github.com/DM-WebSoft-LLP/groundrag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9--3.12-3776AB?style=flat&logo=python&logoColor=white)
![Zero deps](https://img.shields.io/badge/runtime%20deps-0-success?style=flat)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat)
![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat)

> An AI Pod by **DMAI** — the AI studio at DM WebSoft LLP.

**RAG you can trust.** Most "chat with your documents" tools happily make things up when the answer isn't there. GroundRAG doesn't — it is built around the three things that actually matter in production RAG:

- 📌 **Enforced citations** — every answer points to the exact source chunks it came from.
- 🛑 **Refusal over hallucination** — if the answer isn't in your documents, it says so instead of inventing one.
- 📊 **A built-in faithfulness eval** — prove the guardrails work with one command, instead of hoping.

And it runs **zero-key in mock mode** — no API key, no model download, no cloud. `pip install`, and the demo works offline.

## Quickstart

```bash
pip install git+https://github.com/DM-WebSoft-LLP/groundrag.git
```

```python
from groundrag import RAG

rag = RAG()  # offline: mock embedder + extractive LLM, no key needed
rag.add("refunds", "Nimbus Cloud offers a full refund within 30 days of purchase.")
rag.add("support", "Support is available Monday to Friday, 9am to 6pm IST.")

ans = rag.ask("What is the refund window?")
print(ans.text)         # -> "...a full refund within 30 days of purchase."
print(ans.citations)    # -> [Citation(source="refunds", snippet=..., score=...)]

miss = rag.ask("Do you have a mobile app?")
print(miss.refused)     # -> True  (not in the documents — it won't guess)
```

See it run with no setup at all:

```bash
groundrag demo    # grounded answers + citations, and two refusals
groundrag eval    # scorecard: guardrails ON vs OFF
```

## How it works

```
documents ─▶ chunk ─▶ embed ─▶ vector store
                                    │
question ─▶ embed ─▶ retrieve top-k ┤
                                    ▼
                           generate (answer ONLY from context, cite chunks)
                                    ▼
                    ┌───────── guardrails ─────────┐
                    │ retrieval too weak?  → refuse │
                    │ answer not in context? → refuse│
                    │ answer not grounded? → refuse │
                    └───────────────┬───────────────┘
                                    ▼
                     grounded answer + citations   (or a clean refusal)
```

The generator only ever *proposes*; the pipeline verifies the answer is grounded in the retrieved text before returning it. Nothing the model says is trusted blindly.

## The guardrails

With `guardrails=True` (default), GroundRAG refuses — returns a clean "not found" answer — when:

1. **Retrieval is too weak** — the best chunk scores below `min_retrieval_score`.
2. **The answer isn't in the context** — the generator reports `NOT_FOUND`.
3. **The answer isn't grounded** — it doesn't sufficiently overlap the retrieved text (`min_grounding`).

```python
RAG(guardrails=False)  # raw behaviour — answers anyway, even ungrounded (for comparison)
```

## The eval harness

Score the behaviour that silently breaks RAG systems — did we refuse when we should, cite sources, and stay grounded:

```python
from groundrag import RAG, EvalCase, evaluate

cases = [
    EvalCase("What is the refund window?", answerable=True, expected_contains="30"),
    EvalCase("Do you have a mobile app?",  answerable=False),
]
print(evaluate(rag, cases))
```

```
GroundRAG eval
----------------------------------------
  refusal accuracy   100.0%   (refuse iff unanswerable)
  faithfulness       100.0%   (answers grounded in context)
  citation rate      100.0%   (answers that cite a source)
  answer correctness 100.0%   (expected fact present)
  retrieval hit rate 100.0%   (right chunk retrieved)
```

Run `groundrag eval` to see the same scorecard with guardrails **off** — refusal accuracy and faithfulness drop as the unanswerable questions get answered anyway. That gap is exactly what GroundRAG protects.

## Going to production

Mock mode is a **lexical** baseline (a hashing embedder + extractive answers) — ideal offline, in tests, and in CI. For semantic retrieval and natural-language answers, plug in real components; the guardrails, citations, and eval are unchanged:

```python
from groundrag import RAG, ClaudeLLM

rag = RAG(
    embedder=MySemanticEmbedder(),      # implement Embedder over any model
    llm=ClaudeLLM(),                    # needs ANTHROPIC_API_KEY (stdlib only, no SDK)
)
```

`Embedder` is a tiny protocol (`embed(text) -> list[float]`, `dim`), so sentence-transformers, OpenAI, Voyage, or your own service all drop in.

## Honest limits

The mock embedder matches on shared vocabulary, not meaning — great for demos and deterministic tests, not a substitute for a semantic model in production. GroundRAG raises the floor on *trust* (citations, refusal, evals); retrieval quality is still only as good as the embedder and documents you give it.

## Built by DM WebSoft

**DM WebSoft** builds AI-native applications that are safe for production — grounded, cited, and evaluated. 10+ years, 500+ projects.

📧 **bhargav@dmwebsoft.com** · 💬 **WhatsApp [+91 97128 00450](https://wa.me/919712800450)** · 🌐 [dmwebsoft.com](https://www.dmwebsoft.com)

## License

MIT © DM WebSoft LLP.
