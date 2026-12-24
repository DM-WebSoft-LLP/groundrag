# GroundRAG

[![CI](https://github.com/DM-WebSoft-LLP/groundrag/actions/workflows/ci.yml/badge.svg)](https://github.com/DM-WebSoft-LLP/groundrag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9--3.12-3776AB?style=flat&logo=python&logoColor=white)
![Zero deps](https://img.shields.io/badge/runtime%20deps-0-success?style=flat)
![Web UI + API](https://img.shields.io/badge/web%20UI%20%2B%20API-FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat)
![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat)

> An AI Pod by **DMAI** - the AI studio at DM WebSoft LLP.

**RAG you can trust.** Most "chat with your documents" tools happily make things up when the answer isn't there. GroundRAG doesn't - it is built around the three things that actually matter in production RAG:

- 📌 **Enforced citations** - every answer points to the exact source chunks it came from.
- 🛑 **Refusal over hallucination** - if the answer isn't in your documents, it says so instead of inventing one.
- 📊 **A built-in faithfulness eval** - prove the guardrails work with one command, instead of hoping.

And it runs **zero-key in mock mode** - no API key, no model download, no cloud. `pip install`, and the demo works offline.

## Quickstart

```bash
pip install groundrag-dmwebsoft          # from PyPI
# or the latest from source:
pip install git+https://github.com/DM-WebSoft-LLP/groundrag.git
```

> The distribution is `groundrag-dmwebsoft` (the plain `groundrag` name was already taken on PyPI); the import stays `import groundrag`.

```python
from groundrag import RAG

rag = RAG()  # offline: mock embedder + extractive LLM, no key needed
rag.add("refunds", "Nimbus Cloud offers a full refund within 30 days of purchase.")
rag.add("support", "Support is available Monday to Friday, 9am to 6pm IST.")

ans = rag.ask("What is the refund window?")
print(ans.text)         # -> "...a full refund within 30 days of purchase."
print(ans.citations)    # -> [Citation(source="refunds", snippet=..., score=...)]

miss = rag.ask("Do you have a mobile app?")
print(miss.refused)     # -> True  (not in the documents - it won't guess)
```

See it run with no setup at all:

```bash
groundrag demo    # grounded answers + citations, and two refusals
groundrag eval    # scorecard: guardrails ON vs OFF
```

## Web UI + API

GroundRAG ships a small [FastAPI](https://fastapi.tiangolo.com/) app - a single page to add documents and ask questions (grounded answers with citations, or a clean refusal), plus a JSON API for your own app. The core library stays zero-dependency; the server is an opt-in extra.

```bash
pip install "groundrag-dmwebsoft[server]"
groundrag serve          # -> http://127.0.0.1:8000  (demo knowledge base preloaded)
```

| Endpoint | Does |
|---|---|
| `GET /` | the web UI |
| `POST /ask` `{ "question": "..." }` | `{ text, refused, grounded, confidence, citations[] }` |
| `POST /documents` `{ "id": "...", "text": "..." }` | add a document (returns chunk count) |
| `GET /docs` | auto-generated OpenAPI docs |

## How it works

```
documents ─▶ chunk ─▶ embed ─▶ vector store
                                    │
question ─▶ embed ─▶ retrieve candidates ─▶ rerank ─▶ top-k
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

**Hybrid retrieval.** Embedding search matches on meaning but can miss an exact term (a product name, an error code, an ID). Turn on `hybrid=True` to blend semantic (cosine) and lexical (BM25) scores, so both the meaning and the exact words count. `hybrid_alpha` tunes the mix (1.0 all semantic, 0.0 all keyword). It composes with reranking.

```python
rag = RAG(hybrid=True, hybrid_alpha=0.5)   # semantic + BM25, then optionally rerank
```

**Reranking.** Embedding search is cheap but coarse, so GroundRAG can over-fetch candidates and reorder them with a sharper `(question, passage)` scorer before generation - the standard production pattern. Pass one in; the dependency-free `MockReranker` is a lexical cross-encoder stand-in, and a real cross-encoder drops in behind the same one-method interface:

```python
from groundrag import RAG, MockReranker
rag = RAG(reranker=MockReranker())   # over-fetch, rerank, keep the best few
```

## The guardrails

With `guardrails=True` (default), GroundRAG refuses - returns a clean "not found" answer - when:

1. **Retrieval is too weak** - the best chunk scores below `min_retrieval_score`.
2. **The answer isn't in the context** - the generator reports `NOT_FOUND`.
3. **The answer isn't grounded** - it doesn't sufficiently overlap the retrieved text (`min_grounding`).

```python
RAG(guardrails=False)  # raw behaviour - answers anyway, even ungrounded (for comparison)
```

## The eval harness

Score the behaviour that silently breaks RAG systems - did we refuse when we should, cite sources, and stay grounded:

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

Run `groundrag eval` to see the same scorecard with guardrails **off** - refusal accuracy and faithfulness drop as the unanswerable questions get answered anyway. That gap is exactly what GroundRAG protects.

## Going to production

Mock mode is a **lexical** baseline (a hashing embedder + extractive answers) - ideal offline, in tests, and in CI. For semantic retrieval and natural-language answers, plug in real components; the guardrails, citations, and eval are unchanged:

```python
from groundrag import RAG, ClaudeLLM

rag = RAG(
    embedder=MySemanticEmbedder(),      # implement Embedder over any model
    reranker=MyCrossEncoder(),          # optional: implement Reranker (one method)
    llm=ClaudeLLM(),                    # needs ANTHROPIC_API_KEY (stdlib only, no SDK)
)
```

`Embedder` and `Reranker` are tiny protocols, so sentence-transformers, a cross-encoder, OpenAI, Voyage, or your own service all drop in.

## Honest limits

The mock embedder and mock reranker match on shared vocabulary, not meaning - great for demos and deterministic tests, not a substitute for a semantic model or a real cross-encoder in production. GroundRAG raises the floor on *trust* (citations, refusal, evals); retrieval quality is still only as good as the embedder, reranker, and documents you give it.

## The suite

Part of DM WebSoft's **production-safety pods for AI**:

| Pod | What it does |
|---|---|
| 📌 [GroundRAG](https://github.com/DM-WebSoft-LLP/groundrag) | Grounded, cited RAG that refuses when the answer is not in your documents |
| 🛡️ [Quarantyne](https://github.com/DM-WebSoft-LLP/quarantyne) | A prompt-injection firewall for untrusted content |
| 🧾 [MCP Shield](https://github.com/DM-WebSoft-LLP/mcp-shield) | A governance gateway for MCP servers |
| ⚡ [lmbrake](https://github.com/DM-WebSoft-LLP/lmbrake) | A semantic cache that cuts LLM cost and latency |
| 🔒 [piiguard](https://github.com/DM-WebSoft-LLP/piiguard) | Detect and redact PII before it reaches an LLM |
| ❓ [abstain](https://github.com/DM-WebSoft-LLP/abstain) | Detect hallucinations by self-consistency and abstain when unsure |

## Using GroundRAG in your project? Add the badge

Paste this into your README so others can find it:

```markdown
[![Grounded by GroundRAG](https://img.shields.io/badge/grounded%20by-GroundRAG-6c7bff)](https://github.com/DM-WebSoft-LLP/groundrag)
```

[![Grounded by GroundRAG](https://img.shields.io/badge/grounded%20by-GroundRAG-6c7bff)](https://github.com/DM-WebSoft-LLP/groundrag)

## Built by DM WebSoft

**DM WebSoft** builds AI-native applications that are safe for production - grounded, cited, and evaluated. 10+ years, 500+ projects.

📧 **bhargav@dmwebsoft.com** · 💬 **WhatsApp [+91 97128 00450](https://wa.me/919712800450)** · 🌐 [dmwebsoft.com](https://www.dmwebsoft.com)

## License

MIT © DM WebSoft LLP.
