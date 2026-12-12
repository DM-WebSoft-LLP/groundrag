"""A small FastAPI app that turns GroundRAG into a live, demoable product.

Install the extra and run it:

    pip install "groundrag-dmwebsoft[server]"
    groundrag serve            # -> http://127.0.0.1:8000

The page lets you add documents and ask questions, and shows the grounded
answer with its citations — or a refusal when the answer isn't in the docs.
The JSON API (`POST /documents`, `POST /ask`) is the same thing for apps.
"""

from __future__ import annotations

import os
from typing import List, Optional

try:
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised via the error message
    raise ImportError(
        "GroundRAG's server needs FastAPI. Install it with:  pip install \"groundrag-dmwebsoft[server]\""
    ) from exc

from .cli import KNOWLEDGE_BASE
from .pipeline import RAG
from .reranking import MockReranker


class DocumentIn(BaseModel):
    id: str
    text: str


class AskIn(BaseModel):
    question: str


class CitationOut(BaseModel):
    source: str
    snippet: str
    score: float
    chunk_id: int


class AnswerOut(BaseModel):
    question: str
    text: str
    refused: bool
    grounded: bool
    confidence: float
    citations: List[CitationOut]


def _default_rag() -> RAG:
    rag = RAG(reranker=MockReranker())
    rag.add_many(KNOWLEDGE_BASE)
    return rag


def create_app(rag: Optional[RAG] = None) -> "FastAPI":
    app = FastAPI(title="GroundRAG", description="RAG you can trust.", version="0.2.2")
    app.state.rag = rag or _default_rag()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "reranker": app.state.rag.reranker is not None}

    @app.post("/documents")
    def add_document(doc: DocumentIn) -> dict:
        chunks = app.state.rag.add(doc.id, doc.text)
        return {"id": doc.id, "chunks": chunks}

    @app.post("/reset")
    def reset() -> dict:
        app.state.rag = _default_rag()
        return {"status": "reset"}

    @app.post("/ask", response_model=AnswerOut)
    def ask(body: AskIn) -> AnswerOut:
        ans = app.state.rag.ask(body.question)
        return AnswerOut(
            question=body.question,
            text=ans.text,
            refused=ans.refused,
            grounded=ans.grounded,
            confidence=ans.confidence,
            citations=[
                CitationOut(source=c.source, snippet=c.snippet, score=c.score, chunk_id=c.chunk_id)
                for c in ans.citations
            ],
        )

    return app


def main() -> int:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Running the server needs uvicorn. Install:  pip install \"groundrag-dmwebsoft[server]\""
        ) from exc

    # Env-configurable so the same server runs locally and in a container
    # (e.g. a Hugging Face Space: GROUNDRAG_HOST=0.0.0.0, PORT=7860).
    host = os.environ.get("GROUNDRAG_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT") or os.environ.get("GROUNDRAG_PORT") or "8000")
    print(f"GroundRAG server on http://{host}:{port}  (preloaded demo knowledge base)")
    uvicorn.run(create_app(), host=host, port=port)
    return 0


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>GroundRAG - RAG you can trust</title>
<style>
  :root { --bg:#0f1117; --panel:#171a23; --line:#262b38; --ink:#e7ebf3; --muted:#8b93a7;
          --accent:#6c7bff; --good:#2ecc71; --warn:#f0a73b; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }
  header { padding:28px 24px 10px; max-width:860px; margin:0 auto; }
  h1 { margin:0; font-size:26px; } h1 span { color:var(--accent); }
  .sub { color:var(--muted); margin-top:4px; }
  main { max-width:860px; margin:0 auto; padding:16px 24px 60px; display:grid; gap:16px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:6px; text-transform:uppercase; letter-spacing:.04em; }
  input, textarea { width:100%; background:#0c0e14; border:1px solid var(--line); color:var(--ink);
                    border-radius:8px; padding:10px 12px; font:inherit; }
  textarea { min-height:70px; resize:vertical; }
  .row { display:flex; gap:10px; margin-top:10px; }
  button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:10px 16px;
           font-weight:600; cursor:pointer; }
  button.ghost { background:transparent; border:1px solid var(--line); color:var(--muted); }
  .ans { border-left:3px solid var(--good); }
  .ans.refused { border-left-color:var(--warn); }
  .ans .label { font-size:12px; letter-spacing:.04em; text-transform:uppercase; }
  .ans.refused .label { color:var(--warn); } .ans .label { color:var(--good); }
  .cite { background:#0c0e14; border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin-top:8px; }
  .cite .src { color:var(--accent); font-weight:600; font-size:13px; }
  .cite .snip { color:var(--muted); font-size:13px; margin-top:3px; }
  .hint { color:var(--muted); font-size:13px; }
  .ex { color:var(--accent); cursor:pointer; text-decoration:underline; }
</style>
</head>
<body>
<header>
  <h1>Ground<span>RAG</span></h1>
  <div class="sub">RAG you can trust - grounded answers, enforced citations, refusal over hallucination.</div>
</header>
<main>
  <div class="card">
    <label>Ask a question</label>
    <input id="q" placeholder="e.g. What is the refund window?" autofocus/>
    <div class="row">
      <button onclick="ask()">Ask</button>
      <button class="ghost" onclick="reset()">Reset docs</button>
    </div>
    <div class="hint" style="margin-top:10px">
      Try:
      <span class="ex" onclick="fill('What is the refund window?')">refund window</span> &middot;
      <span class="ex" onclick="fill('Where is my data stored by default?')">data residency</span> &middot;
      <span class="ex" onclick="fill('Do you have a mobile app?')">something not in the docs</span>
    </div>
  </div>

  <div id="out"></div>

  <div class="card">
    <label>Add a document</label>
    <input id="docid" placeholder="id (e.g. pricing)"/>
    <textarea id="doctext" placeholder="Paste text the assistant may answer from..." style="margin-top:8px"></textarea>
    <div class="row"><button onclick="addDoc()">Add document</button></div>
    <div class="hint" style="margin-top:8px">A small demo knowledge base is preloaded.</div>
  </div>
</main>
<script>
  const out = document.getElementById('out');
  function fill(t){ document.getElementById('q').value = t; ask(); }
  async function ask(){
    const q = document.getElementById('q').value.trim(); if(!q) return;
    const r = await fetch('/ask',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({question:q})});
    const a = await r.json();
    let html = `<div class="card ans ${a.refused?'refused':''}">
      <div class="label">${a.refused?'Refused - not in the documents':'Grounded answer'} &middot; confidence ${a.confidence}</div>
      <div style="margin-top:6px">${a.text}</div>`;
    for(const c of a.citations){
      html += `<div class="cite"><div class="src">[${c.source}] &middot; score ${c.score}</div><div class="snip">${c.snippet}</div></div>`;
    }
    html += `</div>`;
    out.innerHTML = html;
  }
  async function addDoc(){
    const id = document.getElementById('docid').value.trim();
    const text = document.getElementById('doctext').value.trim();
    if(!id || !text) return;
    const r = await fetch('/documents',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({id,text})});
    const j = await r.json();
    document.getElementById('docid').value=''; document.getElementById('doctext').value='';
    out.innerHTML = `<div class="card"><div class="hint">Added "${j.id}" (${j.chunks} chunk${j.chunks==1?'':'s'}). Ask away.</div></div>`;
  }
  async function reset(){ await fetch('/reset',{method:'POST'}); out.innerHTML = `<div class="card"><div class="hint">Knowledge base reset to the demo set.</div></div>`; }
  document.getElementById('q').addEventListener('keydown', e => { if(e.key==='Enter') ask(); });
</script>
</body>
</html>"""
