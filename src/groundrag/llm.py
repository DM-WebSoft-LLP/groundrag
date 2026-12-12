"""Answer generators.

An LLM receives the question and the retrieved chunks and must answer *only*
from them, citing the chunks it used, or signal that the answer is not present.
The pipeline still verifies grounding afterwards — the LLM is never trusted
blindly.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

from .text import tokenize
from .types import RetrievedChunk

NOT_FOUND = "NOT_FOUND"


@dataclass
class Generation:
    text: str
    cited_ids: List[int] = field(default_factory=list)
    found: bool = True


class LLM(Protocol):
    def generate(self, question: str, retrieved: List[RetrievedChunk]) -> Generation:
        ...


class MockLLM:
    """Deterministic extractive answerer — zero-key, offline.

    It selects the sentences from the retrieved chunks that best overlap the
    question and returns them verbatim with their citations. Because the answer
    is literally lifted from the context, it is grounded by construction; when
    nothing overlaps, it reports the answer as not found instead of inventing one.
    """

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, retrieved: List[RetrievedChunk]) -> Generation:
        from .text import split_sentences

        q = set(tokenize(question))
        scored = []
        for r in retrieved:
            for sentence in split_sentences(r.chunk.text):
                overlap = len(q & set(tokenize(sentence)))
                if overlap > 0:
                    scored.append((overlap, r.chunk.id, sentence))

        if not scored:
            return Generation(text=NOT_FOUND, cited_ids=[], found=False)

        scored.sort(key=lambda t: t[0], reverse=True)
        taken: List[str] = []
        cited: List[int] = []
        seen = set()
        for _, chunk_id, sentence in scored:
            if sentence in seen:
                continue
            seen.add(sentence)
            taken.append(sentence)
            if chunk_id not in cited:
                cited.append(chunk_id)
            if len(taken) >= self.max_sentences:
                break

        return Generation(text=" ".join(taken), cited_ids=cited, found=True)


class ClaudeLLM:
    """Real natural-language answers via Anthropic's Claude.

    Uses only the standard library (no SDK). The model is instructed to answer
    strictly from the provided context, cite chunks as ``[n]``, and return
    ``NOT_FOUND`` when the answer is absent. The pipeline's grounding check still
    runs on whatever it returns.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-5-5",
        max_tokens: int = 512,
        endpoint: str = "https://api.anthropic.com/v1/messages",
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ClaudeLLM requires an Anthropic API key (ANTHROPIC_API_KEY).")
        self.model = model
        self.max_tokens = max_tokens
        self.endpoint = endpoint

    def generate(self, question: str, retrieved: List[RetrievedChunk]) -> Generation:
        if not retrieved:
            return Generation(text=NOT_FOUND, cited_ids=[], found=False)

        marker_to_id = {i + 1: r.chunk.id for i, r in enumerate(retrieved)}
        context = "\n\n".join(
            f"[{i + 1}] (source: {r.chunk.doc_id}) {r.chunk.text}" for i, r in enumerate(retrieved)
        )
        system = (
            "Answer the question using ONLY the numbered context passages. "
            "Cite every passage you use as [n] matching its number. "
            f"If the answer is not contained in the context, reply with exactly {NOT_FOUND}. "
            "Never use outside knowledge."
        )
        user = f"Context:\n{context}\n\nQuestion: {question}"

        text = self._request(system, user).strip()
        if NOT_FOUND in text:
            return Generation(text=NOT_FOUND, cited_ids=[], found=False)

        import re

        cited = []
        for marker in re.findall(r"\[(\d+)\]", text):
            cid = marker_to_id.get(int(marker))
            if cid is not None and cid not in cited:
                cited.append(cid)
        return Generation(text=text, cited_ids=cited, found=True)

    def _request(self, system: str, user: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["content"][0]["text"]
