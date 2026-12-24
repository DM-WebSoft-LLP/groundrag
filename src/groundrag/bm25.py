"""A small BM25 lexical index, for hybrid (keyword + semantic) retrieval.

Embedding search matches on meaning but can miss an exact term (a product name,
an error code, an ID). BM25 matches on the words themselves. Blending the two
recalls more of the right chunks than either alone.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: Dict[int, Counter] = {}     # doc id -> term frequencies
        self._len: Dict[int, int] = {}        # doc id -> length in tokens
        self._df: Counter = Counter()         # term -> number of docs containing it

    @property
    def _avgdl(self) -> float:
        return (sum(self._len.values()) / len(self._len)) if self._len else 0.0

    def add(self, doc_id: int, text: str) -> None:
        toks = tokenize(text)
        tf = Counter(toks)
        self._tf[doc_id] = tf
        self._len[doc_id] = len(toks)
        for term in tf:
            self._df[term] += 1

    def _idf(self, term: str) -> float:
        n = len(self._len)
        df = self._df.get(term, 0)
        # BM25+ style idf, always positive.
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str, doc_id: int) -> float:
        tf = self._tf.get(doc_id)
        if not tf:
            return 0.0
        dl = self._len[doc_id]
        avgdl = self._avgdl or 1.0
        total = 0.0
        for term in tokenize(query):
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / avgdl)
            total += self._idf(term) * (f * (self.k1 + 1)) / denom
        return total
