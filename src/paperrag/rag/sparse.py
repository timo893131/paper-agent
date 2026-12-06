"""BM25 as a Qdrant sparse vector.

Document vectors carry the BM25 term-frequency part, tf*(k1+1) / (tf + k1*(1-b+b*len/avg_len));
the collection is created with modifier=IDF, so Qdrant multiplies in the inverse document
frequency from its own up-to-date corpus statistics. Query vectors are each unique term with
weight 1. The score is therefore standard BM25, apart from avg_len being a fixed constant
(as in fastembed's Bm25) instead of a running corpus average.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client import models

# Short English stopword list; no stemming (keeps the encoder dependency-free and predictable).
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how if in
    into is it its may might more most no not of on or our over such than that the their them
    then there these they this those to under up was we were what when where which while who
    why will with would you your also via using use used both each between""".split()  # noqa: SIM905
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def terms(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def term_index(term: str) -> int:
    return zlib.crc32(term.encode())  # uint32, stable across processes (unlike hash())


class BM25Encoder:
    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_len: float = 256.0):
        self.k1, self.b, self.avg_len = k1, b, avg_len

    def encode_document(self, text: str) -> models.SparseVector:
        toks = terms(text)
        tf = Counter(term_index(t) for t in toks)
        norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avg_len)
        idx = sorted(tf)
        return models.SparseVector(
            indices=idx, values=[tf[i] * (self.k1 + 1) / (tf[i] + norm) for i in idx]
        )

    def encode_query(self, text: str) -> models.SparseVector:
        idx = sorted({term_index(t) for t in terms(text)})
        return models.SparseVector(indices=idx, values=[1.0] * len(idx))
