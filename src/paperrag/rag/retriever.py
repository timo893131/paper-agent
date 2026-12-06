"""query -> first stage (BM25 / dense / hybrid RRF) -> optional cross-encoder rerank -> top k."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .embeddings import Embedder
from .rerank import Reranker
from .sparse import BM25Encoder
from .store import ChunkStore, Hit, Mode


def index_text(title: str, section: str, text: str) -> str:
    """What gets embedded, BM25-encoded and reranked: the chunk plus where it comes from.
    The same header is used for every chunking strategy so they are compared fairly."""
    header = " — ".join(x for x in (title, section) if x)
    return f"{header}\n{text}" if header else text


@dataclass
class RetrievalResult:
    query: str
    mode: Mode
    reranked: bool
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top_score(self) -> float | None:
        return self.hits[0].score if self.hits else None


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        bm25: BM25Encoder,
        reranker: Reranker | None = None,
        candidates: int = 50,
    ):
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(
        self,
        query: str,
        k: int = 8,
        mode: Mode = "hybrid",
        rerank: bool = True,
        arxiv_ids: list[str] | None = None,
    ) -> RetrievalResult:
        timings: dict[str, float] = {}
        t = time.perf_counter()
        dense = self.embedder.embed_query(query) if mode in ("dense", "hybrid") else None
        timings["embed_ms"] = (time.perf_counter() - t) * 1000
        sparse = self.bm25.encode_query(query) if mode in ("bm25", "hybrid") else None

        use_reranker = rerank and self.reranker is not None
        first_k = self.candidates if use_reranker else k
        t = time.perf_counter()
        hits = self.store.search(
            mode,
            first_k,
            dense=dense,
            sparse=sparse,
            arxiv_ids=arxiv_ids,
            prefetch_limit=self.candidates,
        )
        timings["search_ms"] = (time.perf_counter() - t) * 1000

        if use_reranker and hits:
            t = time.perf_counter()
            scores = self.reranker.score(
                query, [index_text(h.title, h.section, h.text) for h in hits]
            )
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000
            for h, s in zip(hits, scores, strict=True):
                h.score = s
            hits.sort(key=lambda h: h.score, reverse=True)
        timings = {key: round(v, 1) for key, v in timings.items()}
        return RetrievalResult(query, mode, use_reranker, hits[:k], timings)
