"""Qdrant index: one collection per (chunking strategy, embedding model).

Each point holds the chunk text and its provenance as payload, a dense vector and a BM25 sparse
vector. Hybrid search runs both queries as prefetches and fuses them with Reciprocal Rank
Fusion on the server, in one round trip.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

from qdrant_client import QdrantClient, models

from .chunking import Chunk

Mode = Literal["bm25", "dense", "hybrid"]
DENSE, SPARSE = "dense", "bm25"


@dataclass
class Hit:
    chunk_id: str
    arxiv_id: str
    title: str
    text: str
    page_start: int
    page_end: int
    section: str
    char_start: int
    char_end: int
    score: float  # first-stage score (BM25, cosine or RRF), replaced by the reranker score
    first_stage_score: float = 0.0
    first_stage_rank: int = 0

    @classmethod
    def from_payload(cls, p: dict[str, Any], score: float, rank: int) -> Hit:
        return cls(
            chunk_id=p["chunk_id"],
            arxiv_id=p["arxiv_id"],
            title=p.get("title", ""),
            text=p["text"],
            page_start=p["page_start"],
            page_end=p["page_end"],
            section=p.get("section", ""),
            char_start=p["char_start"],
            char_end=p["char_end"],
            score=score,
            first_stage_score=score,
            first_stage_rank=rank,
        )


def collection_name(prefix: str, strategy: str, embedding_model: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", embedding_model.split("/")[-1].lower()).strip("-")
    return f"{prefix}_{strategy}_{slug}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


TIE_MARGIN = 10  # extra results fetched so ties at the cut-off are broken deterministically


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim
        self._ready = False

    def ensure(self) -> None:
        if self._ready:
            return
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            self.client.create_payload_index(
                self.collection, "arxiv_id", field_schema=models.PayloadSchemaType.KEYWORD
            )
        self._ready = True

    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[models.SparseVector],
        title: str,
        batch: int = 128,
    ) -> None:
        self.ensure()
        points = [
            models.PointStruct(
                id=point_id(c.chunk_id),
                vector={DENSE: d, SPARSE: s},
                payload={**asdict(c), "title": title},
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), batch):
            self.client.upsert(self.collection, points[i : i + batch], wait=True)

    def _filter(self, arxiv_ids: list[str] | None) -> models.Filter | None:
        if not arxiv_ids:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="arxiv_id", match=models.MatchAny(any=arxiv_ids))]
        )

    def delete_paper(self, arxiv_id: str) -> None:
        self.ensure()
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=self._filter([arxiv_id])),
            wait=True,
        )

    def count(self, arxiv_id: str | None = None) -> int:
        self.ensure()
        f = self._filter([arxiv_id]) if arxiv_id else None
        return self.client.count(self.collection, count_filter=f, exact=True).count

    def spans(self, arxiv_ids: list[str]) -> list[tuple[str, int, int]]:
        """(arxiv_id, char_start, char_end) of every chunk of these papers (for nDCG's ideal)."""
        self.ensure()
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=self._filter(arxiv_ids),
                limit=1000,
                offset=offset,
                with_payload=["arxiv_id", "char_start", "char_end"],
                with_vectors=False,
            )
            out += [
                (p.payload["arxiv_id"], p.payload["char_start"], p.payload["char_end"])
                for p in points
            ]
            if offset is None:
                return out

    def search(
        self,
        mode: Mode,
        limit: int,
        dense: list[float] | None = None,
        sparse: models.SparseVector | None = None,
        arxiv_ids: list[str] | None = None,
        prefetch_limit: int | None = None,
    ) -> list[Hit]:
        self.ensure()
        flt = self._filter(arxiv_ids)
        if mode == "dense":
            kwargs: dict[str, Any] = {"query": dense, "using": DENSE}
        elif mode == "bm25":
            if not sparse or not sparse.indices:
                return []  # nothing but stopwords
            kwargs = {"query": sparse, "using": SPARSE}
        else:
            n = prefetch_limit or limit
            prefetch = [models.Prefetch(query=dense, using=DENSE, limit=n, filter=flt)]
            if sparse and sparse.indices:
                prefetch.append(models.Prefetch(query=sparse, using=SPARSE, limit=n, filter=flt))
            kwargs = {"prefetch": prefetch, "query": models.FusionQuery(fusion=models.Fusion.RRF)}
        # RRF gives many exact ties (same pair of ranks) and Qdrant returns tied points in no
        # fixed order. Fetch a margin past `limit`, break ties by chunk id, then cut, so the
        # same query always gets the same ranking (and evaluation runs are repeatable).
        res = self.client.query_points(
            self.collection,
            limit=limit + TIE_MARGIN,
            query_filter=flt,
            with_payload=True,
            **kwargs,
        )
        points = sorted(
            res.points, key=lambda p: (-p.score, str((p.payload or {}).get("chunk_id")))
        )
        return [
            Hit.from_payload(p.payload or {}, p.score, i + 1) for i, p in enumerate(points[:limit])
        ]
