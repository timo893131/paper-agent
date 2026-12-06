"""arXiv id -> metadata -> pinned PDF -> parse -> chunk (per strategy) -> embed -> Qdrant."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import arxiv
from .catalog import Catalog, PaperRecord
from .chunking import STRATEGIES, Tokenizer, chunk_document
from .embeddings import Embedder
from .pdf import parse_pdf
from .retriever import index_text
from .sparse import BM25Encoder
from .store import ChunkStore

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    arxiv_id: str
    version: int
    title: str
    status: str  # "ingested" | "skipped" | "error"
    chunks: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None


class Ingestor:
    def __init__(
        self,
        stores: dict[str, ChunkStore],
        embedder: Embedder,
        tokenizer: Tokenizer,
        catalog: Catalog,
        pdf_dir: Path,
        bm25: BM25Encoder | None = None,
        http: httpx.Client | None = None,
    ):
        self.stores = stores  # strategy name -> store
        self.embedder = embedder
        self.tokenizer = tokenizer
        self.catalog = catalog
        self.pdf_dir = pdf_dir
        self.bm25 = bm25 or BM25Encoder()
        self.http = http

    def index_pdf(self, meta: arxiv.PaperMeta, pdf_path: Path) -> PaperRecord:
        """Index one local PDF under every configured strategy (replacing older chunks)."""
        doc = parse_pdf(pdf_path)
        counts: dict[str, int] = {}
        for name, store in self.stores.items():
            chunks = chunk_document(doc, meta.arxiv_id, STRATEGIES[name], self.tokenizer)
            texts = [index_text(meta.title, c.section, c.text) for c in chunks]
            dense = self.embedder.embed_documents(texts)
            sparse = [self.bm25.encode_document(t) for t in texts]
            store.delete_paper(meta.arxiv_id)
            store.upsert(chunks, dense, sparse, title=meta.title)
            counts[name] = len(chunks)
        rec = PaperRecord(
            arxiv_id=meta.arxiv_id,
            version=meta.version,
            title=meta.title,
            authors=meta.authors,
            published=meta.published,
            abstract=meta.abstract,
            pdf_sha256=arxiv.sha256(pdf_path),
            n_pages=doc.n_pages,
            chunks=counts,
        )
        self.catalog.upsert(rec)
        return rec

    def ingest(
        self,
        ids: list[str],
        force: bool = False,
        on_progress: Callable[[IngestResult], None] | None = None,
    ) -> list[IngestResult]:
        metas = arxiv.fetch_metadata(ids, client=self.http)
        results = []
        for meta in metas:
            t = time.perf_counter()
            existing = self.catalog.get(meta.arxiv_id)
            if (
                not force
                and existing
                and existing.version == meta.version
                and all(existing.chunks.get(s) for s in self.stores)
            ):
                res = IngestResult(
                    meta.arxiv_id, meta.version, meta.title, "skipped", existing.chunks
                )
            else:
                try:
                    path = arxiv.download_pdf(meta.versioned_id, self.pdf_dir, client=self.http)
                    rec = self.index_pdf(meta, path)
                    res = IngestResult(
                        meta.arxiv_id, meta.version, meta.title, "ingested", rec.chunks
                    )
                except Exception as exc:  # one bad paper must not stop a batch
                    log.exception("ingest failed for %s", meta.versioned_id)
                    res = IngestResult(
                        meta.arxiv_id,
                        meta.version,
                        meta.title,
                        "error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
            res.seconds = round(time.perf_counter() - t, 2)
            results.append(res)
            if on_progress:
                on_progress(res)
        return results
