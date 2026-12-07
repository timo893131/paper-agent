"""Against real services: `docker compose up -d postgres qdrant`, then
`uv run pytest -m integration`. CI runs these with service containers."""

import os
import uuid

import psycopg
import pytest
from qdrant_client import QdrantClient

from paperrag.rag.arxiv import PaperMeta
from paperrag.rag.catalog import PaperRecord, PostgresCatalog
from paperrag.rag.chunking import WhitespaceTokenizer
from paperrag.rag.embeddings import HashingEmbedder
from paperrag.rag.rerank import OverlapReranker
from paperrag.rag.services import RAG, build_stores

from .helpers import make_pdf, paper_pages

pytestmark = pytest.mark.integration
DSN = os.environ.get("DATABASE_URL", "postgresql://paperrag:paperrag@localhost:5432/paperrag")
QDRANT = os.environ.get("QDRANT_URL", "http://localhost:6333")


def test_postgres_catalog_roundtrip():
    cat = PostgresCatalog(DSN)
    pid = f"9999.{uuid.uuid4().int % 100000:05d}"
    rec = PaperRecord(pid, 2, "T", ["A", "B"], "2024-01-01", "abs", "f" * 64, 12, {"section": 3})
    cat.upsert(rec)
    cat.upsert(PaperRecord(pid, 3, "T2", ["A"], "2024-01-01", "abs", "e" * 64, 12, {"section": 4}))
    got = cat.get(pid)
    assert (got.version, got.title, got.authors, got.chunks) == (3, "T2", ["A"], {"section": 4})
    assert pid in [r.arxiv_id for r in cat.list()]
    cat.delete(pid)
    assert cat.get(pid) is None


def test_qdrant_server_hybrid_search(tmp_path):
    client = QdrantClient(url=QDRANT)
    embedder = HashingEmbedder(64)
    prefix = f"it{uuid.uuid4().hex[:8]}"
    stores = build_stores(client, prefix, ["section"], embedder)
    rag = RAG(
        stores,
        embedder,
        WhitespaceTokenizer(),
        OverlapReranker(),
        PostgresCatalog(DSN),
        tmp_path,
        "section",
    )
    pid = f"8888.{uuid.uuid4().int % 100000:05d}"
    try:
        pdf = make_pdf(tmp_path / "p.pdf", paper_pages("retrieval", "Batch size was 512."))
        rag.ingestor().index_pdf(PaperMeta(pid, 1, "Server Test"), pdf)
        for mode in ("bm25", "dense", "hybrid"):
            hits = rag.retriever().retrieve("batch size", k=2, mode=mode, rerank=False).hits
            assert hits[0].arxiv_id == pid and "512" in hits[0].text, mode
        hits = rag.retriever().retrieve("batch size", k=2, arxiv_ids=["0000.00000"]).hits
        assert hits == []
    finally:
        rag.catalog.delete(pid)
        for s in stores.values():
            client.delete_collection(s.collection)


def test_postgres_query_log_roundtrip():
    from paperrag.agent.trace import Step, Trace
    from paperrag.querylog import PostgresTraceStore

    store = PostgresTraceStore(DSN)
    run_id = uuid.uuid4().hex[:12]
    t = Trace(
        run_id, "q?", "2026-12-07T00:00:00+00:00", "fake", "m", {"mode": "hybrid"}, kind="ask"
    )
    t.status, t.latency_ms, t.answer = "answered", 12.5, "a [S1]"
    usage = {"input_tokens": 7, "output_tokens": 3, "cache_read_tokens": 0}
    t.steps.append(Step(1, "llm", "m", 9.0, {}, {}, usage=usage, cost_usd=None))
    store.save(t)
    t.answer = "b"
    store.save(t)  # upsert
    assert store.get(run_id)["answer"] == "b"
    row = next(r for r in store.list(limit=500, kind="ask") if r["run_id"] == run_id)
    assert row["input_tokens"] == 7 and row["status"] == "answered"
    assert row["started_at"].startswith("2026-12-07")
    with psycopg.connect(DSN) as conn:  # do not leave a test row in a developer's query log
        conn.execute("DELETE FROM query_log WHERE run_id = %s", (run_id,))
