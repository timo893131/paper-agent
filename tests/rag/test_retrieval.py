import pytest

from paperrag.rag.sparse import BM25Encoder, terms

from .helpers import index_two_papers, memory_rag


@pytest.fixture
def rag(tmp_path):
    r = memory_rag(tmp_path)
    index_two_papers(r, tmp_path)
    return r


def test_bm25_encoder():
    enc = BM25Encoder()
    assert terms("The Retriever, and the re-ranker!") == ["retriever", "re-ranker"]
    doc = enc.encode_document("batch size batch")
    assert len(doc.indices) == 2 and doc.indices == sorted(doc.indices)
    weights = dict(zip(doc.indices, doc.values, strict=True))
    q = enc.encode_query("batch")
    assert weights[q.indices[0]] > min(weights.values())  # tf=2 outweighs tf=1
    assert enc.encode_query("the and of").indices == []


def test_catalog_and_chunk_counts(rag):
    recs = rag.catalog.list()
    assert [r.arxiv_id for r in recs] == ["1111.00001", "2222.00002"]
    for r in recs:
        assert r.n_pages == 3 and set(r.chunks) == {"section", "fixed256"}
        assert r.chunks["section"] == rag.stores["section"].count(r.arxiv_id)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_finds_the_fact(rag, mode):
    res = rag.retriever().retrieve("retriever batch size", k=3, mode=mode, rerank=False)
    top = res.hits[0]
    assert top.arxiv_id == "1111.00001"
    assert "batch size of 128" in top.text
    assert top.page_start == 2 and top.section == "2 Method"
    assert top.title == "Dense Retrieval Study"


def test_rerank_reorders_and_reports_timings(rag):
    res = rag.retriever().retrieve("folding accuracy benchmark", k=2, mode="hybrid", rerank=True)
    assert res.reranked
    assert res.hits[0].arxiv_id == "2222.00002"
    assert res.hits[0].score >= res.hits[-1].score
    assert {"embed_ms", "search_ms", "rerank_ms"} <= set(res.timings_ms)


def test_filter_by_paper_and_delete(rag):
    res = rag.retriever().retrieve("batch size", k=5, arxiv_ids=["2222.00002"])
    assert res.hits and all(h.arxiv_id == "2222.00002" for h in res.hits)
    store = rag.stores["section"]
    store.delete_paper("2222.00002")
    assert store.count("2222.00002") == 0 and store.count("1111.00001") > 0


def test_references_are_not_indexed(rag):
    res = rag.retriever("fixed256").retrieve("zebras giraffes", k=5, mode="bm25", rerank=False)
    assert all("zebras" not in h.text for h in res.hits)


def test_reingest_replaces_chunks(rag, tmp_path):
    before = rag.stores["section"].count()
    index_two_papers(rag, tmp_path)
    assert rag.stores["section"].count() == before
