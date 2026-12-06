import pytest
from fastapi.testclient import TestClient

from paperrag.api.main import app, llm_dependency, rag_dependency
from paperrag.llm.fake import FakeProvider
from paperrag.rag import ingest as ingest_mod
from paperrag.rag.arxiv import PaperMeta

from ..test_api import parse_sse
from .helpers import index_two_papers, make_pdf, memory_rag, paper_pages


@pytest.fixture
def client(tmp_path):
    rag = memory_rag(tmp_path)
    index_two_papers(rag, tmp_path)
    app.dependency_overrides[rag_dependency] = lambda: rag
    app.dependency_overrides[llm_dependency] = lambda: FakeProvider()
    yield TestClient(app), rag
    app.dependency_overrides.clear()


def test_list_papers(client):
    c, _ = client
    papers = c.get("/v1/papers").json()["papers"]
    assert [p["arxiv_id"] for p in papers] == ["1111.00001", "2222.00002"]
    assert papers[0]["url"] == "https://arxiv.org/abs/1111.00001v2"
    assert papers[0]["chunks"]["section"] > 0


def test_search_returns_ranked_hits_with_provenance(client):
    c, _ = client
    body = c.post("/v1/search", json={"query": "folding accuracy", "k": 3}).json()
    assert body["reranked"] is True
    top = body["hits"][0]
    assert top["arxiv_id"] == "2222.00002" and top["page_start"] == 2
    assert "92 percent" in top["text"] and top["rank"] == 1


def test_search_unknown_strategy_is_422(client):
    c, _ = client
    r = c.post("/v1/search", json={"query": "x", "strategy": "fixed512"})
    assert r.status_code == 422


def test_ask_streams_retrieval_tokens_citations_done(client):
    c, _ = client
    r = c.post("/v1/ask", json={"question": "What batch size was the retriever trained with?"})
    evs = parse_sse(r.text)
    names = [n for n, _ in evs]
    assert names[0] == "retrieval" and names[-2:] == ["citations", "done"]
    assert names.count("token") > 1
    cites = evs[-2][1]["citations"]
    assert cites[0]["arxiv_id"] == "1111.00001" and cites[0]["page_start"] == 2
    assert evs[-1][1]["refused"] is False


def test_ask_can_be_scoped_to_one_paper(client):
    c, _ = client
    r = c.post("/v1/ask", json={"question": "batch size", "arxiv_ids": ["2222.00002"]})
    hits = parse_sse(r.text)[0][1]["hits"]
    assert hits and {h["arxiv_id"] for h in hits} == {"2222.00002"}


def test_ingest_endpoint_and_delete(client, tmp_path, monkeypatch):
    c, rag = client
    pdf = make_pdf(tmp_path / "new.pdf", paper_pages("graph networks", "Depth was 6 layers."))
    monkeypatch.setattr(
        ingest_mod.arxiv,
        "fetch_metadata",
        lambda ids, client=None: [PaperMeta("3333.00003", 1, "Graph Networks")],
    )
    monkeypatch.setattr(ingest_mod.arxiv, "download_pdf", lambda vid, d, client=None: pdf)
    res = c.post("/v1/papers", json={"arxiv_ids": ["arXiv:3333.00003v1"]}).json()["results"]
    assert res[0]["status"] == "ingested" and res[0]["chunks"]["section"] > 0
    again = c.post("/v1/papers", json={"arxiv_ids": ["3333.00003"]}).json()["results"]
    assert again[0]["status"] == "skipped"
    assert c.delete("/v1/papers/3333.00003").json() == {"deleted": "3333.00003"}
    assert rag.stores["section"].count("3333.00003") == 0
    assert c.delete("/v1/papers/3333.00003").status_code == 404


def test_ingest_rejects_bad_ids(client):
    c, _ = client
    assert c.post("/v1/papers", json={"arxiv_ids": ["../etc/passwd"]}).status_code == 422
