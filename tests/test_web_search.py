from unittest.mock import MagicMock

from src import web_search
from src.web_search import WebSearch
from tests.conftest import chat_response

ARXIV_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>Retrieval-Augmented
      Generation for Papers</title>
    <summary>We study RAG
      for literature review.</summary>
  </entry>
</feed>"""


def test_search_arxiv_parses_atom_feed(fake_openai, monkeypatch):
    response = MagicMock(content=ARXIV_FEED)
    response.raise_for_status.return_value = None
    get = MagicMock(return_value=response)
    monkeypatch.setattr(web_search.requests, "get", get)

    papers = WebSearch().search_arxiv("rag", max_results=1)

    assert papers == [(
        "Retrieval-Augmented       Generation for Papers",
        "We study RAG       for literature review.",
        "http://arxiv.org/abs/2401.00001v1",
    )]
    assert get.call_args.kwargs["params"]["max_results"] == 1
    assert get.call_args.kwargs["params"]["search_query"] == "all:rag"


def test_semantic_scholar_skips_null_abstracts(fake_openai, monkeypatch):
    """The API returns "abstract": null for many papers; those are skipped, not a crash."""
    fake_openai.chat.completions.create.return_value = chat_response("rag")
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": [
        {"paperId": "a", "title": "No abstract", "abstract": None},
        {"paperId": "b", "title": "With abstract", "abstract": "We study RAG.",
         "year": 2024, "authors": [{"name": "Ada"}], "citationCount": 3},
    ]}
    monkeypatch.setattr(web_search.requests, "get", MagicMock(return_value=response))

    papers = WebSearch().search_semantic_scholar("rag papers", max_results=5)

    assert [p["title"] for p in papers] == ["With abstract"]
    assert papers[0]["authors"] == "Ada"
    assert papers[0]["url"] == "https://www.semanticscholar.org/paper/b"
