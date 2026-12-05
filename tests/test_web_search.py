from unittest.mock import MagicMock

from src import web_search
from src.web_search import WebSearch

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
    assert "max_results=1" in get.call_args.args[0]
