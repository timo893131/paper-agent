"""Real Hugging Face models (downloads ~130 MB on first run): `uv run pytest -m models`."""

import pytest

pytestmark = pytest.mark.models


def test_bge_and_cross_encoder_rank_the_relevant_passage_first():
    from paperrag.rag.chunking import HFTokenizer
    from paperrag.rag.embeddings import SentenceTransformerEmbedder
    from paperrag.rag.rerank import CrossEncoderReranker

    passages = [
        "We train the retriever with in-batch negatives and a batch size of 128.",
        "The weather in Paris is usually mild in spring.",
    ]
    q = "What batch size is used to train the retriever?"
    emb = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    assert emb.dim == 384
    d = emb.embed_documents(passages)
    qv = emb.embed_query(q)
    sims = [sum(a * b for a, b in zip(qv, v, strict=True)) for v in d]
    assert sims[0] > sims[1]
    scores = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2").score(q, passages)
    assert scores[0] > scores[1]
    spans = HFTokenizer("BAAI/bge-small-en-v1.5").spans("retrieval-augmented")
    assert spans[0][0] == 0 and spans[-1][1] == len("retrieval-augmented")
