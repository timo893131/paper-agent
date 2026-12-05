from unittest.mock import MagicMock

import numpy as np

from src.compare import PaperComparator
from tests.conftest import chat_response


def test_comparison_report_format(fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    fake_openai.chat.completions.create.return_value = chat_response(
        "- Similarities: both study retrieval\n- Differences: datasets differ"
    )
    comparator = PaperComparator()
    comparator.embedding_model.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]])

    report = comparator.compare_abstracts("abstract one", "abstract two", topic="RAG")

    assert "**Semantic Similarity**: 1.00 (0 to 1, 1 is identical)" in report
    assert "- Similarities: both study retrieval" in report
    assert "- Differences: datasets differ" in report
    kwargs = fake_openai.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert "RAG" in kwargs["messages"][1]["content"]


def test_cached_embeddings_keep_similarity(fake_openai):
    """Comparing the same abstracts twice reuses cached embeddings without losing the score."""
    fake_openai.chat.completions.create.return_value = chat_response("- ok")
    comparator = PaperComparator()
    comparator.embedding_model = MagicMock()
    comparator.embedding_model.encode.return_value = np.array([[1.0, 0.0], [0.6, 0.8]])

    first = comparator.compare_abstracts("abstract one", "abstract two")
    second = comparator.compare_abstracts("abstract one", "abstract two")

    assert "**Semantic Similarity**: 0.60" in first
    assert "**Semantic Similarity**: 0.60" in second
    assert comparator.embedding_model.encode.call_count == 1
