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
