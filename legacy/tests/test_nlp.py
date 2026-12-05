from src.nlp import NLPProcessor
from tests.conftest import chat_response


def test_compare_indices_accepts_fenced_json(fake_openai):
    fake_openai.chat.completions.create.return_value = chat_response(
        '```json\n{"compare": [2, 6]}\n```'
    )

    assert NLPProcessor().extract_compare_indices("比較 arxiv 第2篇與本地第6篇") == [2, 6]
