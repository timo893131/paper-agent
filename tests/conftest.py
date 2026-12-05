"""Shared fixtures. Every test runs offline: no API key, no network, no model download."""
import sys
import types
from unittest.mock import MagicMock

import pytest

# compare.py imports sentence_transformers at module load; stub it so tests never
# pull torch or download a model.
if "sentence_transformers" not in sys.modules:
    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = MagicMock(name="SentenceTransformer")
    sys.modules["sentence_transformers"] = stub


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Isolate tests from any local .env values."""
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL",
                 "LOCAL_EMBEDDING_MODEL", "SEMANTIC_SCHOLAR_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def chat_response(text):
    """Build an object shaped like an OpenAI chat completion response."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = text
    return response


@pytest.fixture
def fake_openai(monkeypatch):
    """Replace get_openai_client everywhere it is imported with one mock client."""
    client = MagicMock(name="OpenAIClient")
    for module in ("src.pdf_processor", "src.compare", "src.nlp"):
        monkeypatch.setattr(f"{module}.get_openai_client", lambda: client)
    return client
