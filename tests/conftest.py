"""Shared helpers. Every test runs offline: providers talk to mock HTTP transports."""

import json

import pytest


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Keep a developer's real .env and API keys out of the tests."""
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_EFFORT",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_FALLBACKS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRACE_BACKEND", "file")  # Postgres only in integration tests
    monkeypatch.setenv("WARM_UP", "false")  # never load real models from the API in unit tests
    from paperrag.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class Recorder:
    """Collects the JSON bodies a mock transport receives."""

    def __init__(self):
        self.requests = []

    def body(self, i=-1):
        return json.loads(self.requests[i].content)


def sse(events):
    """Encode (event_name, payload) pairs as a text/event-stream body."""
    out = []
    for name, payload in events:
        if name:
            out.append(f"event: {name}")
        out.append(f"data: {json.dumps(payload)}")
        out.append("")
    return ("\n".join(out) + "\n").encode()
