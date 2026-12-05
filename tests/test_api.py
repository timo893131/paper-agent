import json

from fastapi.testclient import TestClient

from paperrag.api.main import app, llm_dependency
from paperrag.llm import LLMError, LLMResponse, Usage
from paperrag.llm.fake import FakeProvider


def parse_sse(text):
    events, name = [], None
    for line in text.splitlines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((name, json.loads(line.split(":", 1)[1])))
    return events


def test_health_and_config_hide_secrets(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    cfg = client.get("/v1/config")
    assert cfg.json()["llm_provider"] == "anthropic"
    assert "sk-secret-value" not in cfg.text


def test_chat_streams_tokens_then_done_with_cost():
    scripted = LLMResponse(
        "Dense retrieval wins", [], Usage(1000, 50), "anthropic", "claude-opus-5-5", "end"
    )
    app.dependency_overrides[llm_dependency] = lambda: FakeProvider(script=[scripted])
    try:
        resp = TestClient(app).post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]}
        )
    finally:
        app.dependency_overrides.clear()
    events = parse_sse(resp.text)
    tokens = "".join(d["text"] for n, d in events if n == "token")
    done = next(d for n, d in events if n == "done")
    assert tokens == "Dense retrieval wins"
    assert done["usage"]["input_tokens"] == 1000
    assert done["cost_usd"] == 0.005  # 1000 * $4/M + 50 * $20/M
    assert done["latency_ms"] >= 0 and done["first_token_ms"] is not None


def test_chat_reports_provider_errors_as_events():
    class Broken(FakeProvider):
        def stream(self, messages, max_tokens=None):
            raise LLMError("upstream unavailable")
            yield  # pragma: no cover

    app.dependency_overrides[llm_dependency] = lambda: Broken()
    try:
        resp = TestClient(app).post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]}
        )
    finally:
        app.dependency_overrides.clear()
    assert parse_sse(resp.text) == [("error", {"message": "upstream unavailable"})]


def test_chat_validates_input():
    resp = TestClient(app).post("/v1/chat", json={"messages": []})
    assert resp.status_code == 422
