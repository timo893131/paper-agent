"""HTTP API. Stage 1: health, configuration and a streaming chat endpoint over the LLM layer.

Later stages add /v1/ask (RAG with citations), /v1/agent/runs and /v1/eval.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Annotated, Literal

import httpx
import psycopg
from fastapi import Depends, FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings, get_settings
from ..llm import LLMError, LLMProvider, Message, cost_usd, get_llm

app = FastAPI(title="paperrag", version=__version__)


def llm_dependency() -> LLMProvider:
    return get_llm()


SettingsDep = Annotated[Settings, Depends(get_settings)]
LLMDep = Annotated[LLMProvider, Depends(llm_dependency)]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=50)
    max_tokens: int | None = Field(default=None, ge=1, le=64_000)


@app.get("/health")
def health() -> dict:
    """Liveness: the process is up."""
    return {"status": "ok", "version": __version__}


@app.get("/health/ready")
def ready(settings: SettingsDep) -> dict:
    """Readiness: dependencies answer. Used by docker compose and CI smoke tests."""
    checks: dict[str, str] = {}
    try:
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        checks["postgres"] = "ok"
    except psycopg.Error as exc:
        checks["postgres"] = f"error: {exc.__class__.__name__}"
    try:
        httpx.get(f"{settings.qdrant_url}/readyz", timeout=2).raise_for_status()
        checks["qdrant"] = "ok"
    except httpx.HTTPError as exc:
        checks["qdrant"] = f"error: {exc.__class__.__name__}"
    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": status, "checks": checks}


@app.get("/v1/config")
def config(settings: SettingsDep) -> dict:
    """Which provider and model are active. Never returns secrets."""
    return {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.resolved_model,
        "llm_effort": settings.llm_effort,
    }


@app.post("/v1/chat", response_class=EventSourceResponse)
def chat(req: ChatRequest, llm: LLMDep) -> Iterator[ServerSentEvent]:
    """Stream a reply as SSE: `token` events, then `done` with usage, cost and latency."""
    messages = [Message(role=m.role, content=m.content) for m in req.messages]
    started = time.perf_counter()
    first_token_ms = None
    try:
        for event in llm.stream(messages, max_tokens=req.max_tokens):
            if event.type == "text":
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                yield ServerSentEvent(event="token", data={"text": event.text})
            elif event.type == "done" and event.response is not None:
                r = event.response
                yield ServerSentEvent(
                    event="done",
                    data={
                        "provider": r.provider,
                        "model": r.model,
                        "stop_reason": r.stop_reason,
                        "usage": {
                            "input_tokens": r.usage.input_tokens,
                            "output_tokens": r.usage.output_tokens,
                            "cache_read_tokens": r.usage.cache_read_tokens,
                        },
                        "cost_usd": cost_usd(r.provider, r.model, r.usage),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                        "first_token_ms": first_token_ms,
                    },
                )
    except LLMError as exc:
        yield ServerSentEvent(event="error", data={"message": str(exc)})
