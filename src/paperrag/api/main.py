"""HTTP API: health, configuration, papers (ingest), search, RAG question answering (SSE),
the research agent (SSE), the query log (traces of both, with statistics) and plain chat (SSE).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
import psycopg
from fastapi import Depends, FastAPI, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from .. import __version__
from ..agent import build_agent, trace_store
from ..config import Settings, get_settings
from ..llm import LLMError, LLMProvider, Message, cost_usd, get_llm
from ..querylog import ask_trace, save_quietly, stats
from ..rag import arxiv
from ..rag.answer import hit_summary
from ..rag.catalog import PaperRecord
from ..rag.services import RAG, get_rag

log = logging.getLogger(__name__)
_models = {"status": "not_loaded"}


def _warm_up() -> None:
    """Load the embedding model, reranker and tokenizer (downloading them on first start)
    and run one query, so the first user request does not pay for it."""
    _models["status"] = "loading"
    try:
        rag = get_rag()
        rag.embedder.embed_query("warm up")
        if rag.reranker is not None:
            rag.reranker.score("warm up", ["warm up"])
        _models["status"] = "ok"
    except Exception as exc:  # report through /health/ready; requests retry the load
        log.exception("model warm-up failed")
        _models["status"] = f"error: {exc.__class__.__name__}"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if get_settings().warm_up:
        threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="paperrag", version=__version__, lifespan=lifespan)


def llm_dependency() -> LLMProvider:
    return get_llm()


def rag_dependency() -> RAG:
    return get_rag()


SettingsDep = Annotated[Settings, Depends(get_settings)]
LLMDep = Annotated[LLMProvider, Depends(llm_dependency)]
RAGDep = Annotated[RAG, Depends(rag_dependency)]
Mode = Literal["bm25", "dense", "hybrid"]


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
    # Models load in the background after start; reported separately so readiness of the
    # services does not wait for a first-time model download.
    return {"status": status, "checks": checks, "models": _models["status"]}


@app.get("/v1/config")
def config(settings: SettingsDep) -> dict:
    """Active provider, models and retrieval settings. Never returns secrets."""
    return {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.resolved_model,
        "llm_effort": settings.llm_effort,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "chunk_strategy": settings.chunk_strategy,
        "index_strategies": settings.strategies,
        "retrieval_candidates": settings.retrieval_candidates,
        "retrieval_top_k": settings.retrieval_top_k,
        "refusal_min_score": settings.refusal_min_score,
    }


# ---- papers ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    arxiv_ids: list[str] = Field(min_length=1, max_length=30)
    force: bool = False


def _paper(rec: PaperRecord) -> dict:
    return {
        "arxiv_id": rec.arxiv_id,
        "version": rec.version,
        "title": rec.title,
        "authors": rec.authors,
        "published": rec.published,
        "n_pages": rec.n_pages,
        "chunks": rec.chunks,
        "pdf_sha256": rec.pdf_sha256,
        "ingested_at": rec.ingested_at,
        "url": f"https://arxiv.org/abs/{rec.arxiv_id}v{rec.version}",
    }


@app.get("/v1/papers")
def list_papers(rag: RAGDep) -> dict:
    return {"papers": [_paper(r) for r in rag.catalog.list()]}


@app.post("/v1/papers")
def ingest_papers(req: IngestRequest, rag: RAGDep) -> dict:
    """Download, parse, chunk and index arXiv papers (blocking; ~seconds per paper on CPU)."""
    try:
        ids = [arxiv.parse_id(i) for i in req.arxiv_ids]
    except arxiv.ArxivError as exc:
        raise HTTPException(422, str(exc)) from exc
    pinned = [f"{base}v{v}" if v else base for base, v in ids]
    try:
        results = rag.ingestor().ingest(pinned, force=req.force)
    except (arxiv.ArxivError, httpx.HTTPError) as exc:
        raise HTTPException(502, f"arXiv request failed: {exc}") from exc
    return {"results": [r.__dict__ for r in results]}


@app.delete("/v1/papers/{arxiv_id}")
def delete_paper(arxiv_id: str, rag: RAGDep) -> dict:
    if rag.catalog.get(arxiv_id) is None:
        raise HTTPException(404, f"{arxiv_id} is not indexed")
    for store in rag.stores.values():
        store.delete_paper(arxiv_id)
    rag.catalog.delete(arxiv_id)
    return {"deleted": arxiv_id}


# ---- retrieval and answers -------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    k: int = Field(default=8, ge=1, le=50)
    mode: Mode = "hybrid"
    rerank: bool = True
    strategy: str | None = None
    arxiv_ids: list[str] | None = None


@app.post("/v1/search")
def search(req: SearchRequest, rag: RAGDep) -> dict:
    """Retrieval only (no LLM): ranked chunks with scores and per-stage timings."""
    try:
        retriever = rag.retriever(req.strategy)
    except KeyError as exc:
        raise HTTPException(422, str(exc)) from exc
    res = retriever.retrieve(
        req.query, k=req.k, mode=req.mode, rerank=req.rerank, arxiv_ids=req.arxiv_ids
    )
    return {
        "mode": res.mode,
        "reranked": res.reranked,
        "timings_ms": res.timings_ms,
        "hits": [hit_summary(h, i) | {"text": h.text} for i, h in enumerate(res.hits, 1)],
    }


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    mode: Mode = "hybrid"
    rerank: bool = True
    strategy: str | None = None
    arxiv_ids: list[str] | None = None


@app.post("/v1/ask", response_class=EventSourceResponse)
def ask(
    req: AskRequest, rag: RAGDep, llm: LLMDep, settings: SettingsDep
) -> Iterator[ServerSentEvent]:
    """RAG answer as SSE: `retrieval`, `token`*, `citations`, `done`
    (or `retrieval`, `refusal`, `done` when the evidence is insufficient).
    The request is stored in the query log; `done` carries its `run_id`."""
    try:
        engine = rag.answer_engine(llm, req.strategy)
    except KeyError as exc:
        yield ServerSentEvent(event="error", data={"message": str(exc)})
        return
    request = req.model_dump() | {"strategy": req.strategy or rag.default_strategy}
    events: list[tuple[str, dict]] = []
    for name, data in engine.stream(
        req.question, arxiv_ids=req.arxiv_ids, mode=req.mode, rerank=req.rerank
    ):
        events.append((name, data))
        if name == "done":
            trace = ask_trace(req.question, request, events, llm.name, llm.model)
            if save_quietly(trace_store(settings), trace):
                data = data | {"run_id": trace.run_id}
        yield ServerSentEvent(event=name, data=data)


# ---- agent ---------------------------------------------------------------------------
class AgentRunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    arxiv_ids: list[str] | None = Field(default=None, max_length=30)
    strategy: str | None = None
    max_steps: int | None = Field(default=None, ge=1, le=20)
    allow_ingest: bool | None = None


@app.post("/v1/agent/runs", response_class=EventSourceResponse)
def agent_run(
    req: AgentRunRequest, rag: RAGDep, llm: LLMDep, settings: SettingsDep
) -> Iterator[ServerSentEvent]:
    """Run the agent as SSE: `start`, one `step` per model or tool call, then `done` with the
    full trace (answer, citations, totals). The trace is stored and served by GET."""
    try:
        scope = [arxiv.parse_id(i)[0] for i in req.arxiv_ids] if req.arxiv_ids else None
        agent = build_agent(
            rag,
            llm,
            settings,
            scope=scope,
            strategy=req.strategy,
            max_steps=req.max_steps,
            # a request can turn ingesting off, never on when the server disables it
            allow_ingest=False if req.allow_ingest is False else None,
        )
    except (arxiv.ArxivError, KeyError) as exc:
        yield ServerSentEvent(event="error", data={"message": str(exc)})
        return
    for name, data in agent.run(req.question):
        if name == "step":
            yield ServerSentEvent(event="step", data=data.to_dict())
        elif name == "done":
            save_quietly(trace_store(settings), data)
            yield ServerSentEvent(event="done", data=data.to_dict())
        else:
            yield ServerSentEvent(event=name, data=data)


@app.get("/v1/agent/runs")
def agent_runs(settings: SettingsDep, limit: int = 50) -> dict:
    return {"runs": trace_store(settings).list(limit=max(1, min(limit, 200)), kind="agent")}


@app.get("/v1/agent/runs/{run_id}")
def agent_run_trace(run_id: str, settings: SettingsDep) -> dict:
    return get_trace(run_id, settings)


# ---- query log -----------------------------------------------------------------------
TraceKind = Literal["ask", "agent"]
TraceStatus = Literal["answered", "refused", "error"]


@app.get("/v1/traces")
def list_traces(
    settings: SettingsDep,
    limit: int = 50,
    kind: TraceKind | None = None,
    status: TraceStatus | None = None,
) -> dict:
    """Recent questions and agent runs, newest first, as summary rows."""
    runs = trace_store(settings).list(limit=max(1, min(limit, 500)), kind=kind, status=status)
    return {"runs": runs}


@app.get("/v1/traces/stats")
def trace_stats(settings: SettingsDep, limit: int = 200) -> dict:
    """Aggregates over the most recent `limit` runs, per kind: status counts, answered
    latency p50/p95, tokens, cost (None if any call has no price), rate-limit retries."""
    rows = trace_store(settings).list(limit=max(1, min(limit, 1000)))
    return {"window": len(rows), "by_kind": stats(rows)}


@app.get("/v1/traces/{run_id}")
def get_trace(run_id: str, settings: SettingsDep) -> dict:
    try:
        return trace_store(settings).get(run_id)
    except KeyError as exc:
        raise HTTPException(404, f"no run {run_id}") from exc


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
