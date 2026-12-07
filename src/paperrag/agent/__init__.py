"""Multi-step research agent: provider-neutral tool calling over the RAG system, with every
step recorded in an inspectable trace."""

from __future__ import annotations

from ..config import Settings
from ..llm import LLMProvider
from ..rag.services import RAG
from .loop import Agent, AgentAnswerEngine, AgentConfig
from .tools import Toolbox
from .trace import FileTraceStore, Step, Trace

__all__ = [
    "Agent",
    "AgentAnswerEngine",
    "AgentConfig",
    "FileTraceStore",
    "Step",
    "Trace",
    "build_agent",
    "trace_store",
]


def build_agent(
    rag: RAG,
    llm: LLMProvider,
    settings: Settings,
    scope: list[str] | None = None,
    strategy: str | None = None,
    **overrides,
) -> Agent:
    cfg = AgentConfig(
        max_steps=settings.agent_max_steps,
        max_tool_calls=settings.agent_max_tool_calls,
        max_total_tokens=settings.agent_max_total_tokens,
        allow_ingest=settings.agent_allow_ingest,
        max_ingest=settings.agent_max_ingest,
    )
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    toolbox = Toolbox(
        rag,
        strategy,
        allow_ingest=cfg.allow_ingest,
        max_ingest=cfg.max_ingest,
        search_k=cfg.search_k,
        scope=scope,
    )
    return Agent(llm, toolbox, cfg)


def trace_store(settings: Settings):
    """The query log the API writes to (Postgres, or files under data_dir/traces)."""
    from ..querylog import get_trace_store

    return get_trace_store(settings)
