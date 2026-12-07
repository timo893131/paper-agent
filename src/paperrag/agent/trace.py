"""Run traces: every retrieval, LLM call and tool call of a request, with inputs, outputs,
latency, tokens, cost and HTTP retries. Agent runs and plain RAG questions (`kind`) share the
format, so one page shows both. Stored in Postgres by the API (see `paperrag.querylog`) and as
one JSON file per run next to evaluation results."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

StepKind = Literal["retrieval", "llm", "tool"]
Status = Literal["answered", "refused", "error"]


@dataclass
class Step:
    index: int
    kind: StepKind
    name: str  # model name for "llm", tool name for "tool", retrieval mode for "retrieval"
    latency_ms: float
    input: dict[str, Any]
    output: dict[str, Any]
    usage: dict[str, int] | None = None
    cost_usd: float | None = None
    error: str | None = None
    http: dict[str, Any] | None = None  # LLM steps: attempts, rate_limited, retry_wait_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trace:
    run_id: str
    question: str
    started_at: str
    provider: str
    model: str
    config: dict[str, Any]
    steps: list[Step] = field(default_factory=list)
    status: Status | None = None
    answer: str = ""
    refusal_reason: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    budget_exhausted: bool = False
    latency_ms: float | None = None
    error: str | None = None
    kind: str = "agent"  # "agent" or "ask"

    def totals(self) -> dict[str, Any]:
        llm = [s for s in self.steps if s.kind == "llm"]
        usage = [s.usage for s in llm if s.usage]
        costs = [s.cost_usd for s in llm]
        http = [s.http for s in llm if s.http]
        return {
            "llm_calls": len(llm),
            "tool_calls": sum(1 for s in self.steps if s.kind == "tool"),
            "tool_errors": sum(1 for s in self.steps if s.kind == "tool" and s.error),
            "input_tokens": sum(u["input_tokens"] for u in usage),
            "output_tokens": sum(u["output_tokens"] for u in usage),
            "cache_read_tokens": sum(u.get("cache_read_tokens", 0) for u in usage),
            # None when any call has no price (unknown model): a partial sum would look exact
            "cost_usd": round(sum(costs), 6) if costs and None not in costs else None,
            "llm_ms": round(sum(s.latency_ms for s in llm), 1),
            "tool_ms": round(sum(s.latency_ms for s in self.steps if s.kind == "tool"), 1),
            "retrieval_ms": round(
                sum(s.latency_ms for s in self.steps if s.kind == "retrieval"), 1
            ),
            # None when no call recorded its HTTP attempts (e.g. the fake or Ollama provider)
            "http_attempts": sum(h["attempts"] for h in http) if http else None,
            "rate_limited": sum(h["rate_limited"] for h in http) if http else None,
            "retry_wait_ms": round(sum(h["retry_wait_ms"] for h in http), 1) if http else None,
        }

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["totals"] = self.totals()
        return d


_RUN_ID = re.compile(r"^[0-9A-Za-z-]{1,64}$")


class FileTraceStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, run_id: str) -> Path:
        if not _RUN_ID.match(run_id):  # run ids come from URLs: no path traversal
            raise KeyError(run_id)
        return self.root / f"{run_id}.json"

    def save(self, trace: Trace) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._path(trace.run_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(trace.to_dict(), indent=1, ensure_ascii=False))
        tmp.replace(self._path(trace.run_id))

    def get(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        if not path.exists():
            raise KeyError(run_id)
        return json.loads(path.read_text())

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        files = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for p in files[:limit]:
            d = json.loads(p.read_text())
            out.append(
                {k: d.get(k) for k in ("run_id", "question", "started_at", "status", "model")}
                | {"totals": d.get("totals"), "latency_ms": d.get("latency_ms")}
            )
        return out
