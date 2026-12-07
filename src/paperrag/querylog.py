"""Query log: every API question (plain RAG and agent) stored as a trace, with summary columns
for listing, filtering and aggregate statistics.

Plain RAG answers are turned into the same `Trace` format as agent runs (a retrieval step and
an LLM step), so one Traces page and one set of statistics cover both. The API stores traces in
Postgres; tests and evaluation runs use the file store with the same interface.
"""

from __future__ import annotations

import json
import logging
import statistics
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row

from .agent.trace import _RUN_ID, FileTraceStore, Step, Trace
from .config import Settings

log = logging.getLogger(__name__)

SUMMARY_FIELDS = (
    "run_id",
    "kind",
    "started_at",
    "question",
    "status",
    "model",
    "latency_ms",
    "refusal_reason",
    "error",
)
TOTAL_FIELDS = (
    "llm_calls",
    "tool_calls",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "llm_ms",
    "retrieval_ms",
    "http_attempts",
    "rate_limited",
    "retry_wait_ms",
)


def summary(trace: dict[str, Any]) -> dict[str, Any]:
    """The flat row used for lists and statistics."""
    totals = trace.get("totals") or {}
    return {k: trace.get(k) for k in SUMMARY_FIELDS} | {
        "kind": trace.get("kind") or "agent",  # traces written before `kind` existed
        **{k: totals.get(k) for k in TOTAL_FIELDS},
    }


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 1)
    return round(statistics.quantiles(values, n=100, method="inclusive")[q - 1], 1)


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a list of summaries, per kind. Missing values stay missing (never guessed)."""
    out: dict[str, Any] = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        answered = [r["latency_ms"] for r in rs if r["status"] == "answered" and r["latency_ms"]]
        costs = [r["cost_usd"] for r in rs if r["llm_calls"]]
        http = [r for r in rs if r["http_attempts"] is not None]
        out[kind] = {
            "runs": len(rs),
            "status": {
                s: sum(1 for r in rs if r["status"] == s)
                for s in sorted({r["status"] or "unknown" for r in rs})
            },
            "answered_latency_ms_p50": _pct(answered, 50),
            "answered_latency_ms_p95": _pct(answered, 95),
            "input_tokens": sum(r["input_tokens"] or 0 for r in rs),
            "output_tokens": sum(r["output_tokens"] or 0 for r in rs),
            # a partial sum would look exact: None as soon as one priced call is missing
            "cost_usd": round(sum(costs), 6) if costs and None not in costs else None,
            "runs_with_http_stats": len(http),
            "runs_rate_limited": sum(1 for r in http if r["rate_limited"]),
            "retry_wait_ms": round(sum(r["retry_wait_ms"] or 0 for r in http), 1),
        }
    return out


# ---- plain RAG answers as traces -----------------------------------------------------------
def ask_trace(
    question: str,
    request: dict[str, Any],
    events: list[tuple[str, dict[str, Any]]],
    provider: str,
    model: str,
    started_at: str | None = None,
) -> Trace:
    """Build a trace from the events of `AnswerEngine.stream`."""
    ev: dict[str, dict[str, Any]] = {}
    for name, data in events:
        if name != "token":
            ev[name] = data
    done, retrieval = ev.get("done", {}), ev.get("retrieval", {})
    trace = Trace(
        run_id=uuid.uuid4().hex[:12],
        question=question,
        started_at=started_at or datetime.now(UTC).isoformat(timespec="seconds"),
        provider=provider,
        model=done.get("model") or model,
        config=request,
        kind="ask",
    )
    if retrieval:
        timings = retrieval.get("timings_ms") or {}
        trace.steps.append(
            Step(
                1,
                "retrieval",
                retrieval.get("mode", "") + ("+rerank" if retrieval.get("reranked") else ""),
                round(sum(timings.values()), 1),
                {"query": question} | {k: request.get(k) for k in ("mode", "rerank", "arxiv_ids")},
                {
                    "timings_ms": timings,
                    "passages": [
                        {k: h.get(k) for k in ("rank", "chunk_id", "arxiv_id", "score")}
                        for h in retrieval.get("hits", [])
                    ],
                },
            )
        )
    if "llm_ms" in done or "error" in ev:
        trace.steps.append(
            Step(
                len(trace.steps) + 1,
                "llm",
                done.get("model") or model,
                done.get("llm_ms") or 0.0,
                {"first_token_ms": done.get("first_token_ms")},
                {"stop_reason": done.get("stop_reason")},
                usage=done.get("usage"),
                cost_usd=done.get("cost_usd"),
                error=(ev.get("error") or {}).get("message"),
                http=done.get("http"),
            )
        )
    citations = ev.get("citations", {})
    trace.citations = citations.get("citations", [])
    trace.invalid_citations = citations.get("invalid", [])
    trace.answer = done.get("answer", "")
    trace.latency_ms = done.get("latency_ms")
    if "error" in ev:
        trace.status, trace.error = "error", ev["error"].get("message")
    elif done.get("refused"):
        trace.status, trace.refusal_reason = "refused", done.get("refusal_reason")
    else:
        trace.status = "answered"
    return trace


# ---- stores ------------------------------------------------------------------------------
class TraceStore(Protocol):
    def save(self, trace: Trace) -> None: ...
    def get(self, run_id: str) -> dict[str, Any]: ...
    def list(
        self, limit: int = 50, kind: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]: ...


class FileStore(FileTraceStore):
    """`FileTraceStore` with the query-log interface (filters, summaries)."""

    def list(self, limit: int = 50, kind: str | None = None, status: str | None = None):
        if not self.root.exists():
            return []
        files = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for p in files:
            row = summary(json.loads(p.read_text()))
            if (kind and row["kind"] != kind) or (status and row["status"] != status):
                continue
            out.append(row)
            if len(out) >= limit:
                break
        return out


_SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    run_id         text PRIMARY KEY,
    kind           text NOT NULL,
    started_at     timestamptz NOT NULL,
    question       text NOT NULL,
    status         text,
    model          text,
    latency_ms     double precision,
    refusal_reason text,
    error          text,
    llm_calls      integer,
    tool_calls     integer,
    input_tokens   integer,
    output_tokens  integer,
    cost_usd       double precision,
    llm_ms         double precision,
    retrieval_ms   double precision,
    http_attempts  integer,
    rate_limited   integer,
    retry_wait_ms  double precision,
    trace          jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS query_log_started ON query_log (started_at DESC);
CREATE INDEX IF NOT EXISTS query_log_kind ON query_log (kind, started_at DESC);
"""

_COLUMNS = SUMMARY_FIELDS + TOTAL_FIELDS


class PostgresTraceStore:
    def __init__(self, dsn: str):
        self.dsn = dsn
        with psycopg.connect(dsn) as conn:
            conn.execute(_SCHEMA)

    def _conn(self):
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def save(self, trace: Trace) -> None:
        d = trace.to_dict()
        row = summary(d) | {"trace": json.dumps(d, ensure_ascii=False)}
        cols = list(row)  # fixed names, never user input
        sql = (
            f"INSERT INTO query_log ({', '.join(cols)}) "
            f"VALUES ({', '.join(f'%({c})s' for c in cols)}) "
            f"ON CONFLICT (run_id) DO UPDATE SET "
            + ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "run_id")
        )
        with self._conn() as conn:
            conn.execute(sql, row)

    def get(self, run_id: str) -> dict[str, Any]:
        if not _RUN_ID.match(run_id):
            raise KeyError(run_id)
        with self._conn() as conn:
            sql = "SELECT trace FROM query_log WHERE run_id = %s"
            row = conn.execute(sql, (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return row["trace"]

    def list(self, limit: int = 50, kind: str | None = None, status: str | None = None):
        where, args = [], []
        if kind:
            where.append("kind = %s")
            args.append(kind)
        if status:
            where.append("status = %s")
            args.append(status)
        sql = (
            f"SELECT {', '.join(_COLUMNS)} FROM query_log "
            + (f"WHERE {' AND '.join(where)} " if where else "")
            + "ORDER BY started_at DESC, run_id LIMIT %s"
        )
        with self._conn() as conn:
            rows = conn.execute(sql, (*args, limit)).fetchall()
        for r in rows:
            r["started_at"] = r["started_at"].isoformat(timespec="seconds")
        return rows


@lru_cache
def _postgres(dsn: str) -> PostgresTraceStore:
    return PostgresTraceStore(dsn)  # creates the table once per process


def get_trace_store(settings: Settings) -> TraceStore:
    if settings.trace_backend == "postgres":
        return _postgres(settings.database_url)
    return FileStore(Path(settings.data_dir) / "traces")


def save_quietly(store: TraceStore, trace: Trace) -> bool:
    """Logging must never break an answer the user already received."""
    try:
        store.save(trace)
        return True
    except Exception:
        log.exception("could not store trace %s", trace.run_id)
        return False
