"""Read committed evaluation results for display (the UI's Evaluation and Traces pages).

Only reads files under `results/`; never recomputes or estimates a number. Every table row
carries the path of the file it came from, so the UI can show its source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

KINDS = ("retrieval", "answer", "finetune")
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def list_runs(root: Path | str = "results") -> list[dict[str, Any]]:
    """Every run directory with a metrics.json, newest first within each kind."""
    root = Path(root)
    runs = []
    for kind in KINDS:
        for d in sorted((root / kind).glob("*/"), reverse=True):
            if not (d / "metrics.json").exists():
                continue
            cfg = _json(d / "config.json") if (d / "config.json").exists() else {}
            runs.append(
                {
                    "kind": kind,
                    "run_id": d.name,
                    "path": str(d),
                    "commit": cfg.get("git_commit"),
                    "timestamp_utc": cfg.get("timestamp_utc"),
                    "n_questions": cfg.get("n_questions"),
                    "agent": "agent" in cfg,
                    "has_traces": (d / "traces").is_dir(),
                    "has_compare": (d / "compare_vs_base.json").exists(),
                }
            )
    return runs


def retrieval_table(run: Path | str, qtype: str | None = None) -> list[dict[str, Any]]:
    """One row per (chunking, retriever): metrics with 95% CIs and latency."""
    m = _json(Path(run) / "metrics.json")
    rows = []
    for name, c in m["configs"].items():
        if qtype:
            c = c.get("by_type", {}).get(qtype)
            if not c:
                continue
        strategy, variant = name.split("/", 1)
        row: dict[str, Any] = {"chunking": strategy, "retrieval": variant, "n": c["n_questions"]}
        for k in METRICS:
            row[k] = c[k]
            row[f"{k} CI"] = c.get(f"{k}_ci95")
        row["p50 ms"], row["p95 ms"] = c.get("total_ms_p50"), c.get("total_ms_p95")
        rows.append(row)
    return rows


def refusal_calibration(run: Path | str) -> dict[str, Any] | None:
    return _json(Path(run) / "metrics.json").get("refusal")


ANSWER_METRICS = (
    ("false_refusal_rate", "answerable questions refused"),
    ("correct_refusal_rate", "unanswerable questions refused"),
    ("correct", "correct (judge)"),
    ("correct_or_partial", "correct or partial (judge)"),
    ("faithfulness", "faithfulness (judge)"),
    ("citation_precision", "citation precision (rule)"),
    ("evidence_recall", "evidence recall (rule)"),
    ("answers_with_invalid_citations", "answers with invalid citations (rule)"),
    ("answerable_correct_overall", "end to end: answerable answered correctly"),
)


def answer_summary(run: Path | str) -> dict[str, Any]:
    """Metric rows (value, 95% CI, n) overall and per question type, plus latency and usage."""
    m = _json(Path(run) / "metrics.json")
    groups = {"all": m["overall"], **m.get("by_type", {})}
    rows = []
    for key, label in ANSWER_METRICS:
        row: dict[str, Any] = {"metric": label}
        for g, d in groups.items():
            v = d.get(key)
            row[g] = None if not v or not v.get("n") else (v["value"], v["ci95"], v["n"])
        rows.append(row)
    o = m["overall"]
    usage = {
        "generator_tokens": o.get("generator_tokens"),
        "generator_cost_usd": o.get("generator_cost_usd"),
        "judge_tokens": o.get("judge_tokens"),
        "judge_cost_usd": o.get("judge_cost_usd"),
    }
    latency = {
        k[: -len("_p50")]: (o[k], o.get(k[:-3] + "p95"), o.get(k[:-3] + "n"))
        for k in o
        if k.endswith("_p50")
    }
    return {
        "complete": m.get("complete"),
        "missing_answers": m.get("missing_answers", []),
        "unjudged": m.get("unjudged", []),
        "metrics": rows,
        "groups": list(groups),
        "latency": latency,
        "usage": usage,
        "refusal_reasons": o.get("refusal_reasons", {}),
    }


def outcome(row: dict[str, Any] | None) -> str:
    """One word per answered question: correct / partial / incorrect / refused / error /
    unjudged, or missing when the run has no answer for it."""
    if row is None:
        return "missing"
    if row.get("error"):
        return "error"
    if row.get("refused"):
        return "refused"
    return row.get("correctness") or "unjudged"


def per_question(run: Path | str) -> list[dict[str, Any]]:
    out = []
    for r in _jsonl(Path(run) / "per_question.jsonl"):
        usage = r.get("generator_usage") or {}
        out.append(
            {
                "id": r["id"],
                "type": r["type"],
                "outcome": outcome(r),
                "refusal_reason": r.get("refusal_reason"),
                "evidence_recall": r.get("evidence_recall"),
                "citation_precision": r.get("citation_precision"),
                "faithfulness": r.get("faithfulness"),
                "latency_ms": r.get("latency_ms"),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "question": r["question"],
                "answer": r.get("answer"),
                "reference": r.get("reference"),
                "judge_reason": (r.get("judge") or {}).get("reason"),
                "citations": r.get("citations") or [],
            }
        )
    return out


def compare_runs(a: Path | str, b: Path | str) -> list[dict[str, Any]]:
    """Outcome per question for the questions run `b` answered (e.g. agent vs plain RAG)."""
    rows_a = {r["id"]: r for r in _jsonl(Path(a) / "per_question.jsonl")}
    out = []
    for r in _jsonl(Path(b) / "per_question.jsonl"):
        out.append(
            {
                "id": r["id"],
                "type": r["type"],
                Path(a).name: outcome(rows_a.get(r["id"])),
                Path(b).name: outcome(r),
                "question": r["question"],
            }
        )
    return out


def finetune_comparison(run: Path | str) -> dict[str, Any] | None:
    path = Path(run) / "compare_vs_base.json"
    if not path.exists():
        return None
    c = _json(path)
    rows = []
    for name, metrics in c["configs"].items():
        for metric, v in metrics.items():
            if not isinstance(v, dict):
                continue
            rows.append(
                {
                    "config": name,
                    "metric": metric,
                    "base": v["base"],
                    "fine-tuned": v["other"],
                    "diff": v["diff"],
                    "diff CI": v["diff_ci95"],
                    "better": v["better"],
                    "worse": v["worse"],
                }
            )
    return {"base_run": c["base_run"], "method": c["method"], "rows": rows, "source": str(path)}


def eval_traces(run: Path | str) -> list[dict[str, Any]]:
    """Agent traces stored with an evaluation run, as query-log summary rows."""
    from ..querylog import FileStore

    traces = Path(run) / "traces"
    rows = FileStore(traces).list(limit=10_000) if traces.is_dir() else []
    return sorted(rows, key=lambda r: r["started_at"] or "")  # file times change on checkout


def eval_trace(run: Path | str, run_id: str) -> dict[str, Any]:
    from ..querylog import FileStore

    return FileStore(Path(run) / "traces").get(run_id)
