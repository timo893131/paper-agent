"""Retrieval evaluation: Recall@k, MRR@10, nDCG@10 for every (chunking, retriever) pair,
latency per stage, and calibration of the retrieval-layer refusal threshold."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..rag.services import RAG
from .metrics import bootstrap_ci, mean, ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from .questions import GoldSpan, Locator, Question, gold_spans, overlaps

K = 10


@dataclass(frozen=True)
class Variant:
    mode: str
    rerank: bool

    @property
    def name(self) -> str:
        return f"{self.mode}+rerank" if self.rerank else self.mode


VARIANTS = [
    Variant("bm25", False),
    Variant("dense", False),
    Variant("hybrid", False),
    Variant("hybrid", True),
]
CALIBRATION = ("section", Variant("hybrid", True))  # the configuration the API answers with


def score_question(
    rag: RAG, strategy: str, v: Variant, q: Question, gold: list[GoldSpan]
) -> dict[str, Any]:
    res = rag.retriever(strategy).retrieve(q.question, k=K, mode=v.mode, rerank=v.rerank)
    hit_ev = [
        {i for i, g in enumerate(gold) if overlaps(g, h.arxiv_id, h.char_start, h.char_end)}
        for h in res.hits
    ]
    rel = [bool(s) for s in hit_ev]
    n_rel_total = (
        sum(
            1
            for pid, a, b in rag.stores[strategy].spans(sorted({g.arxiv_id for g in gold}))
            if any(overlaps(g, pid, a, b) for g in gold)
        )
        if gold
        else 0
    )
    return {
        "id": q.id,
        "type": q.type,
        "strategy": strategy,
        "variant": v.name,
        "recall@1": recall_at_k(hit_ev, len(gold), 1),
        "recall@5": recall_at_k(hit_ev, len(gold), 5),
        "recall@10": recall_at_k(hit_ev, len(gold), 10),
        "mrr@10": reciprocal_rank(rel, K),
        "ndcg@10": ndcg_at_k(rel, n_rel_total, K),
        "n_relevant_in_index": n_rel_total,
        "top_score": res.top_score,
        "timings_ms": res.timings_ms,
        "ranked": [h.chunk_id for h in res.hits],
        "relevant_ranks": [i + 1 for i, r in enumerate(rel) if r],
    }


METRICS = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_questions": len(rows)}
    for m in METRICS:
        xs = [r[m] for r in rows]
        lo, hi = bootstrap_ci(xs)
        out[m] = round(mean(xs), 4)
        out[f"{m}_ci95"] = [round(lo, 4), round(hi, 4)]
    for stage in ("embed_ms", "search_ms", "rerank_ms"):
        xs = [r["timings_ms"][stage] for r in rows if stage in r["timings_ms"]]
        if xs:
            out[f"{stage}_p50"] = round(percentile(xs, 0.5), 1)
            out[f"{stage}_p95"] = round(percentile(xs, 0.95), 1)
    totals = [sum(r["timings_ms"].values()) for r in rows]
    out["total_ms_p50"] = round(percentile(totals, 0.5), 1)
    out["total_ms_p95"] = round(percentile(totals, 0.95), 1)
    return out


# ---- refusal threshold ------------------------------------------------------------------
def split_dev_test(questions: list[Question]) -> tuple[set[str], set[str]]:
    """Alternate within each type (sorted by id): half to dev, half to test."""
    dev, test = set(), set()
    for t in ("single", "comparison", "unanswerable"):
        ids = sorted(q.id for q in questions if q.type == t)
        dev |= set(ids[0::2])
        test |= set(ids[1::2])
    return dev, test


def _rates(scores: list[tuple[float, bool]], threshold: float) -> dict[str, float]:
    """scores: (top score, answerable). Refuse when score < threshold."""
    ans = [s for s, a in scores if a]
    una = [s for s, a in scores if not a]
    false_refusal = mean([1.0 if s < threshold else 0.0 for s in ans])
    correct_refusal = mean([1.0 if s < threshold else 0.0 for s in una])
    return {
        "correct_refusal_rate": round(correct_refusal, 4),
        "false_refusal_rate": round(false_refusal, 4),
        "balanced_accuracy": round((correct_refusal + 1 - false_refusal) / 2, 4),
        "n_answerable": len(ans),
        "n_unanswerable": len(una),
    }


def calibrate(rows: list[dict[str, Any]], dev: set[str], test: set[str]) -> dict[str, Any]:
    scored = [(r["id"], r["top_score"], r["type"] != "unanswerable") for r in rows]
    dev_s = [(s, a) for i, s, a in scored if i in dev]
    test_s = [(s, a) for i, s, a in scored if i in test]
    values = sorted({s for s, _ in dev_s})
    candidates = [values[0] - 1] + [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]
    candidates.append(values[-1] + 1)
    best = max(
        candidates,
        key=lambda t: (
            _rates(dev_s, t)["balanced_accuracy"],
            -_rates(dev_s, t)["false_refusal_rate"],
        ),
    )
    return {
        "method": "threshold on the best reranker score; chosen on dev to maximise balanced "
        "accuracy (ties: fewer false refusals); reported on the held-out test half",
        "threshold": round(best, 4),
        "dev": _rates(dev_s, best),
        "test": _rates(test_s, best),
        "scores": [
            {"id": i, "top_score": s, "answerable": a, "split": "dev" if i in dev else "test"}
            for i, s, a in scored
        ],
    }


def run(
    rag: RAG,
    questions: list[Question],
    locators: dict[str, Locator],
    strategies: list[str],
    out_dir: Path,
    info: dict[str, Any],
    progress=print,
) -> dict[str, Any]:
    answerable = [q for q in questions if q.answerable]
    gold = {q.id: gold_spans(q, locators) for q in answerable}
    rows: list[dict[str, Any]] = []
    table: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        for v in VARIANTS:
            cfg_rows = [score_question(rag, strategy, v, q, gold[q.id]) for q in answerable]
            if (strategy, v) == CALIBRATION:
                cfg_rows += [
                    score_question(rag, strategy, v, q, []) for q in questions if not q.answerable
                ]
            rows += cfg_rows
            scored = [r for r in cfg_rows if r["type"] != "unanswerable"]
            table[f"{strategy}/{v.name}"] = summarize(scored) | {
                "by_type": {
                    t: summarize([r for r in scored if r["type"] == t])
                    for t in ("single", "comparison")
                    if any(r["type"] == t for r in scored)
                }
            }
            s = table[f"{strategy}/{v.name}"]
            progress(
                f"{strategy:9} {v.name:15} R@1 {s['recall@1']:.3f}  R@5 {s['recall@5']:.3f}  "
                f"R@10 {s['recall@10']:.3f}  MRR {s['mrr@10']:.3f}  nDCG {s['ndcg@10']:.3f}  "
                f"p50 {s['total_ms_p50']} ms"
            )
    cal_rows = [
        r for r in rows if r["strategy"] == CALIBRATION[0] and r["variant"] == CALIBRATION[1].name
    ]
    dev, test = split_dev_test(questions)
    refusal = calibrate(cal_rows, dev, test)
    metrics = {
        "k": K,
        "configs": table,
        "refusal": {k: v for k, v in refusal.items() if k != "scores"},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "refusal_scores.json").write_text(json.dumps(refusal["scores"], indent=2))
    (out_dir / "config.json").write_text(json.dumps(info, indent=2))
    with (out_dir / "per_question.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return metrics
