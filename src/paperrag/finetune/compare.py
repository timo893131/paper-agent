"""Paired comparison of two retrieval runs on the same questions (base vs fine-tuned).

Only answerable questions are compared, as in metrics.json (unanswerable ones are scored
only for the refusal threshold).

Each question is answered by both models, so the confidence interval is taken over the
per-question differences (paired bootstrap): two overlapping per-run intervals do not
say whether one model is better, the interval of the difference does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..eval.metrics import bootstrap_ci, mean

METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def _rows(run: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    out = {}
    for line in (run / "per_question.jsonl").read_text().splitlines():
        r = json.loads(line)
        out[(r["id"], r["strategy"], r["variant"])] = r
    return out


def compare(base: Path, other: Path) -> dict[str, Any]:
    a, b = _rows(base), _rows(other)
    if a.keys() != b.keys():
        raise ValueError("the two runs did not score the same questions and configurations")
    configs: dict[str, Any] = {}
    for name in sorted({f"{s}/{v}" for _, s, v in a}, key=list(_order(a)).index):
        strategy, variant = name.split("/")
        keys = [k for k in a if k[1:] == (strategy, variant) and a[k]["type"] != "unanswerable"]
        res: dict[str, Any] = {"n_questions": len(keys)}
        for m in METRICS:
            d = [b[k][m] - a[k][m] for k in keys]
            lo, hi = bootstrap_ci(d)
            res[m] = {
                "base": round(mean([a[k][m] for k in keys]), 4),
                "other": round(mean([b[k][m] for k in keys]), 4),
                "diff": round(mean(d), 4),
                "diff_ci95": [round(lo, 4), round(hi, 4)],
                "better": sum(x > 0 for x in d),
                "worse": sum(x < 0 for x in d),
            }
        configs[name] = res
    return {
        "base_run": base.as_posix(),
        "other_run": other.as_posix(),
        "method": "paired percentile bootstrap over questions, 2000 resamples, seed 0",
        "configs": configs,
    }


def _order(rows: dict[tuple[str, str, str], Any]) -> dict[str, None]:
    return {f"{s}/{v}": None for _, s, v in rows}
