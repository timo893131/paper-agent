import json
from pathlib import Path

import pytest

from paperrag.finetune.compare import compare


def _run(tmp: Path, name: str, scores: dict[str, float]) -> Path:
    d = tmp / name
    d.mkdir()
    rows = []
    for qid, s in scores.items():
        t = "unanswerable" if qid.startswith("u") else "single"
        m = dict.fromkeys(("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"), s)
        rows.append({"id": qid, "type": t, "strategy": "section", "variant": "dense"} | m)
    (d / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_paired_difference_skips_unanswerable(tmp_path):
    base = _run(tmp_path, "base", {"q1": 0.0, "q2": 0.5, "u1": 0.0})
    ft = _run(tmp_path, "ft", {"q1": 1.0, "q2": 0.5, "u1": 1.0})
    r = compare(base, ft)["configs"]["section/dense"]
    assert r["n_questions"] == 2
    assert r["mrr@10"]["diff"] == 0.5
    assert (r["mrr@10"]["better"], r["mrr@10"]["worse"]) == (1, 0)
    lo, hi = r["mrr@10"]["diff_ci95"]
    assert 0.0 <= lo <= hi <= 1.0


def test_different_question_sets_are_refused(tmp_path):
    base = _run(tmp_path, "base", {"q1": 0.0})
    ft = _run(tmp_path, "ft", {"q2": 0.0})
    with pytest.raises(ValueError):
        compare(base, ft)
