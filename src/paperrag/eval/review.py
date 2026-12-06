"""Human spot check of the LLM-drafted question set (see docs/eval-review.md).

A stratified random sample (by question type, fixed seed) is written to a CSV with the gold
answer, the evidence quote and a link straight to the PDF page. The reviewer fills the y/n
columns; `summarize_review` turns the filled file into the agreement numbers in the README.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from .questions import Question

CHECKS = ["question_clear", "answer_correct", "evidence_supports", "absent_really_absent"]
FIELDS = ["id", "type", "question", "reference_answer", "evidence", "pdf_links", *CHECKS, "notes"]


def sample(questions: list[Question], fraction: float, seed: int) -> list[Question]:
    rng = random.Random(seed)
    picked: list[Question] = []
    for t in ("single", "comparison", "unanswerable"):
        group = [q for q in questions if q.type == t]
        if group:
            picked += rng.sample(group, max(1, math.ceil(fraction * len(group))))
    return sorted(picked, key=lambda q: q.id)


def write_sample(
    questions: list[Question],
    path: Path,
    fraction: float = 0.2,
    seed: int = 13,
    versions: dict[str, int] | None = None,
) -> Path:
    versions = versions or {}
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for q in sample(questions, fraction, seed):
            links = []
            for e in q.evidence:
                v = f"v{versions[e.arxiv_id]}" if e.arxiv_id in versions else ""
                links.append(f"https://arxiv.org/pdf/{e.arxiv_id}{v}#page={e.page}")
            w.writerow(
                {
                    "id": q.id,
                    "type": q.type,
                    "question": q.question,
                    "reference_answer": q.answer,
                    "evidence": " | ".join(
                        f'{e.arxiv_id} p.{e.page}: "{e.quote}"' for e in q.evidence
                    )
                    or "absent terms: " + ", ".join(q.absent_terms),
                    "pdf_links": " ".join(links),
                    **{c: "" for c in CHECKS},
                    "absent_really_absent": "" if not q.answerable else "n/a",
                    "notes": "",
                }
            )
    return path


def summarize_review(path: Path) -> dict:
    """Share of 'y' per check over the rows the reviewer filled in."""
    rows = list(csv.DictReader(path.open()))
    out: dict = {"n_rows": len(rows)}
    for c in CHECKS:
        vals = [r[c].strip().lower() for r in rows if r[c].strip().lower() in ("y", "n")]
        out[c] = {"yes": sum(v == "y" for v in vals), "filled": len(vals)}
    out["questions_needing_fix"] = [
        r["id"] for r in rows if any(r[c].strip().lower() == "n" for c in CHECKS)
    ]
    return out
