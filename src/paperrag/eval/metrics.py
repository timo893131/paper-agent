"""Ranking metrics with binary relevance, plus bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def recall_at_k(hit_evidence: Sequence[set[int]], n_evidence: int, k: int) -> float:
    """Share of evidence items covered by at least one of the top-k results.
    hit_evidence[i] = indices of the evidence items result i is relevant to."""
    if n_evidence == 0:
        return 0.0
    covered = set().union(*hit_evidence[:k]) if hit_evidence[:k] else set()
    return len(covered) / n_evidence


def reciprocal_rank(relevant: Sequence[bool], k: int = 10) -> float:
    for i, r in enumerate(relevant[:k], 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: Sequence[bool], n_relevant_total: int, k: int = 10) -> float:
    """Binary nDCG; the ideal ranking puts all relevant chunks of the index first."""
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(relevant[:k], 1) if r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_relevant_total, k) + 1))
    return dcg / ideal if ideal else 0.0


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(
    xs: Sequence[float], n: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over questions."""
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(mean([rng.choice(xs) for _ in xs]) for _ in range(n))
    return means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    pos = (len(s) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
