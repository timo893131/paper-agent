"""Second-stage rerankers: score (query, passage) pairs jointly."""

from __future__ import annotations

from typing import Protocol

from .sparse import terms


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict(
            [(query, p) for p in passages], batch_size=self.batch_size, convert_to_numpy=True
        )
        return [float(s) for s in scores]


class OverlapReranker:
    """Fraction of query terms present in the passage. Offline tests only."""

    name = "overlap"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(terms(query))
        return [len(q & set(terms(p))) / (len(q) or 1) for p in passages]
