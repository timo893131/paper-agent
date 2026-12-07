"""Train / validation papers for fine-tuning, disjoint from the evaluation corpus (test).

The list is chosen once with arXiv search (`paperrag ft split`) and pinned with versions in
evals/finetune_split.yaml, so the training data can be rebuilt exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ..rag import arxiv
from ..rag.arxiv import parse_id

DEFAULT_SPLIT = Path("evals/finetune_split.yaml")

# Same field as the evaluation corpus (RAG, retrieval, embeddings, LLM evaluation and use),
# so the fine-tuned model learns the vocabulary the test questions use.
SEARCH_QUERIES = [
    "retrieval augmented generation",
    "dense passage retrieval",
    "passage re-ranking",
    "sentence embeddings contrastive learning",
    "open-domain question answering retrieval",
    "multi-hop question answering retrieval",
    "query expansion large language models",
    "learned sparse retrieval",
    "text embedding model training",
    "hallucination large language models",
    "LLM judge evaluation",
    "long context language models",
    "language models tool use",
    "knowledge graph retrieval augmented generation",
    "fact verification evidence retrieval",
    "conversational search question answering",
    "attribution citation language models",
    "in-context learning demonstration retrieval",
    "instruction tuning language models",
    "chain-of-thought reasoning prompting",
]
# Surveys and reviews restate many of the test papers' findings almost verbatim, which would
# leak test content into training. Excluded by title.
EXCLUDE_TITLE = re.compile(r"\b(survey|review|tutorial|overview|position paper)\b", re.I)
MIN_YEAR = 2019
CATEGORIES = ["cs.CL", "cs.IR"]


@dataclass
class SplitPaper:
    arxiv_id: str
    version: int
    title: str
    query: str = ""

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version}"


@dataclass
class Split:
    train: list[SplitPaper]
    val: list[SplitPaper]
    meta: dict = field(default_factory=dict)


def load_split(path: Path = DEFAULT_SPLIT) -> Split:
    data = yaml.safe_load(path.read_text())

    def papers(key: str) -> list[SplitPaper]:
        out = []
        for p in data[key]:
            base, version = parse_id(p["id"])
            if version is None:
                raise ValueError(f"{p['id']}: split ids must pin a version")
            out.append(SplitPaper(base, version, p["title"], p.get("query", "")))
        return out

    return Split(papers("train"), papers("val"), data.get("meta", {}))


def check_disjoint(split: Split, test_ids: set[str]) -> list[str]:
    """Problems (empty = fine): a paper in two sets, or repeated within one."""
    problems = []
    sets = {"train": [p.arxiv_id for p in split.train], "val": [p.arxiv_id for p in split.val]}
    for name, ids in sets.items():
        if len(ids) != len(set(ids)):
            problems.append(f"{name} has duplicate papers")
        if overlap := set(ids) & test_ids:
            problems.append(f"{name} overlaps the evaluation corpus: {sorted(overlap)}")
    if overlap := set(sets["train"]) & set(sets["val"]):
        problems.append(f"train and val overlap: {sorted(overlap)}")
    return problems


def choose(
    candidates: dict[str, list[arxiv.PaperMeta]],
    exclude_ids: set[str],
    n_train: int,
    n_val: int,
) -> Split:
    """Round-robin over the search queries (most relevant first) so every topic is covered,
    then every k-th chosen paper goes to validation."""
    chosen: list[SplitPaper] = []
    seen = set(exclude_ids)
    queues = {q: list(ms) for q, ms in candidates.items()}
    while len(chosen) < n_train + n_val and any(queues.values()):
        for q, queue in queues.items():
            while queue:
                m = queue.pop(0)
                year = int(m.published[:4]) if m.published[:4].isdigit() else 0
                if m.arxiv_id in seen or EXCLUDE_TITLE.search(m.title) or year < MIN_YEAR:
                    continue
                seen.add(m.arxiv_id)
                chosen.append(SplitPaper(m.arxiv_id, m.version, " ".join(m.title.split()), q))
                break
            if len(chosen) >= n_train + n_val:
                break
    if len(chosen) < n_train + n_val:
        raise RuntimeError(f"only {len(chosen)} candidate papers; widen the search")
    step = (n_train + n_val) // n_val
    val = [p for i, p in enumerate(chosen) if i % step == step - 1][:n_val]
    val_ids = {p.arxiv_id for p in val}
    train = [p for p in chosen if p.arxiv_id not in val_ids][:n_train]
    return Split(train, val)


def build_split(
    exclude_ids: set[str], n_train: int = 120, n_val: int = 15, per_query: int = 25
) -> Split:
    candidates = {
        q: arxiv.search(q, max_results=per_query, categories=CATEGORIES, all_terms=True)
        for q in SEARCH_QUERIES
    }
    split = choose(candidates, exclude_ids, n_train, n_val)
    split.meta = {
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "method": f"arXiv search (relevance, every query word required, categories "
        f"{' or '.join(CATEGORIES)}), round-robin over the queries below; titles "
        f"matching {EXCLUDE_TITLE.pattern} excluded, published {MIN_YEAR} or later, "
        "evaluation-corpus papers excluded; every k-th paper to val",
        "queries": SEARCH_QUERIES,
    }
    return split


def dump_split(split: Split, path: Path) -> None:
    def rows(ps: list[SplitPaper]) -> list[dict]:
        return [{"id": p.versioned_id, "title": p.title, "query": p.query} for p in ps]

    path.write_text(
        "# Fine-tuning papers, disjoint from evals/corpus.yaml (the test set). Built by\n"
        "# `paperrag ft split`; versions are pinned so the training data can be rebuilt.\n"
        + yaml.safe_dump(
            {"meta": split.meta, "train": rows(split.train), "val": rows(split.val)},
            sort_keys=False,
            allow_unicode=True,
            width=100,
        )
    )
