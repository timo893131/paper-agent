"""The question set (evals/questions.jsonl): schema, loading, locating evidence, validation.

Gold labels are defined by evidence quotes, not chunk ids: a quote is located in the parsed text
of its paper, and any chunk whose character span covers at least half of the quote counts as
relevant. The same questions therefore grade every chunking strategy without relabelling.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from ..rag.pdf import ParsedPDF

QType = Literal["single", "comparison", "unanswerable"]
DEFAULT_QUESTIONS = Path("evals/questions.jsonl")
MIN_OVERLAP = 0.5  # share of the quote a chunk must cover to be relevant


@dataclass
class Evidence:
    arxiv_id: str
    page: int
    quote: str


@dataclass
class Question:
    id: str
    type: QType
    question: str
    answer: str
    evidence: list[Evidence] = field(default_factory=list)
    # unanswerable: terms that must not occur anywhere in the corpus (checked by validate)
    absent_terms: list[str] = field(default_factory=list)
    author: str = "llm-candidate"
    review_status: str = "unreviewed"

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[Question]:
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            d["evidence"] = [Evidence(**e) for e in d.get("evidence", [])]
            out.append(Question(**d))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    return out


def dump_questions(questions: list[Question], path: Path) -> None:
    path.write_text("".join(json.dumps(asdict(q), ensure_ascii=False) + "\n" for q in questions))


# ---- locating quotes ---------------------------------------------------------------------
_FOLD = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", " ": " "}
)


def _fold(ch: str) -> str:
    return unicodedata.normalize("NFKC", ch).translate(_FOLD).lower()


def _compact(text: str) -> tuple[str, list[int]]:
    """Text without whitespace (folded), plus the original index of every kept character."""
    chars, idx = [], []
    for i, ch in enumerate(text):
        for c in _fold(ch):
            if not c.isspace():
                chars.append(c)
                idx.append(i)
    return "".join(chars), idx


class Locator:
    """Finds quotes in one parsed paper, ignoring whitespace, case and typographic variants."""

    def __init__(self, doc: ParsedPDF):
        self.doc = doc
        self.flat, self.idx = _compact(doc.text)

    def find(self, quote: str) -> tuple[int, int] | None:
        # PDFs keep some line-break hyphens ("atten- tion") and drop others: try both forms.
        for variant in (quote, re.sub(r"(\w)-\s+(\w)", r"\1\2", quote)):
            q, _ = _compact(variant)
            pos = self.flat.find(q) if q else -1
            if pos >= 0:
                return self.idx[pos], self.idx[pos + len(q) - 1] + 1
        return None


@dataclass
class GoldSpan:
    arxiv_id: str
    start: int
    end: int


def overlaps(span: GoldSpan, arxiv_id: str, start: int, end: int) -> bool:
    if arxiv_id != span.arxiv_id:
        return False
    covered = min(end, span.end) - max(start, span.start)
    return covered >= MIN_OVERLAP * (span.end - span.start)


def gold_spans(q: Question, locators: dict[str, Locator]) -> list[GoldSpan]:
    spans = []
    for e in q.evidence:
        hit = locators[e.arxiv_id].find(e.quote)
        if hit is None:
            raise ValueError(f"{q.id}: quote not found in {e.arxiv_id}: {e.quote[:60]!r}")
        spans.append(GoldSpan(e.arxiv_id, *hit))
    return spans


# ---- validation --------------------------------------------------------------------------
def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def validate(
    questions: list[Question],
    corpus_ids: set[str],
    locators: dict[str, Locator] | None = None,
) -> list[str]:
    """Problems found (empty = valid). Without locators only the offline checks run."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    for q in questions:
        where = f"{q.id}:"
        if q.id in seen_ids:
            problems.append(f"{where} duplicate id")
        seen_ids.add(q.id)
        if q.type not in ("single", "comparison", "unanswerable"):
            problems.append(f"{where} unknown type {q.type!r}")
        if q.answerable:
            if not q.evidence:
                problems.append(f"{where} answerable question without evidence")
            papers = {e.arxiv_id for e in q.evidence}
            if q.type == "comparison" and len(papers) < 2:
                problems.append(f"{where} comparison question needs evidence from 2+ papers")
            for e in q.evidence:
                if e.arxiv_id not in corpus_ids:
                    problems.append(f"{where} {e.arxiv_id} is not in the corpus")
                if len(e.quote.split()) < 5:
                    problems.append(f"{where} quote too short to be unambiguous: {e.quote!r}")
            if any(_fold(q.answer.strip()) == _fold(e.quote.strip()) for e in q.evidence):
                problems.append(f"{where} answer is a verbatim copy of the quote")
        else:
            if q.evidence:
                problems.append(f"{where} unanswerable question must not have evidence")
            if not q.absent_terms:
                problems.append(f"{where} unanswerable question needs absent_terms")
    # near-duplicate questions (word Jaccard)
    for i, a in enumerate(questions):
        wa = _words(a.question)
        for b in questions[i + 1 :]:
            wb = _words(b.question)
            if wa and len(wa & wb) / len(wa | wb) > 0.8:
                problems.append(f"{a.id}/{b.id}: near-duplicate questions")
    if locators is not None:
        for q in questions:
            for e in q.evidence:
                loc = locators.get(e.arxiv_id)
                if loc is None:
                    continue
                hit = loc.find(e.quote)
                if hit is None:
                    problems.append(f"{q.id}: quote not found in {e.arxiv_id}: {e.quote[:70]!r}")
                    continue
                pages = {loc.doc.page_at(hit[0]), loc.doc.page_at(hit[1] - 1)}
                if e.page not in pages:
                    problems.append(f"{q.id}: quote is on page {sorted(pages)}, not {e.page}")
                indexed = any(a <= hit[0] and hit[1] <= b for a, b in loc.doc.indexable_spans())
                if not indexed:
                    problems.append(f"{q.id}: quote lies in an unindexed part (bibliography)")
            for term in q.absent_terms:
                t = _compact(term)[0]
                found = [pid for pid, loc in locators.items() if t in loc.flat]
                if found:
                    problems.append(f"{q.id}: absent term {term!r} occurs in {found}")
    return problems
