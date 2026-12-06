"""PDF -> page-aware plain text with section boundaries.

The output is one string for the whole paper plus offset tables, so every chunk (whatever
the chunking strategy) can be mapped back to the pages and section it came from, and an
evaluation quote can be located in the same text independently of chunking.
"""

from __future__ import annotations

import bisect
import re
import statistics
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# Unnumbered headings commonly used in ML papers.
_NAMED = (
    "abstract|introduction|related work|background|method|methods|methodology|approach|"
    "experiments|experimental setup|results|discussion|analysis|limitations|conclusion|"
    "conclusions|future work|acknowledgements|acknowledgments|references|bibliography|"
    "appendix|ethics statement|broader impact"
)
# Section numbers: 2, 2.1, 2.1.3, A, A.1, II (IEEE style), each optionally followed by ".".
_NUMBER = r"(?:\d{1,2}(?:\.\d{1,2}){0,2}|[A-H](?:\.\d{1,2}){0,2}|[IVX]{1,6})\.?"
_NUMBERED_RE = re.compile(rf"^{_NUMBER}\s+[A-Z][^\n]{{1,80}}$")
_NUMBER_PREFIX_RE = re.compile(rf"^{_NUMBER}\s+")
_NAMED_RE = re.compile(rf"^(?:\d{{1,2}}\.?\s+)?(?:{_NAMED})\.?$", re.I)
# Headings PDF outlines often leave out; accepted even when an outline exists.
_UNLISTED_RE = re.compile(
    r"^(?:abstract|references|bibliography|acknowledge?ments|appendix|appendices|"
    r"broader impacts?(?: statement)?|ethics statement|limitations)\.?$",
    re.I,
)
_REFERENCES_RE = re.compile(r"^(?:\d{1,2}\.?\s+)?(?:references|bibliography)$", re.I)
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,3}\s*$")


@dataclass
class ParsedPDF:
    text: str
    page_starts: list[int]  # char offset where page i+1 begins
    sections: list[tuple[int, str]] = field(default_factory=list)  # (char offset, title)
    references_span: tuple[int, int] | None = None  # bibliography, left out of the index

    @property
    def n_pages(self) -> int:
        return len(self.page_starts)

    def page_at(self, offset: int) -> int:
        """1-based page number containing char offset."""
        return max(1, bisect.bisect_right(self.page_starts, offset))

    def section_at(self, offset: int) -> str:
        i = bisect.bisect_right([s for s, _ in self.sections], offset) - 1
        return self.sections[i][1] if i >= 0 else ""

    def indexable_spans(self) -> list[tuple[int, int]]:
        """Char ranges to index: everything except the bibliography."""
        if self.references_span is None:
            return [(0, len(self.text))]
        a, b = self.references_span
        return [(s, e) for s, e in ((0, a), (b, len(self.text))) if e > s]

    def section_spans(self) -> list[tuple[int, int, str]]:
        """(start, end, title) for each section, with the bibliography removed."""
        bounds = [(0, "")] + [s for s in self.sections if s[0] > 0]
        spans = []
        for i, (start, title) in enumerate(bounds):
            end = bounds[i + 1][0] if i + 1 < len(bounds) else len(self.text)
            for a, b in self.indexable_spans():
                lo, hi = max(start, a), min(end, b)
                if hi > lo and self.text[lo:hi].strip():
                    spans.append((lo, hi, title))
        return spans


def normalize(text: str) -> str:
    """Unicode NFKC, join hyphenated line breaks, collapse whitespace (also used for quotes)."""
    text = unicodedata.normalize("NFKC", text).replace("­", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _block_size(block: dict) -> float:
    sizes = [
        s["size"] for line in block.get("lines", []) for s in line["spans"] if s["text"].strip()
    ]
    return statistics.median(sizes) if sizes else 0.0


def _heading_key(text: str) -> str:
    """'II. OVERVIEW OF RAG' and 'Overview of RAG ' -> 'overview of rag'."""
    return _NUMBER_PREFIX_RE.sub("", normalize(text)).lower().rstrip(". ")


def _is_heading(text: str, has_toc: bool, toc_keys: set[str]) -> bool:
    """With a PDF outline, a heading must be one the outline lists for this page; without one,
    fall back to the numbered-heading pattern."""
    if len(text) > 90 or "\n" in text:
        return False
    if _UNLISTED_RE.match(text):
        return True
    if has_toc:
        key = _heading_key(text)
        # Allow a trailing drop-cap letter ("I. INTRODUCTION L").
        return any(key == k or (key.startswith(k) and len(key) - len(k) <= 2) for k in toc_keys)
    return bool(_NUMBERED_RE.match(text) or _NAMED_RE.match(text))


def parse_pdf(path: Path | str) -> ParsedPDF:
    doc = pymupdf.open(path)
    toc_by_page: dict[int, set[str]] = {}
    for _level, title, page in doc.get_toc():
        toc_by_page.setdefault(page, set()).add(_heading_key(title))
    has_toc = bool(toc_by_page)
    # Content-stream order (sort=False) keeps two-column layouts column by column; sorting by
    # position interleaves the columns line by line.
    pages_blocks = [p.get_text("dict", sort=False)["blocks"] for p in doc]
    sizes = [_block_size(b) for blocks in pages_blocks for b in blocks if b.get("type") == 0]
    body = statistics.median([s for s in sizes if s]) if any(sizes) else 10.0

    parts: list[str] = []
    page_starts: list[int] = []
    sections: list[tuple[int, str]] = []
    refs_start: int | None = None
    refs_end: int | None = None
    pos = 0
    for page_no, blocks in enumerate(pages_blocks, 1):
        page_starts.append(pos)
        for b in blocks:
            if b.get("type") != 0 or _block_size(b) < 0.8 * body:  # figure labels, footnotes
                continue
            raw = "\n".join("".join(s["text"] for s in line["spans"]) for line in b["lines"])
            text = normalize(raw)
            if not text or _PAGE_NUMBER_RE.match(text):
                continue
            if _is_heading(text, has_toc, toc_by_page.get(page_no, set())):
                sections.append((pos, text))
                if _REFERENCES_RE.match(text):
                    refs_start = pos
                elif refs_start is not None and refs_end is None:
                    refs_end = pos  # first heading after the bibliography (an appendix)
            chunk = text + "\n\n"
            parts.append(chunk)
            pos += len(chunk)
    full = "".join(parts)
    refs = (refs_start, refs_end if refs_end is not None else len(full)) if refs_start else None
    return ParsedPDF(text=full, page_starts=page_starts, sections=sections, references_span=refs)
