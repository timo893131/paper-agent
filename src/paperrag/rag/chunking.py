"""Three chunking strategies, compared in the evaluation.

- fixed256: 256-token windows, 32-token overlap.
- fixed512: windows at the embedding model's 512-token input limit (508 text tokens, leaving room
            for [CLS]/[SEP] and tokenizer boundary effects), 64-token overlap.
- section:  never crosses a section boundary; packs whole paragraphs up to 400 tokens, splitting
            an oversized paragraph by sentences, then by token windows as a last resort.

Tokens are counted with the embedding model's own tokenizer so no chunk is silently truncated
when it is embedded. Every chunk is a char span of ParsedPDF.text, which is what lets
evaluation decide relevance by span overlap rather than by chunk id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .pdf import ParsedPDF


class Tokenizer(Protocol):
    def spans(self, text: str) -> list[tuple[int, int]]:
        """Char (start, end) of each token in text."""
        ...


class WhitespaceTokenizer:
    """One token per whitespace-separated word. For tests and quick experiments."""

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in re.finditer(r"\S+", text)]


class HFTokenizer:
    """Wordpiece offsets from a Hugging Face fast tokenizer (e.g. the bge-small tokenizer)."""

    def __init__(self, model_name: str):
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_name)

    def spans(self, text: str) -> list[tuple[int, int]]:
        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return [tuple(o) for o in enc["offset_mapping"]]


@dataclass(frozen=True)
class ChunkSpec:
    name: str
    max_tokens: int
    overlap: int = 0
    respect_sections: bool = False


STRATEGIES: dict[str, ChunkSpec] = {
    "fixed256": ChunkSpec("fixed256", 256, 32),
    "fixed512": ChunkSpec("fixed512", 508, 64),
    "section": ChunkSpec("section", 400, 0, respect_sections=True),
}


@dataclass
class Chunk:
    chunk_id: str
    arxiv_id: str
    strategy: str
    ordinal: int
    text: str
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    section: str
    n_tokens: int


def _windows(tokens: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int, int]]:
    """(char_start, char_end, n_tokens) for sliding windows over token spans."""
    out = []
    step = max(1, size - overlap)
    for i in range(0, len(tokens), step):
        window = tokens[i : i + size]
        out.append((window[0][0], window[-1][1], len(window)))
        if i + size >= len(tokens):
            break
    return out


_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)")


def _section_pieces(
    text: str, start: int, end: int, tok: Tokenizer, limit: int
) -> list[tuple[int, int, int]]:
    """Units no longer than `limit` tokens: paragraphs, else sentences, else token windows."""
    pieces: list[tuple[int, int, int]] = []
    for para in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text[start:end]):
        a, b = start + para.start(), start + para.end()
        n = len(tok.spans(text[a:b]))
        if n <= limit:
            pieces.append((a, b, n))
            continue
        for sent in _SENTENCE_RE.finditer(text[a:b]):
            sa, sb = a + sent.start(), a + sent.end()
            if not text[sa:sb].strip():
                continue
            spans = tok.spans(text[sa:sb])
            if len(spans) <= limit:
                pieces.append((sa, sb, len(spans)))
            else:
                pieces += [(sa + s, sa + e, n) for s, e, n in _windows(spans, limit, 0)]
    return pieces


def _pack(pieces: list[tuple[int, int, int]], limit: int) -> list[tuple[int, int, int]]:
    """Greedily merge consecutive pieces while the total stays within limit."""
    out: list[tuple[int, int, int]] = []
    for a, b, n in pieces:
        if out and out[-1][2] + n <= limit:
            out[-1] = (out[-1][0], b, out[-1][2] + n)
        else:
            out.append((a, b, n))
    return out


def chunk_document(
    doc: ParsedPDF, arxiv_id: str, spec: ChunkSpec, tokenizer: Tokenizer
) -> list[Chunk]:
    spans: list[tuple[int, int, int]] = []
    if spec.respect_sections:
        for start, end, _title in doc.section_spans():
            spans += _pack(
                _section_pieces(doc.text, start, end, tokenizer, spec.max_tokens), spec.max_tokens
            )
    else:
        for start, end in doc.indexable_spans():
            toks = [(start + a, start + b) for a, b in tokenizer.spans(doc.text[start:end])]
            if toks:
                spans += _windows(toks, spec.max_tokens, spec.overlap)

    chunks = []
    for i, (a, b, n) in enumerate(spans):
        chunks.append(
            Chunk(
                chunk_id=f"{arxiv_id}#{spec.name}-{i:04d}",
                arxiv_id=arxiv_id,
                strategy=spec.name,
                ordinal=i,
                text=doc.text[a:b].strip(),
                char_start=a,
                char_end=b,
                page_start=doc.page_at(a),
                page_end=doc.page_at(max(a, b - 1)),
                section=doc.section_at(a),
                n_tokens=n,
            )
        )
    return chunks
