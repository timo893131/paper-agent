"""Synthetic papers and an in-memory RAG stack (no network, no model downloads)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from qdrant_client import QdrantClient

from paperrag.rag.arxiv import PaperMeta
from paperrag.rag.catalog import MemoryCatalog
from paperrag.rag.chunking import WhitespaceTokenizer
from paperrag.rag.embeddings import HashingEmbedder
from paperrag.rag.rerank import OverlapReranker
from paperrag.rag.services import RAG, build_stores

FILLER = (
    "This sentence is generic filler text that keeps the page realistic and long enough "
    "for chunking tests to produce several chunks per section. "
)


def make_pdf(path: Path, pages: list[list[tuple[str, str]]], toc=None) -> Path:
    """pages: per page, a list of ("h"|"p", text). Headings are larger than body text.
    toc: optional PDF outline, [[level, title, page], ...]."""
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page(width=595, height=842)
        y = 60.0
        for kind, text in blocks:
            size = 13 if kind == "h" else 10
            rect = pymupdf.Rect(60, y, 535, 800)
            page.insert_textbox(rect, text, fontsize=size, fontname="helv")
            lines = max(1, int(len(text) * size * 0.5 / 475) + 1)
            y += lines * size * 1.3 + 14
        page.insert_text((290, 820), str(doc.page_count), fontsize=10)  # page number footer
    if toc:
        doc.set_toc(toc)
    doc.save(path)
    return path


def paper_pages(topic: str, fact: str) -> list[list[tuple[str, str]]]:
    return [
        [
            ("h", "Abstract"),
            ("p", f"We study {topic}. " + FILLER * 2),
            ("h", "1 Introduction"),
            ("p", f"Research on {topic} matters. " + FILLER * 3),
        ],
        [
            ("h", "2 Method"),
            ("p", fact + " " + FILLER * 2),
            ("p", "A second paragraph in the method section. " + FILLER * 2),
        ],
        [
            ("h", "References"),
            ("p", "[1] A. Author. A cited paper about zebras and giraffes. 2020."),
            ("h", "A Appendix Details"),
            ("p", f"Appendix material about {topic}. " + FILLER),
        ],
    ]


def memory_rag(tmp_path: Path, strategies=("section", "fixed256"), min_score=None) -> RAG:
    embedder = HashingEmbedder(64)
    client = QdrantClient(":memory:")
    return RAG(
        stores=build_stores(client, "test", list(strategies), embedder),
        embedder=embedder,
        tokenizer=WhitespaceTokenizer(),
        reranker=OverlapReranker(),
        catalog=MemoryCatalog(),
        pdf_dir=tmp_path / "pdfs",
        default_strategy=strategies[0],
        candidates=20,
        top_k=4,
        min_score=min_score,
    )


def index_two_papers(rag: RAG, tmp_path: Path) -> None:
    ing = rag.ingestor()
    a = make_pdf(
        tmp_path / "a.pdf",
        paper_pages("dense retrieval", "The retriever was trained with a batch size of 128."),
    )
    b = make_pdf(
        tmp_path / "b.pdf",
        paper_pages("protein folding", "Folding accuracy reached 92 percent on the benchmark."),
    )
    ing.index_pdf(PaperMeta("1111.00001", 2, "Dense Retrieval Study"), a)
    ing.index_pdf(PaperMeta("2222.00002", 1, "Protein Folding Study"), b)
