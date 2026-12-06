from paperrag.rag.chunking import STRATEGIES, ChunkSpec, WhitespaceTokenizer, chunk_document
from paperrag.rag.pdf import normalize, parse_pdf

from .helpers import FILLER, make_pdf, paper_pages

TOK = WhitespaceTokenizer()


def _doc(tmp_path):
    return parse_pdf(make_pdf(tmp_path / "p.pdf", paper_pages("graphs", "Key fact: alpha is 0.5.")))


def test_normalize_joins_hyphenated_breaks_and_whitespace():
    assert normalize("retrie-\nval  augmented\n\ngeneration") == "retrieval augmented generation"


def test_sections_pages_and_references(tmp_path):
    doc = _doc(tmp_path)
    titles = [t for _, t in doc.sections]
    assert titles == ["Abstract", "1 Introduction", "2 Method", "References", "A Appendix Details"]
    assert doc.n_pages == 3
    fact = doc.text.index("Key fact")
    assert doc.page_at(fact) == 2
    assert doc.section_at(fact) == "2 Method"
    # The bibliography is excluded from indexing but the appendix after it is kept.
    start, end = doc.references_span
    assert "zebras" in doc.text[start:end]
    indexed = "".join(doc.text[a:b] for a, b in doc.indexable_spans())
    assert "zebras" not in indexed and "Appendix material" in indexed
    # Page-number footers are dropped.
    assert "\n\n2\n\n" not in doc.text


def test_fixed_windows_respect_size_and_overlap(tmp_path):
    doc = _doc(tmp_path)
    spec = ChunkSpec("w", max_tokens=40, overlap=10)
    chunks = chunk_document(doc, "x", spec, TOK)
    assert len(chunks) > 3
    assert all(c.n_tokens <= 40 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-10:] == second[:10]  # 10-token overlap
    assert all("zebras" not in c.text for c in chunks)


def test_section_chunks_never_cross_sections(tmp_path):
    doc = _doc(tmp_path)
    spec = ChunkSpec("s", max_tokens=30, respect_sections=True)
    chunks = chunk_document(doc, "x", spec, TOK)
    starts = [s for s, _ in doc.sections]
    for c in chunks:
        assert c.n_tokens <= 30
        assert not any(c.char_start < s < c.char_end for s in starts), c.text
        assert c.section == doc.section_at(c.char_start)
        assert c.page_start <= c.page_end


def test_chunk_ids_are_stable_and_text_matches_span(tmp_path):
    doc = _doc(tmp_path)
    a = chunk_document(doc, "1234.5678", STRATEGIES["section"], TOK)
    b = chunk_document(_doc(tmp_path), "1234.5678", STRATEGIES["section"], TOK)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert a[0].chunk_id == "1234.5678#section-0000"
    for c in a:
        assert doc.text[c.char_start : c.char_end].strip() == c.text


def test_outline_headings_match_ieee_style_numbering_on_their_page(tmp_path):
    pages = [
        [("h", "I. INTRODUCTION"), ("p", "Intro text. " + FILLER), ("h", "Method")],
        [
            ("h", "II. METHOD"),
            ("p", "Method text. " + FILLER),
            ("h", "REFERENCES"),
            ("p", "[1] X."),
        ],
    ]
    toc = [[1, "Introduction", 1], [1, "Method ", 2]]
    doc = parse_pdf(make_pdf(tmp_path / "ieee.pdf", pages, toc=toc))
    # "Method" on page 1 is not a heading: the outline puts that section on page 2.
    assert [t for _, t in doc.sections] == ["I. INTRODUCTION", "II. METHOD", "REFERENCES"]
    assert doc.section_at(doc.text.index("Method text")) == "II. METHOD"
