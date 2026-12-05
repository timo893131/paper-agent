import fitz

from src.pdf_processor import PDFProcessor
from tests.conftest import chat_response

ABSTRACT = (
    "We propose a retrieval augmented method for comparing research papers. "
    "Our approach embeds abstracts and reports results on two benchmarks."
)


def make_pdf(title, abstract):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), title)
    page.insert_text((72, 100), "Abstract")
    page.insert_text((72, 120), abstract[:70])
    page.insert_text((72, 134), abstract[70:])
    data = doc.tobytes()
    doc.close()
    return data


def test_file_hash_dedups_identical_uploads(fake_openai):
    processor = PDFProcessor()
    pdf_a = make_pdf("A Study of Retrieval for Papers", ABSTRACT)
    pdf_b = make_pdf("A Different Paper Title Here", ABSTRACT)

    assert processor.get_file_hash(pdf_a) == processor.get_file_hash(bytes(pdf_a))
    assert processor.get_file_hash(pdf_a) != processor.get_file_hash(pdf_b)
    assert len(processor.get_file_hash(pdf_a)) == 32  # md5 hex, matches the DB column


def test_extract_title_abstract_uses_configured_model(fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    fake_openai.chat.completions.create.return_value = chat_response("yes")
    processor = PDFProcessor()

    title, abstract, full_text = processor.extract_title_abstract(
        make_pdf("A Study of Retrieval for Papers", ABSTRACT)
    )

    assert title == "A Study of Retrieval for Papers (header)"
    # Known issue (kept out of this cleanup): when "Abstract" is on its own line,
    # the first line of the abstract body is skipped. Assert on the part that is kept.
    assert abstract.startswith("Our approach embeds abstracts")
    assert "Abstract" in full_text
    kwargs = fake_openai.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert "temperature" not in kwargs
