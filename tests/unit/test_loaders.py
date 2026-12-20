import pytest
from pypdf import PdfWriter

from citerag.ingestion.loaders import load_document, load_pdf, load_text


def test_load_text_returns_single_page(tmp_path):
    f = tmp_path / "note.md"
    f.write_text("# Title\n\nSome body text.", encoding="utf-8")
    pages = load_text(f)
    assert len(pages) == 1
    assert pages[0].source == "note.md"
    assert pages[0].page is None
    assert "Some body text." in pages[0].text


def test_load_text_skips_empty_file(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n", encoding="utf-8")
    assert load_text(f) == []

def test_load_pdf_skips_pages_without_text(tmp_path):
    f = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with f.open("wb") as fh:
        writer.write(fh)
    assert load_pdf(f) == []

def test_load_document_rejects_unsupported_type(tmp_path):
    f = tmp_path / "data.exe"
    f.write_bytes(b"x")
    with pytest.raises(ValueError, match="unsupported"):
        load_document(f)


def test_load_document_enforces_size_limit(tmp_path):
    f = tmp_path / "big.txt"
    f.write_text("a" * 100, encoding="utf-8")
    with pytest.raises(ValueError, match="limit"):
        load_document(f, max_bytes=10)


def test_load_document_dispatches_text(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello", encoding="utf-8")
    assert load_document(f)[0].text == "hello"

def test_load_document_accepts_markdown_extension_variants(tmp_path):
    for name in ("a.md", "b.markdown", "c.txt"):
        f = tmp_path / name
        f.write_text("content", encoding="utf-8")
        assert load_document(f)[0].source == name


def test_load_text_reads_utf8_content(tmp_path):
    f = tmp_path / "es.txt"
    f.write_text("Política de reembolso: 30 días", encoding="utf-8")
    assert "30 días" in load_text(f)[0].text


def test_file_without_extension_is_rejected_with_a_clear_message(tmp_path):
    f = tmp_path / "README"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="none"):
        load_document(f)


def test_file_exactly_at_the_size_limit_is_accepted(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("12345", encoding="utf-8")
    assert load_document(f, max_bytes=5)[0].text == "12345"


def test_markdown_file_loads_as_a_single_unnumbered_page(tmp_path):
    f = tmp_path / "n.markdown"
    f.write_text("# T\n\nbody", encoding="utf-8")
    pages = load_document(f)
    assert len(pages) == 1 and pages[0].page is None


def test_load_text_records_the_file_name_as_source(tmp_path):
    f = tmp_path / "guide.txt"
    f.write_text("some text", encoding="utf-8")
    assert load_text(f)[0].source == "guide.txt"
