import pytest

from citerag.ingestion.chunker import chunk_pages, chunk_text
from citerag.ingestion.models import Page


def test_short_text_is_one_chunk():
    chunks = chunk_text("hello world", "doc.txt")
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].source == "doc.txt"
    assert chunks[0].index == 0


def test_long_text_is_split_with_overlap():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, "doc.txt", size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # consecutive chunks share text because of the overlap
    assert chunks[1].start < chunks[0].end


def test_chunks_cover_the_whole_text():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, "doc.txt", size=150, overlap=30)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)
    assert "w499" in chunks[-1].text


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ", "doc.txt") == []


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        chunk_text("abc", "d", size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", "d", size=10, overlap=10)


def test_chunk_pages_keeps_page_numbers_and_unique_indexes():
    pages = [
        Page(text=" ".join(f"a{i}" for i in range(80)), source="d.pdf", page=1),
        Page(text=" ".join(f"b{i}" for i in range(80)), source="d.pdf", page=2),
    ]
    chunks = chunk_pages(pages, size=120, overlap=20)
    assert {c.page for c in chunks} == {1, 2}
    assert [c.index for c in chunks] == list(range(len(chunks)))

def test_chunk_text_is_deterministic():
    text = "word " * 500
    assert chunk_text(text, "a.txt", 200, 20) == chunk_text(text, "a.txt", 200, 20)


def test_chunk_indexes_are_sequential_from_zero():
    chunks = chunk_text("word " * 400, "doc.txt", size=100, overlap=10)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_offsets_stay_inside_the_text():
    text = "word " * 400
    for c in chunk_text(text, "doc.txt", size=100, overlap=10):
        assert 0 <= c.start < c.end <= len(text)


def test_whitespace_only_text_gives_no_chunks():
    assert chunk_text("   \n\t  ", "doc.txt") == []


def test_zero_overlap_chunks_do_not_overlap():
    chunks = chunk_text("word " * 200, "doc.txt", size=100, overlap=0)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start >= a.end


def test_large_size_keeps_short_text_in_one_chunk():
    chunks = chunk_text("a short note", "doc.txt", size=5000, overlap=100)
    assert len(chunks) == 1 and chunks[0].text == "a short note"


def test_chunks_never_exceed_the_configured_size():
    for c in chunk_text("word " * 500, "doc.txt", size=120, overlap=20):
        assert len(c.text) <= 120


def test_chunk_text_is_never_blank():
    assert all(c.text.strip() for c in chunk_text("word " * 300, "doc.txt", size=90, overlap=10))


def test_chunks_keep_the_source_name():
    assert {c.source for c in chunk_text("word " * 100, "notes.md", size=80, overlap=10)} == {"notes.md"}


def test_consecutive_chunks_share_overlapping_text():
    chunks = chunk_text("word " * 300, "doc.txt", size=100, overlap=30)
    assert chunks[1].start < chunks[0].end
