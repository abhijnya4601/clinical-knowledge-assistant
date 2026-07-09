from src.ingestion.chunker import chunk_page, chunk_pages
from src.ingestion.pdf_loader import PageText


def test_chunk_page_respects_size_limit():
    long_para = "word " * 500  # ~2500 chars, one paragraph
    page = PageText(source_file="test.pdf", page_number=1, text=long_para)
    chunks = chunk_page(page, chunk_size=1000, overlap=100)
    assert all(len(c) <= 1000 for c in chunks)
    assert len(chunks) > 1


def test_chunk_page_keeps_short_paragraphs_together():
    text = "Para one.\n\nPara two.\n\nPara three."
    page = PageText(source_file="test.pdf", page_number=1, text=text)
    chunks = chunk_page(page, chunk_size=1000, overlap=100)
    assert len(chunks) == 1
    assert "Para one." in chunks[0]
    assert "Para three." in chunks[0]


def test_chunk_pages_produces_stable_ids():
    pages = [PageText(source_file="doc.pdf", page_number=1, text="Hello world.")]
    chunks = chunk_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "doc.pdf::p1::c0"
