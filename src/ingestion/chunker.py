"""Chunk page text into overlapping windows, breaking on paragraph boundaries where possible.

This is "semantic-ish" chunking: it never splits a paragraph unless the paragraph
itself exceeds the chunk size, so citations map back to coherent passages rather
than arbitrary character windows.
"""

from dataclasses import dataclass

from src.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS
from src.ingestion.pdf_loader import PageText


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    page_number: int
    text: str


def _split_paragraphs(text: str) -> list[str]:
    raw = [p.strip() for p in text.split("\n\n")]
    return [p for p in raw if p]


def chunk_page(page: PageText, chunk_size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    paragraphs = _split_paragraphs(page.text) or [page.text]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
        if len(para) <= chunk_size:
            current = para
        else:
            # Single paragraph longer than chunk_size: hard-split with overlap.
            for start in range(0, len(para), chunk_size - overlap):
                chunks.append(para[start : start + chunk_size])
            current = ""

    if current:
        chunks.append(current)

    return chunks


def chunk_pages(pages: list[PageText]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(chunk_page(page)):
            chunk_id = f"{page.source_file}::p{page.page_number}::c{i}"
            chunks.append(
                Chunk(chunk_id=chunk_id, source_file=page.source_file, page_number=page.page_number, text=text)
            )
    return chunks
