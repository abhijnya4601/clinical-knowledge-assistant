"""Extract text per page from PDF files (e.g. public CDC/WHO clinical guidance docs)."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class PageText:
    source_file: str
    page_number: int  # 1-indexed
    text: str


def load_pdf_pages(pdf_path: Path) -> list[PageText]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(PageText(source_file=pdf_path.name, page_number=i, text=text))
    return pages


def load_pdf_directory(pdf_dir: Path) -> list[PageText]:
    all_pages = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        all_pages.extend(load_pdf_pages(pdf_path))
    return all_pages
