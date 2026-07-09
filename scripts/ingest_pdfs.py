"""Ingest all PDFs in data/pdfs/ into the Chroma vector store.

Usage: python -m scripts.ingest_pdfs [--reset]
"""

import argparse

from src.config import PDF_DIR
from src.ingestion.chunker import chunk_pages
from src.ingestion.pdf_loader import load_pdf_directory
from src.vectorstore import chroma_store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Drop and recreate the collection first")
    args = parser.parse_args()

    if args.reset:
        chroma_store.reset_collection()

    pages = load_pdf_directory(PDF_DIR)
    if not pages:
        print(f"No PDFs found in {PDF_DIR}. Add public clinical guideline PDFs there first.")
        return

    chunks = chunk_pages(pages)
    count = chroma_store.upsert_chunks(chunks)
    print(f"Ingested {len(pages)} pages -> {count} chunks from {PDF_DIR}")


if __name__ == "__main__":
    main()
