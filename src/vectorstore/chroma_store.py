"""Thin wrapper around a persistent Chroma collection for the guideline-PDF source."""

from functools import lru_cache

import chromadb

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, TOP_K_RETRIEVAL
from src.ingestion.chunker import Chunk
from src.ingestion.embed import embed_texts


@lru_cache(maxsize=1)
def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=chromadb.Settings(anonymized_telemetry=False)
    )


def get_collection():
    client = get_client()
    return client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)


def reset_collection():
    client = get_client()
    if CHROMA_COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(CHROMA_COLLECTION_NAME)
    return client.create_collection(name=CHROMA_COLLECTION_NAME)


def upsert_chunks(chunks: list[Chunk], batch_size: int = 64) -> int:
    collection = get_collection()
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        embeddings = embed_texts([c.text for c in batch])
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            embeddings=embeddings,
            documents=[c.text for c in batch],
            metadatas=[{"source_file": c.source_file, "page_number": c.page_number} for c in batch],
        )
        total += len(batch)
    return total


def query(query_text: str, top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    embedding = embed_texts([query_text])[0]
    result = collection.query(query_embeddings=[embedding], n_results=min(top_k, collection.count()))

    hits = []
    for doc, meta, dist, doc_id in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0], result["ids"][0]
    ):
        hits.append(
            {
                "chunk_id": doc_id,
                "text": doc,
                "source_file": meta["source_file"],
                "page_number": meta["page_number"],
                "distance": dist,
            }
        )
    return hits
