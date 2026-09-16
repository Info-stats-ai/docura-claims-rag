"""Index scraped claim chunks into Pinecone (or the local fallback)."""

from __future__ import annotations

from rag.chunk import build_chunks
from rag.config import DATA_DIR
from rag.embeddings import get_embedder
from rag.store import get_store


def index_claim() -> dict:
    chunks = build_chunks()
    texts = [c["text"] for c in chunks]
    embedder = get_embedder(texts_for_fit=texts, fit=True)
    vectors = embedder.embed(texts)
    store, backend = get_store()
    ids = [c["id"] for c in chunks]
    metas = [c["metadata"] for c in chunks]
    store.upsert(ids, vectors, metas)
    manifest = {
        "backend": backend,
        "embedder": type(embedder).__name__,
        "dim": len(vectors[0]) if vectors else 0,
        "n_chunks": len(chunks),
        "ids": ids,
    }
    (DATA_DIR / "index_manifest.json").write_text(
        __import__("json").dumps(manifest, indent=2)
    )
    print(f"[index] upserted {len(chunks)} chunks via {backend}")
    return manifest


if __name__ == "__main__":
    index_claim()
