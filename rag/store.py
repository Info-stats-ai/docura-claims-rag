"""Pinecone vector store with a local cosine fallback when no API key is set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rag.config import (
    DATA_DIR,
    PINECONE_API_KEY,
    PINECONE_CLOUD,
    PINECONE_INDEX,
    PINECONE_NAMESPACE,
    PINECONE_REGION,
    TOP_K,
)


class LocalVectorStore:
    def __init__(self, path: Path | None = None):
        self.path = path or (DATA_DIR / "local_index.npz")
        self.meta_path = DATA_DIR / "local_index_meta.json"
        self.ids: list[str] = []
        self.vectors: np.ndarray | None = None
        self.metadatas: list[dict] = []
        if self.path.exists() and self.meta_path.exists():
            payload = np.load(self.path, allow_pickle=False)
            self.vectors = payload["vectors"]
            meta = json.loads(self.meta_path.read_text())
            self.ids = meta["ids"]
            self.metadatas = meta["metadatas"]

    def upsert(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        self.ids = ids
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.metadatas = metadatas
        np.savez(self.path, vectors=self.vectors)
        self.meta_path.write_text(json.dumps({"ids": ids, "metadatas": metadatas}))

    def query(
        self,
        vector: list[float],
        top_k: int = TOP_K,
        allowed_claim_ids: list[str] | None = None,
    ) -> list[dict]:
        if self.vectors is None or not len(self.ids):
            return []
        # ACL: restrict candidate rows to allowed claims BEFORE scoring, so the
        # local fallback enforces the same isolation as the Pinecone filter.
        allowed = set(allowed_claim_ids) if allowed_claim_ids is not None else None
        candidate_idx = [
            i for i, meta in enumerate(self.metadatas)
            if allowed is None or meta.get("claim_id") in allowed
        ]
        if not candidate_idx:
            return []
        q = np.asarray(vector, dtype=np.float32)
        matrix = self.vectors[candidate_idx]
        if q.shape[0] != matrix.shape[1]:
            dim = min(q.shape[0], matrix.shape[1])
            q = q[:dim]
            matrix = matrix[:, :dim]
        q_norm = np.linalg.norm(q) or 1.0
        m_norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        m_norm[m_norm == 0] = 1.0
        scores = (matrix @ q) / (m_norm[:, 0] * q_norm)
        order = np.argsort(-scores)[:top_k]
        hits = []
        for pos in order:
            src = candidate_idx[int(pos)]
            hits.append({
                "id": self.ids[src],
                "score": float(scores[int(pos)]),
                "metadata": self.metadatas[src],
            })
        return hits


class PineconeVectorStore:
    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec

        import time

        from rag.embeddings import active_dim

        def _attr(obj, name, default=None):
            # Pinecone SDK returns IndexModel objects (attr access), but be
            # tolerant of dict-like responses too.
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        dim = active_dim()
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index_name = PINECONE_INDEX
        existing = {_attr(idx, "name"): idx for idx in self.pc.list_indexes()}

        if self.index_name in existing:
            current_dim = _attr(existing[self.index_name], "dimension")
            if current_dim is not None and current_dim != dim:
                # Never mix dimensions: drop the stale index and recreate at dim.
                print(
                    f"[rag] Pinecone index '{self.index_name}' is {current_dim}-d "
                    f"but embeddings are {dim}-d — recreating."
                )
                self.pc.delete_index(self.index_name)
                existing.pop(self.index_name, None)

        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
            )
            # Wait until the index is ready before returning.
            for _ in range(60):
                desc = self.pc.describe_index(self.index_name)
                status = _attr(desc, "status", {}) or {}
                ready = status.get("ready") if isinstance(status, dict) else _attr(status, "ready")
                if ready:
                    break
                time.sleep(1)

        self.index = self.pc.Index(self.index_name)
        self.namespace = PINECONE_NAMESPACE

    def upsert(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        payload = []
        for i, vec, meta in zip(ids, vectors, metadatas):
            clean = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}
            payload.append({"id": i, "values": vec, "metadata": clean})
        self.index.upsert(vectors=payload, namespace=self.namespace)

    def query(
        self,
        vector: list[float],
        top_k: int = TOP_K,
        allowed_claim_ids: list[str] | None = None,
    ) -> list[dict]:
        # ACL enforced server-side: Pinecone only returns vectors whose claim_id
        # is in the caller's allowlist. An empty allowlist returns nothing.
        query_kwargs = dict(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace,
        )
        if allowed_claim_ids is not None:
            if not allowed_claim_ids:
                return []
            query_kwargs["filter"] = {"claim_id": {"$in": list(allowed_claim_ids)}}
        result = self.index.query(**query_kwargs)
        hits = []
        for match in result.get("matches") or result.matches:
            meta = match.get("metadata") if isinstance(match, dict) else match.metadata
            hits.append({
                "id": match.get("id") if isinstance(match, dict) else match.id,
                "score": float(match.get("score") if isinstance(match, dict) else match.score),
                "metadata": dict(meta or {}),
            })
        return hits


_STORE = None
_BACKEND = None


def get_store():
    global _STORE, _BACKEND
    if _STORE is not None:
        return _STORE, _BACKEND
    if PINECONE_API_KEY:
        print("[rag] using Pinecone index", PINECONE_INDEX)
        _STORE, _BACKEND = PineconeVectorStore(), "pinecone"
        return _STORE, _BACKEND
    print("[rag] PINECONE_API_KEY not set — using local vector store "
          "(same interface; add the key to upsert to Pinecone)")
    _STORE, _BACKEND = LocalVectorStore(), "local"
    return _STORE, _BACKEND
