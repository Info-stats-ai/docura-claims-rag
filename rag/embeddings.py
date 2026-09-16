"""Dense embeddings for Pinecone. Local TF-IDF+SVD when no OpenAI key."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from rag.config import (
    DATA_DIR,
    LOCAL_EMBED_DIM,
    OPENAI_API_KEY,
    OPENAI_EMBED_DIM,
    OPENAI_EMBED_MODEL,
)


class LocalTfidfEmbedder:
    """Fits on the claim corpus so similar questions land near the right chunks."""

    def __init__(self, dim: int = LOCAL_EMBED_DIM):
        self.dim = dim
        self.pipeline = None

    def fit(self, texts: list[str]) -> None:
        n_features = min(4096, max(64, len(texts) * 80))
        n_components = min(self.dim, max(8, len(texts) - 1), n_features - 1)
        self.pipeline = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_features=n_features,
                stop_words="english",
            ),
            TruncatedSVD(n_components=n_components, random_state=42),
            Normalizer(copy=False),
        )
        self.pipeline.fit(texts)
        self.dim = n_components

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.pipeline is None:
            raise RuntimeError("Local embedder is not fitted")
        matrix = self.pipeline.transform(texts)
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        out = np.asarray(matrix, dtype=np.float32)
        if out.shape[1] < LOCAL_EMBED_DIM:
            pad = np.zeros((out.shape[0], LOCAL_EMBED_DIM - out.shape[1]), dtype=np.float32)
            out = np.hstack([out, pad])
        return out[:, :LOCAL_EMBED_DIM].tolist()

    def save(self, path: Path) -> None:
        joblib.dump({"dim": self.dim, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: Path) -> "LocalTfidfEmbedder":
        payload = joblib.load(path)
        obj = cls(dim=payload["dim"])
        obj.pipeline = payload["pipeline"]
        return obj


class OpenAIEmbedder:
    def __init__(self, model: str = OPENAI_EMBED_MODEL):
        from openai import OpenAI

        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = model
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


def embedder_path() -> Path:
    return DATA_DIR / "embedder.joblib"


_OPENAI_OK: bool | None = None


def openai_available() -> bool:
    """Probe OpenAI once. Falls back to local TF-IDF if the key is missing or
    the account has no quota/credits, so the app still works end-to-end."""
    global _OPENAI_OK
    if _OPENAI_OK is not None:
        return _OPENAI_OK
    if not OPENAI_API_KEY:
        _OPENAI_OK = False
        return False
    try:
        OpenAIEmbedder().embed(["ping"])
        _OPENAI_OK = True
    except Exception as exc:  # noqa: BLE001 - any API failure => fallback
        print(
            f"[rag] OpenAI embeddings unavailable ({exc.__class__.__name__}): "
            "using local TF-IDF fallback embeddings."
        )
        _OPENAI_OK = False
    return _OPENAI_OK


def active_dim() -> int:
    """Vector dimension for the active embedder (keeps Pinecone index in sync)."""
    return OPENAI_EMBED_DIM if openai_available() else LOCAL_EMBED_DIM


_EMBEDDER = None


def get_embedder(texts_for_fit: list[str] | None = None, fit: bool = False):
    global _EMBEDDER
    if _EMBEDDER is not None and not fit:
        return _EMBEDDER
    if openai_available():
        _EMBEDDER = OpenAIEmbedder()
        return _EMBEDDER
    path = embedder_path()
    if fit or not path.exists():
        if not texts_for_fit:
            raise RuntimeError("Need chunk texts to fit the local embedder")
        embedder = LocalTfidfEmbedder()
        embedder.fit(texts_for_fit)
        embedder.save(path)
        _EMBEDDER = embedder
        return embedder
    _EMBEDDER = LocalTfidfEmbedder.load(path)
    return _EMBEDDER
