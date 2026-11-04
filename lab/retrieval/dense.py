"""Dense retrieval (Q1, Q4).

Embedders:
- SentenceTransformerEmbedder: real semantic embeddings (pip install sentence-transformers).
  Good small default: "BAAI/bge-small-en-v1.5" or multilingual "intfloat/multilingual-e5-small"
  (relevant for NL/FR/DE content). On Azure you'd likely use an Azure OpenAI embedding deployment.
- LSAEmbedder: TF-IDF + SVD. Runs anywhere with sklearn, so labs work offline. It is a
  weak semantic model; treat its results as "shape of the experiment", not final numbers.

Index: brute-force cosine in numpy. Fine to ~1M vectors on one box. For 10M (Q1) you need ANN
(HNSW / IVF-PQ in Azure AI Search, pgvector, Qdrant, FAISS) and should reason about
memory: 10M x 768 dims x 4 bytes = ~30 GB float32, ~7.7 GB int8, ~1 GB binary.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> "Embedder": ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class LSAEmbedder:
    def __init__(self, dims: int = 64):
        self.dims = dims

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dims, X.shape[1] - 1, X.shape[0] - 1), random_state=0)
        self.svd.fit(X)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _norm(self.svd.transform(self.vec.transform(texts)))


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _norm(np.asarray(self.model.encode(texts, batch_size=64, show_progress_bar=False)))


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-9, None)


def default_embedder() -> Embedder:
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return LSAEmbedder()


class DenseIndex:
    def __init__(self, texts: list[str], embedder: Embedder | None = None):
        self.embedder = (embedder or LSAEmbedder()).fit(texts)
        self.matrix = self.embedder.encode(texts)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.embedder.encode([query])[0]
        sims = self.matrix @ q
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx]
