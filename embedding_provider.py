from __future__ import annotations

import hashlib
import math
import os
from typing import Iterable

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils import embedding_functions


class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Offline deterministic embedding function used when model download is unavailable."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_text(text) for text in input]

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        if not text:
            return vec

        seed_bytes = text.encode("utf-8")
        index = 0
        while index < self.dim:
            digest = hashlib.sha256(seed_bytes).digest()
            for b in digest:
                if index >= self.dim:
                    break
                vec[index] = (b / 127.5) - 1.0
                index += 1
            seed_bytes = digest

        return _normalize(vec)

    def name(self) -> str:
        return "local-hash-embedding-v1"


def _normalize(vec: Iterable[float]) -> list[float]:
    values = list(vec)
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        return values
    return [v / norm for v in values]


def get_embedding_function():
    if os.getenv("USE_SENTENCE_TRANSFORMER", "0") == "1":
        try:
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        except Exception:
            return LocalHashEmbeddingFunction()
    return LocalHashEmbeddingFunction()
