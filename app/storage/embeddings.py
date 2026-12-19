"""Embedding backends behind one interface."""
from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from threading import Lock

from app.config import Settings


class BaseEmbedder(ABC):
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._lock = Lock()
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self._query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            vecs = self._model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            v = self._model.encode([self._query_prefix + text], normalize_embeddings=True, show_progress_bar=False)[0]
        return v.tolist()


_TOKEN = re.compile(r"[A-Za-z]+|\d+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


class HashingEmbedder(BaseEmbedder):
    """Deterministic, offline bag-of-subwords embedder (feature hashing). Used for tests / air-gapped setups."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        out: list[str] = []
        for tok in _TOKEN.findall(text):
            out.append(tok.lower())
            parts = _CAMEL.findall(tok)
            if len(parts) > 1:
                out.extend(p.lower() for p in parts)
        return out

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in self._tokens(text):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
            vec[h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embedder(s: Settings) -> BaseEmbedder:
    if s.embedding_backend == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(s.embedding_model)
