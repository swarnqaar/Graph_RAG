"""Qdrant-backed vector store with metadata-filtered search (file_path / role / kind)."""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from loguru import logger

from app.config import Settings


@dataclass
class VectorItem:
    key: str  # stable unique key -> deterministic point id
    vector: list[float]
    payload: dict[str, Any]


@dataclass
class VectorHit:
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    @abstractmethod
    def ensure_collection(self, dim: int) -> None: ...

    @abstractmethod
    def delete_repo(self, repo_id: str) -> None: ...

    @abstractmethod
    def upsert(self, repo_id: str, items: list[VectorItem]) -> None: ...

    @abstractmethod
    def search(self, vector: list[float], repo_id: str, limit: int = 10, kind: Optional[str] = None,
               role: Optional[str] = None, file_paths: Optional[list[str]] = None) -> list[VectorHit]: ...

    @abstractmethod
    def count(self, repo_id: str) -> int: ...


class QdrantVectorStore(BaseVectorStore):
    def __init__(self, settings: Settings):
        from qdrant_client import QdrantClient

        self.collection = settings.qdrant_collection
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60)
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.qdrant_path))
        self.remote = bool(settings.qdrant_url)
        import atexit
        atexit.register(self.client.close)
        self._ready = False

    def ensure_collection(self, dim: int) -> None:
        from qdrant_client import models

        if self._ready:
            return
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection not in existing:
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
            for fld in (("repo_id", "file_path", "kind", "role") if self.remote else ()):  # no-op in local mode
                try:
                    self.client.create_payload_index(self.collection, fld, models.PayloadSchemaType.KEYWORD)
                except Exception as exc:  # noqa: BLE001  (no-op in some local modes)
                    logger.debug("payload index {} skipped: {}", fld, exc)
        self._ready = True

    @staticmethod
    def _filter(repo_id: str, kind=None, role=None, file_paths=None):
        from qdrant_client import models

        must = [models.FieldCondition(key="repo_id", match=models.MatchValue(value=repo_id))]
        if kind:
            must.append(models.FieldCondition(key="kind", match=models.MatchValue(value=kind)))
        if role:
            must.append(models.FieldCondition(key="role", match=models.MatchValue(value=role)))
        if file_paths:
            must.append(models.FieldCondition(key="file_path", match=models.MatchAny(any=file_paths)))
        return models.Filter(must=must)

    def delete_repo(self, repo_id: str) -> None:
        from qdrant_client import models

        if self.collection in {c.name for c in self.client.get_collections().collections}:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._filter(repo_id)))

    def upsert(self, repo_id: str, items: list[VectorItem]) -> None:
        from qdrant_client import models

        for i in range(0, len(items), 128):
            batch = items[i:i + 128]
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{repo_id}|{it.key}")), vector=it.vector,
                                       payload={**it.payload, "repo_id": repo_id})
                    for it in batch
                ],
            )

    def search(self, vector, repo_id, limit=10, kind=None, role=None, file_paths=None) -> list[VectorHit]:
        res = self.client.query_points(
            self.collection, query=vector, query_filter=self._filter(repo_id, kind, role, file_paths),
            limit=limit, with_payload=True)
        return [VectorHit(score=float(p.score), payload=p.payload or {}) for p in res.points]

    def count(self, repo_id: str) -> int:
        if self.collection not in {c.name for c in self.client.get_collections().collections}:
            return 0
        return int(self.client.count(self.collection, count_filter=self._filter(repo_id), exact=True).count)


def build_vector_store(s: Settings) -> BaseVectorStore:
    return QdrantVectorStore(s)
