"""Service container: wires config -> swappable backends (singletons)."""
from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.parser.repo_loader import RepoLoader
from app.pipeline.ingestor import RepoIngestor
from app.rag.generator import Generator
from app.rag.retriever import GraphRetriever
from app.storage.embeddings import BaseEmbedder, build_embedder
from app.storage.graph_store import BaseGraphStore, build_graph_store
from app.storage.vector_store import BaseVectorStore, build_vector_store


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.graphs: BaseGraphStore = build_graph_store(settings)
        self.embedder: BaseEmbedder = build_embedder(settings)
        self.vectors: BaseVectorStore = build_vector_store(settings)
        self.generator = Generator(settings)
        self.loader = RepoLoader(settings)
        self.ingestor = RepoIngestor(settings, self.loader, self.graphs, self.vectors, self.embedder, self.generator)
        self.retriever = GraphRetriever(settings, self.graphs, self.vectors, self.embedder)


@lru_cache
def get_services() -> Services:
    return Services(get_settings())
