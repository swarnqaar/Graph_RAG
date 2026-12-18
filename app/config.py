"""Central configuration. Every backend is selected via environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False)

    app_env: str = "production"
    log_level: str = "INFO"
    data_dir: Path = Path("./data")
    cors_origins: str = "*"

    # graph
    graph_backend: Literal["networkx", "neo4j"] = "networkx"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # vector
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_path: Path = Path("./qdrant_data")
    qdrant_collection: str = "repo_chunks"
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # llm
    groq_api_key: Optional[str] = None
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 5
    llm_summaries: bool = False
    llm_summary_max_files: int = 40

    # ingestion guardrails
    github_token: Optional[str] = None
    allowed_git_hosts: str = "github.com"
    allow_local_repos: bool = False
    clone_timeout_seconds: int = 120
    max_repo_size_mb: int = 200
    max_files: int = 5000
    max_file_size_kb: int = 512
    max_concurrent_ingests: int = 2

    # retrieval
    top_k: int = 6
    hops_up: int = 2
    hops_down: int = 2
    hub_degree_threshold: int = 50
    context_token_budget: int = 6000
    blast_radius_hops: int = 3

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()] or ["*"]

    @property
    def allowed_hosts(self) -> set[str]:
        return {h.strip().lower() for h in self.allowed_git_hosts.split(",") if h.strip()}

    @property
    def graph_dir(self) -> Path:
        return self.data_dir / "graphs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
