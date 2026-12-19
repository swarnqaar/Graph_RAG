"""Ingestion pipeline: clone -> filter -> AST -> graph -> roles -> summaries -> embeddings (with commit-SHA caching)."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import networkx as nx
from loguru import logger

from app.config import Settings
from app.models.schemas import ExtractedFile, NodeType, SourceFile
from app.parser.ast_extractor import extract_file
from app.parser.edge_classifier import build_file_graph
from app.parser.graph_analysis import edge_type_breakdown, find_cycles, role_breakdown
from app.parser.repo_loader import LoadedRepo, RepoLoader, make_repo_id
from app.rag.generator import Generator
from app.storage.embeddings import BaseEmbedder
from app.storage.graph_store import BaseGraphStore
from app.storage.vector_store import BaseVectorStore, VectorItem

ProgressCb = Callable[[str, float], None]
MAX_CHUNK_LINES = 70
MAX_EMBED_CHARS = 2400


@dataclass
class Chunk:
    start: int
    end: int
    text: str


def chunk_file(content: str, ef: ExtractedFile, max_lines: int = MAX_CHUNK_LINES) -> list[Chunk]:
    """Symbol-aware chunking: boundaries at top-level symbols, greedily packed, oversized blocks windowed."""
    lines = content.splitlines()
    if not lines:
        return []
    bounds = {1} | {s.line for s in ef.symbols if s.parent is None}
    starts = sorted(b for b in bounds if b <= len(lines)) + [len(lines) + 1]
    chunks: list[Chunk] = []
    cur_start: Optional[int] = None

    def flush(end: int) -> None:
        nonlocal cur_start
        if cur_start is not None and end >= cur_start:
            txt = "\n".join(lines[cur_start - 1:end])
            if txt.strip():
                chunks.append(Chunk(cur_start, end, txt))
        cur_start = None

    for a, b in zip(starts, starts[1:]):
        seg_end = b - 1
        if seg_end - a + 1 > max_lines:  # big symbol: window it with small overlap
            flush(a - 1)
            pos = a
            while pos <= seg_end:
                end = min(pos + max_lines - 1, seg_end)
                chunks.append(Chunk(pos, end, "\n".join(lines[pos - 1:end])))
                pos = end + 1 - (8 if end < seg_end else 0)
            continue
        if cur_start is None:
            cur_start = a
        elif seg_end - cur_start + 1 > max_lines:
            flush(a - 1)
            cur_start = a
    flush(len(lines))
    return [c for c in chunks if c.text.strip()]


def deterministic_summary(g: nx.MultiDiGraph, ef: ExtractedFile, fg: nx.DiGraph) -> str:
    d = g.nodes[ef.path]
    classes = [s.name for s in ef.symbols if s.kind == NodeType.CLASS and not s.parent]
    funcs = [s.qualname for s in ef.symbols if s.kind == NodeType.FUNCTION]
    parts = [f"{d.get('role', '').replace('_', ' ').title()} file `{ef.path}` ({ef.language}, {ef.loc} LOC)."]
    if ef.docstring:
        parts.append(ef.docstring.strip().splitlines()[0][:160])
    if classes:
        parts.append("Classes: " + ", ".join(classes[:8]) + (f" (+{len(classes) - 8})" if len(classes) > 8 else "") + ".")
    if funcs:
        parts.append("Functions: " + ", ".join(funcs[:10]) + (f" (+{len(funcs) - 10})" if len(funcs) > 10 else "") + ".")
    deps = sorted(fg.successors(ef.path)) if ef.path in fg else []
    users = sorted(fg.predecessors(ef.path)) if ef.path in fg else []
    if deps:
        parts.append("Depends on: " + ", ".join(deps[:6]) + ".")
    if users:
        parts.append(f"Used by {len(users)} file(s): " + ", ".join(users[:6]) + ".")
    ext = d.get("external_imports") or []
    if ext:
        parts.append("Third-party: " + ", ".join(ext[:6]) + ".")
    return " ".join(parts)


class RepoIngestor:
    def __init__(self, settings: Settings, loader: RepoLoader, graphs: BaseGraphStore, vectors: BaseVectorStore,
                 embedder: BaseEmbedder, generator: Generator):
        self.s, self.loader, self.graphs, self.vectors, self.embedder, self.generator = \
            settings, loader, graphs, vectors, embedder, generator

    async def ingest(self, repo_url: str, branch: Optional[str], force: bool = False,
                     progress: Optional[ProgressCb] = None) -> dict[str, Any]:
        cb = progress or (lambda stage, pct: None)
        repo_id = make_repo_id(repo_url, branch)
        self.loader.validate_url(repo_url)
        cb("checking_cache", 0.02)
        meta = self.graphs.get_meta(repo_id)
        if meta and not force:
            remote = await asyncio.to_thread(self.loader.remote_head_sha, repo_url, branch)
            if remote and remote == meta.get("commit_sha") and await asyncio.to_thread(self.vectors.count, repo_id) > 0:
                logger.info("repo {} already indexed at {} - served from cache", repo_id, remote[:10])
                cb("cached", 1.0)
                return {**meta, "cached": True}

        cb("cloning", 0.05)
        loaded: LoadedRepo = await asyncio.to_thread(self.loader.load, repo_url, branch)
        if meta and not force and meta.get("commit_sha") == loaded.commit_sha and \
                await asyncio.to_thread(self.vectors.count, repo_id) > 0:
            cb("cached", 1.0)
            return {**meta, "cached": True}
        return await self.index_loaded(loaded, cb)

    async def index_loaded(self, loaded: LoadedRepo, cb: ProgressCb) -> dict[str, Any]:
        t0 = time.time()
        cb("parsing_ast", 0.2)
        extracted = await asyncio.to_thread(lambda: [extract_file(f) for f in loaded.files])
        cb("building_graph", 0.4)
        name = loaded.repo_url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
        g = await asyncio.to_thread(build_file_graph, extracted, loaded.repo_id, name)
        cycles = find_cycles(g)
        if cycles:
            logger.warning("{} circular dependency group(s) detected", len(cycles))
        cb("summarizing", 0.5)
        await self._summaries(g, extracted, loaded.files)
        cb("embedding", 0.6)
        n_vec = await asyncio.to_thread(self._embed, loaded, g, extracted)
        meta = {
            "repo_id": loaded.repo_id, "repo_url": loaded.repo_url, "branch": loaded.branch,
            "commit_sha": loaded.commit_sha, "indexed_at": time.time(), "files": len(loaded.files),
            "nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "vectors": n_vec,
            "role_breakdown": role_breakdown(g), "edge_type_breakdown": edge_type_breakdown(g),
            "circular_dependencies": len(cycles), "skipped": loaded.skipped,
            "duration_seconds": round(time.time() - t0, 2),
        }
        cb("persisting", 0.95)
        await asyncio.to_thread(self.graphs.save, loaded.repo_id, g, meta)
        cb("completed", 1.0)
        logger.info("indexed {} in {}s: {}", loaded.repo_id, meta["duration_seconds"], meta["edge_type_breakdown"])
        return {**meta, "cached": False}

    async def _summaries(self, g: nx.MultiDiGraph, extracted: list[ExtractedFile], sources: list[SourceFile]) -> None:
        from app.parser.graph_analysis import file_view

        fg = file_view(g)
        by_path = {f.path: f for f in extracted}
        for p, ef in by_path.items():
            g.nodes[p]["summary"] = deterministic_summary(g, ef, fg)
        if not (self.s.llm_summaries and self.generator.enabled):
            return
        content = {f.path: f.content for f in sources}
        top = sorted((n for n in fg if g.nodes[n]["role"] not in ("CONFIG", "TEST")),
                     key=lambda n: -g.nodes[n]["pagerank_score"])[: self.s.llm_summary_max_files]
        sem = asyncio.Semaphore(4)

        async def one(p: str) -> None:
            async with sem:
                s = await self.generator.summarize_file(p, g.nodes[p]["role"], content[p])
                if s:
                    g.nodes[p]["summary"] = s

        await asyncio.gather(*(one(p) for p in top))

    def _embed(self, loaded: LoadedRepo, g: nx.MultiDiGraph, extracted: list[ExtractedFile]) -> int:
        self.vectors.ensure_collection(self.embedder.dim)
        self.vectors.delete_repo(loaded.repo_id)
        content = {f.path: f.content for f in loaded.files}
        texts: list[str] = []
        metas: list[tuple[str, dict[str, Any]]] = []
        for ef in extracted:
            node = g.nodes[ef.path]
            base = {"file_path": ef.path, "role": node["role"], "language": ef.language, "commit_sha": loaded.commit_sha}
            summary = node.get("summary") or ""
            if summary:
                texts.append(f"{ef.path}\n{summary}"[:MAX_EMBED_CHARS])
                metas.append((f"{ef.path}#summary", {**base, "kind": "summary", "start_line": 1, "end_line": ef.loc,
                                                    "text": summary}))
            for i, ch in enumerate(chunk_file(content[ef.path], ef)):
                texts.append(f"{ef.path} [{node['role']}]\n{ch.text}"[:MAX_EMBED_CHARS])
                metas.append((f"{ef.path}#{i}", {**base, "kind": "chunk", "start_line": ch.start, "end_line": ch.end,
                                                "text": ch.text}))
        total = 0
        for i in range(0, len(texts), 256):
            vecs = self.embedder.embed_documents(texts[i:i + 256])
            items = [VectorItem(key=k, vector=v, payload=pl) for (k, pl), v in zip(metas[i:i + 256], vecs)]
            self.vectors.upsert(loaded.repo_id, items)
            total += len(items)
        return total
