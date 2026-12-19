"""Hybrid Graph-Vector retrieval: semantic anchors (Qdrant) -> N-hop graph expansion with hub pruning -> budgeted context."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
from loguru import logger

from app.config import Settings
from app.models.schemas import FILE_EDGE_TYPES
from app.parser.graph_analysis import blast_radius, file_view, hub_nodes, primary_type
from app.storage.embeddings import BaseEmbedder
from app.storage.graph_store import BaseGraphStore
from app.storage.vector_store import BaseVectorStore, VectorHit


class RepoNotIndexed(Exception):
    pass


_IMPACT = re.compile(r"\b(break|breaks|broken|impact|affect|affected|modify|modifies|change|changes|changing|refactor|"
                     r"rename|remove|delete|blast|who (uses|calls|imports|depends)|dependents?|used by)\b", re.I)
_FLOW = re.compile(r"\b(flow|trace|how does|how do|lifecycle|call chain|end[- ]to[- ]end|goes through|request path|"
                   r"what does .* (call|use|import|depend))\b", re.I)


def detect_intent(question: str) -> str:
    if _IMPACT.search(question):
        return "impact_analysis"
    if _FLOW.search(question):
        return "code_flow"
    return "architecture"


def est_tokens(text: str) -> int:
    return math.ceil(len(text) / 3.6)


@dataclass
class _Reach:
    depth: int
    parent: str
    root: str
    direction: str  # "up" (dependents) | "down" (dependencies)


@dataclass
class RetrievalResult:
    intent: str
    anchors: list[str]
    node_scores: dict[str, float]
    edges: list[tuple[str, str, str]]  # (src, dst, primary relationship type)
    all_edges: list[tuple[str, str, list[str]]]
    paths: list[str]
    context: str
    context_tokens: int
    context_files: list[str]
    pruned_hubs: list[str] = field(default_factory=list)
    blast: dict[str, dict[str, int]] = field(default_factory=dict)


class GraphRetriever:
    def __init__(self, settings: Settings, graphs: BaseGraphStore, vectors: BaseVectorStore, embedder: BaseEmbedder):
        self.s, self.graphs, self.vectors, self.embedder = settings, graphs, vectors, embedder

    # ------------------------------------------------------------------ step B
    @staticmethod
    def _bfs(fg: nx.DiGraph, seeds: list[str], hops: int, upstream: bool, hubs: set[str]) -> tuple[dict[str, _Reach], set[str]]:
        reach: dict[str, _Reach] = {}
        pruned: set[str] = set()
        seen = set(seeds)
        frontier = [(s, s) for s in seeds]
        for depth in range(1, hops + 1):
            nxt: list[tuple[str, str]] = []
            for node, root in frontier:
                for nb in (fg.predecessors(node) if upstream else fg.successors(node)):
                    if nb in seen:
                        continue
                    if nb in hubs:  # never traverse into hubs: they connect to everything and flood the context
                        pruned.add(nb)
                        continue
                    seen.add(nb)
                    reach[nb] = _Reach(depth, node, root, "up" if upstream else "down")
                    nxt.append((nb, root))
            frontier = nxt
        return reach, pruned

    @staticmethod
    def _chain(node: str, reach: dict[str, _Reach]) -> list[str]:
        """Return node list ordered along edge direction (dependent -> dependency)."""
        chain = [node]
        cur = node
        while cur in reach:
            cur = reach[cur].parent
            chain.append(cur)
        return chain if reach[node].direction == "up" else chain[::-1]

    # ------------------------------------------------------------------ main
    def retrieve(self, repo_id: str, question: str, top_k: Optional[int] = None, hops_up: Optional[int] = None,
                 hops_down: Optional[int] = None, token_budget: Optional[int] = None) -> RetrievalResult:
        g = self.graphs.load(repo_id)
        if g is None:
            raise RepoNotIndexed(repo_id)
        fg = file_view(g)
        top_k = top_k or self.s.top_k
        budget = token_budget or self.s.context_token_budget
        intent = detect_intent(question)
        defaults = {"impact_analysis": (2, 1), "code_flow": (1, 2), "architecture": (1, 1)}[intent]
        hu = hops_up if hops_up is not None else min(self.s.hops_up, defaults[0])
        hd = hops_down if hops_down is not None else min(self.s.hops_down, defaults[1])

        # Step A: semantic anchors
        qvec = self.embedder.embed_query(question)
        hits = self.vectors.search(qvec, repo_id, limit=top_k * 4)
        scores: dict[str, float] = {}
        chunks_by_file: dict[str, list[VectorHit]] = {}
        for h in hits:
            fp = h.payload.get("file_path")
            if fp not in fg:
                continue
            chunks_by_file.setdefault(fp, []).append(h)
        for fp, hs in chunks_by_file.items():
            scores[fp] = max(h.score for h in hs) + 0.05 * (len(hs) - 1)
        mentioned = self._mentioned_files(question, fg)
        for fp in mentioned:
            scores[fp] = scores.get(fp, 0.0) + 1.0
        anchors = [p for p, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:top_k]
        for p in mentioned:  # explicitly named files must always be anchors
            if p not in anchors:
                anchors.append(p)
        if not anchors:
            logger.warning("no anchors for query in {}", repo_id)

        # Step B: graph expansion
        hubs = hub_nodes(fg, self.s.hub_degree_threshold) - set(anchors)
        up, pr_up = self._bfs(fg, anchors, hu, True, hubs)
        down, pr_down = self._bfs(fg, anchors, hd, False, hubs)
        reach: dict[str, _Reach] = {**down, **up}  # a node reachable both ways keeps the upstream record
        node_scores = {a: scores.get(a, 0.0) for a in anchors}
        for n, r in reach.items():
            node_scores[n] = scores.get(r.root, 0.5) * (0.5 ** r.depth)
        nodes = set(node_scores)
        edges_all, edges_primary = [], []
        for u, v, d in fg.edges(data=True):
            if u in nodes and v in nodes:
                edges_all.append((u, v, list(d["types"])))
                edges_primary.append((u, v, primary_type(d["types"])))
        edges_all, edges_primary = edges_all[:300], edges_primary[:300]

        # Step C: context assembly
        paths = self._paths(fg, reach, node_scores)
        blast = {a: blast_radius(fg, a, max(hu, 1)) for a in anchors[:3]}
        context, files = self._assemble(g, fg, question, intent, anchors, reach, node_scores, paths, blast,
                                        chunks_by_file, qvec, repo_id, budget, sorted(pr_up | pr_down))
        return RetrievalResult(intent, anchors, node_scores, edges_primary, edges_all, paths, context,
                               est_tokens(context), files, sorted(pr_up | pr_down), blast)

    @staticmethod
    def _mentioned_files(question: str, fg: nx.DiGraph) -> list[str]:
        q = question.lower()
        out = []
        for p in fg:
            base = p.rsplit("/", 1)[-1].lower()
            dotted = re.sub(r"\.[a-z]+$", "", p.lower()).replace("/", ".")
            if p.lower() in q or (len(base) > 4 and re.search(rf"(?<![\w/.-]){re.escape(base)}(?![\w])", q)) \
                    or (dotted.count(".") >= 1 and dotted in q):
                out.append(p)
        return out[:5]

    def _paths(self, fg: nx.DiGraph, reach: dict[str, _Reach], scores: dict[str, float]) -> list[str]:
        parents = {r.parent for r in reach.values()}
        leaves = [n for n in reach if n not in parents]
        lines: list[str] = []
        for n in sorted(leaves, key=lambda x: -scores.get(x, 0)):
            chain = self._chain(n, reach)
            parts = [chain[0]]
            for a, b in zip(chain, chain[1:]):
                parts.append(f"--[{primary_type(fg[a][b]['types'])}]-->")
                parts.append(b)
            lines.append(" ".join(parts))
            if len(lines) >= 20:
                break
        return lines

    def _assemble(self, g, fg, question, intent, anchors, reach, scores, paths, blast, chunks_by_file, qvec,
                  repo_id, budget, pruned) -> tuple[str, list[str]]:
        ordered = sorted(scores, key=lambda n: -scores[n])
        out: list[str] = []
        used = 0

        def add(block: str, cap: int) -> bool:
            nonlocal used
            t = est_tokens(block)
            if t > cap or used + t > budget:
                return False
            out.append(block)
            used += t
            return True

        add(f"# Retrieval context\nQuery intent: {intent}. Anchor files (semantic matches): {', '.join(anchors) or 'none'}.\n"
            "Edge direction: `A --[TYPE]--> B` means A depends on B (A is a dependent of B; changing B can break A).\n", 400)
        # roles / metadata
        role_lines = ["## Files and architectural roles"]
        for n in ordered[:40]:
            d = g.nodes[n]
            summ = (d.get("summary") or d.get("docstring") or "")[:140]
            role_lines.append(f"- `{n}` [{d.get('role')}] {d.get('language')}, {d.get('loc')} LOC, in={d.get('in_degree')}, "
                              f"out={d.get('out_degree')}, pagerank={d.get('pagerank_score')}" + (f" — {summ}" if summ else ""))
            if est_tokens("\n".join(role_lines)) > budget * 0.25:
                role_lines.pop()
                break
        add("\n".join(role_lines) + "\n", int(budget * 0.3))
        # paths + blast radius
        path_lines = ["## Dependency paths (traversed subgraph)"] + [f"- {p}" for p in paths]
        for a, br in blast.items():
            if br:
                items = ", ".join(f"{p} (hop {h})" for p, h in sorted(br.items(), key=lambda kv: kv[1])[:15])
                path_lines.append(f"- Blast radius of `{a}` (files that transitively depend on it): {items}")
        if pruned:
            path_lines.append(f"- Pruned high-degree hubs (not expanded): {', '.join(pruned[:10])}")
        while len(path_lines) > 1 and est_tokens("\n".join(path_lines)) > budget * 0.2:
            path_lines.pop(1)
        add("\n".join(path_lines) + "\n", int(budget * 0.25))

        # code snippets: anchors first (from step A hits), then neighbours (best chunk per file)
        snippets: list[tuple[str, VectorHit]] = []
        for a in anchors:
            hs = sorted(chunks_by_file.get(a, []), key=lambda h: -h.score)
            if not hs:
                hs = self.vectors.search(qvec, repo_id, limit=2, kind="chunk", file_paths=[a])
            snippets += [(a, h) for h in hs[:2] if h.payload.get("kind") == "chunk"]
        neigh = [n for n in ordered if n not in anchors and g.nodes[n].get("language") not in ("markdown",)][:30]
        if neigh:
            best: dict[str, VectorHit] = {}
            for h in self.vectors.search(qvec, repo_id, limit=len(neigh) * 2, kind="chunk", file_paths=neigh):
                best.setdefault(h.payload["file_path"], h)
            snippets += [(n, best[n]) for n in neigh if n in best]
        files = list(anchors)
        out.append("## Code")
        for fp, h in snippets:
            p = h.payload
            start = int(p.get("start_line", 1))
            body = "\n".join(f"{start + i} | {ln}" for i, ln in enumerate(str(p.get("text", "")).splitlines()))
            block = (f"### {fp}:L{start}-L{p.get('end_line', start)} [{g.nodes[fp].get('role')}]\n```{g.nodes[fp].get('language')}\n{body}\n```\n")
            remaining = budget - used
            if remaining < 200:
                break
            if est_tokens(block) > remaining:
                block = block[: int(remaining * 3.6) - 20].rsplit("\n", 1)[0] + "\n... (truncated)\n```\n"
            out.append(block)
            used += est_tokens(block)
            if fp not in files:
                files.append(fp)
        for n in ordered:  # neighbours without chunks still get a summary line so the LLM knows they exist
            if n not in files and n in reach:
                files.append(n)
        return "\n".join(out), files
