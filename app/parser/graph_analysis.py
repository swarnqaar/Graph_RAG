"""Graph analytics: file-level projection, centrality, cycles, blast radius, architectural roles."""
from __future__ import annotations

import re
from collections import Counter, deque
from typing import Iterable, Optional

import networkx as nx

from app.models.schemas import EDGE_PRIORITY, FILE_EDGE_TYPES, FileRole, NodeType

CYCLE_EDGE_TYPES = frozenset({"IMPORTS_MODULE", "INHERITS_OR_IMPLEMENTS"})


def file_view(g: nx.MultiDiGraph, types: Iterable[str] = FILE_EDGE_TYPES) -> nx.DiGraph:
    """Collapse the multigraph into a simple DiGraph of File nodes; edge attr `types` lists relationship types."""
    types = set(types)
    fg = nx.DiGraph()
    for n, d in g.nodes(data=True):
        if d.get("node_type") == NodeType.FILE.value:
            fg.add_node(n, **d)
    for u, v, k, d in g.edges(keys=True, data=True):
        if k in types and u in fg and v in fg:
            if fg.has_edge(u, v):
                fg[u][v]["types"].append(k)
                fg[u][v]["data"][k] = d
            else:
                fg.add_edge(u, v, types=[k], data={k: d})
    return fg


def primary_type(types: list[str]) -> str:
    for t in EDGE_PRIORITY:
        if t in types:
            return t
    return types[0]


def pagerank(g: nx.DiGraph, d: float = 0.85, iters: int = 100, tol: float = 1e-10) -> dict[str, float]:
    """Dependency-free power-iteration PageRank (rank flows toward files that are depended upon)."""
    n = len(g)
    if n == 0:
        return {}
    rank = {v: 1.0 / n for v in g}
    out_deg = {v: g.out_degree(v) for v in g}
    for _ in range(iters):
        dangling = sum(rank[v] for v in g if out_deg[v] == 0)
        new = {v: (1 - d) / n + d * dangling / n for v in g}
        for u in g:
            if out_deg[u]:
                share = d * rank[u] / out_deg[u]
                for v in g.successors(u):
                    new[v] += share
        diff = sum(abs(new[v] - rank[v]) for v in g)
        rank = new
        if diff < tol:
            break
    return rank


def find_cycles(g: nx.MultiDiGraph, max_cycles: int = 100) -> list[list[str]]:
    """One representative cycle per strongly-connected component (and self-loops). Linear time, no cycle explosion."""
    fg = file_view(g, CYCLE_EDGE_TYPES)
    cycles: list[list[str]] = []
    for comp in nx.strongly_connected_components(fg):
        if len(comp) == 1:
            node = next(iter(comp))
            if fg.has_edge(node, node):
                cycles.append([node, node])
            continue
        sub = fg.subgraph(comp)
        try:
            edges = nx.find_cycle(sub)
            cyc = [e[0] for e in edges] + [edges[0][0]]
        except nx.NetworkXNoCycle:  # pragma: no cover
            continue
        cycles.append(cyc)
        if len(cycles) >= max_cycles:
            break
    return sorted(cycles, key=lambda c: (len(c), c))


def compute_metrics(g: nx.MultiDiGraph) -> nx.DiGraph:
    fg = file_view(g)
    pr = pagerank(fg)
    for n in fg:
        g.nodes[n]["in_degree"] = fg.in_degree(n)
        g.nodes[n]["out_degree"] = fg.out_degree(n)
        g.nodes[n]["pagerank_score"] = round(pr.get(n, 0.0), 6)
    return fg


def hub_nodes(fg: nx.DiGraph, threshold: int) -> set[str]:
    return {n for n in fg if fg.in_degree(n) + fg.out_degree(n) > threshold}


def blast_radius(fg: nx.DiGraph, path: str, hops: int, upstream: bool = True) -> dict[str, int]:
    """Transitive dependents (upstream=True) or dependencies, mapping file -> hop distance. No hub pruning."""
    if path not in fg:
        return {}
    seen = {path: 0}
    q: deque[str] = deque([path])
    while q:
        cur = q.popleft()
        if seen[cur] >= hops:
            continue
        for nb in (fg.predecessors(cur) if upstream else fg.successors(cur)):
            if nb not in seen:
                seen[nb] = seen[cur] + 1
                q.append(nb)
    seen.pop(path)
    return seen


# ----------------------------------------------------------------------------- roles
_API_PATH = re.compile(r"(^|/)(routes?|routers?|api|controllers?|handlers?|endpoints?|views|resolvers)(/|\.|_|$)", re.I)
_MODEL_PATH = re.compile(r"(^|/)(models?|schemas?|entities|entity|dtos?|orm|domain/models)(/|\.|_|$)", re.I)
_UTIL_PATH = re.compile(r"(^|/)(utils?|helpers?|common|lib|shared|tools?|misc)(/|\.|_|$)", re.I)
_MODEL_BASES = {"BaseModel", "Base", "Model", "Document", "Schema", "SQLModel", "Entity", "DeclarativeBase",
                "TypedDict", "Struct"}
_ENTRY_NAMES = {"main.py", "__main__.py", "app.py", "manage.py", "wsgi.py", "asgi.py", "server.js", "server.ts",
                "index.js", "index.ts", "main.ts", "main.js", "main.go", "main.java", "application.java", "cli.py",
                "run.py"}


def classify_role(attrs: dict) -> FileRole:
    path: str = attrs["path"]
    name = path.rsplit("/", 1)[-1].lower()
    ind, outd = attrs.get("in_degree", 0), attrs.get("out_degree", 0)
    if attrs.get("is_test"):
        return FileRole.TEST
    if attrs.get("language") in ("config", "markdown"):
        return FileRole.CONFIG
    if attrs.get("has_entrypoint") or (name in _ENTRY_NAMES and ind <= 1 and outd > 0 and not attrs.get("has_routes")):
        return FileRole.ENTRYPOINT
    if attrs.get("has_routes") or _API_PATH.search(path):
        return FileRole.API_ROUTER
    if _MODEL_PATH.search(path) or set(attrs.get("base_names", [])) & _MODEL_BASES:
        return FileRole.DATA_MODEL
    if _UTIL_PATH.search(path) or (ind >= 5 and outd <= 1):
        return FileRole.UTILITY
    return FileRole.CORE_SERVICE


def classify_roles(g: nx.MultiDiGraph) -> None:
    for n, d in g.nodes(data=True):
        if d.get("node_type") == NodeType.FILE.value:
            d["role"] = classify_role(d).value


def role_breakdown(g: nx.MultiDiGraph) -> dict[str, int]:
    return dict(Counter(d.get("role") for _, d in g.nodes(data=True) if d.get("node_type") == NodeType.FILE.value))


def edge_type_breakdown(g: nx.MultiDiGraph) -> dict[str, int]:
    return dict(Counter(k for _, _, k in g.edges(keys=True) if k in FILE_EDGE_TYPES))
