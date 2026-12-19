"""Graph persistence behind BaseGraphStore: NetworkX (JSON + GraphML) by default, Neo4j optional."""
from __future__ import annotations

import json
import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import networkx as nx
from loguru import logger

from app.config import Settings
from app.models.schemas import EdgeType


class BaseGraphStore(ABC):
    @abstractmethod
    def save(self, repo_id: str, graph: nx.MultiDiGraph, meta: dict[str, Any]) -> None: ...

    @abstractmethod
    def load(self, repo_id: str) -> Optional[nx.MultiDiGraph]: ...

    @abstractmethod
    def get_meta(self, repo_id: str) -> Optional[dict[str, Any]]: ...

    @abstractmethod
    def list_repos(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def delete(self, repo_id: str) -> None: ...

    def exists(self, repo_id: str) -> bool:
        return self.get_meta(repo_id) is not None


def _jsonable(v: Any) -> Any:
    if isinstance(v, (set, frozenset, tuple)):
        return sorted(v) if isinstance(v, (set, frozenset)) else list(v)
    return v


# ----------------------------------------------------------------------------- NetworkX
class NetworkXGraphStore(BaseGraphStore):
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, tuple[float, nx.MultiDiGraph]] = {}
        self._lock = threading.RLock()

    def _path(self, repo_id: str) -> Path:
        safe = "".join(c for c in repo_id if c.isalnum() or c in "-_.")
        return self.dir / f"{safe}.json"

    def save(self, repo_id: str, graph: nx.MultiDiGraph, meta: dict[str, Any]) -> None:
        payload = {
            "meta": meta,
            "nodes": [{"id": n, **{k: _jsonable(v) for k, v in d.items()}} for n, d in graph.nodes(data=True)],
            "edges": [{"source": u, "target": v, "key": k, **{a: _jsonable(b) for a, b in d.items()}}
                      for u, v, k, d in graph.edges(keys=True, data=True)],
        }
        path = self._path(repo_id)
        tmp = path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, path)
            self._cache.pop(repo_id, None)
            self._write_graphml(repo_id, graph)
        logger.info("graph saved: {} ({} nodes, {} edges)", path, graph.number_of_nodes(), graph.number_of_edges())

    def _write_graphml(self, repo_id: str, graph: nx.MultiDiGraph) -> None:
        flat = nx.MultiDiGraph()
        for n, d in graph.nodes(data=True):
            flat.add_node(n, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in d.items()})
        for u, v, k, d in graph.edges(keys=True, data=True):
            flat.add_edge(u, v, key=k, **{a: (json.dumps(b) if isinstance(b, (list, dict)) else ("" if b is None else b)) for a, b in d.items()})
        try:
            nx.write_graphml(flat, self._path(repo_id).with_suffix(".graphml"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("graphml export failed: {}", exc)

    def _read(self, repo_id: str) -> Optional[dict[str, Any]]:
        p = self._path(repo_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def load(self, repo_id: str) -> Optional[nx.MultiDiGraph]:
        p = self._path(repo_id)
        if not p.exists():
            return None
        mtime = p.stat().st_mtime
        with self._lock:
            hit = self._cache.get(repo_id)
            if hit and hit[0] == mtime:
                return hit[1]
            data = self._read(repo_id)
            g = nx.MultiDiGraph()
            for n in data["nodes"]:
                nid = n.pop("id")
                g.add_node(nid, **n)
            for e in data["edges"]:
                u, v, k = e.pop("source"), e.pop("target"), e.pop("key")
                g.add_edge(u, v, key=k, **e)
            self._cache[repo_id] = (mtime, g)
            return g

    def get_meta(self, repo_id: str) -> Optional[dict[str, Any]]:
        data = self._read(repo_id)
        return data["meta"] if data else None

    def list_repos(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8"))["meta"])
            except Exception:  # noqa: BLE001
                continue
        return out

    def delete(self, repo_id: str) -> None:
        with self._lock:
            for suffix in (".json", ".graphml"):
                self._path(repo_id).with_suffix(suffix).unlink(missing_ok=True)
            self._cache.pop(repo_id, None)


# ----------------------------------------------------------------------------- Neo4j
class Neo4jGraphStore(BaseGraphStore):
    """Stores nodes as (:Entity {repo_id,id,node_type,path,role,props}) and edges as typed relationships."""

    _VALID_TYPES = {e.value for e in EdgeType}

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        from neo4j import GraphDatabase  # lazy import

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        with self.driver.session(database=database) as s:
            s.run("CREATE INDEX entity_lookup IF NOT EXISTS FOR (n:Entity) ON (n.repo_id, n.id)")

    def save(self, repo_id: str, graph: nx.MultiDiGraph, meta: dict[str, Any]) -> None:
        nodes = [{"id": n, "node_type": d.get("node_type"), "path": d.get("path"), "role": d.get("role"),
                  "props": json.dumps({k: _jsonable(v) for k, v in d.items()})} for n, d in graph.nodes(data=True)]
        by_type: dict[str, list[dict]] = {}
        for u, v, k, d in graph.edges(keys=True, data=True):
            if k in self._VALID_TYPES:
                by_type.setdefault(k, []).append(
                    {"src": u, "dst": v, "props": json.dumps({a: _jsonable(b) for a, b in d.items()})})
        with self.driver.session(database=self.database) as s:
            s.run("MATCH (n:Entity {repo_id:$r}) DETACH DELETE n", r=repo_id)
            s.run("MATCH (m:RepoMeta {repo_id:$r}) DELETE m", r=repo_id)
            for i in range(0, len(nodes), 500):
                s.run("UNWIND $rows AS row CREATE (n:Entity {repo_id:$r, id:row.id, node_type:row.node_type, "
                      "path:row.path, role:row.role, props:row.props})", rows=nodes[i:i + 500], r=repo_id)
            for rtype, rows in by_type.items():  # rtype validated against the enum -> safe to interpolate
                for i in range(0, len(rows), 500):
                    s.run(f"UNWIND $rows AS row MATCH (a:Entity {{repo_id:$r, id:row.src}}), "
                          f"(b:Entity {{repo_id:$r, id:row.dst}}) CREATE (a)-[:{rtype} {{props:row.props}}]->(b)",
                          rows=rows[i:i + 500], r=repo_id)
            s.run("CREATE (m:RepoMeta {repo_id:$r, meta:$m})", r=repo_id, m=json.dumps(meta))

    def load(self, repo_id: str) -> Optional[nx.MultiDiGraph]:
        if not self.exists(repo_id):
            return None
        g = nx.MultiDiGraph()
        with self.driver.session(database=self.database) as s:
            for rec in s.run("MATCH (n:Entity {repo_id:$r}) RETURN n.id AS id, n.props AS props", r=repo_id):
                g.add_node(rec["id"], **json.loads(rec["props"]))
            for rec in s.run("MATCH (a:Entity {repo_id:$r})-[e]->(b:Entity {repo_id:$r}) "
                             "RETURN a.id AS src, b.id AS dst, type(e) AS t, e.props AS props", r=repo_id):
                g.add_edge(rec["src"], rec["dst"], key=rec["t"], **json.loads(rec["props"]))
        return g

    def get_meta(self, repo_id: str) -> Optional[dict[str, Any]]:
        with self.driver.session(database=self.database) as s:
            rec = s.run("MATCH (m:RepoMeta {repo_id:$r}) RETURN m.meta AS meta", r=repo_id).single()
        return json.loads(rec["meta"]) if rec else None

    def list_repos(self) -> list[dict[str, Any]]:
        with self.driver.session(database=self.database) as s:
            return [json.loads(r["meta"]) for r in s.run("MATCH (m:RepoMeta) RETURN m.meta AS meta")]

    def delete(self, repo_id: str) -> None:
        with self.driver.session(database=self.database) as s:
            s.run("MATCH (n:Entity {repo_id:$r}) DETACH DELETE n", r=repo_id)
            s.run("MATCH (m:RepoMeta {repo_id:$r}) DELETE m", r=repo_id)


def build_graph_store(s: Settings) -> BaseGraphStore:
    if s.graph_backend == "neo4j":
        return Neo4jGraphStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password, s.neo4j_database)
    return NetworkXGraphStore(s.graph_dir)
