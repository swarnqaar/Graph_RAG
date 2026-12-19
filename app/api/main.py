"""FastAPI server: background ingestion jobs, graph/connection queries, Hybrid Graph RAG."""
from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.config import get_settings
from app.logging_config import setup_logging
from app.models.schemas import (
    FileConnection, FileConnectionsResponse, GraphEdgeOut, GraphNodeOut, GraphResponse, IngestRequest,
    IngestResponse, JobStatus, NodeType, QueryRequest, QueryResponse,
)
from app.parser.graph_analysis import (
    blast_radius, edge_type_breakdown, file_view, find_cycles, primary_type, role_breakdown,
)
from app.parser.repo_loader import RepoError, make_repo_id
from app.rag.generator import Generator
from app.rag.retriever import RepoNotIndexed
from app.services import get_services

JOBS: dict[str, JobStatus] = {}
_TASKS: set[asyncio.Task] = set()
_ingest_sem: Optional[asyncio.Semaphore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ingest_sem
    s = get_settings()
    setup_logging(s.log_level)
    _ingest_sem = asyncio.Semaphore(s.max_concurrent_ingests)
    get_services()  # fail fast on bad backend config
    logger.info("startup complete (graph={}, embeddings={})", s.graph_backend, s.embedding_backend)
    yield


app = FastAPI(title="Repo Graph RAG", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origin_list, allow_methods=["*"],
                   allow_headers=["*"], allow_credentials=False)


def _node_out(nid: str, d: dict[str, Any]) -> GraphNodeOut:
    return GraphNodeOut(id=nid, label=d.get("label", nid), node_type=d.get("node_type", ""), path=d.get("path"),
                        language=d.get("language"), role=d.get("role") or None, loc=d.get("loc"),
                        summary=d.get("summary") or None, in_degree=d.get("in_degree"), out_degree=d.get("out_degree"),
                        pagerank_score=d.get("pagerank_score"))


def _load(repo_id: str):
    g = get_services().graphs.load(repo_id)
    if g is None:
        raise HTTPException(404, f"Repository '{repo_id}' has not been indexed")
    return g


# ----------------------------------------------------------------------------- jobs
async def _run_job(job: JobStatus, force: bool) -> None:
    def progress(stage: str, pct: float) -> None:
        job.stage, job.progress = stage, round(pct, 2)

    assert _ingest_sem is not None
    async with _ingest_sem:
        job.status = "running"
        try:
            result = await get_services().ingestor.ingest(job.repo_url, job.branch, force, progress)
            job.stats = {k: v for k, v in result.items() if k != "skipped"}
            job.status = "cached" if result.get("cached") else "completed"
            job.progress = 1.0
        except RepoError as exc:
            job.status, job.error = "failed", str(exc)
            logger.warning("job {} failed: {}", job.job_id, exc)
        except Exception as exc:  # noqa: BLE001
            job.status, job.error = "failed", f"Internal error: {type(exc).__name__}"
            logger.exception("job {} crashed", job.job_id)
        finally:
            job.finished_at = time.time()


@app.get("/health")
async def health() -> dict[str, Any]:
    s = get_settings()
    return {"status": "ok", "graph_backend": s.graph_backend, "embedding_backend": s.embedding_backend,
            "llm_configured": bool(s.groq_api_key), "jobs": len(JOBS)}


@app.post("/api/v1/repos/ingest", response_model=IngestResponse, status_code=202)
async def ingest(req: IngestRequest) -> IngestResponse:
    try:
        get_services().loader.validate_url(req.repo_url)
    except RepoError as exc:
        raise HTTPException(400, str(exc)) from None
    repo_id = make_repo_id(req.repo_url, req.branch)
    for j in JOBS.values():  # de-duplicate concurrent ingests of the same repo
        if j.repo_id == repo_id and j.status in ("queued", "running"):
            return IngestResponse(job_id=j.job_id, repo_id=repo_id, status=j.status)
    job = JobStatus(job_id=uuid.uuid4().hex[:12], repo_id=repo_id, repo_url=req.repo_url, branch=req.branch,
                    created_at=time.time())
    JOBS[job.job_id] = job
    task = asyncio.create_task(_run_job(job, req.force))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return IngestResponse(job_id=job.job_id, repo_id=repo_id, status=job.status)


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatus)
async def job_status(job_id: str) -> JobStatus:
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


@app.get("/api/v1/repos")
async def list_repos() -> list[dict[str, Any]]:
    return await asyncio.to_thread(get_services().graphs.list_repos)


# ----------------------------------------------------------------------------- graph
@app.get("/api/v1/repos/{repo_id}/graph", response_model=GraphResponse)
async def graph(repo_id: str, include_structure: bool = False, include_symbols: bool = False) -> GraphResponse:
    g = await asyncio.to_thread(_load, repo_id)
    meta = get_services().graphs.get_meta(repo_id) or {}
    keep = {NodeType.FILE.value}
    if include_structure:
        keep |= {NodeType.REPOSITORY.value, NodeType.DIRECTORY.value}
    if include_symbols:
        keep |= {NodeType.CLASS.value, NodeType.FUNCTION.value}
    nodes = [_node_out(n, d) for n, d in g.nodes(data=True) if d.get("node_type") in keep]
    ids = {n.id for n in nodes}
    edges = []
    for u, v, k, d in g.edges(keys=True, data=True):
        structural = k in ("CONTAINS", "DEFINES")
        if u in ids and v in ids and (not structural or include_structure or include_symbols):
            edges.append(GraphEdgeOut(source=u, target=v, relationship_type=k, line=d.get("line"),
                                      symbols=d.get("symbols", []), weight=d.get("weight", 1)))
    return GraphResponse(repo_id=repo_id, meta=meta, nodes=nodes, edges=edges, circular_dependencies=find_cycles(g),
                         role_breakdown=role_breakdown(g), edge_type_breakdown=edge_type_breakdown(g))


@app.get("/api/v1/repos/{repo_id}/file-connections", response_model=FileConnectionsResponse)
async def file_connections(repo_id: str, path: str = Query(..., min_length=1)) -> FileConnectionsResponse:
    g = await asyncio.to_thread(_load, repo_id)
    if path not in g or g.nodes[path].get("node_type") != NodeType.FILE.value:
        raise HTTPException(404, f"File '{path}' not found in graph")
    fg = file_view(g)
    d = g.nodes[path]

    def conn(other: str, edata: dict) -> FileConnection:
        types = edata["types"]
        best = edata["data"][primary_type(types)]
        return FileConnection(path=other, relationship_type=primary_type(types), all_relationship_types=types,
                              role=g.nodes[other].get("role"), line=best.get("line"), symbols=best.get("symbols", []))

    outgoing = [conn(v, fg[path][v]) for v in fg.successors(path)]
    incoming = [conn(u, fg[u][path]) for u in fg.predecessors(path)]
    hops = get_settings().blast_radius_hops
    br = blast_radius(fg, path, hops, upstream=True)
    by_role: dict[str, int] = {}
    for p in br:
        by_role[g.nodes[p].get("role", "?")] = by_role.get(g.nodes[p].get("role", "?"), 0) + 1
    cycles = [c for c in find_cycles(g) if path in c]
    return FileConnectionsResponse(
        repo_id=repo_id, path=path, role=d.get("role"), language=d.get("language"), summary=d.get("summary"),
        in_degree=d.get("in_degree", 0), out_degree=d.get("out_degree", 0), pagerank_score=d.get("pagerank_score", 0.0),
        outgoing=sorted(outgoing, key=lambda c: c.path), incoming=sorted(incoming, key=lambda c: c.path),
        blast_radius={"hops": hops, "total_affected_files": len(br), "affected_by_role": by_role,
                      "affected_files": dict(sorted(br.items(), key=lambda kv: (kv[1], kv[0])))},
        in_cycle=bool(cycles))


# ----------------------------------------------------------------------------- query
@app.post("/api/v1/repos/{repo_id}/query", response_model=QueryResponse)
async def query(repo_id: str, req: QueryRequest) -> QueryResponse:
    if not req.question.strip():
        raise HTTPException(422, "question must not be empty")
    svc = get_services()
    try:
        result = await asyncio.to_thread(svc.retriever.retrieve, repo_id, req.question, req.top_k, req.hops_up,
                                         req.hops_down, req.token_budget)
    except RepoNotIndexed:
        raise HTTPException(404, f"Repository '{repo_id}' has not been indexed") from None

    llm_used = svc.generator.enabled
    if llm_used:
        try:
            answer = await svc.generator.answer(req.question, result)
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM generation failed: {}", exc)
            raise HTTPException(502, f"LLM call failed: {type(exc).__name__}") from None
    else:
        answer = Generator.extractive_answer(req.question, result)

    low = answer.lower()
    cited = [f for f in result.context_files if f.lower() in low] or result.anchors
    g = svc.graphs.load(repo_id)
    nodes = [_node_out(n, g.nodes[n]) for n in sorted(result.node_scores, key=lambda x: -result.node_scores[x])]
    edges = [GraphEdgeOut(source=u, target=v, relationship_type=t) for u, v, t in result.edges]
    return QueryResponse(repo_id=repo_id, question=req.question, answer=answer, intent=result.intent,
                         cited_files=cited, anchors=result.anchors, subgraph_nodes=nodes, subgraph_edges=edges,
                         connection_paths=result.paths, context_tokens=result.context_tokens, llm_used=llm_used)
