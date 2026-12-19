"""Domain + API models: node types, edge types, file roles, extraction results, request/response DTOs."""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class NodeType(str, Enum):
    REPOSITORY = "Repository"
    DIRECTORY = "Directory"
    FILE = "File"
    FUNCTION = "Function"
    CLASS = "Class"


class EdgeType(str, Enum):
    IMPORTS_MODULE = "IMPORTS_MODULE"
    CALLS_SYMBOL = "CALLS_SYMBOL"
    INHERITS_OR_IMPLEMENTS = "INHERITS_OR_IMPLEMENTS"
    CONFIGURES_OR_REFERENCES = "CONFIGURES_OR_REFERENCES"
    TESTS_TARGET = "TESTS_TARGET"
    # structural (not file-to-file dependencies)
    CONTAINS = "CONTAINS"
    DEFINES = "DEFINES"


FILE_EDGE_TYPES: frozenset[str] = frozenset(
    e.value
    for e in (
        EdgeType.IMPORTS_MODULE,
        EdgeType.CALLS_SYMBOL,
        EdgeType.INHERITS_OR_IMPLEMENTS,
        EdgeType.CONFIGURES_OR_REFERENCES,
        EdgeType.TESTS_TARGET,
    )
)
# When several relationship types connect the same two files, show the most specific one first.
EDGE_PRIORITY = [
    EdgeType.CALLS_SYMBOL.value,
    EdgeType.INHERITS_OR_IMPLEMENTS.value,
    EdgeType.IMPORTS_MODULE.value,
    EdgeType.TESTS_TARGET.value,
    EdgeType.CONFIGURES_OR_REFERENCES.value,
]


class FileRole(str, Enum):
    ENTRYPOINT = "ENTRYPOINT"
    API_ROUTER = "API_ROUTER"
    CORE_SERVICE = "CORE_SERVICE"
    DATA_MODEL = "DATA_MODEL"
    UTILITY = "UTILITY"
    CONFIG = "CONFIG"
    TEST = "TEST"


# ----------------------------------------------------------------------------- extraction models
class SourceFile(BaseModel):
    path: str  # posix path relative to repo root
    language: str  # python | javascript | typescript | tsx | java | go | config | markdown
    content: str
    size: int = 0


class ImportBinding(BaseModel):
    local: str  # name visible in the importing file
    imported: Optional[str] = None  # None => the binding is the module itself


class ImportRef(BaseModel):
    module: str
    kind: str = "import"  # import | from | require | dynamic | export | static
    level: int = 0  # python relative-import depth
    names: list[str] = Field(default_factory=list)
    bindings: list[ImportBinding] = Field(default_factory=list)
    line: int = 1


class SymbolDef(BaseModel):
    name: str
    kind: NodeType  # Function | Class
    line: int
    end_line: int
    parent: Optional[str] = None
    bases: list[str] = Field(default_factory=list)

    @property
    def qualname(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


class CallRef(BaseModel):
    name: str
    qualifier: Optional[str] = None
    line: int = 1


class ExtractedFile(BaseModel):
    path: str
    language: str
    loc: int = 0
    imports: list[ImportRef] = Field(default_factory=list)
    symbols: list[SymbolDef] = Field(default_factory=list)
    calls: list[CallRef] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)  # config files: path / "mod:<dotted>" tokens
    docstring: Optional[str] = None
    package: Optional[str] = None  # java/go package
    has_entrypoint: bool = False
    has_routes: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    parse_error: Optional[str] = None


# ----------------------------------------------------------------------------- API models
class IngestRequest(BaseModel):
    repo_url: str
    branch: Optional[str] = None
    force: bool = False


class IngestResponse(BaseModel):
    job_id: str
    repo_id: str
    status: str


class JobStatus(BaseModel):
    job_id: str
    repo_id: str
    repo_url: str
    branch: Optional[str] = None
    status: str = "queued"  # queued | running | completed | cached | failed
    stage: str = "queued"
    progress: float = 0.0
    error: Optional[str] = None
    stats: dict[str, Any] = Field(default_factory=dict)
    created_at: float = 0.0
    finished_at: Optional[float] = None


class GraphNodeOut(BaseModel):
    id: str
    label: str
    node_type: str
    path: Optional[str] = None
    language: Optional[str] = None
    role: Optional[str] = None
    loc: Optional[int] = None
    summary: Optional[str] = None
    in_degree: Optional[int] = None
    out_degree: Optional[int] = None
    pagerank_score: Optional[float] = None


class GraphEdgeOut(BaseModel):
    source: str
    target: str
    relationship_type: str
    line: Optional[int] = None
    symbols: list[str] = Field(default_factory=list)
    weight: int = 1


class GraphResponse(BaseModel):
    repo_id: str
    meta: dict[str, Any]
    nodes: list[GraphNodeOut]
    edges: list[GraphEdgeOut]
    circular_dependencies: list[list[str]]
    role_breakdown: dict[str, int]
    edge_type_breakdown: dict[str, int]


class FileConnection(BaseModel):
    path: str
    relationship_type: str
    all_relationship_types: list[str]
    role: Optional[str] = None
    line: Optional[int] = None
    symbols: list[str] = Field(default_factory=list)


class FileConnectionsResponse(BaseModel):
    repo_id: str
    path: str
    role: Optional[str]
    language: Optional[str]
    summary: Optional[str]
    in_degree: int
    out_degree: int
    pagerank_score: float
    outgoing: list[FileConnection]  # what this file depends on
    incoming: list[FileConnection]  # who depends on this file
    blast_radius: dict[str, Any]
    in_cycle: bool = False


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    hops_up: Optional[int] = None
    hops_down: Optional[int] = None
    token_budget: Optional[int] = None


class QueryResponse(BaseModel):
    repo_id: str
    question: str
    answer: str
    intent: str
    cited_files: list[str]
    anchors: list[str]
    subgraph_nodes: list[GraphNodeOut]
    subgraph_edges: list[GraphEdgeOut]
    connection_paths: list[str]
    context_tokens: int
    llm_used: bool
