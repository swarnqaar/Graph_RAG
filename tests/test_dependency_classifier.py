"""Unit tests: AST import resolution, edge classification, roles, cycle detection, blast radius, chunking, e2e API."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.models.schemas import SourceFile
from app.parser.ast_extractor import extract_file
from app.parser.edge_classifier import build_file_graph
from app.parser.graph_analysis import blast_radius, file_view, find_cycles, pagerank
from app.pipeline.ingestor import chunk_file

MOCK_REPO = {
    # --- python package with a deliberate import cycle (auth <-> audit)
    "app/__init__.py": "",
    "app/main.py": "from fastapi import FastAPI\nfrom app.api.routes import router\napp = FastAPI()\napp.include_router(router)\n"
                   "if __name__ == '__main__':\n    pass\n",
    "app/api/__init__.py": "",
    "app/api/routes.py": "from fastapi import APIRouter\nfrom app.services.auth import login\nrouter = APIRouter()\n\n"
                         "@router.post('/login')\ndef do_login():\n    return login()\n",
    "app/services/__init__.py": "",
    "app/services/auth.py": "from app.db.models import User\nfrom app.services import audit\n\n"
                            "def login():\n    audit.log()\n    return User()\n",
    "app/services/audit.py": "from app.services.auth import login\n\ndef log():\n    return login\n",
    "app/db/__init__.py": "",
    "app/db/base.py": "class Base:\n    pass\n",
    "app/db/models.py": "from .base import Base\n\nclass User(Base):\n    name = 'x'\n",
    "app/utils/helpers.py": "import os\n\ndef slug(x):\n    return x\n",
    "tests/test_auth.py": "from app.services.auth import login\n\ndef test_login():\n    assert login()\n",
    "tests/test_models.py": "def test_nothing():\n    pass\n",
    "app/db/test_models_helper.py": "",
    # --- config
    "Dockerfile": 'FROM python:3.11\nCMD ["uvicorn", "app.main:app", "--port", "8000"]\n',
    "package.json": '{"main": "src/index.js", "scripts": {"start": "node src/index.js"}}',
    # --- javascript / typescript
    "src/index.js": "import { helper } from './utils/helper';\nconst legacy = require('./legacy');\nimport React from 'react';\n"
                    "helper();\nlegacy.run();\n",
    "src/utils/helper.ts": "export function helper() { return 1; }\n",
    "src/legacy.js": "module.exports = { run() {} };\nfunction run() {}\n",
    "src/shapes.ts": "import { Base } from './base';\nexport class Circle extends Base {}\n",
    "src/base.ts": "export class Base {}\n",
    "src/index.spec.ts": "import { helper } from './utils/helper';\nhelper();\n",
    # --- java
    "src/main/java/com/acme/App.java": "package com.acme;\nimport com.acme.svc.Greeter;\npublic class App {\n"
                                       "  public static void main(String[] a) { Greeter.hello(); new Local(); }\n}\n",
    "src/main/java/com/acme/Local.java": "package com.acme;\npublic class Local extends com.acme.svc.Greeter {}\n",
    "src/main/java/com/acme/svc/Greeter.java": "package com.acme.svc;\npublic class Greeter {\n  public static void hello() {}\n}\n",
    # --- go
    "go.mod": "module example.com/svc\n\ngo 1.21\n",
    "cmd/main.go": 'package main\nimport "example.com/svc/internal/auth"\nfunc main() { auth.Login() }\n',
    "internal/auth/auth.go": "package auth\nfunc Login() { helper() }\n",
    "internal/auth/util.go": "package auth\nfunc helper() {}\n",
}


def _lang(path: str) -> str:
    ext = path.rsplit(".", 1)[-1]
    return {"py": "python", "js": "javascript", "ts": "typescript", "java": "java", "go": "go"}.get(ext, "config")


@pytest.fixture(scope="module")
def graph():
    files = [extract_file(SourceFile(path=p, language=_lang(p), content=c)) for p, c in MOCK_REPO.items()]
    return build_file_graph(files, "mock", "mock")


def edges(g, etype):
    return {(u, v) for u, v, k in g.edges(keys=True) if k == etype}


# ----------------------------------------------------------------------------- AST import resolution
def test_python_imports_resolved_to_internal_files(graph):
    e = edges(graph, "IMPORTS_MODULE")
    assert ("app/main.py", "app/api/routes.py") in e
    assert ("app/api/routes.py", "app/services/auth.py") in e
    assert ("app/services/auth.py", "app/db/models.py") in e
    assert ("app/db/models.py", "app/db/base.py") in e  # relative import
    assert ("app/services/auth.py", "app/services/audit.py") in e  # `from pkg import submodule`


def test_third_party_imports_are_not_edges(graph):
    targets = {v for _, v in edges(graph, "IMPORTS_MODULE")}
    assert not any("fastapi" in t or "react" in t for t in targets)
    assert "fastapi" in graph.nodes["app/main.py"]["external_imports"]
    assert "react" in graph.nodes["src/index.js"]["external_imports"]


def test_js_ts_resolution_with_extensions_and_require(graph):
    e = edges(graph, "IMPORTS_MODULE")
    assert ("src/index.js", "src/utils/helper.ts") in e
    assert ("src/index.js", "src/legacy.js") in e  # require()
    assert ("src/shapes.ts", "src/base.ts") in e


def test_java_and_go_resolution(graph):
    e = edges(graph, "IMPORTS_MODULE")
    assert ("src/main/java/com/acme/App.java", "src/main/java/com/acme/svc/Greeter.java") in e
    assert ("cmd/main.go", "internal/auth/auth.go") in e  # narrowed to the file defining Login
    assert ("cmd/main.go", "internal/auth/util.go") not in e


# ----------------------------------------------------------------------------- edge classification
def test_calls_symbol_edges(graph):
    c = edges(graph, "CALLS_SYMBOL")
    assert ("app/api/routes.py", "app/services/auth.py") in c
    assert ("app/services/auth.py", "app/services/audit.py") in c  # audit.log()
    assert ("src/index.js", "src/utils/helper.ts") in c
    assert ("internal/auth/auth.go", "internal/auth/util.go") in c  # same-package call
    assert ("src/main/java/com/acme/App.java", "src/main/java/com/acme/Local.java") in c  # same-package `new Local()`
    data = graph.get_edge_data("app/api/routes.py", "app/services/auth.py", key="CALLS_SYMBOL")
    assert data["symbols"] == ["login"] and data["line"] == 7


def test_inheritance_edges(graph):
    i = edges(graph, "INHERITS_OR_IMPLEMENTS")
    assert ("app/db/models.py", "app/db/base.py") in i
    assert ("src/shapes.ts", "src/base.ts") in i
    assert ("src/main/java/com/acme/Local.java", "src/main/java/com/acme/svc/Greeter.java") in i


def test_config_references(graph):
    c = edges(graph, "CONFIGURES_OR_REFERENCES")
    assert ("Dockerfile", "app/main.py") in c  # uvicorn app.main:app
    assert ("package.json", "src/index.js") in c


def test_tests_target_edges(graph):
    t = edges(graph, "TESTS_TARGET")
    assert ("tests/test_auth.py", "app/services/auth.py") in t
    assert ("src/index.spec.ts", "src/utils/helper.ts") in t
    # test->source edges must not be double-counted as plain imports
    assert ("tests/test_auth.py", "app/services/auth.py") not in edges(graph, "IMPORTS_MODULE")


# ----------------------------------------------------------------------------- roles
def test_architectural_roles(graph):
    role = lambda p: graph.nodes[p]["role"]  # noqa: E731
    assert role("app/main.py") == "ENTRYPOINT"
    assert role("app/api/routes.py") == "API_ROUTER"
    assert role("app/db/models.py") == "DATA_MODEL"
    assert role("app/utils/helpers.py") == "UTILITY"
    assert role("app/services/auth.py") == "CORE_SERVICE"
    assert role("tests/test_auth.py") == "TEST"
    assert role("Dockerfile") == "CONFIG"
    assert role("cmd/main.go") == "ENTRYPOINT"
    assert role("src/main/java/com/acme/App.java") == "ENTRYPOINT"


def test_centrality_metrics(graph):
    base = graph.nodes["app/db/base.py"]
    assert base["in_degree"] >= 1 and base["out_degree"] == 0
    assert base["pagerank_score"] > graph.nodes["app/main.py"]["pagerank_score"]


# ----------------------------------------------------------------------------- cycles / blast radius
def test_cycle_detection(graph):
    cycles = find_cycles(graph)
    assert len(cycles) == 1
    assert set(cycles[0]) == {"app/services/auth.py", "app/services/audit.py"}
    assert cycles[0][0] == cycles[0][-1]


def test_no_cycle_in_acyclic_graph():
    files = [extract_file(SourceFile(path=p, language="python", content=c)) for p, c in
             {"a.py": "import b\n", "b.py": "import c\n", "c.py": "x = 1\n"}.items()]
    assert find_cycles(build_file_graph(files, "t")) == []


def test_self_import_cycle_and_three_node_cycle():
    srcs = {"a.py": "import b\n", "b.py": "import c\n", "c.py": "import a\n", "d.py": "x=1\n"}
    g = build_file_graph([extract_file(SourceFile(path=p, language="python", content=c)) for p, c in srcs.items()], "t")
    cyc = find_cycles(g)
    assert len(cyc) == 1 and set(cyc[0]) == {"a.py", "b.py", "c.py"}


def test_blast_radius(graph):
    fg = file_view(graph)
    br = blast_radius(fg, "app/db/base.py", hops=3)
    assert br["app/db/models.py"] == 1
    assert br["app/services/auth.py"] == 2
    assert "app/api/routes.py" in br and br["app/api/routes.py"] == 3
    assert blast_radius(fg, "app/db/base.py", hops=1) == {"app/db/models.py": 1}


def test_pagerank_sums_to_one(graph):
    pr = pagerank(file_view(graph))
    assert abs(sum(pr.values()) - 1.0) < 1e-6


# ----------------------------------------------------------------------------- misc
def test_syntax_error_does_not_crash():
    ef = extract_file(SourceFile(path="bad.py", language="python", content="def (:\n  import\n"))
    assert ef.parse_error is not None


def test_chunking_respects_symbol_boundaries():
    code = "import os\n\n" + "\n".join(f"def f{i}():\n    return {i}\n" for i in range(5))
    ef = extract_file(SourceFile(path="m.py", language="python", content=code))
    chunks = chunk_file(code, ef, max_lines=6)
    assert len(chunks) >= 2 and all(c.text.strip() for c in chunks)
    assert chunks[0].start == 1


# ----------------------------------------------------------------------------- end-to-end (local git repo, offline)
def test_end_to_end_api(tmp_path, monkeypatch):
    repo = tmp_path / "src_repo"
    for p, c in MOCK_REPO.items():
        f = repo / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(c)
    (repo / ".gitignore").write_text("ignored_dir/\n*.log\n")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir/x.py").write_text("import app\n")
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "PATH": __import__("os").environ["PATH"], "HOME": str(tmp_path)}
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "init"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True, env=env)

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("ALLOW_LOCAL_REPOS", "true")
    monkeypatch.setenv("GROQ_API_KEY", "")
    from app.config import get_settings
    from app.services import get_services
    get_settings.cache_clear()
    get_services.cache_clear()

    import time

    from fastapi.testclient import TestClient

    from app.api.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/api/v1/repos/ingest", json={"repo_url": str(repo)})
        assert r.status_code == 202, r.text
        job_id, repo_id = r.json()["job_id"], r.json()["repo_id"]
        for _ in range(100):
            job = client.get(f"/api/v1/jobs/{job_id}").json()
            if job["status"] in ("completed", "failed", "cached"):
                break
            time.sleep(0.2)
        assert job["status"] == "completed", job

        gr = client.get(f"/api/v1/repos/{repo_id}/graph").json()
        paths = {n["id"] for n in gr["nodes"]}
        assert "app/services/auth.py" in paths and "ignored_dir/x.py" not in paths
        assert len(gr["circular_dependencies"]) == 1
        assert gr["role_breakdown"]["TEST"] >= 2

        fc = client.get(f"/api/v1/repos/{repo_id}/file-connections", params={"path": "app/services/auth.py"}).json()
        assert {c["path"] for c in fc["incoming"]} >= {"app/api/routes.py", "app/services/audit.py"}
        assert fc["in_cycle"] is True and fc["blast_radius"]["total_affected_files"] >= 3
        assert client.get(f"/api/v1/repos/{repo_id}/file-connections", params={"path": "nope.py"}).status_code == 404

        q = client.post(f"/api/v1/repos/{repo_id}/query",
                        json={"question": "What breaks if I modify app/services/auth.py?"}).json()
        assert q["intent"] == "impact_analysis" and "app/services/auth.py" in q["anchors"]
        assert "app/api/routes.py" in {n["id"] for n in q["subgraph_nodes"]}
        assert q["llm_used"] is False and q["context_tokens"] > 0
        assert client.post("/api/v1/repos/missing/query", json={"question": "hi"}).status_code == 404

        # incremental re-index: same commit -> cached (served instantly)
        r2 = client.post("/api/v1/repos/ingest", json={"repo_url": str(repo)}).json()
        for _ in range(50):
            j2 = client.get(f"/api/v1/jobs/{r2['job_id']}").json()
            if j2["status"] in ("completed", "failed", "cached"):
                break
            time.sleep(0.2)
        assert j2["status"] == "cached"
        assert client.post("/api/v1/repos/ingest", json={"repo_url": "https://evil.example.com/a/b"}).status_code == 400
