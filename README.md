# Repo Graph RAG

Ingest a GitHub repo → AST-extract deterministic file edges → classify them → store graph (NetworkX/Neo4j) + vectors (Qdrant) → answer architecture / impact / code-flow questions with hybrid graph-vector retrieval.

## Quick start
```bash
cp .env.example .env            # add GROQ_API_KEY (optional: without it, /query returns the retrieved graph context)
pip install -r requirements.txt
uvicorn app.api.main:app --reload          # API  :8000/docs
streamlit run ui/streamlit_app.py          # UI   :8501
# or: docker compose up --build
pytest -q
```
Offline / no model download: `EMBEDDING_BACKEND=hashing`. Private repos: set `GITHUB_TOKEN`.
Local Qdrant mode (empty `QDRANT_URL`) is single-process; use the compose Qdrant server for multiple workers.

## Edge types
`IMPORTS_MODULE`, `CALLS_SYMBOL`, `INHERITS_OR_IMPLEMENTS`, `CONFIGURES_OR_REFERENCES`, `TESTS_TARGET`
(`A --[T]--> B` = A depends on B). Roles: ENTRYPOINT, API_ROUTER, CORE_SERVICE, DATA_MODEL, UTILITY, CONFIG, TEST.

## Known limits (by design: deterministic, no LLM guessing)
- Calls are resolved through import bindings and same-package symbols only; instance-method calls (`obj.method()`) are not typed.
- Dynamic imports with computed paths, TS path aliases other than `@/`, and Python `__all__` re-export chains are not followed.
- Go imports link to the files defining the used symbols; Java wildcard imports link to up to 10 package files.
