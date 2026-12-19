"""Streamlit UI: ingest a repo, explore the classified dependency graph, chat with the Hybrid Graph RAG."""
from __future__ import annotations

import os
import time

import requests
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

API = os.getenv("API_BASE_URL", "http://localhost:8000")
ROLE_COLORS = {"ENTRYPOINT": "#e63946", "API_ROUTER": "#f4a261", "CORE_SERVICE": "#2a9d8f", "DATA_MODEL": "#8d6cc2",
               "UTILITY": "#6c8ebf", "CONFIG": "#9aa0a6", "TEST": "#7cb518"}
EDGE_COLORS = {"IMPORTS_MODULE": "#888888", "CALLS_SYMBOL": "#1d7bd8", "INHERITS_OR_IMPLEMENTS": "#c2185b",
               "CONFIGURES_OR_REFERENCES": "#e0a800", "TESTS_TARGET": "#43a047"}

st.set_page_config(page_title="Repo Graph RAG", layout="wide")


def call(method: str, path: str, **kw):
    r = requests.request(method, f"{API}{path}", timeout=kw.pop("timeout", 120), **kw)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json()


@st.cache_data(ttl=30, show_spinner=False)
def fetch_graph(repo_id: str) -> dict:
    return call("GET", f"/api/v1/repos/{repo_id}/graph")


def render_graph(nodes: list[dict], edges: list[dict], highlight: set[str] | None = None, height: int = 650) -> None:
    net = Network(height=f"{height}px", width="100%", directed=True, bgcolor="#0e1117", font_color="#e6e6e6",
                  cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=140)
    ids = {n["id"] for n in nodes}
    for n in nodes:
        size = 10 + 60 * min(float(n.get("pagerank_score") or 0) * 8, 1.0)
        title = f"{n['id']}\nrole: {n.get('role')}\nin/out: {n.get('in_degree')}/{n.get('out_degree')}\n{(n.get('summary') or '')[:200]}"
        border = "#ffffff" if highlight and n["id"] in highlight else None
        net.add_node(n["id"], label=n["label"], title=title, color={"background": ROLE_COLORS.get(n.get("role"), "#999"),
                     "border": border or ROLE_COLORS.get(n.get("role"), "#999")}, size=size,
                     borderWidth=4 if border else 1)
    for e in edges:
        if e["source"] in ids and e["target"] in ids:
            net.add_edge(e["source"], e["target"], color=EDGE_COLORS.get(e["relationship_type"], "#666"),
                         title=e["relationship_type"], arrows="to")
    components.html(net.generate_html(), height=height + 20, scrolling=False)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Repo Graph RAG")
    st.caption(f"API: {API}")
    url = st.text_input("GitHub repo URL", "https://github.com/pallets/click")
    branch = st.text_input("Branch (optional)")
    force = st.checkbox("Force re-index")
    if st.button("Ingest", type="primary"):
        try:
            res = call("POST", "/api/v1/repos/ingest", json={"repo_url": url, "branch": branch or None, "force": force})
            bar, box = st.progress(0.0), st.empty()
            while True:
                job = call("GET", f"/api/v1/jobs/{res['job_id']}")
                bar.progress(min(job["progress"], 1.0))
                box.write(f"**{job['status']}** — {job['stage']}")
                if job["status"] in ("completed", "cached", "failed"):
                    break
                time.sleep(1)
            if job["status"] == "failed":
                st.error(job["error"])
            else:
                st.session_state["repo_id"] = res["repo_id"]
                fetch_graph.clear()
                st.success(f"Ready ({job['status']})")
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
    try:
        repos = call("GET", "/api/v1/repos", timeout=10)
    except Exception:  # noqa: BLE001
        repos = []
        st.warning("API unreachable")
    if repos:
        ids = [r["repo_id"] for r in repos]
        idx = ids.index(st.session_state["repo_id"]) if st.session_state.get("repo_id") in ids else 0
        st.session_state["repo_id"] = st.selectbox("Indexed repositories", ids, index=idx)

repo_id = st.session_state.get("repo_id")
if not repo_id:
    st.info("Ingest a repository from the sidebar to begin.")
    st.stop()

try:
    data = fetch_graph(repo_id)
except Exception as exc:  # noqa: BLE001
    st.error(str(exc))
    st.stop()

tab_graph, tab_file, tab_chat = st.tabs(["Dependency graph", "File connections", "Graph RAG chat"])

with tab_graph:
    c1, c2, c3, c4 = st.columns(4)
    meta = data["meta"]
    c1.metric("Files", meta.get("files", len(data["nodes"])))
    c2.metric("Dependency edges", sum(data["edge_type_breakdown"].values()))
    c3.metric("Circular deps", len(data["circular_dependencies"]))
    c4.metric("Commit", (meta.get("commit_sha") or "")[:8])
    f1, f2, f3 = st.columns(3)
    roles = f1.multiselect("Roles", list(ROLE_COLORS), default=[r for r in ROLE_COLORS if r != "TEST"])
    etypes = f2.multiselect("Edge types", list(EDGE_COLORS), default=list(EDGE_COLORS))
    hide_isolated = f3.checkbox("Hide isolated files", True)
    nodes = [n for n in data["nodes"] if n.get("role") in roles]
    keep = {n["id"] for n in nodes}
    edges = [e for e in data["edges"] if e["relationship_type"] in etypes and e["source"] in keep and e["target"] in keep]
    if hide_isolated:
        linked = {e["source"] for e in edges} | {e["target"] for e in edges}
        nodes = [n for n in nodes if n["id"] in linked]
    if len(nodes) > 400:
        st.warning(f"Showing top 400 of {len(nodes)} files by PageRank for performance.")
        nodes = sorted(nodes, key=lambda n: -(n.get("pagerank_score") or 0))[:400]
    render_graph(nodes, edges)
    st.markdown(" ".join(f"<span style='color:{c}'>■</span> {r}" for r, c in ROLE_COLORS.items()), unsafe_allow_html=True)
    if data["circular_dependencies"]:
        with st.expander(f"Circular dependencies ({len(data['circular_dependencies'])})"):
            for cyc in data["circular_dependencies"]:
                st.code(" → ".join(cyc))
    st.json({"roles": data["role_breakdown"], "edge_types": data["edge_type_breakdown"]}, expanded=False)

with tab_file:
    paths = sorted(n["id"] for n in data["nodes"])
    sel = st.selectbox("File", paths)
    if sel:
        fc = call("GET", f"/api/v1/repos/{repo_id}/file-connections", params={"path": sel})
        st.markdown(f"**{fc['role']}** · {fc['language']} · in={fc['in_degree']} out={fc['out_degree']} · PageRank {fc['pagerank_score']}"
                    + (" · ⚠️ in dependency cycle" if fc["in_cycle"] else ""))
        st.caption(fc["summary"] or "")
        a, b = st.columns(2)
        a.subheader("Depends on")
        a.dataframe([{"file": c["path"], "type": c["relationship_type"], "line": c["line"], "role": c["role"],
                      "symbols": ", ".join(c["symbols"][:4])} for c in fc["outgoing"]], use_container_width=True)
        b.subheader("Used by")
        b.dataframe([{"file": c["path"], "type": c["relationship_type"], "line": c["line"], "role": c["role"],
                      "symbols": ", ".join(c["symbols"][:4])} for c in fc["incoming"]], use_container_width=True)
        br = fc["blast_radius"]
        st.subheader(f"Blast radius ({br['hops']} hops): {br['total_affected_files']} files")
        st.write(br["affected_by_role"])
        st.dataframe([{"file": p, "hops": h} for p, h in br["affected_files"].items()], use_container_width=True)

with tab_chat:
    st.session_state.setdefault("history", [])
    for item in st.session_state["history"]:
        with st.chat_message("user"):
            st.write(item["q"])
        with st.chat_message("assistant"):
            st.markdown(item["res"]["answer"])
            st.caption(f"intent: {item['res']['intent']} · ~{item['res']['context_tokens']} context tokens · "
                       f"cited: {', '.join(item['res']['cited_files'][:8])}")
    q = st.chat_input("Ask about architecture, code flow, or impact (e.g. 'What breaks if I modify core.py?')")
    if q:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"), st.spinner("Retrieving graph context…"):
            try:
                res = call("POST", f"/api/v1/repos/{repo_id}/query", json={"question": q}, timeout=180)
                st.session_state["history"].append({"q": q, "res": res})
                st.markdown(res["answer"])
                with st.expander("Traversed subgraph", expanded=True):
                    render_graph(res["subgraph_nodes"], res["subgraph_edges"], highlight=set(res["anchors"]), height=480)
                    for p in res["connection_paths"]:
                        st.code(p, language=None)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
