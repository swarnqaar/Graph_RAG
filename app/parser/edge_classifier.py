"""Deterministic cross-file edge resolution + classification, graph construction and role assignment."""
from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from typing import Optional

import networkx as nx

from app.models.schemas import EdgeType, ExtractedFile, NodeType
from app.parser.graph_analysis import classify_roles, compute_metrics

JS_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs)/|(^|/)test_[^/]+\.py$|_test\.(py|go)$|\.(test|spec)\.(js|jsx|ts|tsx|mjs)$|(Test|Tests|IT)\.java$|(^|/)conftest\.py$"
)
_TEST_STEM = re.compile(r"^(test_)|(_test|\.test|\.spec|Tests?|IT)$")


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH.search(path))


def _test_stem(path: str) -> str:
    stem = posixpath.basename(path).rsplit(".", 1)[0]
    stem = re.sub(r"^test_", "", stem)
    stem = re.sub(r"(_test|\.test|\.spec|Tests?|IT)$", "", stem)
    return stem


class _Resolver:
    """Symbol tables + module indexes over the whole repository."""

    def __init__(self, files: list[ExtractedFile]):
        self.by_path = {f.path: f for f in files}
        self.paths = set(self.by_path)
        self.defs: dict[str, set[str]] = {f.path: {s.name for s in f.symbols} for f in files}
        self.classes: dict[str, set[str]] = {f.path: {s.name for s in f.symbols if s.kind == NodeType.CLASS} for f in files}
        self.py_modules: dict[str, list[str]] = defaultdict(list)
        self.java_qnames: dict[str, str] = {}
        self.pkg_defs: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.java_pkg_files: dict[str, list[str]] = defaultdict(list)
        self.go_dirs: dict[str, list[str]] = defaultdict(list)
        self.global_classes: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.go_module: Optional[str] = None
        for f in files:
            if f.language == "python":
                self._index_python(f.path)
            elif f.language == "java":
                stem = posixpath.basename(f.path)[:-5]
                pkg = f.package or ""
                self.java_qnames[f"{pkg}.{stem}" if pkg else stem] = f.path
                self.java_pkg_files[pkg].append(f.path)
            elif f.language == "go" and not f.path.endswith("_test.go"):
                self.go_dirs[posixpath.dirname(f.path)].append(f.path)
            if f.language == "config" and "go_module" in f.metadata:
                cur = self.go_module
                if cur is None or f.path.count("/") == 0:
                    self.go_module = f.metadata["go_module"]
            for name in self.classes[f.path]:
                self.global_classes[(self._family(f.language), name)].append(f.path)
            key = self._pkg_key(f)
            if key is not None:
                for name in self.defs[f.path]:
                    self.pkg_defs[key][name].append(f.path)

    @staticmethod
    def _family(lang: str) -> str:
        return "js" if lang in ("javascript", "typescript", "tsx") else lang

    @staticmethod
    def _pkg_key(f: ExtractedFile) -> Optional[tuple[str, str]]:
        if f.language == "java":
            return ("java", f.package or posixpath.dirname(f.path))
        if f.language == "go":
            return ("go", posixpath.dirname(f.path))
        return None

    # ------------------------------------------------------------------ python
    def _index_python(self, path: str) -> None:
        d = posixpath.dirname(path)
        stem = posixpath.basename(path)[:-3]
        segs = [] if stem == "__init__" else [stem]
        cur = d
        while cur and posixpath.join(cur, "__init__.py") in self.paths:
            segs.insert(0, posixpath.basename(cur))
            cur = posixpath.dirname(cur)
        keys = {".".join(segs)} if segs else set()
        full = path[:-3].split("/")
        if full[-1] == "__init__":
            full = full[:-1]
        if full:
            keys.add(".".join(full))
        for k in keys:
            if path not in self.py_modules[k]:
                self.py_modules[k].append(path)

    def _py_file(self, p: str) -> Optional[str]:
        p = posixpath.normpath(p) if p else "."
        if p == ".":
            return "__init__.py" if "__init__.py" in self.paths else None
        for cand in (p + ".py", posixpath.join(p, "__init__.py")):
            if cand in self.paths:
                return cand
        return None

    def _py_dotted(self, dotted: str, src: str) -> Optional[str]:
        cands = self.py_modules.get(dotted)
        if cands:
            sd = posixpath.dirname(src)
            return max(cands, key=lambda c: (len(posixpath.commonpath([posixpath.dirname(c) or ".", sd or "."]).strip(".")), -len(c)))
        return self._py_file(posixpath.join(posixpath.dirname(src), dotted.replace(".", "/")))

    def resolve_python(self, ef: ExtractedFile, imp) -> tuple[set[str], list[tuple[str, str, Optional[str]]], Optional[str]]:
        targets: set[str] = set()
        binds: list[tuple[str, str, Optional[str]]] = []
        if imp.level > 0:
            base = posixpath.dirname(ef.path)
            for _ in range(imp.level - 1):
                base = posixpath.dirname(base)
            mod_path = posixpath.join(base, imp.module.replace(".", "/")) if imp.module else base
            mod_file = self._py_file(mod_path)
            sub = lambda n: self._py_file(posixpath.join(mod_path, n))  # noqa: E731
        else:
            mod_file = self._py_dotted(imp.module, ef.path)
            sub = lambda n: self._py_dotted(f"{imp.module}.{n}", ef.path)  # noqa: E731
        if imp.kind == "import":
            if mod_file:
                targets.add(mod_file)
                binds.append((imp.bindings[0].local, mod_file, None))
        else:
            need_mod = not imp.bindings or "*" in imp.names
            for b in imp.bindings:
                s = sub(b.imported or "")
                if s:
                    targets.add(s)
                    binds.append((b.local, s, None))
                else:
                    need_mod = True
                    if mod_file:
                        binds.append((b.local, mod_file, b.imported))
            if need_mod and mod_file:
                targets.add(mod_file)
        targets.discard(ef.path)
        external = None
        if not targets and imp.level == 0 and not self._py_dotted(imp.module, ef.path):
            external = imp.module.split(".")[0]
        return targets, binds, external

    # ------------------------------------------------------------------ javascript
    def _js_file(self, base: str) -> Optional[str]:
        base = posixpath.normpath(base)
        noext = re.sub(r"\.(m?jsx?|cjs)$", "", base)
        cands = [base] + [noext + e for e in JS_EXTS] + [base + e for e in JS_EXTS] \
            + [posixpath.join(base, "index" + e) for e in JS_EXTS]
        return next((c for c in cands if c in self.paths), None)

    def resolve_js(self, ef: ExtractedFile, imp) -> tuple[set[str], list[tuple[str, str, Optional[str]]], Optional[str]]:
        spec = imp.module
        if spec.startswith(("./", "../")) or spec in (".", ".."):
            base = posixpath.join(posixpath.dirname(ef.path), spec)
        elif spec.startswith(("@/", "~/")):
            base = ("src/" if any(p.startswith("src/") for p in self.paths) else "") + spec[2:]
        elif spec.startswith("/"):
            base = spec.lstrip("/")
        else:
            parts = spec.split("/")
            return set(), [], "/".join(parts[:2]) if spec.startswith("@") else parts[0]
        tgt = self._js_file(base)
        if not tgt or tgt == ef.path:
            return set(), [], None
        binds = [(b.local, tgt, b.imported) for b in imp.bindings]
        return {tgt}, binds, None

    # ------------------------------------------------------------------ java
    def resolve_java(self, ef: ExtractedFile, imp) -> tuple[set[str], list[tuple[str, str, Optional[str]]], Optional[str]]:
        mod = imp.module
        if "*" in imp.names:
            files = self.java_pkg_files.get(mod, [])
            if files:
                return set(sorted(files)[:10]) - {ef.path}, [], None
            cls = self.java_qnames.get(mod)  # static wildcard on class
            return ({cls} if cls and cls != ef.path else set()), [], None if cls else mod.split(".")[0]
        tgt = self.java_qnames.get(mod) or (self.java_qnames.get(mod.rsplit(".", 1)[0]) if "." in mod else None)
        if not tgt:
            return set(), [], mod.split(".")[0]
        binds = [(b.local, tgt, b.imported if imp.kind == "static" else b.imported) for b in imp.bindings]
        return ({tgt} - {ef.path}), binds, None

    # ------------------------------------------------------------------ go
    def resolve_go(self, ef: ExtractedFile, imp) -> tuple[set[str], list[tuple[str, str, Optional[str]]], Optional[str]]:
        path, rel = imp.module, None
        if self.go_module and (path == self.go_module or path.startswith(self.go_module + "/")):
            rel = path[len(self.go_module):].lstrip("/")
        else:
            best = ""
            for d in self.go_dirs:
                if d and (path == d or path.endswith("/" + d)) and len(d) > len(best):
                    best = d
            rel = best or None
        if rel is None or rel not in self.go_dirs:
            return set(), [], path
        files = [f for f in self.go_dirs[rel] if f != ef.path]
        local = imp.bindings[0].local if imp.bindings else None
        used: set[str] = set()
        if local:
            for c in ef.calls:
                if c.qualifier == local:
                    used |= {f for f in files if c.name in self.defs[f]}
        targets = used or set(files[:8])
        binds = [(local, f, None) for f in files] if local else []
        return targets, binds, None

    def resolve(self, ef: ExtractedFile, imp):
        lang = ef.language
        if lang == "python":
            return self.resolve_python(ef, imp)
        if lang in ("javascript", "typescript", "tsx"):
            return self.resolve_js(ef, imp)
        if lang == "java":
            return self.resolve_java(ef, imp)
        if lang == "go":
            return self.resolve_go(ef, imp)
        return set(), [], None

    # ------------------------------------------------------------------ config references
    def resolve_reference(self, cfg: ExtractedFile, ref: str) -> Optional[str]:
        if ref.startswith("mod:"):
            return self._py_dotted(ref[4:], "")  # root-anchored
        base_dir = posixpath.dirname(cfg.path)
        cleaned = ref[2:] if ref.startswith("./") else ref
        for cand in (posixpath.normpath(posixpath.join(base_dir, cleaned)), posixpath.normpath(cleaned)):
            if cand in self.paths and cand != cfg.path:
                return cand
        return None


class _Acc:
    def __init__(self) -> None:
        self.edges: dict[tuple[str, str, str], dict] = {}

    def add(self, src: str, dst: str, etype: EdgeType, line: int, symbol: Optional[str] = None) -> None:
        if src == dst:
            return
        e = self.edges.setdefault((src, dst, etype.value), {"line": line, "symbols": [], "weight": 0})
        e["weight"] += 1
        e["line"] = min(e["line"], line)
        if symbol and symbol not in e["symbols"]:
            e["symbols"].append(symbol)


def _same_package_targets(r: _Resolver, ef: ExtractedFile, name: str) -> list[str]:
    key = r._pkg_key(ef)
    if key is None:
        return []
    return [p for p in r.pkg_defs.get(key, {}).get(name, []) if p != ef.path]


def classify_edges(files: list[ExtractedFile]) -> tuple[dict[tuple[str, str, str], dict], dict[str, list[str]]]:
    """Return ({(src,dst,type): attrs}, {file: [external packages]})."""
    r = _Resolver(files)
    acc = _Acc()
    externals: dict[str, list[str]] = {}
    for ef in files:
        binds: dict[str, list[tuple[str, Optional[str]]]] = defaultdict(list)
        ext: set[str] = set()
        for imp in ef.imports:
            targets, bl, external = r.resolve(ef, imp)
            if external:
                ext.add(external)
            for t in targets:
                acc.add(ef.path, t, EdgeType.IMPORTS_MODULE, imp.line, imp.module)
            for local, tgt, sym in bl:
                binds[local].append((tgt, sym))
        externals[ef.path] = sorted(ext)

        # ---- CALLS_SYMBOL
        for c in ef.calls:
            if c.qualifier is None:
                hit = False
                for tgt, sym in binds.get(c.name, []):
                    if sym == "default" or (sym and sym in r.defs.get(tgt, ())):
                        acc.add(ef.path, tgt, EdgeType.CALLS_SYMBOL, c.line, sym if sym != "default" else c.name)
                        hit = True
                if not hit and ef.language in ("java", "go") and c.name not in r.defs[ef.path]:
                    for tgt in _same_package_targets(r, ef, c.name):
                        acc.add(ef.path, tgt, EdgeType.CALLS_SYMBOL, c.line, c.name)
            else:
                for tgt, sym in binds.get(c.qualifier, []):
                    if c.name in r.defs.get(tgt, ()):
                        acc.add(ef.path, tgt, EdgeType.CALLS_SYMBOL, c.line, c.name)

        # ---- INHERITS_OR_IMPLEMENTS
        for s in ef.symbols:
            for base in s.bases:
                found: set[str] = set()
                if "." in base:
                    qual, name = base.rsplit(".", 1)
                    found = {t for t, _ in binds.get(qual, []) if name in r.classes.get(t, ())}
                    if not found and ef.language == "java" and base in r.java_qnames:  # fully-qualified reference
                        found = {r.java_qnames[base]}
                else:
                    found = {t for t, sym in binds.get(base, []) if sym and sym in r.classes.get(t, ()) or (sym == "default")}
                    if not found and ef.language in ("java", "go"):
                        found = {p for p in _same_package_targets(r, ef, base) if base in r.classes[p]}
                    if not found and base not in r.classes[ef.path]:
                        cands = [p for p in r.global_classes.get((r._family(ef.language), base), []) if p != ef.path]
                        found = set(cands) if len(cands) == 1 else set()
                for t in found:
                    acc.add(ef.path, t, EdgeType.INHERITS_OR_IMPLEMENTS, s.line, f"{s.name}->{base}")

        # ---- CONFIGURES_OR_REFERENCES
        if ef.language == "config":
            for ref in ef.references:
                t = r.resolve_reference(ef, ref)
                if t and r.by_path[t].language != "config":
                    acc.add(ef.path, t, EdgeType.CONFIGURES_OR_REFERENCES, 1, ref.removeprefix("mod:"))

    _reclassify_tests(acc, r, files)
    return acc.edges, externals


def _reclassify_tests(acc: _Acc, r: _Resolver, files: list[ExtractedFile]) -> None:
    """Edges from test files to production code become TESTS_TARGET; add naming-convention matches."""
    dep_types = {EdgeType.IMPORTS_MODULE.value, EdgeType.CALLS_SYMBOL.value, EdgeType.INHERITS_OR_IMPLEMENTS.value}
    for (src, dst, et) in list(acc.edges):
        if et in dep_types and is_test_path(src) and not is_test_path(dst) and r.by_path[dst].language != "config":
            data = acc.edges.pop((src, dst, et))
            tgt = acc.edges.setdefault((src, dst, EdgeType.TESTS_TARGET.value), {"line": data["line"], "symbols": [], "weight": 0})
            tgt["weight"] += data["weight"]
            tgt["line"] = min(tgt["line"], data["line"])
            tgt["symbols"] = list(dict.fromkeys(tgt["symbols"] + data["symbols"]))
    by_stem: dict[str, list[str]] = defaultdict(list)
    for f in files:
        if f.language not in ("config", "markdown") and not is_test_path(f.path):
            by_stem[posixpath.basename(f.path).rsplit(".", 1)[0]].append(f.path)
    for f in files:
        if f.language in ("config", "markdown") or not is_test_path(f.path):
            continue
        for tgt in by_stem.get(_test_stem(f.path), []):
            if r.by_path[tgt].language == f.language or r._family(r.by_path[tgt].language) == r._family(f.language):
                acc.add(f.path, tgt, EdgeType.TESTS_TARGET, 1, "name-match")


def build_file_graph(files: list[ExtractedFile], repo_id: str, repo_name: str = "") -> nx.MultiDiGraph:
    """Build the full property graph: Repository/Directory/File/Symbol nodes + classified edges + metrics + roles."""
    g = nx.MultiDiGraph()
    repo_node = f"repo:{repo_id}"
    g.add_node(repo_node, node_type=NodeType.REPOSITORY.value, label=repo_name or repo_id, path="")
    edges, externals = classify_edges(files)

    dirs: set[str] = set()
    for f in files:
        base_names = sorted({b for s in f.symbols for b in s.bases})
        g.add_node(
            f.path, node_type=NodeType.FILE.value, label=posixpath.basename(f.path), path=f.path, language=f.language,
            loc=f.loc, summary="", role="", in_degree=0, out_degree=0, pagerank_score=0.0,
            is_test=is_test_path(f.path), has_entrypoint=f.has_entrypoint, has_routes=f.has_routes,
            external_imports=externals.get(f.path, []), base_names=[b.rsplit(".", 1)[-1] for b in base_names],
            docstring=(f.docstring or "")[:300], parse_error=f.parse_error,
        )
        d = posixpath.dirname(f.path)
        parent_id = repo_node if not d else f"dir:{d}"
        while d and d not in dirs:
            dirs.add(d)
            pd = posixpath.dirname(d)
            g.add_node(f"dir:{d}", node_type=NodeType.DIRECTORY.value, label=posixpath.basename(d), path=d)
            g.add_edge(repo_node if not pd else f"dir:{pd}", f"dir:{d}", key=EdgeType.CONTAINS.value,
                       relationship_type=EdgeType.CONTAINS.value)
            d = pd
        g.add_edge(parent_id, f.path, key=EdgeType.CONTAINS.value, relationship_type=EdgeType.CONTAINS.value)
        for s in f.symbols:
            sid = f"{f.path}::{s.qualname}"
            g.add_node(sid, node_type=s.kind.value, label=s.qualname, path=f.path, line=s.line, end_line=s.end_line,
                       bases=s.bases)
            g.add_edge(f.path, sid, key=EdgeType.DEFINES.value, relationship_type=EdgeType.DEFINES.value)

    for (src, dst, et), attrs in edges.items():
        g.add_edge(src, dst, key=et, relationship_type=et, **attrs)

    compute_metrics(g)
    classify_roles(g)
    return g
