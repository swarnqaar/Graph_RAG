"""Tree-sitter multi-language extractor: imports, symbols, calls, inheritance. Config files use a regex fallback."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Iterator, Optional

from loguru import logger

from app.models.schemas import (
    CallRef, ExtractedFile, ImportBinding, ImportRef, NodeType, SourceFile, SymbolDef,
)

TREE_SITTER_LANGS = {"python", "javascript", "typescript", "tsx", "java", "go"}
_DOTTED = re.compile(r"^[\w$.]+$")


@lru_cache(maxsize=None)
def _parser(lang: str) -> Any:
    from tree_sitter_language_pack import get_language  # lazy: heavy import
    from tree_sitter import Parser

    return Parser(get_language(lang))


def _walk(root: Any) -> Iterator[Any]:
    stack = [root]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def _t(node: Any, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _ln(node: Any) -> int:
    return node.start_point[0] + 1


def _end(node: Any) -> int:
    return node.end_point[0] + 1


def _unquote(s: str) -> str:
    return s.strip().strip("`'\"")


def _enclosing(node: Any, class_types: set[str], func_types: set[str], src: bytes) -> tuple[bool, Optional[str]]:
    """Return (is_nested_in_function, enclosing_class_name)."""
    p = node.parent
    while p is not None:
        if p.type in func_types:
            return True, None
        if p.type in class_types:
            nm = p.child_by_field_name("name")
            return False, _t(nm, src) if nm is not None else None
        p = p.parent
    return False, None


def _collect_types(node: Any, src: bytes, simple: set[str], full: set[str], out: Optional[list[str]] = None) -> list[str]:
    """Collect referenced type/base names under a heritage clause (generic args are ignored)."""
    out = out if out is not None else []
    if node.type in simple or node.type in full:
        out.append(_t(node, src))
        return out
    if node.type == "generic_type" and node.children:
        return _collect_types(node.children[0], src, simple, full, out)
    for c in node.children:
        _collect_types(c, src, simple, full, out)
    return out


def _dotted_qualifier(node: Any, src: bytes) -> Optional[str]:
    txt = _t(node, src)
    return txt if _DOTTED.match(txt) else None


# ----------------------------------------------------------------------------- python
PY_FUNCS = {"function_definition"}


def _py(root: Any, src: bytes, ef: ExtractedFile) -> None:
    first = root.named_children[0] if root.named_children else None
    if first is not None and first.type == "expression_statement" and first.named_children \
            and first.named_children[0].type == "string":
        ef.docstring = _t(first.named_children[0], src).strip("\"' \n")
    for n in _walk(root):
        t = n.type
        if t == "import_statement":
            for c in n.named_children:
                if c.type == "dotted_name":
                    mod = _t(c, src)
                    ef.imports.append(ImportRef(module=mod, bindings=[ImportBinding(local=mod)], line=_ln(n)))
                elif c.type == "aliased_import":
                    nm, al = c.child_by_field_name("name"), c.child_by_field_name("alias")
                    mod = _t(nm, src)
                    ef.imports.append(ImportRef(module=mod, line=_ln(n),
                                                bindings=[ImportBinding(local=_t(al, src) if al else mod)]))
        elif t == "import_from_statement":
            mn = n.child_by_field_name("module_name")
            txt = _t(mn, src) if mn is not None else ""
            mod = txt.lstrip(".")
            names, binds = [], []
            for c in n.children_by_field_name("name"):
                if c.type == "aliased_import":
                    nm = _t(c.child_by_field_name("name"), src)
                    al = c.child_by_field_name("alias")
                    local = _t(al, src) if al else nm
                else:
                    nm = local = _t(c, src)
                names.append(nm)
                binds.append(ImportBinding(local=local, imported=nm))
            if any(c.type == "wildcard_import" for c in n.children):
                names.append("*")
            ef.imports.append(ImportRef(module=mod, kind="from", level=len(txt) - len(mod), names=names,
                                        bindings=binds, line=_ln(n)))
        elif t == "class_definition":
            nested, parent = _enclosing(n, {"class_definition"}, PY_FUNCS, src)
            if nested:
                continue
            bases = []
            sc = n.child_by_field_name("superclasses")
            if sc is not None:
                bases = [_t(c, src) for c in sc.named_children if c.type in ("identifier", "attribute")]
            ef.symbols.append(SymbolDef(name=_t(n.child_by_field_name("name"), src), kind=NodeType.CLASS,
                                        line=_ln(n), end_line=_end(n), parent=parent, bases=bases))
        elif t == "function_definition":
            nested, parent = _enclosing(n, {"class_definition"}, PY_FUNCS, src)
            if nested:
                continue
            ef.symbols.append(SymbolDef(name=_t(n.child_by_field_name("name"), src), kind=NodeType.FUNCTION,
                                        line=_ln(n), end_line=_end(n), parent=parent))
        elif t == "call":
            fn = n.child_by_field_name("function")
            if fn is None:
                continue
            if fn.type == "identifier":
                ef.calls.append(CallRef(name=_t(fn, src), line=_ln(n)))
            elif fn.type == "attribute":
                obj, attr = fn.child_by_field_name("object"), fn.child_by_field_name("attribute")
                if obj is not None and attr is not None:
                    ef.calls.append(CallRef(name=_t(attr, src), qualifier=_dotted_qualifier(obj, src), line=_ln(n)))
        elif t == "if_statement" and n.parent is not None and n.parent.type == "module":
            cond = n.child_by_field_name("condition")
            if cond is not None and "__name__" in _t(cond, src):
                ef.has_entrypoint = True


# ----------------------------------------------------------------------------- javascript / typescript
JS_FUNCS = {"function_declaration", "generator_function_declaration", "method_definition", "arrow_function",
            "function_expression", "function"}
JS_CLASS = {"class_declaration", "class", "abstract_class_declaration"}


def _js_require_bindings(n: Any, src: bytes, mod: str, ef: ExtractedFile, line: int) -> None:
    binds: list[ImportBinding] = []
    p = n.parent
    if p is not None and p.type == "variable_declarator":
        name = p.child_by_field_name("name")
        if name is not None and name.type == "identifier":
            binds.append(ImportBinding(local=_t(name, src)))
        elif name is not None and name.type == "object_pattern":
            for c in name.named_children:
                if c.type == "shorthand_property_identifier_pattern":
                    nm = _t(c, src)
                    binds.append(ImportBinding(local=nm, imported=nm))
                elif c.type == "pair_pattern":
                    k, v = c.child_by_field_name("key"), c.child_by_field_name("value")
                    if k is not None and v is not None:
                        binds.append(ImportBinding(local=_t(v, src), imported=_t(k, src)))
    ef.imports.append(ImportRef(module=mod, kind="require", bindings=binds, line=line))


def _js(root: Any, src: bytes, ef: ExtractedFile) -> None:
    for n in _walk(root):
        t = n.type
        if t == "import_statement":
            source = n.child_by_field_name("source")
            if source is None:
                continue
            binds, names = [], []
            for c in n.children:
                if c.type != "import_clause":
                    continue
                for d in c.children:
                    if d.type == "identifier":
                        binds.append(ImportBinding(local=_t(d, src), imported="default"))
                    elif d.type == "namespace_import":
                        ids = [x for x in d.children if x.type == "identifier"]
                        if ids:
                            binds.append(ImportBinding(local=_t(ids[0], src)))
                    elif d.type == "named_imports":
                        for sp in d.named_children:
                            if sp.type != "import_specifier":
                                continue
                            nm, al = sp.child_by_field_name("name"), sp.child_by_field_name("alias")
                            names.append(_t(nm, src))
                            binds.append(ImportBinding(local=_t(al, src) if al else _t(nm, src), imported=_t(nm, src)))
            ef.imports.append(ImportRef(module=_unquote(_t(source, src)), kind="import", names=names,
                                        bindings=binds, line=_ln(n)))
        elif t == "export_statement":
            source = n.child_by_field_name("source")
            if source is not None:
                ef.imports.append(ImportRef(module=_unquote(_t(source, src)), kind="export", line=_ln(n)))
        elif t == "call_expression":
            fn = n.child_by_field_name("function")
            args = n.child_by_field_name("arguments")
            if fn is None:
                continue
            first_arg = args.named_children[0] if args is not None and args.named_children else None
            is_str = first_arg is not None and first_arg.type in ("string", "template_string")
            if fn.type == "identifier" and _t(fn, src) == "require" and is_str:
                _js_require_bindings(n, src, _unquote(_t(first_arg, src)), ef, _ln(n))
            elif fn.type == "import" and is_str:
                ef.imports.append(ImportRef(module=_unquote(_t(first_arg, src)), kind="dynamic", line=_ln(n)))
            elif fn.type == "identifier":
                ef.calls.append(CallRef(name=_t(fn, src), line=_ln(n)))
            elif fn.type == "member_expression":
                obj, prop = fn.child_by_field_name("object"), fn.child_by_field_name("property")
                if obj is not None and prop is not None:
                    pname = _t(prop, src)
                    ef.calls.append(CallRef(name=pname, qualifier=_dotted_qualifier(obj, src), line=_ln(n)))
                    if pname == "listen":
                        ef.has_entrypoint = True
        elif t == "new_expression":
            ctor = n.child_by_field_name("constructor")
            if ctor is not None and ctor.type == "identifier":
                ef.calls.append(CallRef(name=_t(ctor, src), line=_ln(n)))
            elif ctor is not None and ctor.type == "member_expression":
                obj, prop = ctor.child_by_field_name("object"), ctor.child_by_field_name("property")
                if obj is not None and prop is not None:
                    ef.calls.append(CallRef(name=_t(prop, src), qualifier=_dotted_qualifier(obj, src), line=_ln(n)))
        elif t in ("class_declaration", "abstract_class_declaration", "interface_declaration"):
            nm = n.child_by_field_name("name")
            if nm is None:
                continue
            bases: list[str] = []
            for c in n.children:
                if c.type in ("class_heritage", "extends_type_clause", "extends_clause", "implements_clause"):
                    _collect_types(c, src, {"identifier", "type_identifier"}, {"member_expression", "nested_type_identifier"}, bases)
            ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.CLASS, line=_ln(n), end_line=_end(n), bases=bases))
        elif t in ("function_declaration", "generator_function_declaration"):
            nested, _ = _enclosing(n, JS_CLASS, JS_FUNCS, src)
            nm = n.child_by_field_name("name")
            if not nested and nm is not None:
                ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.FUNCTION, line=_ln(n), end_line=_end(n)))
        elif t == "method_definition":
            nested, parent = _enclosing(n, JS_CLASS, JS_FUNCS - {"method_definition"}, src)
            nm = n.child_by_field_name("name")
            if not nested and nm is not None:
                ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.FUNCTION, line=_ln(n), end_line=_end(n), parent=parent))
        elif t == "variable_declarator":
            val, nm = n.child_by_field_name("value"), n.child_by_field_name("name")
            if val is not None and nm is not None and nm.type == "identifier" \
                    and val.type in ("arrow_function", "function_expression", "function"):
                nested, _ = _enclosing(n, set(), JS_FUNCS, src)
                if not nested:
                    ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.FUNCTION, line=_ln(n), end_line=_end(n)))


# ----------------------------------------------------------------------------- java
JAVA_TYPES = {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}
_JAVA_IMPORT = re.compile(r"import\s+(static\s+)?([\w.]+?)(\.\*)?\s*;")


def _java(root: Any, src: bytes, ef: ExtractedFile) -> None:
    for n in _walk(root):
        t = n.type
        if t == "package_declaration":
            ef.package = _t(n, src).replace("package", "").replace(";", "").strip()
        elif t == "import_declaration":
            m = _JAVA_IMPORT.search(_t(n, src))
            if not m:
                continue
            static, qn, wild = bool(m.group(1)), m.group(2), bool(m.group(3))
            if wild:
                ef.imports.append(ImportRef(module=qn, kind="static" if static else "import", names=["*"], line=_ln(n)))
            elif static and "." in qn:
                cls, member = qn.rsplit(".", 1)
                ef.imports.append(ImportRef(module=cls, kind="static", line=_ln(n),
                                            bindings=[ImportBinding(local=member, imported=member)]))
            else:
                last = qn.rsplit(".", 1)[-1]
                ef.imports.append(ImportRef(module=qn, line=_ln(n), bindings=[ImportBinding(local=last, imported=last)]))
        elif t in JAVA_TYPES:
            nm = n.child_by_field_name("name")
            if nm is None:
                continue
            _, parent = _enclosing(n, JAVA_TYPES, set(), src)
            bases: list[str] = []
            for c in n.children:
                if c.type in ("superclass", "super_interfaces", "extends_interfaces"):
                    _collect_types(c, src, {"type_identifier"}, {"scoped_type_identifier"}, bases)
            ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.CLASS, line=_ln(n), end_line=_end(n),
                                        parent=parent, bases=bases))
        elif t in ("method_declaration", "constructor_declaration"):
            nm = n.child_by_field_name("name")
            _, parent = _enclosing(n, JAVA_TYPES, set(), src)
            if nm is None:
                continue
            ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.FUNCTION, line=_ln(n), end_line=_end(n), parent=parent))
            if _t(nm, src) == "main" and "static" in _t(n, src).split("{")[0]:
                ef.has_entrypoint = True
        elif t == "method_invocation":
            nm, obj = n.child_by_field_name("name"), n.child_by_field_name("object")
            if nm is not None:
                ef.calls.append(CallRef(name=_t(nm, src), qualifier=_dotted_qualifier(obj, src) if obj is not None else None, line=_ln(n)))
        elif t == "object_creation_expression":
            ty = n.child_by_field_name("type")
            if ty is not None:
                names = _collect_types(ty, src, {"type_identifier"}, {"scoped_type_identifier"})
                if names:
                    ef.calls.append(CallRef(name=names[0].rsplit(".", 1)[-1], line=_ln(n)))


# ----------------------------------------------------------------------------- go
def _go(root: Any, src: bytes, ef: ExtractedFile) -> None:
    for n in _walk(root):
        t = n.type
        if t == "package_clause":
            ids = [c for c in n.children if c.type == "package_identifier"]
            if ids:
                ef.package = _t(ids[0], src)
        elif t == "import_spec":
            path, name = n.child_by_field_name("path"), n.child_by_field_name("name")
            if path is None:
                continue
            mod = _unquote(_t(path, src))
            alias = _t(name, src) if name is not None else mod.rsplit("/", 1)[-1]
            if alias in ("_", "."):
                alias = ""
            ef.imports.append(ImportRef(module=mod, line=_ln(n), bindings=[ImportBinding(local=alias)] if alias else []))
        elif t == "function_declaration":
            nm = n.child_by_field_name("name")
            if nm is not None:
                ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.FUNCTION, line=_ln(n), end_line=_end(n)))
                if _t(nm, src) == "main" and ef.package == "main":
                    ef.has_entrypoint = True
        elif t == "method_declaration":
            nm, recv = n.child_by_field_name("name"), n.child_by_field_name("receiver")
            parent = None
            if recv is not None:
                tys = _collect_types(recv, src, {"type_identifier"}, set())
                parent = tys[0] if tys else None
            if nm is not None:
                ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.FUNCTION, line=_ln(n), end_line=_end(n), parent=parent))
        elif t == "type_spec":
            nm, ty = n.child_by_field_name("name"), n.child_by_field_name("type")
            if nm is None:
                continue
            bases: list[str] = []
            if ty is not None and ty.type == "struct_type":
                for fd in _walk(ty):
                    if fd.type == "field_declaration" and fd.child_by_field_name("name") is None:
                        _collect_types(fd, src, {"type_identifier"}, {"qualified_type"}, bases)
            elif ty is not None and ty.type == "interface_type":
                for te in _walk(ty):
                    if te.type == "type_elem":
                        _collect_types(te, src, {"type_identifier"}, {"qualified_type"}, bases)
            ef.symbols.append(SymbolDef(name=_t(nm, src), kind=NodeType.CLASS, line=_ln(n), end_line=_end(n), bases=bases))
        elif t == "call_expression":
            fn = n.child_by_field_name("function")
            if fn is None:
                continue
            if fn.type == "identifier":
                ef.calls.append(CallRef(name=_t(fn, src), line=_ln(n)))
            elif fn.type == "selector_expression":
                op, fld = fn.child_by_field_name("operand"), fn.child_by_field_name("field")
                if op is not None and fld is not None:
                    ef.calls.append(CallRef(name=_t(fld, src), qualifier=_dotted_qualifier(op, src), line=_ln(n)))


_HANDLERS = {"python": _py, "javascript": _js, "typescript": _js, "tsx": _js, "java": _java, "go": _go}

# ----------------------------------------------------------------------------- route / config heuristics
_ROUTE_RE = {
    "python": re.compile(r"@\w+\.(get|post|put|delete|patch|route|api_route|websocket)\(|urlpatterns\s*="),
    "javascript": re.compile(r"\b(app|router|server)\.(get|post|put|delete|patch|use)\("),
    "java": re.compile(r"@(RestController|Controller|RequestMapping|GetMapping|PostMapping|Path)\b"),
    "go": re.compile(r"\.(GET|POST|PUT|DELETE|HandleFunc|Handle)\("),
}
_ROUTE_RE["typescript"] = _ROUTE_RE["tsx"] = _ROUTE_RE["javascript"]

_CFG_PATH = re.compile(
    r"(?<![\w@./:-])((?:\.{1,2}/)?(?:[\w@.\-]+/)*[\w@.\-]+\.(?:py|js|jsx|mjs|cjs|ts|tsx|go|java|sh|ya?ml|json|toml|cfg|ini))(?![\w])"
)
_CFG_MOD = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+):([A-Za-z_]\w*)")
_CFG_M_FLAG = re.compile(r"-m\s+([A-Za-z_][\w.]*)")
_GO_MODULE = re.compile(r"^module\s+(\S+)", re.M)


def extract_config(src: SourceFile) -> ExtractedFile:
    ef = ExtractedFile(path=src.path, language=src.language, loc=src.content.count("\n") + 1)
    if src.language != "config":
        return ef  # markdown: node only, no edges (avoids noisy doc links)
    refs: list[str] = []
    for m in _CFG_PATH.finditer(src.content):
        refs.append(m.group(1))
    refs += [f"mod:{m.group(1)}" for m in _CFG_MOD.finditer(src.content)]
    refs += [f"mod:{m.group(1)}" for m in _CFG_M_FLAG.finditer(src.content)]
    ef.references = list(dict.fromkeys(refs))
    if src.path.rsplit("/", 1)[-1] == "go.mod":
        m = _GO_MODULE.search(src.content)
        if m:
            ef.metadata["go_module"] = m.group(1)
    return ef


def extract_file(src: SourceFile) -> ExtractedFile:
    """Parse one file. Never raises: parse failures are recorded on the result."""
    if src.language not in TREE_SITTER_LANGS:
        return extract_config(src)
    ef = ExtractedFile(path=src.path, language=src.language, loc=src.content.count("\n") + 1)
    try:
        data = src.content.encode("utf-8")
        tree = _parser(src.language).parse(data)
        if tree.root_node.has_error:
            ef.parse_error = "syntax errors present; extraction is best-effort"
        _HANDLERS[src.language](tree.root_node, data, ef)
        rx = _ROUTE_RE.get(src.language)
        ef.has_routes = bool(rx and rx.search(src.content))
    except Exception as exc:  # noqa: BLE001
        logger.warning("AST extraction failed for {}: {}", src.path, exc)
        ef.parse_error = f"{type(exc).__name__}: {exc}"
    return ef
