#!/usr/bin/env python
"""Deterministic code index for the mdwater project.

Stdlib only; parses sources with ``ast`` and never imports the package.

Outputs (under docs/generated/):
    API_INDEX.md    every module / class / method / function: signature, file:line,
                    first docstring line
    CALL_GRAPH.md   per function: package-internal callees and callers
    IMPORTS.md      module import graph (forward / reverse), mermaid subpackage graph,
                    test-coverage map, external dependencies
    manifest.json   per-file content hashes + fingerprint (includes this script's hash)

Usage:
    python docs/tools/gen_index.py            build, print a one-line summary
    python docs/tools/gen_index.py --quiet    build, print nothing unless the build fails
    python docs/tools/gen_index.py --check    list source files changed since the last build;
                                              never writes, always exits 0

Output contains no timestamps: regenerating unchanged code produces byte-identical files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import sysconfig
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "generated"
GENERATOR = Path(__file__).resolve()

# (directory relative to ROOT, module-name prefix). Module name = prefix + dotted relpath.
INDEXED = [
    ("refactor/mdwater", "mdwater"),
    ("refactor/results", "results"),
    ("refactor/tests", "tests"),
    ("refactor/notebooks", "notebooks"),
]
# Frozen, superseded code: listed at file level only.
LEGACY = ["src", "hist", "testing"]
LEGACY_EXT = {".py", ".ipynb"}
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "outputs", "outputs_ensemble",
             "_tutorial_out", ".pytest_cache"}
PACKAGE = "mdwater"

# obj.method() calls are resolved heuristically only when ``method`` is defined by exactly
# one package class AND is not a common method of builtin / numpy / h5py / matplotlib
# objects (which would make the guess almost always wrong).
HEURISTIC_STOPLIST = frozenset("""
append extend insert pop remove clear copy update get items keys values setdefault index
count sort reverse join split strip lstrip rstrip replace format startswith endswith lower
upper encode decode read write readline readlines close open flush seek tell add discard
mean sum min max std var reshape astype ravel flatten transpose dot any all argmax argmin
cumsum fill tolist item squeeze nonzero round clip take put view sum prod real imag conj
create_dataset create_group attrs plot scatter set_xlabel set_ylabel set_title legend
savefig subplots fit transform query run start stop result send name shape size dtype
ndim T nbytes itemsize flat base strides data
__init__ __call__ __enter__ __exit__ __repr__ __len__ __getitem__ __iter__ __next__
""".split())


# --------------------------------------------------------------------------- discovery

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def walk(base: Path, exts: set[str]) -> list[Path]:
    out = []
    if not base.exists():
        return out
    for p in base.rglob("*"):
        if p.is_file() and p.suffix in exts and not (set(p.relative_to(base).parts[:-1]) & SKIP_DIRS):
            out.append(p)
    return sorted(out, key=lambda q: q.as_posix())


def module_name(path: Path, base: Path, prefix: str) -> str:
    parts = list(path.relative_to(base).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join([prefix] + parts)


# --------------------------------------------------------------------------- parsing

def unparse(node) -> str:
    if node is None:
        return ""
    try:
        s = ast.unparse(node)
    except Exception:  # pragma: no cover - defensive
        s = "?"
    return s if len(s) <= 60 else s[:57] + "..."


def signature(fn: ast.AST) -> str:
    a = fn.args
    parts: list[str] = []

    def fmt(arg, default=None):
        s = arg.arg
        if arg.annotation is not None:
            s += f": {unparse(arg.annotation)}"
        if default is not None:
            s += f" = {unparse(default)}" if arg.annotation is not None else f"={unparse(default)}"
        return s

    positional = list(a.posonlyargs) + list(a.args)
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    for i, (arg, d) in enumerate(zip(positional, defaults)):
        parts.append(fmt(arg, d))
        if a.posonlyargs and i == len(a.posonlyargs) - 1:
            parts.append("/")
    if a.vararg:
        parts.append("*" + fmt(a.vararg))
    elif a.kwonlyargs:
        parts.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        parts.append(fmt(arg, d))
    if a.kwarg:
        parts.append("**" + fmt(a.kwarg))
    sig = f"({', '.join(parts)})"
    if fn.returns is not None:
        sig += f" -> {unparse(fn.returns)}"
    return sig


def first_doc_line(node) -> str:
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return ""
    for line in doc.splitlines():
        if line.strip():
            return line.strip().replace("|", "\\|")
    return ""


class Symbol:
    """A module-level function, a class, or a method."""

    def __init__(self, qual, kind, module, node, path, cls=None):
        self.qual = qual
        self.kind = kind  # "function" | "class" | "method"
        self.module = module
        self.node = node
        self.path = path
        self.cls = cls
        self.line = node.lineno
        self.name = node.name
        self.sig = signature(node) if kind != "class" else ""
        self.doc = first_doc_line(node)
        self.decorators = [unparse(d) for d in getattr(node, "decorator_list", [])]


class Module:
    def __init__(self, name, path, tree, is_pkg):
        self.name = name
        self.path = path
        self.tree = tree
        self.is_pkg = is_pkg
        self.doc = first_doc_line(tree) if tree is not None else ""
        self.lines = 0
        self.imports: dict[str, str] = {}       # local alias -> absolute dotted target
        self.raw_imports: set[str] = set()      # absolute dotted modules referenced
        self.symbols: dict[str, Symbol] = {}    # top-level name -> Symbol
        self.classes: dict[str, dict[str, Symbol]] = {}
        self.class_bases: dict[str, list[str]] = {}
        self.all_names: list[str] | None = None


def resolve_relative(mod: Module, level: int, target: str | None) -> str:
    base = mod.name.split(".")
    if not mod.is_pkg:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join(base + ([target] if target else []))


def collect_imports(mod: Module, body_nodes, into: dict[str, str]):
    """Record imports found anywhere inside ``body_nodes`` into ``into``."""
    for node in body_nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    mod.raw_imports.add(alias.name)
                    if alias.asname:
                        into[alias.asname] = alias.name
                    else:
                        top = alias.name.split(".")[0]
                        into.setdefault(top, top)
            elif isinstance(sub, ast.ImportFrom):
                src = resolve_relative(mod, sub.level, sub.module) if sub.level else (sub.module or "")
                for alias in sub.names:
                    if alias.name == "*":
                        mod.raw_imports.add(src)
                        continue
                    full = f"{src}.{alias.name}" if src else alias.name
                    mod.raw_imports.add(full)  # may be a symbol; trimmed to a module later
                    into[alias.asname or alias.name] = full


def parse_module(name: str, path: Path) -> Module:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    mod = Module(name, path, tree, path.name == "__init__.py")
    mod.lines = src.count("\n") + (0 if src.endswith("\n") or not src else 1)
    top_level_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    collect_imports(mod, top_level_imports, mod.imports)
    # imports nested in if/try at top level count as module scope
    nested = [n for n in tree.body if isinstance(n, (ast.If, ast.Try))]
    collect_imports(mod, nested, mod.imports)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mod.symbols[node.name] = Symbol(f"{name}.{node.name}", "function", mod, node, path)
        elif isinstance(node, ast.ClassDef):
            cs = Symbol(f"{name}.{node.name}", "class", mod, node, path)
            mod.symbols[node.name] = cs
            mod.class_bases[node.name] = [unparse(b) for b in node.bases]
            methods = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = Symbol(f"{name}.{node.name}.{item.name}", "method",
                                                mod, item, path, cls=node.name)
            mod.classes[node.name] = methods
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                    mod.all_names = [e.value for e in node.value.elts
                                     if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    # function-local imports also contribute to the module's import edges
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            collect_imports(mod, node.body, {})
    return mod


def notebook_imports(path: Path) -> tuple[int, set[str], str]:
    """(n_code_cells, imported dotted names, first markdown heading)."""
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return 0, set(), "(unparseable notebook)"
    cells = nb.get("cells", [])
    code, heading, n = [], "", 0
    for c in cells:
        src = "".join(c.get("source", []))
        if c.get("cell_type") == "code":
            n += 1
            code.append("\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))))
        elif c.get("cell_type") == "markdown" and not heading:
            for l in src.splitlines():
                if l.strip().startswith("#"):
                    heading = l.strip("# ").strip()
                    break
    names: set[str] = set()
    for chunk in code:
        try:
            t = ast.parse(chunk)
        except SyntaxError:
            continue
        for sub in ast.walk(t):
            if isinstance(sub, ast.Import):
                names.update(a.name for a in sub.names)
            elif isinstance(sub, ast.ImportFrom) and sub.module and not sub.level:
                names.update(f"{sub.module}.{a.name}" for a in sub.names if a.name != "*")
                names.add(sub.module)
    return n, names, heading.replace("|", "\\|")


# --------------------------------------------------------------------------- index

class Index:
    def __init__(self):
        self.modules: dict[str, Module] = {}
        self.notebooks: list[tuple[str, Path, int, set[str], str]] = []
        self.legacy: list[tuple[Path, int]] = []
        self.files: dict[str, str] = {}  # relpath -> sha256 (all tracked sources)

    # ---- build
    def build(self):
        for d, prefix in INDEXED:
            base = ROOT / d
            for p in walk(base, {".py"}):
                name = module_name(p, base, prefix)
                self.modules[name] = parse_module(name, p)
                self.files[rel(p)] = sha256(p)
            for p in walk(base, {".ipynb"}):
                n, imps, head = notebook_imports(p)
                self.notebooks.append((module_name(p, base, prefix), p, n, imps, head))
                self.files[rel(p)] = sha256(p)
        for d in LEGACY:
            for p in walk(ROOT / d, LEGACY_EXT):
                try:
                    n = p.read_bytes().count(b"\n")
                except OSError:
                    n = 0
                self.legacy.append((p, n))
                self.files[rel(p)] = sha256(p)
        self._method_owners()

    def _method_owners(self):
        self.method_owner: dict[str, list[Symbol]] = defaultdict(list)
        self.property_owner: dict[str, list[Symbol]] = defaultdict(list)
        for m in self.pkg_modules():
            for cls, methods in m.classes.items():
                for mname, sym in methods.items():
                    (self.property_owner if is_property(sym) else self.method_owner)[mname].append(sym)
        # a property name that is also a plain attribute / dataclass field of any package
        # class cannot be attributed from `obj.name` alone: drop it from the heuristic
        fields = set()
        for m in self.pkg_modules():
            for node in ast.walk(m.tree):
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                            fields.add(item.target.id)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) \
                        and isinstance(node.value, ast.Name) and node.value.id == "self":
                    fields.add(node.attr)
        for name in sorted(fields):
            self.property_owner.pop(name, None)

    def pkg_modules(self):
        return [m for n, m in sorted(self.modules.items()) if n == PACKAGE or n.startswith(PACKAGE + ".")]

    # ---- name resolution
    def module_of(self, dotted: str) -> str | None:
        """Longest prefix of ``dotted`` that is an indexed module."""
        parts = dotted.split(".")
        for i in range(len(parts), 0, -1):
            cand = ".".join(parts[:i])
            if cand in self.modules:
                return cand
        return None

    def resolve(self, dotted: str, _seen=None):
        """Resolve an absolute dotted name to ('module', name) | ('symbol', Symbol) | None,
        following package re-exports."""
        _seen = _seen or set()
        if dotted in _seen:
            return None
        _seen.add(dotted)
        if dotted in self.modules:
            return ("module", dotted)
        modname = self.module_of(dotted)
        if modname is None:
            return None
        rest = dotted[len(modname) + 1:].split(".")
        mod = self.modules[modname]
        head = rest[0]
        if head in mod.symbols:
            sym = mod.symbols[head]
            if len(rest) == 1:
                return ("symbol", sym)
            if sym.kind == "class" and len(rest) == 2:
                meth = self.find_method(mod, head, rest[1])
                return ("symbol", meth) if meth else None
            return None
        if head in mod.imports:  # re-export
            target = mod.imports[head]
            tail = ".".join([target] + rest[1:])
            return self.resolve(tail, _seen)
        return None

    def find_method(self, mod: Module, cls: str, meth: str, _depth=0):
        """Method lookup through package-internal base classes."""
        if _depth > 10:
            return None
        if meth in mod.classes.get(cls, {}):
            return mod.classes[cls][meth]
        for base in mod.class_bases.get(cls, []):
            r = self.resolve_name_in(mod, {}, base)
            if r and r[0] == "symbol" and r[1].kind == "class":
                found = self.find_method(r[1].module, r[1].name, meth, _depth + 1)
                if found:
                    return found
        return None

    def resolve_name_in(self, mod: Module, local_imports: dict, name: str):
        """Resolve a (possibly dotted) expression string as seen from inside ``mod``."""
        parts = name.split(".")
        head = parts[0]
        if head in local_imports:
            return self.resolve(".".join([local_imports[head]] + parts[1:]))
        if head in mod.symbols:
            sym = mod.symbols[head]
            if len(parts) == 1:
                return ("symbol", sym)
            if sym.kind == "class" and len(parts) == 2:
                m = self.find_method(mod, head, parts[1])
                return ("symbol", m) if m else None
            return None
        if head in mod.imports:
            return self.resolve(".".join([mod.imports[head]] + parts[1:]))
        return None

    # ---- call graph
    def call_graph(self):
        """Return callees: qual -> {(callee_qual, heuristic)} for all indexed functions."""
        self.symbols_by_qual: dict[str, Symbol] = {}
        for m in self.modules.values():
            for s in m.symbols.values():
                self.symbols_by_qual[s.qual] = s
            for methods in m.classes.values():
                for s in methods.values():
                    self.symbols_by_qual[s.qual] = s
        callees: dict[str, set[tuple[str, bool]]] = defaultdict(set)
        for m in self.modules.values():
            # module-level code (scripts' __main__ blocks, etc.)
            mod_body = [n for n in m.tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            self._scan(m, None, mod_body, {}, callees, f"{m.name}.<module>")
            for s in list(m.symbols.values()):
                if s.kind == "function":
                    self._scan_fn(m, s, None, callees)
                elif s.kind == "class":
                    for meth in m.classes[s.name].values():
                        self._scan_fn(m, meth, s.name, callees)
        return callees

    def _scan_fn(self, mod, sym, cls, callees):
        local: dict[str, str] = {}
        collect_imports(mod, sym.node.body, local)
        self._scan(mod, cls, sym.node.body, local, callees, sym.qual)

    def _scan(self, mod, cls, body, local, callees, caller):
        for stmt in body:
            call_funcs = set()
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    call_funcs.add(id(node.func))
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    target = self._resolve_call(mod, cls, node.func, local)
                elif isinstance(node, ast.Attribute) and id(node) not in call_funcs:
                    target = self._property_ref(mod, cls, node, local)
                else:
                    continue
                if target is not None:
                    qual, heuristic = target
                    if qual != caller:
                        callees[caller].add((qual, heuristic))

    def _resolve_call(self, mod, cls, func, local):
        dotted = dotted_name(func)
        if dotted is not None:
            parts = dotted.split(".")
            if parts[0] in ("self", "cls") and cls is not None and len(parts) == 2:
                m = self.find_method(mod, cls, parts[1])
                if m:
                    return (m.qual, False)
            else:
                r = self.resolve_name_in(mod, local, dotted)
                if r and r[0] == "symbol":
                    return (r[1].qual, False)
        # heuristic: obj.method() with a package-unique method name
        if isinstance(func, ast.Attribute):
            return self._heuristic(mod, func, local, self.method_owner)
        return None

    def _heuristic(self, mod, attr: ast.Attribute, local, owners_map):
        name = attr.attr
        if name in HEURISTIC_STOPLIST or name.startswith("__"):
            return None
        # never guess when the receiver is an imported name (np.load, json.load, a module
        # alias): that is either resolvable exactly or an external object
        root = attr.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and (root.id in local or root.id in mod.imports):
            return None
        owners = owners_map.get(name, [])
        if len(owners) == 1:
            return (owners[0].qual, True)
        return None

    def _property_ref(self, mod, cls, node: ast.Attribute, local):
        """Attribute *read* of a package @property: self.prop (exact) or obj.prop (~)."""
        if not isinstance(node.ctx, ast.Load):
            return None
        if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls") and cls is not None:
            m = self.find_method(mod, cls, node.attr)
            if m is not None and is_property(m):
                return (m.qual, False)
            return None
        return self._heuristic(mod, node, local, self.property_owner)


def is_property(sym: Symbol) -> bool:
    return any(d in ("property", "functools.cached_property", "cached_property")
               or d.endswith(".setter") for d in sym.decorators)


def dotted_name(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


# --------------------------------------------------------------------------- rendering

HEADER = ("<!-- GENERATED by docs/tools/gen_index.py -- do not edit by hand. "
          "Regenerate: python docs/tools/gen_index.py -->\n")


def loc(sym_or_path, line=None) -> str:
    if isinstance(sym_or_path, Symbol):
        return f"{rel(sym_or_path.path)}:{sym_or_path.line}"
    return f"{rel(sym_or_path)}:{line}" if line else rel(sym_or_path)


def area(modname: str) -> str:
    return modname.split(".")[0]


def render_api(ix: Index) -> str:
    out = [HEADER, "# API index\n",
           "Every module, class, method and function under `refactor/` "
           "(mdwater, results, tests, notebooks). Signatures are taken from source; "
           "long defaults/annotations are truncated with `...`.\n"]
    for a in ("mdwater", "results", "notebooks", "tests"):
        mods = [m for n, m in sorted(ix.modules.items()) if area(n) == a]
        if not mods:
            continue
        out.append(f"\n## {a}\n")
        for m in mods:
            out.append(f"\n### `{m.name}` — {loc(m.path)} ({m.lines} lines)\n")
            if m.doc:
                out.append(f"{m.doc}\n")
            if m.all_names is not None:
                out.append(f"\n`__all__`: {', '.join(m.all_names)}\n")
            rows = []
            for s in sorted(m.symbols.values(), key=lambda s: s.line):
                if s.kind == "class":
                    bases = m.class_bases.get(s.name) or []
                    deco = " ".join("@" + d for d in s.decorators)
                    rows.append(f"| class | `{s.name}`{'(' + ', '.join(bases) + ')' if bases else ''}"
                                f"{' ' + deco if deco else ''} | {loc(s)} | {s.doc} |")
                    for meth in sorted(m.classes[s.name].values(), key=lambda x: x.line):
                        md = " ".join("@" + d for d in meth.decorators)
                        rows.append(f"| method | `{s.name}.{meth.name}{esc(meth.sig)}`"
                                    f"{' ' + md if md else ''} | {loc(meth)} | {meth.doc} |")
                else:
                    deco = " ".join("@" + d for d in s.decorators)
                    rows.append(f"| def | `{s.name}{esc(s.sig)}`{' ' + deco if deco else ''} | {loc(s)} | {s.doc} |")
            if rows:
                out.append("\n| kind | signature | location | summary |\n|---|---|---|---|\n")
                out.append("\n".join(rows) + "\n")
    if ix.notebooks:
        out.append("\n## notebooks (.ipynb, file level)\n\n| notebook | code cells | first heading |\n|---|---|---|\n")
        for name, p, n, _, head in ix.notebooks:
            out.append(f"| {rel(p)} | {n} | {head} |\n")
    out.append("\n## legacy (frozen, superseded by refactor/mdwater — file level only)\n\n"
               "| file | lines |\n|---|---|\n")
    for p, n in ix.legacy:
        out.append(f"| {rel(p)} | {n} |\n")
    return "".join(out)


def esc(s: str) -> str:
    return s.replace("|", "\\|")


def short(qual: str) -> str:
    return qual


def render_calls(ix: Index, callees) -> str:
    callers: dict[str, set[tuple[str, bool]]] = defaultdict(set)
    for caller, cs in callees.items():
        for q, h in cs:
            callers[q].add((caller, h))
    out = [HEADER, "# Call graph\n",
           "Package-internal edges only (calls into numpy/scipy/stdlib are omitted). "
           "Edges are resolved through imports and package re-exports. "
           "`~` marks a heuristic edge: `obj.method()` resolved because `method` is defined by "
           "exactly one package class. Only *calls* are edges; functions passed as values "
           "(callbacks) are not, except that reading a package `@property` counts as a "
           "call to it. `<module>` is top-level script code. Callers from tests are "
           "grouped per test file with a count.\n"]

    def fmt_edge(q, h):
        return f"{'~' if h else ''}`{q}`"

    def fmt_callers(cs):
        normal, tests = [], defaultdict(int)
        for q, h in sorted(cs):
            if area(q) == "tests":
                tests[q.split(".")[1]] += 1
            else:
                normal.append(fmt_edge(q, h))
        parts = normal + [f"tests/{t}.py ({c})" for t, c in sorted(tests.items())]
        return ", ".join(parts) if parts else "—"

    for a in ("mdwater", "results", "notebooks"):
        mods = [m for n, m in sorted(ix.modules.items()) if area(n) == a]
        out.append(f"\n## {a}\n")
        for m in mods:
            entries = []
            syms = []
            for s in sorted(m.symbols.values(), key=lambda s: s.line):
                if s.kind == "function":
                    syms.append(s)
                elif s.kind == "class":
                    syms.append(s)
                    syms.extend(sorted(m.classes[s.name].values(), key=lambda x: x.line))
            modq = f"{m.name}.<module>"
            for s in syms:
                ce = sorted(callees.get(s.qual, ()))
                cr = callers.get(s.qual, set())
                if s.kind == "class" and not cr:
                    continue
                label = s.qual[len(m.name) + 1:]
                entries.append(f"- **`{label}`** ({loc(s)})\n"
                               f"  - calls: {', '.join(fmt_edge(q, h) for q, h in ce) or '—'}\n"
                               f"  - called by: {fmt_callers(cr)}")
            if callees.get(modq):
                entries.append(f"- **`<module>`**\n  - calls: "
                               + ", ".join(fmt_edge(q, h) for q, h in sorted(callees[modq])))
            if entries:
                out.append(f"\n### `{m.name}`\n\n" + "\n".join(entries) + "\n")
    # unreferenced package functions
    dead = []
    for m in ix.pkg_modules():
        for s in m.symbols.values():
            if s.kind == "function" and not callers.get(s.qual) and not s.name.startswith("__"):
                dead.append(s)
        for methods in m.classes.values():
            for s in methods.values():
                if not callers.get(s.qual) and not s.name.startswith("__"):
                    dead.append(s)
    out.append("\n## mdwater symbols with no resolved caller\n\n"
               "Candidates only: may be public API used from notebooks, called via callbacks, "
               "or reached through an unresolved `obj.method()`.\n\n")
    for s in sorted(dead, key=lambda s: s.qual):
        out.append(f"- `{s.qual}` ({loc(s)})\n")
    return "".join(out)


def stdlib_names() -> set[str]:
    names = set(getattr(sys, "stdlib_module_names", ()))
    names |= set(sys.builtin_module_names)
    return names


def is_stdlib(top: str, cache={}) -> bool:
    if top in cache:
        return cache[top]
    names = stdlib_names()
    if names and hasattr(sys, "stdlib_module_names"):
        res = top in names
    else:
        res = top in names
        if not res:
            try:
                spec = importlib.util.find_spec(top)  # top-level only: does not execute it
            except (ImportError, ValueError):
                spec = None
            origin = (spec.origin or "") if spec else ""
            std = Path(sysconfig.get_paths()["stdlib"]).resolve().as_posix().lower()
            o = origin.replace("\\", "/").lower()
            res = bool(spec) and (o.startswith(std) and "site-packages" not in o or origin in ("built-in", "frozen"))
    cache[top] = res
    return res


def render_imports(ix: Index) -> str:
    internal = set(ix.modules)
    fwd: dict[str, set[str]] = defaultdict(set)
    ext: dict[str, set[str]] = defaultdict(set)  # top-level external -> importing modules
    for name, m in ix.modules.items():
        for imp in m.raw_imports:
            tgt = ix.module_of(imp)
            if tgt is not None and tgt != name:
                fwd[name].add(tgt)
                # follow re-export: `from mdwater.observables import compute_rdf` also
                # depends on the defining module
                r = ix.resolve(imp)
                if r and r[0] == "symbol" and r[1].module.name != name:
                    fwd[name].add(r[1].module.name)
            elif tgt is None:
                top = imp.split(".")[0]
                if top and top not in ("__future__",) and top not in {area(x) for x in internal}:
                    ext[top].add(name)
    for nbname, p, _, imps, _ in ix.notebooks:
        for imp in imps:
            tgt = ix.module_of(imp)
            if tgt is not None:
                fwd[nbname].add(tgt)
                r = ix.resolve(imp)
                if r and r[0] == "symbol":
                    fwd[nbname].add(r[1].module.name)
            else:
                top = imp.split(".")[0]
                if top and top != "__future__":
                    ext[top].add(nbname)
    rev: dict[str, set[str]] = defaultdict(set)
    for a, bs in fwd.items():
        for b in bs:
            rev[b].add(a)

    out = [HEADER, "# Imports\n",
           "Module-level import graph (imports anywhere in a module, including function-local "
           "ones). An import of a re-exported name also counts as an import of the defining "
           "module.\n"]

    # mermaid at subpackage level
    def group(n: str) -> str:
        p = n.split(".")
        if p[0] == PACKAGE:
            if len(p) >= 2 and (n in ix.modules and ix.modules[n].is_pkg or len(p) >= 3):
                return f"{PACKAGE}.{p[1]}"
            return f"{PACKAGE} core"
        return p[0]

    gedges = set()
    for a, bs in fwd.items():
        for b in bs:
            ga, gb = group(a), group(b)
            if ga != gb:
                gedges.add((ga, gb))
    ids = {}

    def gid(g):
        if g not in ids:
            ids[g] = "n" + str(len(ids))
        return ids[g]

    groups = sorted({group(n) for n in internal} | {group(nb[0]) for nb in ix.notebooks})
    for g in groups:
        gid(g)
    out.append("\n## Subpackage graph\n\n`mdwater core` = top-level modules "
               "(trajectory, config, pbc, species, stats, constants, plotting, ...).\n\n```mermaid\ngraph LR\n")
    for g in groups:
        out.append(f'  {ids[g]}["{g}"]\n')
    for a, b in sorted(gedges):
        if a in ("tests",):
            continue  # tests edges shown in coverage map; keep diagram readable
        out.append(f"  {ids[a]} --> {ids[b]}\n")
    out.append("```\n\n(tests → * edges omitted from the diagram; see the coverage map.)\n")

    # mdwater internal layering summary: core-module deps per subpackage
    out.append("\n## Forward imports (internal)\n\n| module | imports |\n|---|---|\n")
    for n in sorted(set(internal) | {nb[0] for nb in ix.notebooks}):
        if area(n) == "tests":
            continue
        deps = sorted(fwd.get(n, ()))
        out.append(f"| `{n}` | {', '.join(f'`{d}`' for d in deps) or '—'} |\n")
    out.append("\n## Reverse imports (who imports each mdwater / results module)\n\n"
               "| module | imported by (non-test) | test files |\n|---|---|---|\n")
    for n in sorted(internal):
        if area(n) == "tests":
            continue
        r = sorted(rev.get(n, ()))
        nt = [x for x in r if area(x) != "tests"]
        tt = [x for x in r if area(x) == "tests"]
        out.append(f"| `{n}` | {', '.join(f'`{x}`' for x in nt) or '—'} | "
                   f"{', '.join(x.split('.', 1)[1] for x in tt) or '—'} |\n")

    # test coverage map
    out.append("\n## Test-coverage map (import-based)\n\nWhich test files import each mdwater "
               "module (directly or via a re-exported name). Import ≠ exercised; it is a "
               "lower bound on where to look.\n\n| mdwater module | test files | count |\n|---|---|---|\n")
    for m in ix.pkg_modules():
        tt = sorted(x.split(".", 1)[1] for x in rev.get(m.name, ()) if area(x) == "tests")
        out.append(f"| `{m.name}` | {', '.join(tt) or '**none**'} | {len(tt)} |\n")

    # external deps
    out.append("\n## External dependencies\n\n| package | stdlib | imported by |\n|---|---|---|\n")
    for top in sorted(ext):
        users = sorted(ext[top])
        by_area = defaultdict(list)
        for u in users:
            by_area[area(u)].append(u)
        summary = "; ".join(f"{a}: " + (", ".join(f"`{u}`" for u in us) if a == "mdwater"
                                        else f"{len(us)} module(s)")
                            for a, us in sorted(by_area.items()))
        out.append(f"| {top} | {'yes' if is_stdlib(top) else '**no**'} | {summary} |\n")
    return "".join(out)


def generator_hash() -> str:
    return sha256(GENERATOR)


def fingerprint(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    h.update(generator_hash().encode())
    for k in sorted(files):
        h.update(f"{k}\0{files[k]}\n".encode())
    return h.hexdigest()


def write_if_changed(path: Path, text: str) -> bool:
    data = text.encode("utf-8")
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def current_files() -> dict[str, str]:
    files = {}
    for d, _ in INDEXED:
        for p in walk(ROOT / d, {".py", ".ipynb"}):
            files[rel(p)] = sha256(p)
    for d in LEGACY:
        for p in walk(ROOT / d, LEGACY_EXT):
            files[rel(p)] = sha256(p)
    return files


def check() -> int:
    mf = OUT / "manifest.json"
    if not mf.exists():
        print("gen_index --check: no manifest yet; run `python docs/tools/gen_index.py`.")
        return 0
    try:
        old = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        print("gen_index --check: manifest unreadable; rebuild the index.")
        return 0
    prev = old.get("files", {})
    now = current_files()
    changed = sorted(k for k in now if k in prev and prev[k] != now[k])
    added = sorted(k for k in now if k not in prev)
    removed = sorted(k for k in prev if k not in now)
    gen_changed = old.get("generator_sha256") != generator_hash()
    if not (changed or added or removed or gen_changed):
        print("gen_index --check: index up to date with sources "
              f"(fingerprint {old.get('fingerprint', '')[:12]}).")
        return 0
    print("gen_index --check: sources changed since the last index build:")
    for tag, lst in (("modified", changed), ("added", added), ("removed", removed)):
        for k in lst:
            print(f"  {tag:9s} {k}")
    if gen_changed:
        print("  modified  docs/tools/gen_index.py (generator itself)")
    print("Generated docs may be stale for these files; curated docs (docs/*.md) may need review.")
    return 0


def build(quiet: bool) -> int:
    ix = Index()
    ix.build()
    callees = ix.call_graph()
    manifest = {
        "generator": "docs/tools/gen_index.py",
        "generator_sha256": generator_hash(),
        "fingerprint": fingerprint(ix.files),
        "files": dict(sorted(ix.files.items())),
    }
    changed = []
    for fname, text in (("API_INDEX.md", render_api(ix)),
                        ("CALL_GRAPH.md", render_calls(ix, callees)),
                        ("IMPORTS.md", render_imports(ix)),
                        ("manifest.json", json.dumps(manifest, indent=1, sort_keys=True) + "\n")):
        if write_if_changed(OUT / fname, text):
            changed.append(fname)
    if not quiet:
        n_sym = sum(len(m.symbols) + sum(len(c) for c in m.classes.values()) for m in ix.modules.values())
        print(f"gen_index: {len(ix.modules)} modules, {n_sym} symbols, {len(ix.notebooks)} notebooks, "
              f"{len(ix.legacy)} legacy files; "
              f"{'updated ' + ', '.join(changed) if changed else 'no changes'}.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="report source drift since last build; exit 0")
    g.add_argument("--quiet", action="store_true", help="build without output")
    args = ap.parse_args(argv)
    if args.check:
        return check()
    try:
        return build(args.quiet)
    except SyntaxError as e:  # a broken source file must not break the hook silently
        print(f"gen_index: syntax error, index not rebuilt: {e}", file=sys.stderr)
        return 0 if args.quiet else 1


if __name__ == "__main__":
    sys.exit(main())
