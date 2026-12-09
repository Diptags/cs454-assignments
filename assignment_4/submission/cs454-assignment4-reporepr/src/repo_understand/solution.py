"""YOUR IMPLEMENTATION – fill in this file.

Replace every ``raise NotImplementedError`` with real code.

Design hints
------------
* In ``build()``, build a graph or index.  A flat list (like the baseline)
  is correct for easy questions but too slow and structurally limited for
  medium/hard questions.
* For structural questions, parse with Python's ``ast`` module.  Do NOT
  use text search or regular expressions.
* For SE1 (test files) and SE2 (missing docstrings), a careful static
  analysis is sufficient.  No LLM is needed.
* ``answer()`` is called in a tight loop – keep each call fast.  Put all
  expensive work in ``build()``.

Good luck!
"""

from __future__ import annotations

import ast
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .representation import RepositoryRepresentation


# ======================================================================
# Facts: one small record per "thing" we find in the code
# ======================================================================

@dataclass
class FuncInfo:
    name: str                 # simple name, e.g. "send"
    qualname: str             # e.g. "Session.send" or "outer.inner"
    file: str
    line: int
    cls: str | None           # enclosing class (None = not a method)
    decorators: list[str]     # as written in source, e.g. ["property"]
    returns: str | None       # return annotation as text, None = missing
    is_async: bool
    has_docstring: bool


@dataclass
class ClassInfo:
    name: str
    qualname: str
    file: str
    line: int
    bases: list[str]          # as written, e.g. ["RequestException"]
    decorators: list[str]


@dataclass
class ImportInfo:            # import X [as Y]
    module: str
    asname: str | None
    file: str
    line: int


@dataclass
class FromImportInfo:        # from [.]X import name [as Y]
    module: str | None        # None for "from . import x"
    name: str
    asname: str | None
    level: int                # number of leading dots
    file: str
    line: int


@dataclass
class CallInfo:
    callee: str               # simple name: f() -> "f", obj.f() -> "f"
    caller: str | None        # enclosing function name (None = module level)
    file: str
    line: int


@dataclass
class HandlerInfo:
    types: list[str] | None   # None = bare "except:"
    file: str
    line: int


@dataclass
class RaiseInfo:
    exc: str | None           # "ValueError" for raise ValueError(...)
    file: str
    line: int


@dataclass
class FileFacts:
    """Everything one file contributes."""
    path: str
    tree: ast.Module
    funcs: list[FuncInfo] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    imports: list[ImportInfo] = field(default_factory=list)
    from_imports: list[FromImportInfo] = field(default_factory=list)
    calls: list[CallInfo] = field(default_factory=list)
    handlers: list[HandlerInfo] = field(default_factory=list)
    raises: list[RaiseInfo] = field(default_factory=list)


def _text(node: ast.AST) -> str:
    """Turn an AST node back into source text."""
    try:
        return ast.unparse(node)
    except Exception:
        return "<unknown>"


# ======================================================================
# The visitor: walks one file's tree, remembering where it is (scope)
# ======================================================================

class FactCollector(ast.NodeVisitor):
    """Collect facts from one file.

    ``self.scope`` is the "where am I right now" stack, e.g.
    [("class", "Session"), ("func", "send")] while inside Session.send.
    """

    def __init__(self, facts: FileFacts) -> None:
        self.f = facts
        self.scope: list[tuple[str, str]] = []

    # --- helpers about the current position --------------------------
    def _qual(self, name: str) -> str:
        return ".".join([n for _, n in self.scope] + [name])

    def _current_func(self) -> str | None:
        for kind, name in reversed(self.scope):
            if kind == "func":
                return name
        return None

    def _current_class(self) -> str | None:
        # nearest enclosing class (a helper nested inside a method still
        # belongs to that class – same rule the benchmark uses for S1.6)
        for kind, name in reversed(self.scope):
            if kind == "class":
                return name
        return None

    # --- definitions --------------------------------------------------
    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        body0 = node.body[0] if node.body else None
        self.f.funcs.append(FuncInfo(
            name=node.name,
            qualname=self._qual(node.name),
            file=self.f.path,
            line=node.lineno,
            cls=self._current_class(),
            decorators=[_text(d) for d in node.decorator_list],
            returns=_text(node.returns) if node.returns else None,
            is_async=isinstance(node, ast.AsyncFunctionDef),
            has_docstring=(
                isinstance(body0, ast.Expr)
                and isinstance(body0.value, ast.Constant)
                and isinstance(body0.value.value, str)
            ),
        ))
        self.scope.append(("func", node.name))   # go in
        self.generic_visit(node)                 # visit everything inside
        self.scope.pop()                         # come back out

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.f.classes.append(ClassInfo(
            name=node.name,
            qualname=self._qual(node.name),
            file=self.f.path,
            line=node.lineno,
            bases=[_text(b) for b in node.bases],
            decorators=[_text(d) for d in node.decorator_list],
        ))
        self.scope.append(("class", node.name))
        self.generic_visit(node)
        self.scope.pop()

    # --- imports ------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self.f.imports.append(ImportInfo(a.name, a.asname, self.f.path, node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for a in node.names:
            self.f.from_imports.append(FromImportInfo(
                node.module, a.name, a.asname, node.level or 0,
                self.f.path, node.lineno,
            ))

    # --- calls --------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        fn = node.func
        callee = (fn.id if isinstance(fn, ast.Name)
                  else fn.attr if isinstance(fn, ast.Attribute)
                  else None)
        if callee:
            self.f.calls.append(CallInfo(callee, self._current_func(),
                                         self.f.path, node.lineno))
        self.generic_visit(node)   # calls can contain calls: f(g(x))

    # --- exceptions ---------------------------------------------------
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None:
            types = None
        elif isinstance(node.type, ast.Tuple):
            types = [_text(e) for e in node.type.elts]
        else:
            types = [_text(node.type)]
        self.f.handlers.append(HandlerInfo(types, self.f.path, node.lineno))
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        exc = None
        if node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            exc = _text(target)
        self.f.raises.append(RaiseInfo(exc, self.f.path, node.lineno))
        self.generic_visit(node)


_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "env", ".env", "node_modules",
    ".tox", "dist", "build", ".eggs", ".mypy_cache", ".pytest_cache",
    "site-packages",
})

### ===== Separate function to collect facts from all files in the repo ===== ###

def _is_test_file(path: str, tree: ast.Module) -> bool:
    """Static test-file heuristic: file name, test imports, or test defs."""
    stem = path.rsplit("/", 1)[-1].removesuffix(".py")
    if stem.startswith("test_") or stem.endswith("_test") or stem == "test":
        return True
    for node in ast.iter_child_nodes(tree):          # top level only
        if isinstance(node, ast.Import):
            if any(a.name in ("pytest", "unittest") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in ("pytest", "unittest"):
                return True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                return True
        elif isinstance(node, ast.ClassDef):
            if any("TestCase" in _text(b) for b in node.bases):
                return True
    return False


def collect_facts(repo_path: str) -> dict[str, FileFacts]:
    """Parse every .py file once.  Returns {relative_path: FileFacts}."""
    root = os.path.abspath(repo_path)
    result: dict[str, FileFacts] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in _SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            abs_path = os.path.join(dirpath, fn)
            rel = os.path.relpath(abs_path, root).replace(os.sep, "/")
            try:
                src = Path(abs_path).read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(src, filename=rel)
            except SyntaxError:
                continue
            facts = FileFacts(path=rel, tree=tree)
            FactCollector(facts).visit(tree)
            result[rel] = facts
    return result


class MyRepresentation(RepositoryRepresentation):
    """Your repository representation.

    ``build`` is called once; ``answer`` is called once per question.
    """

    # ------------------------------------------------------------------
    # Build phase – called once, may take as long as needed
    # ------------------------------------------------------------------

    def build(self, repo_path: str) -> None:
        """Construct your representation from the repository at *repo_path*.

        Suggested steps
        ~~~~~~~~~~~~~~~
        1. Walk the directory tree, find all ``.py`` files.
        2. Parse each file with ``ast.parse()``.
        3. Extract facts using ``ast.NodeVisitor``.
        4. Build graph / index structures suited to the question catalogue.
        5. (Optional) Add a semantic layer: embed docstrings, use an LLM to
           annotate modules, build a keyword index, etc.

        You may create any attributes on ``self`` here; they persist for
        the lifetime of the object.
        """
        self._repo_path = repo_path

        # Step 1 (Step 2): parse every file once and collect raw facts.
        self._files: dict[str, FileFacts] = collect_facts(repo_path)

        # Step 2: turn the facts into indexes (lookup tables).
        self._build_definition_index()   # S1
        self._build_import_index()       # S2.1 – S2.4
        self._build_call_graph()         # S3.1 – S3.5
        self._build_class_hierarchy()    # S5
        self._build_import_graph()       # S2.5
        self._build_exception_index()    # S6
        self._build_function_attr_index()  # S7, S8, S9, SE2
        self._test_files = sorted(p for p, f in self._files.items()
                                  if _is_test_file(p, f.tree))   # SE1

    # ------------------------------------------------------------------
    # Index builders (Step 3)
    #
    # Each index is a dict "key → answer", so a query is one dict lookup
    # instead of scanning every fact (what NaiveBaseline does).
    # ------------------------------------------------------------------

    def _build_definition_index(self) -> None:
        # name → files where a function / class with that name is defined
        self._func_files: dict[str, set[str]] = defaultdict(set)
        self._class_files: dict[str, set[str]] = defaultdict(set)
        # file → names defined in it
        self._funcs_in_file: dict[str, set[str]] = defaultdict(set)
        self._classes_in_file: dict[str, set[str]] = defaultdict(set)
        # (file, class) → method names
        self._methods_of: dict[tuple[str, str], set[str]] = defaultdict(set)

        for path, facts in self._files.items():
            for fn in facts.funcs:
                self._func_files[fn.name].add(path)
                self._funcs_in_file[path].add(fn.name)
                if fn.cls is not None:
                    self._methods_of[(path, fn.cls)].add(fn.name)
            for c in facts.classes:
                self._class_files[c.name].add(path)
                self._classes_in_file[path].add(c.name)

    def _build_import_index(self) -> None:
        # `import X [as Y]`            module X → files
        self._import_files: dict[str, set[str]] = defaultdict(set)
        # `from X import ...`          module X → files
        self._from_files: dict[str, set[str]] = defaultdict(set)
        # `from X import N`            (X, N)   → files
        self._from_name_files: dict[tuple[str, str], set[str]] = defaultdict(set)

        for path, facts in self._files.items():
            for imp in facts.imports:
                self._import_files[imp.module].add(path)
            for fi in facts.from_imports:
                # "from .models import x" is stored under "models" (as written,
                # dots dropped) – this matches how the benchmark asks.
                mod = fi.module or ""
                self._from_files[mod].add(path)
                self._from_name_files[(mod, fi.name)].add(path)

    def _build_call_graph(self) -> None:
        """Call graph keyed by *simple function names*.

        A call ``obj.send()`` inside ``def run`` gives the edge run → send.
        Names are not resolved to a specific definition (we can't know the
        type of ``obj`` statically); the benchmark uses the same rule.
        """
        # callee name → every call location  (S3.1)
        self._call_sites: dict[str, set[tuple[str, int]]] = defaultdict(set)
        # callee → callers   (reverse edges, S3.2)
        self._callers_of: dict[str, set[str]] = defaultdict(set)
        # caller → callees, only repo-defined callees   (forward edges, S3.3/S3.4)
        self._callees_of: dict[str, set[str]] = defaultdict(set)
        # (caller, callee) → files containing such a call  (S3.5)
        self._call_pair_files: dict[tuple[str, str], set[str]] = defaultdict(set)

        repo_funcs = self._func_files.keys()      # names defined in the repo

        for path, facts in self._files.items():
            for c in facts.calls:
                self._call_sites[c.callee].add((path, c.line))
                if c.caller is None:              # module-level call: no caller
                    continue
                self._callers_of[c.callee].add(c.caller)
                self._call_pair_files[(c.caller, c.callee)].add(path)
                if c.callee in repo_funcs:
                    self._callees_of[c.caller].add(c.callee)

    def _build_class_hierarchy(self) -> None:
        """S5: two lookups for classes, plus a parent -> children graph.

            _bases_of[(file, cls)]  = ["RequestException", "ValueError"]
            _children_of["Timeout"] = {"ConnectTimeout", "ReadTimeout"}
        """
        self._bases_of: dict[tuple[str, str], list[str]] = {}
        self._children_of: dict[str, set[str]] = defaultdict(set)
        repo_classes = self._class_files.keys()

        for path, facts in self._files.items():
            for c in facts.classes:
                self._bases_of[(path, c.name)] = c.bases
                for base in c.bases:
                    parent = base.split(".")[-1]   # "exceptions.Timeout" -> "Timeout"
                    if parent in repo_classes:
                        self._children_of[parent].add(c.name)

    @staticmethod
    def _module_name(path: str) -> str:
        """"src/requests/api.py" -> "requests.api"; package __init__ -> package."""
        parts = path[:-3].split("/")
        if parts[0] == "src":
            parts = parts[1:]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)

    def _build_import_graph(self) -> None:
        """S2.5: file -> set of repo files it imports.

            _imports_graph["src/requests/api.py"] = {"src/requests/sessions.py"}
        """
        mod_to_file = {self._module_name(p): p for p in self._files}
        self._imports_graph: dict[str, set[str]] = defaultdict(set)

        for path, facts in self._files.items():
            # package this file lives in, used for relative imports
            pkg = self._module_name(path).split(".")
            if not path.endswith("__init__.py"):
                pkg = pkg[:-1]

            targets = [i.module for i in facts.imports]
            for fi in facts.from_imports:
                if fi.level:                        # relative: resolve against package
                    base = pkg[: len(pkg) - (fi.level - 1)]
                    mod = ".".join(base + ([fi.module] if fi.module else []))
                else:                               # `from requests.models import X`
                    mod = fi.module
                # `from . import certs` / `from pkg import submodule` -> the
                # submodule file; otherwise the module named after `from`
                sub = f"{mod}.{fi.name}" if mod else fi.name
                targets.append(sub if sub in mod_to_file else mod)

            for mod in targets:
                target = mod_to_file.get(mod)
                if target is None or target == path:
                    continue
                self._imports_graph[path].add(target)

    def _build_exception_index(self) -> None:
        """S6: exception name -> locations, plus bare excepts.

            _handled_at["ValueError"] = {("src/requests/utils.py", 120), ...}
        """
        self._handled_at: dict[str, set[tuple[str, int]]] = defaultdict(set)
        self._raised_at: dict[str, set[tuple[str, int]]] = defaultdict(set)
        self._bare_excepts: set[tuple[str, int]] = set()

        for path, facts in self._files.items():
            for h in facts.handlers:
                if h.types is None:
                    self._bare_excepts.add((path, h.line))
                else:
                    for t in h.types:
                        self._handled_at[t].add((path, h.line))
            for r in facts.raises:
                if r.exc is not None:
                    self._raised_at[r.exc].add((path, r.line))

        # Custom exceptions: repo classes whose base is a builtin exception
        # or (transitively) another exception class, e.g. ReadTimeout(Timeout).
        import builtins
        known = {n for n, v in vars(builtins).items()
                 if isinstance(v, type) and issubclass(v, BaseException)}
        classes = [c for f in self._files.values() for c in f.classes]
        self._custom_exceptions: set[str] = set()
        changed = True
        while changed:
            changed = False
            for c in classes:
                if c.name in self._custom_exceptions:
                    continue
                if any(b.rsplit(".", 1)[-1] in known or "Error" in b or "Exception" in b
                       for b in c.bases):
                    self._custom_exceptions.add(c.name)
                    known.add(c.name)
                    changed = True

    def _build_function_attr_index(self) -> None:
        """S7/S8/S9/SE2: group function and class names by their attributes.

            _funcs_with_decorator["property"] = {"text", "content", ...}
            _funcs_with_return["str"]         = {"get_full_url", ...}
        """
        self._funcs_with_decorator: dict[str, set[str]] = defaultdict(set)
        self._classes_with_decorator: dict[str, set[str]] = defaultdict(set)
        self._funcs_with_return: dict[str, set[str]] = defaultdict(set)
        self._unannotated_funcs: set[str] = set()
        self._async_funcs: set[str] = set()
        self._undocumented_public: set[str] = set()

        for facts in self._files.values():
            for f in facts.funcs:
                for d in f.decorators:
                    self._funcs_with_decorator[d].add(f.name)
                if f.returns is None:
                    self._unannotated_funcs.add(f.name)
                else:
                    self._funcs_with_return[f.returns].add(f.name)
                if f.is_async:
                    self._async_funcs.add(f.name)
                if not f.has_docstring and not f.name.startswith("_"):
                    self._undocumented_public.add(f.name)
            for c in facts.classes:
                for d in c.decorators:
                    self._classes_with_decorator[d].add(c.name)

    @staticmethod
    def _locations(pairs) -> list[dict]:
        """{(file, line), ...} -> sorted [{"file": ..., "line": ...}, ...]"""
        return [{"file": f, "line": l} for f, l in sorted(pairs)]

    @staticmethod
    def _bfs(graph: dict, start) -> set:
        """Everything reachable from ``start`` (start itself excluded)."""
        seen, queue = set(), deque([start])
        while queue:
            for nxt in graph.get(queue.popleft(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        seen.discard(start)
        return seen

    # ------------------------------------------------------------------
    # Query phase – called once per question, must finish within 10 s
    # ------------------------------------------------------------------

    def answer(
        self,
        question_id: str,
        template_id: str,
        params: dict[str, Any],
        answer_type: str,
    ) -> Any:
        """Dispatch to the per-template handler."""
        _handlers: dict[str, Any] = {
            # ── S1: Definition Location ─────────────────────────────────
            "S1.1":  self._s1_1_function_file,
            "S1.2":  self._s1_2_class_file,
            "S1.4":  self._s1_4_functions_in_file,
            "S1.5":  self._s1_5_classes_in_file,
            "S1.6":  self._s1_6_methods_of_class,
            # ── S2: Import Analysis ─────────────────────────────────────
            "S2.1":  self._s2_1_direct_import,
            "S2.2":  self._s2_2_from_import,
            "S2.3":  self._s2_3_specific_name_import,
            "S2.4":  self._s2_4_import_any_alias,
            "S2.5":  self._s2_5_transitive_imports,     # HARD – transitive
            # ── S3: Call Graph ──────────────────────────────────────────
            "S3.1":  self._s3_1_call_sites,
            "S3.2":  self._s3_2_direct_callers,
            "S3.3":  self._s3_3_direct_callees,
            "S3.4":  self._s3_4_transitive_callees,     # HARD – transitive
            "S3.5":  self._s3_5_call_from_to_files,
            # ── S5: Class Hierarchy ─────────────────────────────────────
            "S5.1":  self._s5_1_direct_bases,
            "S5.2":  self._s5_2_direct_subclasses,
            "S5.3":  self._s5_3_all_descendants,       # HARD – transitive
            # ── S6: Exception Analysis ──────────────────────────────────
            "S6.1":  self._s6_1_handler_locations,
            "S6.2":  self._s6_2_raise_locations,
            "S6.3":  self._s6_3_bare_excepts,
            "S6.5":  self._s6_5_custom_exceptions,
            # ── S7: Decorator Analysis ──────────────────────────────────
            "S7.1":  self._s7_1_decorated_functions,
            "S7.2":  self._s7_2_decorated_classes,
            "S7.4":  self._s7_4_property_methods,
            "S7.5a": self._s7_5a_staticmethods,
            "S7.5b": self._s7_5b_classmethods,
            # ── S8: Type Annotations ────────────────────────────────────
            "S8.1":  self._s8_1_return_type,
            "S8.3":  self._s8_3_unannotated,
            # ── S9: Control Flow ────────────────────────────────────────
            "S9.3":  self._s9_3_async_functions,
            # ── SE1: Test Coverage (statically computed) ─────────────────
            "SE1":   self._se1_test_files,
            # ── SE2: Documentation Quality (statically computed) ─────────
            "SE2":   self._se2_missing_docstrings,
        }
        handler = _handlers.get(template_id)
        if handler is None:
            return None     # unknown template – skip
        try:
            return handler(params)
        except NotImplementedError:
            return None     # not yet implemented – skip

    # ==================================================================
    # Per-template handlers
    # Each method receives the ``params`` dict for that question instance.
    # See docs/question_types.md for params keys and expected return shapes.
    # ==================================================================

    # ── S1: Definition Location ─────────────────────────────────────────

    def _s1_1_function_file(self, params: dict) -> str | None:
        """Return the file path where function ``params["func"]`` is defined.

        Returns a single ``str`` (repo-relative path) or ``None``.
        """
        files = self._func_files.get(params["func"])
        return min(files) if files else None   # benchmark only asks unique names

    def _s1_2_class_file(self, params: dict) -> str | None:
        """Return the file path where class ``params["cls"]`` is defined."""
        files = self._class_files.get(params["cls"])
        return min(files) if files else None

    def _s1_4_functions_in_file(self, params: dict) -> list[str]:
        """Return sorted list of all function names defined in ``params["file"]``."""
        return sorted(self._funcs_in_file.get(params["file"], ()))

    def _s1_5_classes_in_file(self, params: dict) -> list[str]:
        """Return sorted list of all class names defined in ``params["file"]``."""
        return sorted(self._classes_in_file.get(params["file"], ()))

    def _s1_6_methods_of_class(self, params: dict) -> list[str]:
        """Return sorted list of method names in class ``params["cls"]``
        (as defined in file ``params["file"]``).
        """
        return sorted(self._methods_of.get((params["file"], params["cls"]), ()))

    # ── S2: Import Analysis ─────────────────────────────────────────────

    def _s2_1_direct_import(self, params: dict) -> list[str]:
        """Files using ``import {module}`` (not ``from X import``).

        params: {"module": str}
        Returns sorted list of file paths.
        """
        return sorted(self._import_files.get(params["module"], ()))

    def _s2_5_transitive_imports(self, params: dict) -> list[str]:
        """Repo files reachable from ``{file}`` in the import graph.

        params: {"file": str}
        """
        return sorted(self._bfs(self._imports_graph, params["file"]))

    def _s2_2_from_import(self, params: dict) -> list[str]:
        """Files using ``from {module} import ...``.

        params: {"module": str}
        """
        return sorted(self._from_files.get(params["module"], ()))

    def _s2_3_specific_name_import(self, params: dict) -> list[str]:
        """Files importing ``{name}`` from ``{module}``.

        params: {"module": str, "name": str}
        """
        key = (params["module"], params["name"])
        return sorted(self._from_name_files.get(key, ()))

    def _s2_4_import_any_alias(self, params: dict) -> list[str]:
        """Files that import ``{module}`` under any alias.

        params: {"module": str}
        """
        # `import numpy as np` is stored under "numpy", so the alias is
        # already irrelevant for the lookup.
        return sorted(self._import_files.get(params["module"], ()))

    # ── S3: Call Graph ──────────────────────────────────────────────────

    def _s3_1_call_sites(self, params: dict) -> list[dict]:
        """All locations where ``{func}`` is called.

        params: {"func": str}
        Returns sorted list of {"file": str, "line": int}.
        """
        sites = sorted(self._call_sites.get(params["func"], ()))
        return [{"file": f, "line": line} for f, line in sites]

    def _s3_2_direct_callers(self, params: dict) -> list[str]:
        """Functions that contain a direct call to ``{func}``.

        params: {"func": str}
        Returns sorted list of function names.
        """
        return sorted(self._callers_of.get(params["func"], ()))

    def _s3_3_direct_callees(self, params: dict) -> list[str]:
        """Repo-defined functions that ``{func}`` directly calls.

        params: {"func": str}
        Returns sorted list of function names.
        """
        return sorted(self._callees_of.get(params["func"], ()))

    def _s3_4_transitive_callees(self, params: dict) -> list[str]:
        """Repo-defined functions reachable from ``{func}`` at any depth.

        BFS over the forward call graph; ``seen`` stops infinite loops on
        recursion / cycles.  The start function itself is not reported.
        """
        start = params["func"]
        seen: set[str] = set()
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for nxt in self._callees_of.get(current, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        seen.discard(start)
        return sorted(seen)

    def _s3_5_call_from_to_files(self, params: dict) -> list[str]:
        """Files containing an explicit call from ``{caller}`` to ``{callee}``.

        params: {"caller": str, "callee": str}
        Returns sorted list of file paths.
        """
        key = (params["caller"], params["callee"])
        return sorted(self._call_pair_files.get(key, ()))

    # ── S5: Class Hierarchy ─────────────────────────────────────────────

    def _s5_1_direct_bases(self, params: dict) -> list[str]:
        """Base classes of ``{cls}`` as written in source.

        params: {"cls": str, "file": str}
        Returns sorted list of base-class name strings.
        """
        return sorted(self._bases_of.get((params["file"], params["cls"]), []))

    def _s5_2_direct_subclasses(self, params: dict) -> list[str]:
        """Classes that directly inherit from ``{cls}``.

        params: {"cls": str}
        Returns sorted list of class names.
        """
        return sorted(self._children_of.get(params["cls"], ()))

    def _s5_3_all_descendants(self, params: dict) -> list[str]:
        """All classes that inherit from ``{cls}`` at any depth (transitive closure).

        params: {"cls": str}
        Returns sorted list of class names.

        HINT: build a directed graph in build() and run BFS/DFS here.
        """
        return sorted(self._bfs(self._children_of, params["cls"]))

    # ── S6: Exception Analysis ──────────────────────────────────────────

    def _s6_1_handler_locations(self, params: dict) -> list[dict]:
        """All ``except {exc}`` locations.

        params: {"exc": str}
        Returns sorted list of {"file": str, "line": int}.
        """
        return self._locations(self._handled_at.get(params["exc"], ()))

    def _s6_2_raise_locations(self, params: dict) -> list[dict]:
        """All ``raise {exc}(...)`` locations.

        params: {"exc": str}
        Returns sorted list of {"file": str, "line": int}.
        """
        return self._locations(self._raised_at.get(params["exc"], ()))

    def _s6_3_bare_excepts(self, params: dict) -> list[dict]:
        """All bare ``except:`` clauses.

        Returns sorted list of {"file": str, "line": int}.
        """
        return self._locations(self._bare_excepts)

    def _s6_5_custom_exceptions(self, params: dict) -> list[str]:
        """Classes that inherit from an exception base class.

        Returns sorted list of class names.
        """
        return sorted(self._custom_exceptions)

    # ── S7: Decorator Analysis ──────────────────────────────────────────

    def _s7_1_decorated_functions(self, params: dict) -> list[str]:
        """Functions/methods decorated with ``{decorator}``.

        params: {"decorator": str}
        Returns sorted list of function names.
        """
        return sorted(self._funcs_with_decorator.get(params["decorator"], ()))

    def _s7_2_decorated_classes(self, params: dict) -> list[str]:
        """Classes decorated with ``{decorator}``.

        params: {"decorator": str}
        Returns sorted list of class names.
        """
        return sorted(self._classes_with_decorator.get(params["decorator"], ()))

    def _s7_4_property_methods(self, params: dict) -> list[str]:
        """All ``@property`` methods.  Returns sorted list of names."""
        return sorted(self._funcs_with_decorator.get("property", ()))

    def _s7_5a_staticmethods(self, params: dict) -> list[str]:
        """All ``@staticmethod`` methods.  Returns sorted list of names."""
        return sorted(self._funcs_with_decorator.get("staticmethod", ()))

    def _s7_5b_classmethods(self, params: dict) -> list[str]:
        """All ``@classmethod`` methods.  Returns sorted list of names."""
        return sorted(self._funcs_with_decorator.get("classmethod", ()))

    # ── S8: Type Annotations ────────────────────────────────────────────

    def _s8_1_return_type(self, params: dict) -> list[str]:
        """Functions with return type annotation ``{return_type}``.

        params: {"return_type": str}
        Returns sorted list of function names.
        """
        return sorted(self._funcs_with_return.get(params["return_type"], ()))

    def _s8_3_unannotated(self, params: dict) -> list[str]:
        """Functions with no return-type annotation.

        Returns sorted list of function names.
        """
        return sorted(self._unannotated_funcs)

    # ── S9: Control Flow ────────────────────────────────────────────────

    def _s9_3_async_functions(self, params: dict) -> list[str]:
        """All async functions/methods.  Returns sorted list of names."""
        return sorted(self._async_funcs)

    # ── SE1: Test Coverage ──────────────────────────────────────────────

    def _se1_test_files(self, params: dict) -> list[str]:
        """All test files in the repository.

        Returns sorted list of repo-relative file paths.

        HINT: classify by file-name pattern (test_*.py / *_test.py),
        top-level ``import pytest`` / ``import unittest``, or the presence
        of ``test_`` functions / ``TestCase`` subclasses at module level.
        """
        return list(self._test_files)

    # ── SE2: Documentation Quality ──────────────────────────────────────

    def _se2_missing_docstrings(self, params: dict) -> list[str]:
        """Public functions and methods missing a docstring.

        "Public" means the name does not start with ``_``.
        Returns sorted list of function names (simple names, not qualified).

        HINT: check whether the first statement in each function body is a
        string literal (``ast.Expr`` containing ``ast.Constant(str)``).
        """
        return sorted(self._undocumented_public)
