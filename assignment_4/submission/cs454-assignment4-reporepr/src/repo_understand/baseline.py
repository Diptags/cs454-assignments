"""NaiveBaseline – a reference implementation you are expected to surpass.

This baseline correctly answers all *structural* benchmark questions by
storing flat lists of AST-extracted facts and scanning them linearly at
query time.  It is intentionally NOT a graph: it cannot answer transitive
questions (S5.3) efficiently, it cannot answer any semantic questions
(SE*), and it would be very slow on large repositories because every query
is an O(n) scan with no index.

Read this file to understand:
  - what facts can be extracted with Python's built-in ``ast`` module
  - what each structural template expects as an answer
  - the gap between "flat facts" and "structured graph representation"

DO NOT submit this file as your solution.
"""

from __future__ import annotations

import ast
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .representation import RepositoryRepresentation

# ---------------------------------------------------------------------------
# Fact dataclasses (minimal, self-contained)
# ---------------------------------------------------------------------------

@dataclass
class _FuncDef:
    name: str
    file: str
    line: int
    class_name: str | None        # None = top-level function
    decorators: list[str]
    is_async: bool
    returns: str | None           # return annotation as string, or None
    has_docstring: bool = False   # True if first body statement is a string literal


@dataclass
class _ClassDef:
    name: str
    file: str
    line: int
    bases: list[str]              # base class names as written in source
    decorators: list[str]


@dataclass
class _Import:
    module: str
    asname: str | None
    file: str
    line: int


@dataclass
class _FromImport:
    module: str
    name: str                     # the imported name
    asname: str | None
    file: str
    line: int
    level: int                    # number of leading dots (relative import)


@dataclass
class _Call:
    callee: str                   # simple function/method name
    caller_func: str | None       # enclosing function (None = module level)
    caller_class: str | None      # enclosing class
    file: str
    line: int


@dataclass
class _Handler:
    exc_type: str | list[str] | None  # None = bare except:
    file: str
    line: int
    handler_func: str | None


@dataclass
class _Raise:
    exc_type: str | None
    file: str
    line: int


_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "env", ".env",
    "node_modules", ".tox", "dist", "build", ".eggs", ".mypy_cache",
    ".pytest_cache", "site-packages",
})


def _is_test_file(filename: str, tree: ast.Module) -> bool:
    """Heuristically classify a file as a test file."""
    stem = filename.removesuffix(".py")
    if stem.startswith("test_") or stem.endswith("_test") or stem == "test":
        return True
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            if any(a.name in ("pytest", "unittest") for a in node.names):
                return True
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in ("pytest", "unittest"):
                return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                return True
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if "TestCase" in ast.unparse(base):
                    return True
    return False


# ---------------------------------------------------------------------------
# AST visitor
# ---------------------------------------------------------------------------

class _Visitor(ast.NodeVisitor):
    def __init__(self, rel_path: str) -> None:
        self.file = rel_path
        self.funcs: list[_FuncDef] = []
        self.classes: list[_ClassDef] = []
        self.imports: list[_Import] = []
        self.from_imports: list[_FromImport] = []
        self.calls: list[_Call] = []
        self.handlers: list[_Handler] = []
        self.raises: list[_Raise] = []
        self._func_stack: list[str] = []
        self._cls_stack: list[str] = []

    def _unparse(self, node: ast.expr) -> str:
        try:
            return ast.unparse(node)
        except Exception:
            return "<unknown>"

    def _handle_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        decs = [self._unparse(d) for d in node.decorator_list]
        cls = self._cls_stack[-1] if self._cls_stack else None
        has_docstring = (
            bool(node.body)
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        )
        self.funcs.append(_FuncDef(
            name=node.name, file=self.file, line=node.lineno,
            class_name=cls, decorators=decs,
            is_async=isinstance(node, ast.AsyncFunctionDef),
            returns=self._unparse(node.returns) if node.returns else None,
            has_docstring=has_docstring,
        ))
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    visit_FunctionDef = _handle_func         # type: ignore[assignment]
    visit_AsyncFunctionDef = _handle_func    # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        decs = [self._unparse(d) for d in node.decorator_list]
        bases = [self._unparse(b) for b in node.bases]
        self.classes.append(_ClassDef(
            name=node.name, file=self.file, line=node.lineno,
            bases=bases, decorators=decs,
        ))
        self._cls_stack.append(node.name)
        self.generic_visit(node)
        self._cls_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self.imports.append(_Import(module=a.name, asname=a.asname,
                                        file=self.file, line=node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for a in node.names:
            self.from_imports.append(_FromImport(
                module=mod, name=a.name, asname=a.asname,
                file=self.file, line=node.lineno, level=node.level or 0,
            ))

    def visit_Call(self, node: ast.Call) -> None:
        callee: str | None = None
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        elif isinstance(node.func, ast.Attribute):
            callee = node.func.attr
        if callee:
            self.calls.append(_Call(
                callee=callee,
                caller_func=self._func_stack[-1] if self._func_stack else None,
                caller_class=self._cls_stack[-1] if self._cls_stack else None,
                file=self.file, line=node.lineno,
            ))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None:
            exc: str | list[str] | None = None
        elif isinstance(node.type, ast.Tuple):
            exc = [self._unparse(e) for e in node.type.elts]
        else:
            exc = self._unparse(node.type)
        self.handlers.append(_Handler(
            exc_type=exc, file=self.file, line=node.lineno,
            handler_func=self._func_stack[-1] if self._func_stack else None,
        ))
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        exc_type: str | None = None
        if node.exc is not None:
            n = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            exc_type = self._unparse(n)
        self.raises.append(_Raise(exc_type=exc_type, file=self.file, line=node.lineno))
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Naive baseline
# ---------------------------------------------------------------------------

class NaiveBaseline(RepositoryRepresentation):
    """Correct but flat: stores raw AST facts and scans them at query time.

    Limitations compared to a proper graph representation:
    - No graph structure → cannot answer transitive queries (S5.3) easily
    - No semantic layer → returns None for all SE* questions
    - O(n) scan per query → would be slow on very large repos
    """

    def build(self, repo_path: str) -> None:
        self._root = os.path.abspath(repo_path)
        self._funcs: list[_FuncDef] = []
        self._classes: list[_ClassDef] = []
        self._imports: list[_Import] = []
        self._from_imports: list[_FromImport] = []
        self._calls: list[_Call] = []
        self._handlers: list[_Handler] = []
        self._raises: list[_Raise] = []
        self._test_files: list[str] = []

        for dirpath, dirnames, filenames in os.walk(self._root):
            dirnames[:] = [d for d in dirnames
                           if d not in _SKIP_DIRS and not d.startswith(".")]
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                abs_path = os.path.join(dirpath, fn)
                rel = os.path.relpath(abs_path, self._root)
                try:
                    src = Path(abs_path).read_text(encoding="utf-8", errors="replace")
                    tree = ast.parse(src, filename=rel)
                except SyntaxError:
                    continue
                v = _Visitor(rel)
                v.visit(tree)
                self._funcs.extend(v.funcs)
                self._classes.extend(v.classes)
                self._imports.extend(v.imports)
                self._from_imports.extend(v.from_imports)
                self._calls.extend(v.calls)
                self._handlers.extend(v.handlers)
                self._raises.extend(v.raises)
                if _is_test_file(fn, tree):
                    self._test_files.append(rel)

        self._test_files.sort()

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def answer(self, question_id: str, template_id: str,
               params: dict[str, Any], answer_type: str) -> Any:
        _dispatch = {
            # S1 – Definition Location
            "S1.1": self._s1_1,
            "S1.2": self._s1_2,
            "S1.4": self._s1_4,
            "S1.5": self._s1_5,
            "S1.6": self._s1_6,
            # S2 – Import Analysis
            "S2.1": self._s2_1,
            "S2.2": self._s2_2,
            "S2.3": self._s2_3,
            "S2.4": self._s2_4,
            # S3 – Call Graph
            "S3.1": self._s3_1,
            "S3.2": self._s3_2,
            "S3.3": self._s3_3,
            "S3.5": self._s3_5,
            # S5 – Class Hierarchy
            "S5.1": self._s5_1,
            "S5.2": self._s5_2,
            "S5.3": self._s5_3,   # ← transitive; naive impl may be slow/wrong
            # S6 – Exception Analysis
            "S6.1": self._s6_1,
            "S6.2": self._s6_2,
            "S6.3": self._s6_3,
            "S6.5": self._s6_5,
            # S7 – Decorators
            "S7.1":  self._s7_1,
            "S7.2":  self._s7_2,
            "S7.4":  self._s7_4,
            "S7.5a": self._s7_5a,
            "S7.5b": self._s7_5b,
            # S8 – Type annotations
            "S8.1": self._s8_1,
            "S8.3": self._s8_3,
            # S9 – Control flow
            "S9.3": self._s9_3,
            # SE* – Statically-computable semantic questions
            "SE1": self._se1,
            "SE2": self._se2,
        }
        fn = _dispatch.get(template_id)
        return fn(params) if fn else None

    # ------------------------------------------------------------------
    # S1 – Definition Location
    # ------------------------------------------------------------------

    def _s1_1(self, p: dict) -> str | None:
        """In which file is function {func} defined?"""
        matches = [f.file for f in self._funcs if f.name == p["func"]]
        return matches[0] if len(matches) == 1 else (matches[0] if matches else None)

    def _s1_2(self, p: dict) -> str | None:
        """In which file is class {cls} defined?"""
        matches = [c.file for c in self._classes if c.name == p["cls"]]
        return matches[0] if matches else None

    def _s1_4(self, p: dict) -> list[str]:
        """List all functions defined in file {file}."""
        return sorted({f.name for f in self._funcs if f.file == p["file"]})

    def _s1_5(self, p: dict) -> list[str]:
        """List all classes defined in file {file}."""
        return sorted({c.name for c in self._classes if c.file == p["file"]})

    def _s1_6(self, p: dict) -> list[str]:
        """List all methods of class {cls} (in {file})."""
        return sorted({f.name for f in self._funcs
                       if f.class_name == p["cls"] and f.file == p["file"]})

    # ------------------------------------------------------------------
    # S2 – Import Analysis
    # ------------------------------------------------------------------

    def _s2_1(self, p: dict) -> list[str]:
        """Files using `import {module}`."""
        return sorted({i.file for i in self._imports if i.module == p["module"]})

    def _s2_2(self, p: dict) -> list[str]:
        """Files using `from {module} import ...`."""
        return sorted({i.file for i in self._from_imports if i.module == p["module"]})

    def _s2_3(self, p: dict) -> list[str]:
        """Files importing {name} from {module}."""
        return sorted({
            i.file for i in self._from_imports
            if i.module == p["module"] and i.name == p["name"]
        })

    def _s2_4(self, p: dict) -> list[str]:
        """Files importing {module} under any alias."""
        return sorted({i.file for i in self._imports if i.module == p["module"]})

    # ------------------------------------------------------------------
    # S3 – Call Graph
    # ------------------------------------------------------------------

    def _s3_1(self, p: dict) -> list[dict]:
        """All locations where {func} is called."""
        locs = [{"file": c.file, "line": c.line}
                for c in self._calls if c.callee == p["func"]]
        return sorted(locs, key=lambda x: (x["file"], x["line"]))

    def _s3_2(self, p: dict) -> list[str]:
        """Functions that directly call {func}."""
        return sorted({
            c.caller_func for c in self._calls
            if c.callee == p["func"] and c.caller_func is not None
        })

    def _s3_3(self, p: dict) -> list[str]:
        """Repo-defined functions that {func} directly calls."""
        known = {f.name for f in self._funcs}
        return sorted({
            c.callee for c in self._calls
            if c.caller_func == p["func"] and c.callee in known
        })

    def _s3_5(self, p: dict) -> list[str]:
        """Files with a call from {caller} to {callee}."""
        return sorted({
            c.file for c in self._calls
            if c.caller_func == p["caller"] and c.callee == p["callee"]
        })

    # ------------------------------------------------------------------
    # S5 – Class Hierarchy
    # ------------------------------------------------------------------

    def _s5_1(self, p: dict) -> list[str]:
        """Direct base classes of {cls}."""
        for c in self._classes:
            if c.name == p["cls"] and c.file == p.get("file", c.file):
                return sorted(c.bases)
        return []

    def _s5_2(self, p: dict) -> list[str]:
        """Direct subclasses of {cls}."""
        parent = p["cls"]
        return sorted({
            c.name for c in self._classes
            if any(b == parent or b.endswith("." + parent) for b in c.bases)
        })

    def _s5_3(self, p: dict) -> list[str]:
        """All descendants of {cls} (transitive).

        NOTE: The baseline does BFS over the flat class list.
        This is O(classes²) and produces correct results only when
        base-class names are unambiguous simple names.
        A proper graph representation handles this more efficiently
        and handles qualified names (e.g. ``module.Base``) correctly.
        """
        known = {c.name: c for c in self._classes}
        child_to_parents: dict[str, set[str]] = defaultdict(set)
        for c in self._classes:
            for base in c.bases:
                simple = base.split(".")[-1]
                if simple in known:
                    child_to_parents[c.name].add(simple)

        # BFS from root outward
        descendants: set[str] = set()
        queue = [p["cls"]]
        while queue:
            current = queue.pop()
            for name in known:
                if current in child_to_parents.get(name, set()) and name not in descendants:
                    descendants.add(name)
                    queue.append(name)
        return sorted(descendants)

    # ------------------------------------------------------------------
    # S6 – Exception Analysis
    # ------------------------------------------------------------------

    def _s6_1(self, p: dict) -> list[dict]:
        """All locations where exception {exc} is handled."""
        target = p["exc"]
        locs = []
        for h in self._handlers:
            types: list[str] = []
            if isinstance(h.exc_type, list):
                types = h.exc_type
            elif isinstance(h.exc_type, str):
                types = [h.exc_type]
            if target in types:
                locs.append({"file": h.file, "line": h.line})
        return sorted(locs, key=lambda x: (x["file"], x["line"]))

    def _s6_2(self, p: dict) -> list[dict]:
        """All locations where exception {exc} is raised."""
        target = p["exc"]
        locs = [{"file": r.file, "line": r.line}
                for r in self._raises if r.exc_type == target]
        return sorted(locs, key=lambda x: (x["file"], x["line"]))

    def _s6_3(self, _p: dict) -> list[dict]:
        """All bare except: clauses."""
        locs = [{"file": h.file, "line": h.line}
                for h in self._handlers if h.exc_type is None]
        return sorted(locs, key=lambda x: (x["file"], x["line"]))

    def _s6_5(self, _p: dict) -> list[str]:
        """Custom exception classes."""
        exc_keywords = {"Exception", "BaseException", "Error"}
        return sorted({
            c.name for c in self._classes
            if any("Error" in b or "Exception" in b or b.split(".")[-1] in exc_keywords
                   for b in c.bases)
        })

    # ------------------------------------------------------------------
    # S7 – Decorator Analysis
    # ------------------------------------------------------------------

    def _s7_1(self, p: dict) -> list[str]:
        """Functions decorated with {decorator}."""
        d = p["decorator"]
        return sorted({f.name for f in self._funcs if d in f.decorators})

    def _s7_2(self, p: dict) -> list[str]:
        """Classes decorated with {decorator}."""
        d = p["decorator"]
        return sorted({c.name for c in self._classes if d in c.decorators})

    def _s7_4(self, _p: dict) -> list[str]:
        """All @property methods."""
        return sorted({f.name for f in self._funcs if "property" in f.decorators})

    def _s7_5a(self, _p: dict) -> list[str]:
        """All @staticmethod methods."""
        return sorted({f.name for f in self._funcs if "staticmethod" in f.decorators})

    def _s7_5b(self, _p: dict) -> list[str]:
        """All @classmethod methods."""
        return sorted({f.name for f in self._funcs if "classmethod" in f.decorators})

    # ------------------------------------------------------------------
    # S8 – Type Annotations
    # ------------------------------------------------------------------

    def _s8_1(self, p: dict) -> list[str]:
        """Functions with return type {return_type}."""
        return sorted({f.name for f in self._funcs if f.returns == p["return_type"]})

    def _s8_3(self, _p: dict) -> list[str]:
        """Functions with no return-type annotation."""
        return sorted({f.name for f in self._funcs if f.returns is None})

    # ------------------------------------------------------------------
    # S9 – Control Flow
    # ------------------------------------------------------------------

    def _s9_3(self, _p: dict) -> list[str]:
        """All async functions."""
        return sorted({f.name for f in self._funcs if f.is_async})

    # ------------------------------------------------------------------
    # SE2.1 / SE3.1 – Statically computable "semantic" questions
    # ------------------------------------------------------------------

    def _se1(self, _p: dict) -> list[str]:
        """SE1 – All test files detected by static heuristics."""
        return list(self._test_files)

    def _se2(self, _p: dict) -> list[str]:
        """SE2 – Public functions/methods missing a docstring."""
        return sorted({
            f.name for f in self._funcs
            if not f.has_docstring and not f.name.startswith("_")
        })
