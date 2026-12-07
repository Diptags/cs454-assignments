# Benchmark Question Catalogue

## CS454 AI-Based Software Engineering
### Assignment 4: Repository Understanding

This document describes every question template used in the benchmark.
Questions are generated **automatically** from the target repository.
Your implementation must be able to answer them by querying the representation
you build — not by re-parsing the source files at query time.

---

## Answer Format

Your implementation must produce an `answers.json` file:

```json
{
  "S1.1_parse_args": "src/cli.py",
  "S2.1_os":         ["src/main.py", "src/util.py"],
  "S3.1_connect":    [{"file": "src/db.py", "line": 42}, {"file": "src/pool.py", "line": 7}],
  "S6.3_":           [{"file": "src/util.py", "line": 18}]
}
```

Each key is the `question_id` from the benchmark.
The value shape depends on the question's **answer type**:

| Answer Type | Shape | Example |
|---|---|---|
| `single_file` | `"rel/path.py"` | `"src/parser.py"` |
| `file_list` | `["rel/path.py", ...]` sorted | `["src/a.py", "src/b.py"]` |
| `string_list` | `["name", ...]` sorted | `["foo", "bar"]` |
| `location_list` | `[{"file":"...", "line":N}, ...]` sorted | see above |
| `boolean` | `true` or `false` | `true` |
| `integer` | `N` | `5` |

**Sorting:** always sort lists lexicographically.
For `location_list`, sort by `file` then `line`.
Omitting a question is allowed (you score 0 on it).

---

## Evaluation Metrics

- **Exact Match (EM)** – 1 if your answer equals ground truth exactly, 0 otherwise.  
- **F1 (set-based)** – for list answers, measures token-level overlap between your set and the ground-truth set.  
  - `F1 = 2 · Precision · Recall / (Precision + Recall)`  
  - Precision = fraction of your answers that are correct.  
  - Recall = fraction of ground-truth items you found.  
- **Final score** = macro-average F1/EM across all questions.

---

## Structural Questions

Structural questions are derived entirely from the **static structure** of Python source files using the `ast` module.
A correct representation must capture precise, parser-level facts.
Approximations (e.g., regex-based extraction) will fail on edge cases.

### S1 — Definition Location

Questions about where functions and classes are declared.

---

#### S1.1 — Function definition file

> In which file is function `{func}` defined?

**Answer type:** `single_file`  
**Difficulty:** Easy  
**Example:**
```
Q: In which file is function `parse_args` defined?
A: "src/cli.py"
```
**Notes:** Only generated for functions with unique names across the repository.

---

#### S1.2 — Class definition file

> In which file is class `{cls}` defined?

**Answer type:** `single_file`  
**Difficulty:** Easy  
**Notes:** Only generated for classes with unique names.

---

#### S1.4 — Functions in a file

> List all functions (including methods) defined in file `{file}`

**Answer type:** `string_list`  
**Difficulty:** Easy  
**Notes:** Includes both top-level functions and class methods.
Inner/nested functions also count.

---

#### S1.5 — Classes in a file

> List all classes defined in file `{file}`

**Answer type:** `string_list`  
**Difficulty:** Easy

---

#### S1.6 — Methods of a class

> List all methods defined in class `{cls}` (in file `{file}`)

**Answer type:** `string_list`  
**Difficulty:** Easy  
**Notes:** Includes `__init__`, `__str__`, etc.

---

### S2 — Import Analysis

Questions about what a file imports and how.

---

#### S2.1 — Direct import

> Find all files that directly import module `{module}` using `import {module}`

**Answer type:** `file_list`  
**Difficulty:** Easy  
**Example:**
```
Q: Find all files that directly import module `os`
A: ["src/main.py", "src/util.py"]
```
**Notes:** Only counts `import X` statements, not `from X import Y`.

---

#### S2.2 — From-import

> Find all files that use `from {module} import ...`

**Answer type:** `file_list`  
**Difficulty:** Easy  
**Notes:** Any `from {module} import ...` counts, regardless of the name imported.

---

#### S2.3 — Specific name import

> Find all files that import `{name}` from `{module}`

**Answer type:** `file_list`  
**Difficulty:** Easy  
**Example:**
```
Q: Find all files that import `Path` from `pathlib`
A: ["src/io.py", "src/main.py"]
```

---

#### S2.4 — Module usage under any alias

> Find all files that import module `{module}` (including under an alias)

**Answer type:** `file_list`  
**Difficulty:** Easy  
**Notes:** `import numpy as np` still counts for module `numpy`.

---

#### S2.5 — Transitive import closure  *(Hard)*

> Find all repository files transitively imported by `{file}`
> (directly or through files it imports, following the import graph within the repository)

**Answer type:** `file_list`  
**Difficulty:** Hard  
**Example:**
```
Q: Find all repository files transitively imported by `requests/__init__.py`
A: ["requests/adapters.py", "requests/auth.py", "requests/models.py", ...]
```
**Notes:** Follows both `import X` and `from X import Y` statements.
Only repository files count — standard-library and third-party modules are excluded.
Relative imports (e.g. `from .auth import …`) are resolved against the importing
file's package.
Requires building an **import graph** and running BFS/DFS from the query file.
S2.1–S2.4 only capture direct imports; this question tests transitive reachability.

---

### S3 — Call Graph

Questions about which functions call which other functions.

> **Scope:** Only *explicit*, *syntactically visible* calls are considered.
> Dynamic dispatch, `getattr`, `eval`, and similar cannot be detected statically
> and are **out of scope** for this benchmark.

---

#### S3.1 — All call sites of a function

> Find all locations (file + line number) where function `{func}` is called

**Answer type:** `location_list`  
**Difficulty:** Medium  
**Example:**
```
Q: Find all locations where function `connect` is called
A: [{"file": "src/db.py", "line": 42}, {"file": "src/pool.py", "line": 7}]
```
**Notes:** Counts every call expression (`f()`, `obj.f()`, `module.f()`).
The line number is the line of the call expression itself.

---

#### S3.2 — Direct callers of a function

> Find all functions that contain a direct call to `{func}` (direct callers)

**Answer type:** `string_list`  
**Difficulty:** Medium  
**Notes:** A function F is a caller of G if F's body contains at least one call to G.
Only functions defined in the repository are reported as callers.

---

#### S3.3 — Direct callees of a function

> Find all repository-defined functions that `{func}` calls directly

**Answer type:** `string_list`  
**Difficulty:** Medium  
**Notes:** Only functions *defined in the repository* appear in the answer —
calls to standard-library or third-party functions are excluded.

---

#### S3.4 — Transitive callees of a function  *(Hard)*

> Find all repository-defined functions transitively called by `{func}`
> (directly or through other functions, at any depth)

**Answer type:** `string_list`  
**Difficulty:** Hard  
**Example:**
```
Q: Find all functions transitively called by `send_request`
A: ["build_headers", "encode_params", "prepare_body", "resolve_redirects", ...]
```
**Notes:** Both direct and indirect callees at all depths are included.
Only repository-defined functions count.
Recursive cycles are allowed; a visited set prevents infinite loops.
Requires building a **directed call graph** and running BFS/DFS from the query function.
S3.3 only captures the direct callees; this question tests transitive reachability.

---

#### S3.5 — Call-from-to file membership

> Find all files that contain an explicit call from function `{caller}` to function `{callee}`

**Answer type:** `file_list`  
**Difficulty:** Medium  
**Example:**
```
Q: Find all files containing an explicit call from function `run` to function `connect`
A: ["src/main.py"]
```
**Notes:** This is the most direct test of having a queryable call graph.

---

### S5 — Class Hierarchy

Questions about inheritance relationships.

---

#### S5.1 — Direct base classes

> What base classes does `{cls}` explicitly inherit from?
> List them as they appear in the class definition.

**Answer type:** `string_list`  
**Difficulty:** Easy  
**Example:**
```
Q: What base classes does `HTTPHandler` explicitly inherit from?
A: ["BaseHandler", "Mixin"]
```
**Notes:** Report names exactly as written in source, including qualified names
like `http.server.BaseHTTPRequestHandler`.

---

#### S5.2 — Direct subclasses

> Find all classes that directly inherit from `{cls}`
> (i.e., `{cls}` appears in their `class` declaration's base list)

**Answer type:** `string_list`  
**Difficulty:** Easy  
**Notes:** Only direct subclasses — not grandchildren.

---

#### S5.3 — Transitive descendants  *(Hard)*

> Find all classes that are descendants of `{cls}` at any depth
> (direct and indirect subclasses, considering only classes defined in this repository)

**Answer type:** `string_list`  
**Difficulty:** Hard  
**Notes:** Requires computing the transitive closure of the inheritance graph.
Only classes *defined in the repository* are considered.

---

### S6 — Exception Analysis

Questions about exception handling and raising.

---

#### S6.1 — Exception handler locations

> Find all locations where exception `{exc}` is handled
> (appears in an `except {exc}` clause)

**Answer type:** `location_list`  
**Difficulty:** Medium  
**Notes:** The reported line is the line of the `except` keyword.
A multi-exception handler `except (A, B):` counts for both A and B.

---

#### S6.2 — Exception raise locations

> Find all locations where exception `{exc}` is raised

**Answer type:** `location_list`  
**Difficulty:** Medium  
**Notes:** Includes `raise ExcType()`, `raise ExcType`, and `raise ExcType(msg)`.
The reported line is the line of the `raise` keyword.

---

#### S6.3 — Bare except clauses

> Find all bare `except:` clauses (handlers that catch any exception without naming a type)

**Answer type:** `location_list`  
**Difficulty:** Easy

---

#### S6.5 — Custom exception classes

> Find all custom exception classes defined in the repository
> (classes that inherit from `Exception`, `BaseException`, or another exception type)

**Answer type:** `string_list`  
**Difficulty:** Medium

---

### S7 — Decorator Analysis

Questions about the use of decorators.

---

#### S7.1 — Functions with a specific decorator

> Find all functions or methods decorated with `{decorator}`

**Answer type:** `string_list`  
**Difficulty:** Medium  
**Example:**
```
Q: Find all functions decorated with `staticmethod`
A: ["from_string", "create_default"]
```
**Notes:** The decorator is matched by its syntactic appearance in source,
including arguments (`@pytest.mark.parametrize` is distinct from `@pytest.mark.skip`).

---

#### S7.2 — Classes with a specific decorator

> Find all classes decorated with `{decorator}`

**Answer type:** `string_list`  
**Difficulty:** Medium

---

#### S7.4 — Property methods

> Find all methods decorated with `@property` in the repository

**Answer type:** `string_list`  
**Difficulty:** Easy

---

#### S7.5 — Staticmethod / classmethod declarations

> Find all methods decorated with `@staticmethod` / `@classmethod` in the repository

**Answer type:** `string_list`  
**Difficulty:** Easy

---

### S8 — Type Annotations

Questions about PEP 3107 / PEP 526 annotations.

---

#### S8.1 — Functions with a given return type

> Find all functions with return type annotation `{return_type}` (as written in source)

**Answer type:** `string_list`  
**Difficulty:** Medium  
**Notes:** The type is compared *lexically* as it appears in source
(e.g., `list[str]` and `List[str]` are treated as different).

---

#### S8.3 — Unannotated functions

> Find all functions and methods that have no return-type annotation

**Answer type:** `string_list`  
**Difficulty:** Easy  
**Notes:** Only the return annotation is checked (`-> type`).

---

### S9 — Control-Flow Structure

---

#### S9.3 — Async functions

> Find all async functions and methods defined in the repository

**Answer type:** `string_list`  
**Difficulty:** Easy

---

## Semantic Questions

Semantic questions ask about *properties of the code that go beyond raw
syntax* — but both are still **statically computable** from the AST without
an LLM.  They reward implementations that track richer structural metadata
(e.g. whether a function has a docstring, whether a file follows test-file
conventions).

---

### SE1 — Test Coverage

---

#### SE1 — Test files

> Find all test files in the repository
> (files whose primary purpose is testing rather than production code)

**Answer type:** `file_list`  
**Difficulty:** Medium  
**Notes:** A file is classified as a test file if **any** of the following hold:
- Its name matches `test_*.py` or `*_test.py` (conventional pytest layout).
- It contains a top-level `import pytest` or `import unittest`.
- It defines at least one top-level `def test_*` function.
- It defines a class that inherits from `unittest.TestCase`.

---

### SE2 — Documentation Quality

---

#### SE2 — Missing docstrings

> Find all public functions and methods that are missing a docstring

**Answer type:** `string_list`  
**Difficulty:** Medium  
**Notes:** "Public" = name does not start with `_`.  A docstring is the first
statement of the function body when that statement is a string literal
(`ast.Expr` wrapping `ast.Constant(str)`).  Report simple function names
(not qualified names like `ClassName.method`).

---

## Tips for Building Your Representation

The benchmark is designed to reward **structured, queryable** representations.
Here are the properties that distinguish high-scoring systems:

1. **Precise parsing** — use Python's `ast` module, not regex or string search.
   Edge cases (multi-line expressions, aliases, relative imports) matter.

2. **Scope awareness** — tracking which function or class a call appears in is
   essential for S3 questions.  Flat extraction misses this.

3. **Graph queryability** — S3 and S5 questions require graph traversal (BFS/DFS).
   A flat list of facts is not enough.

4. **Rich metadata** — SE questions reward implementations that record extra
   per-function facts (e.g. `has_docstring`) and per-file facts (e.g. test-file
   classification) during the parse phase.

5. **Disambiguation** — several templates are only generated for *unique* names.
   Your representation should store fully-qualified names where possible.
