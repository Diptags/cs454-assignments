# CS454 Assignment – Repository Understanding for Coding Agents

## Overview

Modern coding agents (GitHub Copilot, Cursor, Devin, …) need to understand
a repository before they can make meaningful edits.  Naive approaches — dumping
every file into the context window — do not scale to real-world codebases.

The practical alternative is a **pre-built index**: parse the repository once,
store the results in a fast, queryable data structure, and answer questions
about the codebase by querying that structure rather than re-reading source
files.  This is what tools like `gopls`, `rust-analyzer`, and `pyright` do
under the hood.

In this assignment you will design and implement exactly such an index for
Python repositories.

---

## The Two-Phase Model

Your system must follow a strict two-phase design:

```
Phase 1 — Build (called once)
  Input:  path to a Python repository
  Action: parse all source files; build your index / graph
  Cost:   may be slow; this happens offline before any queries arrive

Phase 2 — Query (called once per question, must be fast)
  Input:  a question template + parameters
  Action: look up the answer in your pre-built index
  Cost:   must complete in under 10 seconds; aim for milliseconds
```

**No re-reading source files during Phase 2.**  Every byte of information
needed to answer a query must already be in your index from Phase 1.
This constraint is the core design challenge of the assignment.

---

## Assignment Goals

You must build a system that:

1. **Parses** a Python repository once and extracts all relevant information.
2. **Represents** that information in a data structure suited for fast querying.
3. **Answers** a set of benchmark questions by querying your representation —
   not by re-examining the source files.

Your representation should capture two complementary layers:

| Layer | What it captures | Example queries |
|---|---|---|
| **Structural** | Syntactic relationships extracted by the AST | "Where is function F defined?" / "Which files import module X?" / "What are all subclasses of class C?" |
| **Semantic** | Richer per-entity metadata beyond raw syntax | "Which files are test files?" / "Which public functions lack a docstring?" |

The key insight is that the **data structure design** determines what queries
are fast.  A flat list of facts (like the reference baseline) answers every
structural query correctly — but at O(n) cost per query.  A well-designed
graph with the right indexes answers the same queries in O(1) or O(k), where k
is the size of the result.  For S3 (call graph) and S5 (class hierarchy)
questions this difference is the gap between usable and unusable on a real
codebase.

---

## Deliverables

Submit a ZIP archive containing:

```
cs454-assignment4-reporepr/
  report.pdf          # Design document (see below)
  src/                # Your implementation
  answers.json        # Your answers to the benchmark questions
```

### What should be in the report

Describe your representation in detail:

- **Data structure design** – what information you store, what graph nodes and
  edges you create, what indexes you build, and what query interface you expose.
- **Phase 1 (build)** – how you walk the AST, what facts you extract, how long
  it takes on the target repository.
- **Phase 2 (query)** – how each question template maps to an operation on your
  data structure; why that operation is fast.
- **Design rationale** – why you made the choices you did; what alternatives
  you considered and rejected.
- **Limitations** – what your system cannot answer efficiently, and why.

###  & Benchmark Questions

See [question_types.md](question_types.md) for the full question
catalogue and answer format. The submission will be graded against a benchmark
generated from an open source Python repository that is not publicly known in
advance. For development, we provide an example repository — a snapshot of
[requests](https://github.com/psf/requests) — together with its
`example_benchmark.json` (including correct answers). Note that the benchmark only contains a subset of full questions that can be generated for the example repo.

Run your implementation on the repository, query your representation for each
question, and write the results to `answers.json`.

Question categories:

| Category | Templates | Difficulty |
|---|---|---|
| Definition location | S1.1 – S1.6 | Easy |
| Import analysis | S2.1 – S2.5 | Easy – **Hard** |
| Call graph | S3.1 – S3.5 | Medium – **Hard** |
| Class hierarchy | S5.1 – S5.3 | Easy – Hard |
| Exception analysis | S6.1 – S6.5 | Easy – Medium |
| Decorator analysis | S7.1 – S7.5 | Easy – Medium |
| Type annotations | S8.1, S8.3 | Easy – Medium |
| Control flow | S9.3 | Easy |
| Test coverage | SE1 | Medium |
| Documentation quality | SE2 | Medium |

Use the skeletons in `student_template/`. It contains a web-based dev server which allows easier browsing of benchmark questions and your answers.

---

## Evaluation

Answers are scored using **macro-average F1** across all questions (see the
question catalogue for the per-type scoring rules) against hidden repositories. In addition, the report is graded on clarity, correctness of the design description, and depth of analysis.

A useful self-check before submitting: could you explain, for each question
template, exactly which data structure operation your `answer()` call performs,
and why that operation can run efficiently?

---

## Technical Requirements

- Your parser **must** use Python's built-in `ast` module for structural
  extraction.  Do **not** use tree-sitter or other third-party parsers for
  structural facts.
- Your system must run on a standard Linux environment with Python 3.14.
- Query time per question must be under 10 seconds on the evaluation machine
  (excluding the one-time build step).
