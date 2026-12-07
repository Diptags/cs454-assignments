# CS454 – Repository Understanding Assignment
## Student Template

This is your starting point.  You will implement a **repository representation
system** inside `src/repo_understand/solution.py` and demonstrate that it can
answer the benchmark questions automatically.

---

## Directory Layout

```
student_template/
├── src/repo_understand/
│   ├── representation.py   ← Abstract interface  (DO NOT MODIFY)
│   ├── baseline.py         ← Working reference   (DO NOT MODIFY, READ IT)
│   └── solution.py         ← YOUR IMPLEMENTATION (edit this)
├── run_benchmark.py        ← Produce answers.json from your system
├── dev_server.py           ← Interactive dev UI (browser-based)
├── tests/
│   └── test_interface.py   ← Correctness tests against a tiny repo
├── benchmark_student.json  ← Questions (place here after downloading)
└── pyproject.toml
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install the package in editable mode
pip install -e .

# 3. Place the benchmark file here
cp /path/to/distributed/benchmark_student.json .
```

---

## Workflow

### Step 1 — Read the baseline

Open [`src/repo_understand/baseline.py`](src/repo_understand/baseline.py).
It is a **correct but deliberately limited** reference implementation.
Reading it will tell you:

- Which facts can be extracted from Python's `ast` module.
- What each question template expects as an input/output.
- The gap between "flat fact lists" and "graph-based representation".

### Step 2 — Run the tests (with the baseline)

```bash
pytest tests/ -v
```

All tests should pass against `NaiveBaseline`.  As you implement
`MyRepresentation`, the `TestMyRepresentationContract` tests will also run.

### Step 3 — Implement your representation

Edit [`src/repo_understand/solution.py`](src/repo_understand/solution.py).

- `build(repo_path)` — called **once**; build your graph/index here.
- Per-template methods (e.g. `_s3_5_call_from_to_files`) — queried per question.

Return `None` from any handler you have not yet implemented; the runner will
skip that question.

### Step 4 — Test interactively with the dev server

```bash
python dev_server.py
# open http://localhost:5001
```

In the browser you can:
1. Enter the target repository path and click **Build (MyRepresentation)**.
2. Browse all benchmark questions in the sidebar.
3. Click any question → **Answer This Question** to see your answer
   (and correctness if the full `benchmark.json` is present).
4. Click **Run All & Score** to evaluate every question at once and
   download `answers.json`.

### Step 5 — Generate your final answers

```bash
python run_benchmark.py \
    --repo /path/to/target_repo \
    --benchmark benchmark_student.json \
    --output answers.json
```

Check that the answered count and answer shapes look reasonable before submitting.

### Step 6 — Compare against the baseline

```bash
# See what the naive baseline scores
python run_benchmark.py \
    --repo /path/to/target_repo \
    --baseline \
    --output answers_baseline.json
```

Your implementation should outperform the baseline on medium/hard structural
questions and on all semantic (SE*) questions.

---

## Answer Format

`answers.json` must be a JSON object mapping each `question_id` to an answer:

```json
{
  "S1.1_parse_args":       "src/cli.py",
  "S2.1_os":               ["src/main.py", "src/util.py"],
  "S3.1_connect":          [{"file": "src/db.py", "line": 42}],
  "S6.3_":                 [{"file": "src/util.py", "line": 18}],
  "SE1.1_authentication":  ["src/auth.py", "src/tokens.py"]
}
```

See [`../docs/question_types.md`](../docs/question_types.md) for the complete
answer-type spec per template.

---

## Submission Checklist

- [ ] `answers.json` produced by your `MyRepresentation`, not the baseline.
- [ ] `src/repo_understand/solution.py` contains your implementation.
- [ ] `report.pdf` explains your representation design (see assignment brief).
- [ ] All three files are in a ZIP named `<student_id>.zip`.

---

## Tips

| Aspect | Advice |
|---|---|
| **Structural accuracy** | Use `ast.NodeVisitor` with a scope stack. Regex-based extraction will fail on multi-line statements, string literals, and aliases. |
| **Graph structure** | For S3 (call graph) and S5 (class hierarchy) you need adjacency maps, not flat lists. Transitive queries (S5.3) need BFS/DFS at query time. |
| **Semantic layer** | Embed docstrings + identifiers, or ask an LLM to summarise each module/function and store the summaries in a searchable index. |
| **Speed** | All expensive computation belongs in `build()`. Each `answer()` call must be ≤10 s; aim for <100 ms with a good index. |
| **Disambiguation** | Track fully-qualified names (`ClassName.method`) to avoid collisions between identically-named functions in different classes. |
