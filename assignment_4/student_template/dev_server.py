"""Local development server for interactive testing of your representation.

Run this while you work on solution.py to get instant feedback.

Usage
-----
    pip install -e .                            # once
    python dev_server.py                        # open http://localhost:5001

Then in the browser:
  1. Enter the path to the target repository and click **Build**.
  2. Browse questions; click **Answer** on any question to see what your
     system returns.
  3. Click **Run All** to generate answers.json and see a score breakdown
     (only if you also have the lecturer's benchmark.json with ground truth).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# Make src/ importable without pip install
sys.path.insert(0, str(Path(__file__).parent / "src"))

from flask import Flask, jsonify, render_template_string, request, send_file

app = Flask(__name__)

# ---------------------------------------------------------------------------
# State (server-side, single user)
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {
    "status": "idle",           # idle | building | ready | error
    "message": "",
    "repo_path": "",
    "build_time_s": 0.0,
    "representation": None,
    "benchmark": None,          # list of question dicts
    "benchmark_has_gt": False,  # True if ground truth present
    "last_answers": {},
    "last_scores": None,
}
_state_lock = threading.Lock()


def _load_benchmark(path: str | None = None) -> None:
    """Try to find and load a benchmark file."""
    candidates = [
        path,
        "benchmark.json",
        "benchmark_student.json",
    ]
    for c in candidates:
        if c and Path(c).exists():
            data = json.loads(Path(c).read_text(encoding="utf-8"))
            with _state_lock:
                _state["benchmark"] = data["questions"]
                _state["benchmark_has_gt"] = any(
                    "ground_truth" in q for q in data["questions"]
                )
            print(f"[server] Loaded {len(data['questions'])} questions from {c}")
            return
    print("[server] No benchmark file found – place benchmark_student.json here")


def _build_thread(repo_path: str, use_baseline: bool) -> None:
    with _state_lock:
        _state["status"] = "building"
        _state["message"] = "Parsing repository…"

    try:
        if use_baseline:
            from repo_understand.baseline import NaiveBaseline
            rep = NaiveBaseline()
        else:
            from repo_understand.solution import MyRepresentation
            rep = MyRepresentation()

        t0 = time.time()
        rep.build(repo_path)
        elapsed = time.time() - t0

        with _state_lock:
            _state["representation"] = rep
            _state["repo_path"] = repo_path
            _state["build_time_s"] = elapsed
            _state["status"] = "ready"
            _state["message"] = f"Built in {elapsed:.1f}s"

    except NotImplementedError:
        with _state_lock:
            _state["status"] = "error"
            _state["message"] = (
                "build() is not implemented yet. "
                "Edit src/repo_understand/solution.py and try again."
            )
    except Exception:
        tb = traceback.format_exc()
        with _state_lock:
            _state["status"] = "error"
            _state["message"] = tb


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/api/status")
def api_status():
    with _state_lock:
        return jsonify({
            "status": _state["status"],
            "message": _state["message"],
            "repo_path": _state["repo_path"],
            "build_time_s": _state["build_time_s"],
            "question_count": len(_state["benchmark"] or []),
            "has_ground_truth": _state["benchmark_has_gt"],
        })


@app.route("/api/build", methods=["POST"])
def api_build():
    data = request.get_json() or {}
    repo_path = data.get("repo_path", "").strip()
    use_baseline = bool(data.get("use_baseline", False))

    if not repo_path:
        return jsonify({"error": "repo_path is required"}), 400
    if not Path(repo_path).is_dir():
        return jsonify({"error": f"Not a directory: {repo_path}"}), 400

    with _state_lock:
        if _state["status"] == "building":
            return jsonify({"error": "Already building"}), 409

    t = threading.Thread(target=_build_thread, args=(repo_path, use_baseline), daemon=True)
    t.start()
    return jsonify({"ok": True})


@app.route("/api/questions")
def api_questions():
    with _state_lock:
        questions = _state["benchmark"] or []
        has_gt = _state["benchmark_has_gt"]
    # strip ground truth before sending to the page
    safe = [{k: v for k, v in q.items() if k != "ground_truth"} for q in questions]
    return jsonify({"questions": safe, "has_ground_truth": has_gt})


@app.route("/api/answer/<qid>")
def api_answer(qid: str):
    with _state_lock:
        status = _state["status"]
        rep = _state["representation"]
        questions = _state["benchmark"] or []

    if status != "ready" or rep is None:
        return jsonify({"error": "Representation not ready"}), 503

    q = next((x for x in questions if x["id"] == qid), None)
    if q is None:
        return jsonify({"error": "Unknown question id"}), 404

    student_answer = None
    error_msg = None
    t0 = time.time()
    try:
        student_answer = rep.answer(qid, q["template_id"], q["params"], q["answer_type"])
    except NotImplementedError:
        error_msg = "NotImplementedError – handler not written yet"
    except Exception as exc:
        error_msg = str(exc)
    elapsed_ms = (time.time() - t0) * 1000

    result: dict[str, Any] = {
        "question_id": qid,
        "answer": student_answer,
        "elapsed_ms": round(elapsed_ms, 1),
        "error": error_msg,
    }

    # if ground truth is available, compute correctness
    if "ground_truth" in q and student_answer is not None:
        gt = q["ground_truth"]
        f1, em = _score(student_answer, gt, q["answer_type"])
        result["ground_truth"] = gt
        result["f1"] = round(f1, 3)
        result["exact_match"] = em

    return jsonify(result)


@app.route("/api/run_all", methods=["POST"])
def api_run_all():
    with _state_lock:
        status = _state["status"]
        rep = _state["representation"]
        questions = _state["benchmark"] or []

    if status != "ready" or rep is None:
        return jsonify({"error": "Representation not ready"}), 503

    answers: dict = {}
    scores: list[dict] = []
    total_f1 = 0.0

    for q in questions:
        qid = q["id"]
        try:
            answer = rep.answer(qid, q["template_id"], q["params"], q["answer_type"])
        except Exception:
            answer = None

        if answer is not None:
            answers[qid] = answer

        row: dict[str, Any] = {
            "id": qid,
            "template_id": q["template_id"],
            "category": q["category"],
            "difficulty": q["difficulty"],
            "answered": answer is not None,
        }
        if "ground_truth" in q and answer is not None:
            f1, em = _score(answer, q["ground_truth"], q["answer_type"])
            row["f1"] = round(f1, 3)
            row["exact_match"] = em
            total_f1 += f1
        scores.append(row)

    with _state_lock:
        _state["last_answers"] = answers
        _state["last_scores"] = scores

    has_gt = any("f1" in r for r in scores)
    overall_f1 = total_f1 / len(scores) if (scores and has_gt) else None

    return jsonify({
        "answered": len(answers),
        "total": len(questions),
        "overall_f1": round(overall_f1, 3) if overall_f1 is not None else None,
        "has_ground_truth": has_gt,
        "scores": scores,
    })


@app.route("/api/download_answers")
def api_download_answers():
    with _state_lock:
        answers = _state["last_answers"]
    if not answers:
        return jsonify({"error": "No answers yet – run 'Run All' first"}), 404
    tmp = Path("/tmp/answers.json")
    tmp.write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return send_file(str(tmp), as_attachment=True, download_name="answers.json")


# ---------------------------------------------------------------------------
# Scoring helper (mirrors lecturer evaluator)
# ---------------------------------------------------------------------------

def _score(pred: Any, gt: Any, answer_type: str) -> tuple[float, bool]:
    if answer_type in ("file_list", "string_list"):
        ps, gs = set(pred or []), set(gt or [])
        tp = len(ps & gs)
        p = tp / len(ps) if ps else (1.0 if not gs else 0.0)
        r = tp / len(gs) if gs else 1.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return f1, ps == gs
    elif answer_type == "location_list":
        def _k(x): return (x["file"], x["line"]) if isinstance(x, dict) else x
        ps = {_k(x) for x in (pred or [])}
        gs = {_k(x) for x in (gt or [])}
        tp = len(ps & gs)
        p = tp / len(ps) if ps else (1.0 if not gs else 0.0)
        r = tp / len(gs) if gs else 1.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return f1, ps == gs
    else:
        em = pred == gt
        return (1.0 if em else 0.0), em


# ---------------------------------------------------------------------------
# Web UI (single-page, all inline)
# ---------------------------------------------------------------------------

_HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CS454 Dev Server</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,sans-serif;background:#f8fafc;color:#1e293b;font-size:14px}
header{background:#1e40af;color:#fff;padding:12px 20px;display:flex;align-items:center;gap:16px}
header h1{font-size:1.1rem;font-weight:700}
header .sub{font-size:.8rem;opacity:.8}
main{display:grid;grid-template-columns:320px 1fr;height:calc(100vh - 48px)}
aside{border-right:1px solid #e2e8f0;background:#fff;overflow-y:auto;display:flex;flex-direction:column}
.sidebar-header{padding:12px 14px;border-bottom:1px solid #e2e8f0;background:#f1f5f9}
.sidebar-header h2{font-size:.85rem;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:.05em}
#q-list{flex:1;overflow-y:auto}
.q-item{padding:10px 14px;border-bottom:1px solid #f1f5f9;cursor:pointer;transition:background .1s}
.q-item:hover{background:#eff6ff}
.q-item.active{background:#dbeafe;border-left:3px solid #2563eb}
.q-item .qid{font-family:monospace;font-size:.72rem;color:#64748b}
.q-item .qtext{font-size:.82rem;margin-top:2px;line-height:1.3;color:#334155}
.badge{display:inline-block;padding:1px 6px;border-radius:9px;font-size:.68rem;font-weight:700;margin-left:4px}
.easy{background:#d1fae5;color:#065f46}
.medium{background:#fef3c7;color:#92400e}
.hard{background:#fee2e2;color:#991b1b}
section.panel{padding:20px;overflow-y:auto;background:#f8fafc}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:16px}
.card h3{font-size:.85rem;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:.04em;margin-bottom:10px}
input[type=text],input[type=number]{width:100%;border:1px solid #cbd5e1;border-radius:6px;padding:7px 10px;font-size:.85rem;color:#0f172a}
input:focus{outline:2px solid #3b82f6;border-color:#3b82f6}
.row{display:flex;gap:8px;align-items:center;margin-top:8px}
button{padding:7px 14px;border:none;border-radius:6px;font-size:.82rem;font-weight:600;cursor:pointer;transition:background .1s}
.btn-primary{background:#2563eb;color:#fff} .btn-primary:hover{background:#1d4ed8}
.btn-secondary{background:#e2e8f0;color:#334155} .btn-secondary:hover{background:#cbd5e1}
.btn-sm{padding:4px 10px;font-size:.76rem}
.btn-danger{background:#dc2626;color:#fff} .btn-danger:hover{background:#b91c1c}
.btn-success{background:#059669;color:#fff} .btn-success:hover{background:#047857}
#status-dot{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:6px;flex-shrink:0}
.dot-idle{background:#94a3b8} .dot-building{background:#f59e0b;animation:pulse .8s infinite alternate}
.dot-ready{background:#22c55e} .dot-error{background:#ef4444}
@keyframes pulse{from{opacity:.5}to{opacity:1}}
pre{background:#f1f5f9;border:1px solid #e2e8f0;border-radius:6px;padding:10px;font-size:.78rem;overflow-x:auto;white-space:pre-wrap;word-break:break-all}
.score-good{color:#059669;font-weight:700}
.score-bad{color:#dc2626;font-weight:700}
.score-na{color:#94a3b8}
.q-detail-text{font-size:.9rem;line-height:1.5;color:#0f172a;margin-bottom:12px}
.meta{font-size:.76rem;color:#64748b;margin-bottom:4px}
.filter-row{padding:8px 14px;display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid #f1f5f9}
.filter-btn{padding:3px 10px;border-radius:9px;font-size:.72rem;font-weight:600;background:#e2e8f0;color:#475569;border:none;cursor:pointer}
.filter-btn.active{background:#2563eb;color:#fff}
table{width:100%;border-collapse:collapse;font-size:.8rem}
th{background:#f1f5f9;padding:6px 8px;text-align:left;font-weight:600;color:#475569;border-bottom:1px solid #e2e8f0}
td{padding:5px 8px;border-bottom:1px solid #f8fafc;color:#334155}
tr:hover td{background:#f8fafc}
.pct-bar{height:6px;background:#dbeafe;border-radius:3px;overflow:hidden;width:60px;display:inline-block;vertical-align:middle;margin-left:4px}
.pct-fill{height:100%;background:#3b82f6;border-radius:3px}
</style>
</head>
<body>
<header>
  <div>
    <h1>CS454 – Repository Understanding Dev Server</h1>
    <div class="sub">Interactive testing tool for your representation</div>
  </div>
</header>
<main>
<!-- ── Left sidebar: question list ───────────────────────────────── -->
<aside>
  <div class="sidebar-header">
    <h2>Questions <span id="q-count" style="font-weight:400;color:#64748b"></span></h2>
  </div>
  <div class="filter-row" id="cat-filters"></div>
  <div id="q-list"><div style="padding:16px;color:#64748b;font-size:.82rem">No benchmark loaded.</div></div>
</aside>

<!-- ── Right panel ───────────────────────────────────────────────── -->
<section class="panel">

  <!-- Build card -->
  <div class="card" id="build-card">
    <h3>1 · Build Your Representation</h3>
    <label style="font-size:.82rem;color:#475569;display:block;margin-bottom:4px">Repository path</label>
    <input type="text" id="repo-path" placeholder="/absolute/path/to/target/repo">
    <div class="row" style="margin-top:10px">
      <button class="btn-primary" onclick="startBuild(false)">Build (MyRepresentation)</button>
      <button class="btn-secondary" onclick="startBuild(true)">Build (NaiveBaseline)</button>
    </div>
    <div style="margin-top:10px;display:flex;align-items:center;font-size:.82rem">
      <span id="status-dot" class="dot-idle"></span>
      <span id="status-text" style="color:#475569">Idle – enter a repo path and click Build.</span>
    </div>
  </div>

  <!-- Question detail card (shown when a question is clicked) -->
  <div class="card" id="q-detail" style="display:none">
    <h3>2 · Question</h3>
    <div class="meta" id="q-meta"></div>
    <div class="q-detail-text" id="q-text"></div>
    <div class="row">
      <button class="btn-primary btn-sm" onclick="answerCurrent()">Answer This Question</button>
      <span id="q-timing" style="font-size:.75rem;color:#94a3b8"></span>
    </div>

    <!-- Answer box -->
    <div id="q-answer-box" style="margin-top:12px;display:none">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
        <div>
          <div style="font-size:.74rem;font-weight:700;color:#475569;margin-bottom:4px;text-transform:uppercase">Your Answer</div>
          <pre id="q-your-answer">—</pre>
        </div>
        <div id="gt-col" style="display:none">
          <div style="font-size:.74rem;font-weight:700;color:#475569;margin-bottom:4px;text-transform:uppercase">Ground Truth</div>
          <pre id="q-gt">—</pre>
        </div>
      </div>
      <div id="q-score" style="margin-top:6px;font-size:.8rem"></div>
      <div id="q-error" style="margin-top:6px;color:#dc2626;font-size:.8rem"></div>
    </div>
  </div>

  <!-- Run all + results -->
  <div class="card">
    <h3>3 · Run All Questions</h3>
    <div class="row">
      <button class="btn-success" onclick="runAll()">Run All &amp; Score</button>
      <button class="btn-secondary" id="dl-btn" style="display:none" onclick="downloadAnswers()">Download answers.json</button>
    </div>
    <div id="run-results" style="margin-top:14px"></div>
  </div>

</section>
</main>

<script>
let _questions = [];
let _activeQid = null;
let _activeFilter = 'all';
let _pollInterval = null;

// ── init ──────────────────────────────────────────────────────────────────
window.onload = async () => {
  await refreshStatus();
  await loadQuestions();
};

// ── status polling ────────────────────────────────────────────────────────
async function refreshStatus() {
  const r = await fetch('/api/status').then(x => x.json());
  const dot = document.getElementById('status-dot');
  const txt = document.getElementById('status-text');
  dot.className = 'dot-' + r.status;

  const msgs = {
    idle: 'Idle – enter a repo path and click Build.',
    building: 'Building… ' + r.message,
    ready: `Ready ✓  (${r.repo_path.split('/').pop()}, built in ${r.build_time_s.toFixed(1)}s)`,
    error: 'Error: ' + r.message,
  };
  txt.textContent = msgs[r.status] || r.status;
  txt.style.color = r.status === 'error' ? '#dc2626' : (r.status === 'ready' ? '#059669' : '#475569');

  if (r.status === 'building') {
    if (!_pollInterval) _pollInterval = setInterval(refreshStatus, 1200);
  } else {
    if (_pollInterval) { clearInterval(_pollInterval); _pollInterval = null; }
  }
}

// ── build ─────────────────────────────────────────────────────────────────
async function startBuild(useBaseline) {
  const path = document.getElementById('repo-path').value.trim();
  if (!path) { alert('Enter a repository path first.'); return; }
  await fetch('/api/build', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({repo_path: path, use_baseline: useBaseline}),
  });
  await refreshStatus();
  _pollInterval = setInterval(refreshStatus, 1200);
}

// ── questions ─────────────────────────────────────────────────────────────
async function loadQuestions() {
  const r = await fetch('/api/questions').then(x => x.json());
  _questions = r.questions;
  document.getElementById('q-count').textContent = `(${_questions.length})`;
  buildCategoryFilters();
  renderQuestions();
}

function buildCategoryFilters() {
  const cats = [...new Set(_questions.map(q => q.category))].sort();
  const el = document.getElementById('cat-filters');
  el.innerHTML = '<button class="filter-btn active" onclick="setFilter(\'all\',this)">all</button>' +
    cats.map(c => `<button class="filter-btn" onclick="setFilter('${c}',this)">${c.replace('_',' ')}</button>`).join('');
}

function setFilter(cat, btn) {
  _activeFilter = cat;
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderQuestions();
}

function renderQuestions() {
  const qs = _activeFilter === 'all' ? _questions : _questions.filter(q => q.category === _activeFilter);
  const el = document.getElementById('q-list');
  if (!qs.length) { el.innerHTML = '<div style="padding:16px;color:#64748b;font-size:.82rem">No questions.</div>'; return; }
  el.innerHTML = qs.map(q => `
    <div class="q-item${q.id === _activeQid ? ' active' : ''}" id="qi-${q.id}" onclick="selectQ('${q.id}')">
      <div class="qid">${q.id} <span class="badge ${q.difficulty}">${q.difficulty}</span></div>
      <div class="qtext">${q.text.slice(0, 80)}${q.text.length > 80 ? '…' : ''}</div>
    </div>`).join('');
}

function selectQ(qid) {
  _activeQid = qid;
  renderQuestions();
  const q = _questions.find(x => x.id === qid);
  if (!q) return;
  document.getElementById('q-detail').style.display = '';
  document.getElementById('q-meta').textContent =
    `${q.template_id}  ·  ${q.category}  ·  ${q.difficulty}  ·  answer type: ${q.answer_type}`;
  document.getElementById('q-text').textContent = q.text;
  document.getElementById('q-answer-box').style.display = 'none';
  document.getElementById('q-timing').textContent = '';
  document.getElementById('q-score').textContent = '';
  document.getElementById('q-error').textContent = '';
}

async function answerCurrent() {
  if (!_activeQid) return;
  const r = await fetch(`/api/answer/${_activeQid}`).then(x => x.json());

  document.getElementById('q-answer-box').style.display = '';
  document.getElementById('q-your-answer').textContent =
    r.error ? `ERROR: ${r.error}` : JSON.stringify(r.answer, null, 2);
  document.getElementById('q-timing').textContent = `${r.elapsed_ms}ms`;
  document.getElementById('q-error').textContent = r.error || '';

  if (r.ground_truth !== undefined) {
    document.getElementById('gt-col').style.display = '';
    document.getElementById('q-gt').textContent = JSON.stringify(r.ground_truth, null, 2);
    const scoreEl = document.getElementById('q-score');
    const cls = r.f1 >= 0.7 ? 'score-good' : 'score-bad';
    scoreEl.innerHTML = `F1: <span class="${cls}">${r.f1}</span>  |  Exact Match: <span class="${cls}">${r.exact_match ? '✓' : '✗'}</span>`;
  } else {
    document.getElementById('gt-col').style.display = 'none';
    document.getElementById('q-score').innerHTML = '<span class="score-na">Ground truth not available (student benchmark)</span>';
  }
}

// ── run all ───────────────────────────────────────────────────────────────
async function runAll() {
  document.getElementById('run-results').innerHTML = '<em style="color:#475569">Running…</em>';
  const r = await fetch('/api/run_all', {method:'POST'}).then(x => x.json());
  if (r.error) { document.getElementById('run-results').innerHTML = `<span style="color:#dc2626">${r.error}</span>`; return; }

  document.getElementById('dl-btn').style.display = '';

  let html = `<div style="margin-bottom:12px;font-size:.85rem">
    <strong>Answered:</strong> ${r.answered}/${r.total}`;
  if (r.has_ground_truth && r.overall_f1 !== null) {
    const cls = r.overall_f1 >= 0.7 ? 'score-good' : 'score-bad';
    html += `  &nbsp;·&nbsp;  <strong>Overall F1:</strong> <span class="${cls}">${r.overall_f1}</span>`;
  }
  html += `</div>`;

  // Category summary
  const cats = {};
  r.scores.forEach(s => {
    if (!cats[s.category]) cats[s.category] = {n:0, ans:0, f1sum:0, has_gt:false};
    cats[s.category].n++;
    if (s.answered) cats[s.category].ans++;
    if (s.f1 !== undefined) { cats[s.category].f1sum += s.f1; cats[s.category].has_gt = true; }
  });

  html += `<table><tr><th>Category</th><th>N</th><th>Ans</th>${r.has_ground_truth ? '<th>Avg F1</th>' : ''}</tr>`;
  Object.entries(cats).sort().forEach(([cat, c]) => {
    const f1 = c.has_gt ? (c.f1sum / c.n) : null;
    const f1html = f1 !== null
      ? `<td><span class="${f1>=.7?'score-good':'score-bad'}">${f1.toFixed(3)}</span>
           <span class="pct-bar"><span class="pct-fill" style="width:${(f1*100).toFixed(0)}%"></span></span></td>`
      : '';
    html += `<tr><td>${cat}</td><td>${c.n}</td><td>${c.ans}</td>${r.has_ground_truth ? f1html : ''}</tr>`;
  });
  html += `</table>`;

  // Per-question table
  html += `<details style="margin-top:12px"><summary style="cursor:pointer;font-size:.8rem;color:#475569;font-weight:600">Per-question breakdown</summary>
  <table style="margin-top:8px"><tr><th>ID</th><th>Tmpl</th><th>Diff</th><th>Ans?</th>${r.has_ground_truth ? '<th>F1</th><th>EM</th>' : ''}</tr>`;
  r.scores.forEach(s => {
    const f1cell = s.f1 !== undefined
      ? `<td class="${s.f1>=.7?'score-good':'score-bad'}">${s.f1}</td><td>${s.exact_match?'✓':'✗'}</td>`
      : `<td class="score-na">—</td><td class="score-na">—</td>`;
    html += `<tr>
      <td style="font-family:monospace;font-size:.72rem;cursor:pointer;color:#2563eb" onclick="selectQ('${s.id}')">${s.id}</td>
      <td>${s.template_id}</td>
      <td><span class="badge ${s.difficulty}">${s.difficulty}</span></td>
      <td>${s.answered ? '✓' : '✗'}</td>
      ${r.has_ground_truth ? f1cell : ''}
    </tr>`;
  });
  html += `</table></details>`;

  document.getElementById('run-results').innerHTML = html;
}

async function downloadAnswers() {
  window.location.href = '/api/download_answers';
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(_HTML)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default=None, help="Path to benchmark file.")
    ap.add_argument("--port", type=int, default=5001)
    args = ap.parse_args()

    _load_benchmark(args.benchmark)

    print(f"\n  CS454 Dev Server")
    print(f"  Open → http://localhost:{args.port}\n")
    app.run(debug=False, port=args.port, threaded=True)
