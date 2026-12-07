#!/usr/bin/env python3
"""Run your representation against a benchmark and produce answers.json.

Quick start
-----------
    # Install the package in editable mode first:
    pip install -e .

    # Generate answers using your implementation:
    python run_benchmark.py --repo /path/to/target_repo

    # Use the provided baseline to sanity-check the toolchain:
    python run_benchmark.py --repo /path/to/target_repo --baseline
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# ── make sure local src/ is importable even without pip install ─────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))


@contextmanager
def _per_question_timeout(seconds: int):
    """Raise TimeoutError if the wrapped block takes longer than *seconds*."""
    if sys.platform == "win32":
        # SIGALRM is not available on Windows; just run without a timeout.
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError(f"exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run a RepositoryRepresentation against a benchmark file."
    )
    ap.add_argument(
        "--repo", required=True,
        help="Absolute or relative path to the target Python repository.",
    )
    ap.add_argument(
        "--benchmark", required=True,
        help="Path to the benchmark question file.",
    )
    ap.add_argument(
        "--output", default="answers.json",
        help="Output file for your answers (default: answers.json).",
    )
    ap.add_argument(
        "--timeout", type=int, default=10,
        help="Per-question time limit in seconds (default: 10).",
    )
    ap.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print each question ID and its answer.",
    )
    args = ap.parse_args()

    # ── load the representation ──────────────────────────────────────────────
    from repo_understand.solution import MyRepresentation
    rep = MyRepresentation()
    print("[INFO] Using MyRepresentation")

    # ── load questions ───────────────────────────────────────────────────────
    bench_path = Path(args.benchmark)
    if not bench_path.exists():
        print(f"[ERROR] Benchmark file not found: {bench_path}")
        sys.exit(1)

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    questions = bench["questions"]
    print(f"[INFO] Loaded {len(questions)} questions from {bench_path.name}")

    # ── build phase ──────────────────────────────────────────────────────────
    repo_path = os.path.abspath(args.repo)
    print(f"[INFO] Building representation for: {repo_path}")
    t0 = time.time()
    try:
        rep.build(repo_path)
    except NotImplementedError:
        print("[ERROR] build() is not implemented – edit src/repo_understand/solution.py")
        sys.exit(1)
    build_time = time.time() - t0
    print(f"[INFO] Build completed in {build_time:.2f}s")

    # ── answer phase ─────────────────────────────────────────────────────────
    answers: dict = {}
    stats = {"answered": 0, "skipped_not_impl": 0, "skipped_timeout": 0, "errors": 0}

    for q in questions:
        qid = q["id"]
        template_id = q["template_id"]
        params = q["params"]
        answer_type = q["answer_type"]

        answer = None
        try:
            with _per_question_timeout(args.timeout):
                answer = rep.answer(qid, template_id, params, answer_type)
        except NotImplementedError:
            stats["skipped_not_impl"] += 1
            if args.verbose:
                print(f"  [SKIP-NI]   {qid}")
            continue
        except TimeoutError:
            stats["skipped_timeout"] += 1
            print(f"  [TIMEOUT]   {qid}")
            continue
        except Exception as exc:
            stats["errors"] += 1
            print(f"  [ERROR]     {qid}: {exc}")
            continue

        if answer is not None:
            answers[qid] = answer
            stats["answered"] += 1
            if args.verbose:
                print(f"  [OK]        {qid} → {json.dumps(answer)[:80]}")

    # ── write output ─────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")

    print()
    print("─" * 50)
    print(f"Answered:          {stats['answered']} / {len(questions)}")
    if stats["skipped_not_impl"]:
        print(f"Not implemented:   {stats['skipped_not_impl']}")
    if stats["skipped_timeout"]:
        print(f"Timed out:         {stats['skipped_timeout']}")
    if stats["errors"]:
        print(f"Errors:            {stats['errors']}")
    print(f"Output written to: {out_path}")
    print("─" * 50)


if __name__ == "__main__":
    main()
