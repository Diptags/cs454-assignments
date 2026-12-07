#!/usr/bin/env python3
"""Score a representation against example_benchmark.json (local helper).

Usage:
    python score.py              # score MyRepresentation (solution.py)
    python score.py --baseline   # score NaiveBaseline
    python score.py -v           # also show details of every imperfect answer
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

A4 = HERE.parent
DEFAULT_REPO = A4 / "example_repo"
DEFAULT_BENCH = A4 / "example_benchmark.json"


def _key(x):
    return (x["file"], x["line"]) if isinstance(x, dict) else x


def f1_score(pred, gt, answer_type: str) -> float:
    """Same rule as dev_server._score (set-based F1, exact match otherwise)."""
    if answer_type in ("file_list", "string_list", "location_list"):
        ps = {_key(x) for x in (pred or [])}
        gs = {_key(x) for x in (gt or [])}
        tp = len(ps & gs)
        p = tp / len(ps) if ps else (1.0 if not gs else 0.0)
        r = tp / len(gs) if gs else 1.0
        return 2 * p * r / (p + r) if (p + r) else 0.0
    return 1.0 if pred == gt else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="score NaiveBaseline")
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--benchmark", default=str(DEFAULT_BENCH))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.baseline:
        from repo_understand.baseline import NaiveBaseline as Rep
    else:
        from repo_understand.solution import MyRepresentation as Rep
    rep = Rep()
    print(f"[INFO] {Rep.__name__} on {args.repo}")

    t0 = time.perf_counter()
    try:
        rep.build(args.repo)
    except NotImplementedError:
        print("[ERROR] build() belum diimplementasikan di solution.py")
        sys.exit(1)
    print(f"[INFO] build: {time.perf_counter() - t0:.2f}s")

    questions = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))["questions"]
    per_tmpl: dict[str, list[float]] = defaultdict(list)
    skipped = 0
    slowest = (0.0, "")

    for q in questions:
        t1 = time.perf_counter()
        try:
            pred = rep.answer(q["id"], q["template_id"], q["params"], q["answer_type"])
        except Exception as exc:  # count as 0
            print(f"  [ERROR] {q['id']}: {exc!r}")
            pred = None
        dt = time.perf_counter() - t1
        slowest = max(slowest, (dt, q["id"]))

        gt = q["answer"]
        score = f1_score(pred, gt, q["answer_type"]) if pred is not None else 0.0
        skipped += pred is None
        per_tmpl[q["template_id"]].append(score)

        if args.verbose and score < 1.0:
            if pred is None:
                print(f"  [SKIP] {q['id']}")
            elif isinstance(gt, list) and isinstance(pred, list):
                gs, ps = {_key(x) for x in gt}, {_key(x) for x in pred}
                print(f"  [{score:.2f}] {q['id']}\n"
                      f"         missing={sorted(gs - ps)[:8]}\n"
                      f"         extra  ={sorted(ps - gs)[:8]}")
            else:
                print(f"  [{score:.2f}] {q['id']}  pred={pred!r}  gt={gt!r}")

    print("\nTemplate   N   F1")
    all_scores = []
    for t in sorted(per_tmpl):
        s = per_tmpl[t]
        all_scores += s
        print(f"  {t:6s} {len(s):3d}   {sum(s) / len(s):.3f}")
    print(f"\nOVERALL F1 = {sum(all_scores) / len(all_scores):.3f}"
          f"   (skipped {skipped}/{len(all_scores)},"
          f" slowest query {slowest[0] * 1000:.1f} ms: {slowest[1]})")


if __name__ == "__main__":
    main()
