#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compare pre- vs post-tuning LaneID metrics at 10 m tolerance.

Inputs (defaults; can be overridden with --pre/--post):
- EvalBaseline/output/combined/coverage_correctness_f1_all_tolerances.csv (pre)
- EvalBaseline/output/combined/coverage_correctness_f1_all_tolerances_tuned.csv (post)

If the tuned CSV is not found at the default location, the script will automatically
look for the latest in EvalBaseline/output/combined/sweeps/*/coverage_correctness_f1_all_tolerances_tuned.csv.

Output:
- EvalBaseline/output/combined/compare/<timestamp>/laneid_pre_vs_post_10m.csv
Columns: dataset, pre_correctness, pre_coverage, pre_f1, post_correctness, post_coverage, post_f1,
         delta_correctness, delta_coverage, delta_f1
"""
from __future__ import annotations

import csv
from pathlib import Path
import argparse
import time
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMBINED = PROJECT_ROOT / "EvalBaseline" / "output" / "combined"
PRE = COMBINED / "coverage_correctness_f1_all_tolerances.csv"
POST = COMBINED / "coverage_correctness_f1_all_tolerances_tuned.csv"

FIELDS_OUT = [
    "dataset",
    "pre_correctness", "pre_coverage", "pre_f1",
    "post_correctness", "post_coverage", "post_f1",
    "delta_correctness", "delta_coverage", "delta_f1",
]


def unique_path(p: Path) -> Path:
    if not p.exists():
        return p
    i = 1
    while True:
        cand = p.with_name(f"{p.stem}_{i}{p.suffix}")
        if not cand.exists():
            return cand
        i += 1


def _latest_tuned_csv() -> Path | None:
    """Return the newest tuned sweep CSV under combined/sweeps/*/ if available."""
    candidates = list((COMBINED / "sweeps").glob("*/coverage_correctness_f1_all_tolerances_tuned.csv"))
    if not candidates:
        return None
    # Pick most recent by modification time
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _new_compare_dir() -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = COMBINED / "compare"
    base.mkdir(parents=True, exist_ok=True)
    cand = base / ts
    i = 0
    while cand.exists():
        i += 1
        cand = base / f"{ts}_{i}"
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def load_laneid_10m(path: Path) -> Dict[str, Tuple[float, float, float]]:
    rows = {}
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                if row.get("method") != "LaneID":
                    continue
                tol = float(row.get("tolerance_m", 0.0))
                if abs(tol - 10.0) > 1e-6:
                    continue
                ds = row.get("dataset")
                c = float(row.get("correctness", 0.0))
                v = float(row.get("coverage", 0.0))
                f1 = float(row.get("f1", 0.0))
            except Exception:
                continue
            if ds:
                rows[ds] = (c, v, f1)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Compare pre vs post LaneID at 10 m tolerance")
    ap.add_argument("--pre", type=str, default=str(PRE), help="Path to pre-tuning all-tolerances CSV")
    ap.add_argument("--post", type=str, default=str(POST), help="Path to post-tuning all-tolerances CSV")
    args = ap.parse_args()

    pre_path = Path(args.pre)
    post_path = Path(args.post)

    if not pre_path.exists():
        raise SystemExit(f"Missing pre-tuning CSV: {pre_path}")
    if not post_path.exists():
        alt = _latest_tuned_csv()
        if alt is None:
            raise SystemExit(f"Missing post-tuning CSV: {post_path} (no tuned sweeps found under {COMBINED/'sweeps'})")
        print(f"[INFO] Using latest tuned sweep: {alt}")
        post_path = alt

    pre = load_laneid_10m(pre_path)
    post = load_laneid_10m(post_path)

    out_dir = _new_compare_dir()
    out_path = out_dir / "laneid_pre_vs_post_10m.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS_OUT)
        w.writeheader()
        for ds in sorted(set(pre.keys()) | set(post.keys())):
            c0, v0, f10 = pre.get(ds, (0.0, 0.0, 0.0))
            c1, v1, f11 = post.get(ds, (0.0, 0.0, 0.0))
            w.writerow({
                "dataset": ds,
                "pre_correctness": c0,
                "pre_coverage": v0,
                "pre_f1": f10,
                "post_correctness": c1,
                "post_coverage": v1,
                "post_f1": f11,
                "delta_correctness": round(c1 - c0, 4),
                "delta_coverage": round(v1 - v0, 4),
                "delta_f1": round(f11 - f10, 4),
            })
    print(f"Wrote comparison to: {out_path}")


if __name__ == "__main__":
    main()
