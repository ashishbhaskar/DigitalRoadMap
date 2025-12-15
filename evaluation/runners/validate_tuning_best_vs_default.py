#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Validate that evaluation uses the tuned best-run LaneID centerlines by comparing
metrics between:
  (a) default path EvalBaseline/output/laneid/<dataset>/centerlines.geojson, and
  (b) archived best-run path from tuning JSON: EvalBaseline/output/laneid/tuning/<dataset>/run_*/centerlines.geojson

Writes a validation CSV without overwriting prior results.

Usage:
  python EvalBaseline/runners/validate_tuning_best_vs_default.py --dataset all --verbose
  python EvalBaseline/runners/validate_tuning_best_vs_default.py --dataset intersection --tolerance 10
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

# Allow running as a script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import DATASETS, OUTPUT_DIR_LANEID  # noqa: E402
from evaluation.evaluate_against_gt import evaluate_dataset  # noqa: E402

COMBINED_OUT_DIR = PROJECT_ROOT / "EvalBaseline" / "output" / "combined"
DEFAULT_NAME = "laneid_tuning_validation.csv"
FIELDS = [
    "dataset",
    "tolerance_m",
    # default
    "f1_default",
    "correctness_default",
    "coverage_default",
    "pred_len_default_m",
    # best archived
    "f1_archived",
    "correctness_archived",
    "coverage_archived",
    "pred_len_archived_m",
    # deltas
    "delta_f1",
    "delta_correctness",
    "delta_coverage",
    # meta
    "gt_len_m",
    "default_geojson",
    "archived_geojson",
    "run_dir",
]


def unique_path(p: Path) -> Path:
    if not p.exists():
        return p
    stem, suffix = p.stem, p.suffix
    parent = p.parent
    i = 1
    while True:
        cand = parent / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def load_best_json(dataset: str) -> Optional[Dict]:
    p = OUTPUT_DIR_LANEID / "tuning" / f"best_params_{dataset}.json"
    if not p.exists():
        return None
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return None


def first_laneid_row(rows: List[Dict]) -> Optional[Dict]:
    for r in rows:
        if r.get("method") == "LaneID":
            return r
    return None


def evaluate_pair(dataset: str, tol_m: float, archived_geojson: Optional[Path], verbose: bool = False) -> Dict:
    # Default evaluation (loads from OUTPUT_DIR_LANEID/<dataset>/centerlines.geojson)
    rows_default = evaluate_dataset(dataset, tol_m=tol_m)
    r_def = first_laneid_row(rows_default) or {}

    # Archived best-run evaluation from explicit path
    if archived_geojson is not None and archived_geojson.exists():
        rows_arch = evaluate_dataset(dataset, tol_m=tol_m, laneid_geojson_path=str(archived_geojson))
        r_arch = first_laneid_row(rows_arch) or {}
    else:
        r_arch = {}

    # Compose record
    f1_def = float(r_def.get("f1", 0.0) or 0.0)
    f1_arch = float(r_arch.get("f1", 0.0) or 0.0)
    rec = {
        "dataset": dataset,
        "tolerance_m": tol_m,
        "f1_default": round(f1_def, 4) if f1_def else 0.0,
        "correctness_default": r_def.get("correctness", 0.0) or 0.0,
        "coverage_default": r_def.get("coverage", 0.0) or 0.0,
        "pred_len_default_m": r_def.get("pred_len_m", 0.0) or 0.0,
        "f1_archived": round(f1_arch, 4) if f1_arch else 0.0,
        "correctness_archived": r_arch.get("correctness", 0.0) or 0.0,
        "coverage_archived": r_arch.get("coverage", 0.0) or 0.0,
        "pred_len_archived_m": r_arch.get("pred_len_m", 0.0) or 0.0,
        "delta_f1": round((f1_arch - f1_def), 4),
        "delta_correctness": round((float(r_arch.get("correctness", 0.0)) - float(r_def.get("correctness", 0.0))), 4),
        "delta_coverage": round((float(r_arch.get("coverage", 0.0)) - float(r_def.get("coverage", 0.0))), 4),
        "gt_len_m": r_def.get("gt_len_m", r_arch.get("gt_len_m", 0.0)) or 0.0,
    }
    if verbose:
        print(f"[VAL] {dataset} tol={tol_m}m default_f1={f1_def:.4f} archived_f1={f1_arch:.4f} delta={rec['delta_f1']:+.4f}")
    return rec


def main():
    ap = argparse.ArgumentParser(description="Validate that tuned best-run LaneID centerlines are used in evaluation")
    ap.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    ap.add_argument("--tolerance", type=float, default=None, help="tolerance in meters; default: use tolerance from best JSON or 10.0")
    ap.add_argument("--out-file", type=str, default=str(COMBINED_OUT_DIR / DEFAULT_NAME))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    targets = DATASETS if args.dataset == "all" else [args.dataset]
    COMBINED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = unique_path(Path(args.out_file))

    rows_out: List[Dict] = []
    for ds in targets:
        best = load_best_json(ds)
        tol = float(args.tolerance) if args.tolerance is not None else float(best.get("tolerance_m", 10.0) if best else 10.0)
        run_dir = None
        archived_geojson = None
        if best and isinstance(best.get("run_dir"), str):
            run_dir = Path(best["run_dir"]).resolve()
            archived_geojson = run_dir / "centerlines.geojson"
        rec = evaluate_pair(ds, tol_m=tol, archived_geojson=archived_geojson, verbose=args.verbose)
        rec.update({
            "default_geojson": str((OUTPUT_DIR_LANEID / ds / "centerlines.geojson").resolve()),
            "archived_geojson": str(archived_geojson.resolve()) if archived_geojson else "",
            "run_dir": str(run_dir) if run_dir else "",
        })
        rows_out.append(rec)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k, "") for k in FIELDS})

    print(f"Wrote validation CSV: {out_path}")


if __name__ == "__main__":
    main()
