#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LaneID Hyperparameter Tuning

Runs grid search over LaneID parameters (min_samples, max_level, min_distance),
executes the LaneID pipeline and evaluates F1 against GT at a given tolerance.

Outputs:
- Per-run centerlines copied to: EvalBaseline/output/laneid/tuning/<dataset>/run_<params>/centerlines.geojson
- Aggregated CSV: EvalBaseline/output/laneid/tuning/laneid_tuning_results.csv
- Best-per-dataset JSON: EvalBaseline/output/laneid/tuning/best_params_<dataset>.json
- The best run is also re-run to write its centerlines to the default
  EvalBaseline/output/laneid/<dataset>/centerlines.geojson for downstream use.

Usage example:
  python EvalBaseline/tune_laneid.py --dataset all --tolerance 10 \
    --min-samples 3 5 7 --max-level 2 3 4 --min-distance 0.05 0.1 0.2
"""

import argparse
import csv
import json
import shutil
import sys
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

# Allow running as a script directly: python EvalBaseline/tune_laneid.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Local imports
from evaluation.config import (
    DATASETS,
    DATASET_PKLS,
    OUTPUT_DIR_LANEID,
)
from evaluation.eval_laneid import run_laneid  # writes to OUTPUT_DIR_LANEID/<dataset>
from evaluation.evaluate_against_gt import evaluate_dataset  # returns list of dict rows


TUNING_DIR = OUTPUT_DIR_LANEID / "tuning"
TUNING_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "dataset",
    "min_samples",
    "max_level",
    "min_distance",
    "tolerance_m",
    "correctness",
    "coverage",
    "f1",
    "pred_len_m",
    "gt_len_m",
    "runtime_sec",
    "run_dir",
]


def run_id(min_samples: int, max_level: int, min_distance: float) -> str:
    return f"ms{min_samples}_ml{max_level}_md{min_distance:g}"


def write_centerlines_copy(dataset: str, dest_dir: Path) -> None:
    """Copy the default centerlines.geojson into dest_dir for archival."""
    src = OUTPUT_DIR_LANEID / dataset / "centerlines.geojson"
    if src.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / "centerlines.geojson")


def evaluate_laneid_row(rows: List[Dict]) -> Tuple[float, Dict]:
    """Return (f1, row) for the LaneID method from evaluate_dataset rows."""
    for r in rows:
        if r.get("method") == "LaneID":
            return float(r.get("f1", 0.0)), r
    return 0.0, {}


def grid_search(
    dataset: str,
    tol_m: float,
    min_samples_list: List[int],
    max_level_list: List[int],
    min_distance_list: List[float],
    skip_existing: bool = True,
    verbose: bool = False,
) -> Tuple[Dict, List[Dict]]:
    """Run grid search for a dataset. Returns (best_record, all_records)."""
    assert dataset in DATASET_PKLS, f"Unknown dataset {dataset}"
    all_records: List[Dict] = []
    best_record: Dict = {}
    best_f1 = -1.0

    ds_tune_dir = TUNING_DIR / dataset
    ds_tune_dir.mkdir(parents=True, exist_ok=True)

    for ms, ml, md in product(min_samples_list, max_level_list, min_distance_list):
        rid = run_id(ms, ml, md)
        run_dir = ds_tune_dir / f"run_{rid}"
        if skip_existing and (run_dir / "centerlines.geojson").exists():
            # Evaluate directly from archived output without touching default path
            rows = evaluate_dataset(dataset, tol_m=tol_m, laneid_geojson_path=str(run_dir / "centerlines.geojson"))
            f1, laneid_row = evaluate_laneid_row(rows)
            record = {
                "dataset": dataset,
                "min_samples": ms,
                "max_level": ml,
                "min_distance": md,
                "tolerance_m": tol_m,
                "correctness": laneid_row.get("correctness", 0.0),
                "coverage": laneid_row.get("coverage", 0.0),
                "f1": f1,
                "pred_len_m": laneid_row.get("pred_len_m", 0.0),
                "gt_len_m": laneid_row.get("gt_len_m", 0.0),
                "runtime_sec": None,
                "run_dir": str(run_dir),
            }
            all_records.append(record)
            if f1 > best_f1:
                best_f1 = f1
                best_record = record
            if verbose:
                print(f"[SKIP-EXISTING] {dataset} {rid}: f1={f1}")
            continue

        if verbose:
            print(f"[RUN] {dataset} {rid}")
        t0 = time.perf_counter()
        # Run LaneID pipeline (writes default centerlines for dataset)
        _ = run_laneid(
            dataset,
            min_samples=ms,
            max_level=ml,
            min_distance=md,
            verbose=verbose,
            show_plots=False,
        )
        dt = time.perf_counter() - t0

        # Copy centerlines to archival run directory
        write_centerlines_copy(dataset, run_dir)

        # Evaluate
        rows = evaluate_dataset(dataset, tol_m=tol_m)
        f1, laneid_row = evaluate_laneid_row(rows)
        record = {
            "dataset": dataset,
            "min_samples": ms,
            "max_level": ml,
            "min_distance": md,
            "tolerance_m": tol_m,
            "correctness": laneid_row.get("correctness", 0.0),
            "coverage": laneid_row.get("coverage", 0.0),
            "f1": f1,
            "pred_len_m": laneid_row.get("pred_len_m", 0.0),
            "gt_len_m": laneid_row.get("gt_len_m", 0.0),
            "runtime_sec": round(dt, 3),
            "run_dir": str(run_dir),
        }
        all_records.append(record)
        if f1 > best_f1:
            best_f1 = f1
            best_record = record
        if verbose:
            print(f"[DONE] {dataset} {rid}: f1={f1} (dt={dt:.2f}s)")

    # Ensure best centerlines are present at default path by re-running best
    if best_record:
        if verbose:
            print(f"[BEST] {dataset}: f1={best_record['f1']} @ ms={best_record['min_samples']} ml={best_record['max_level']} md={best_record['min_distance']}")
        _ = run_laneid(
            dataset,
            min_samples=int(best_record["min_samples"]),
            max_level=int(best_record["max_level"]),
            min_distance=float(best_record["min_distance"]),
            verbose=verbose,
            show_plots=False,
        )

    return best_record, all_records


def write_results_csv(rows: List[Dict]) -> Path:
    out_csv = TUNING_DIR / "laneid_tuning_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Grid search tuning for LaneID")
    p.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    p.add_argument("--tolerance", type=float, default=10.0, help="evaluation tolerance in meters")
    p.add_argument("--min-samples", nargs="+", type=int, default=[3, 5, 7], help="grid values for min_samples")
    p.add_argument("--max-level", nargs="+", type=int, default=[2, 3, 4], help="grid values for max_level")
    p.add_argument("--min-distance", nargs="+", type=float, default=[0.05, 0.1, 0.2], help="grid values for min_distance")
    p.add_argument("--no-skip-existing", action="store_true", help="do not skip existing archived runs")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    all_rows: List[Dict] = []
    best_map: Dict[str, Dict] = {}

    for ds in datasets:
        print(f"\n=== Tuning LaneID on {ds} @ tol={args.tolerance} m ===")
        best, rows = grid_search(
            ds,
            tol_m=args.tolerance,
            min_samples_list=args.min_samples,
            max_level_list=args.max_level,
            min_distance_list=args.min_distance,
            skip_existing=(not args.no_skip_existing),
            verbose=args.verbose,
        )
        all_rows.extend(rows)
        best_map[ds] = best

        # Save best params JSON for this dataset
        best_json = TUNING_DIR / f"best_params_{ds}.json"
        with open(best_json, "w") as f:
            json.dump(best, f, indent=2)
        print(f"Best for {ds}: f1={best.get('f1')} params={{'min_samples': {best.get('min_samples')}, 'max_level': {best.get('max_level')}, 'min_distance': {best.get('min_distance')}}}")

    out_csv = write_results_csv(all_rows)
    print(f"\nSummary written: {out_csv}")


if __name__ == "__main__":
    main()
