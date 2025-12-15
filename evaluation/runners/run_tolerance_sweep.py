#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sweep evaluation tolerances for selected baselines (LaneID, Ahmed2012, DeepMG, Arman)
without overwriting prior combined CSVs. Uses tuned LaneID outputs if present.

Writes: EvalBaseline/output/combined/coverage_correctness_f1_all_tolerances_tuned.csv
(If the file already exists, appends an auto-incrementing suffix: _tuned_1.csv, _tuned_2.csv, ...)

Usage:
  python EvalBaseline/runners/run_tolerance_sweep.py --dataset all \
      --tolerances 5 7.5 10 12.5 15 20

This script assumes the tuned LaneID centerlines are present at
EvalBaseline/output/laneid/<dataset>/centerlines.geojson (as ensured by the tuner).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Dict, List, Tuple, DefaultDict

# Allow running as a script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import DATASETS, OUTPUT_DIR_LANEID  # noqa: E402
from evaluation.evaluate_against_gt import evaluate_dataset  # noqa: E402

COMBINED_OUT_DIR = PROJECT_ROOT / "EvalBaseline" / "output" / "combined"
DEFAULT_NAME = "coverage_correctness_f1_all_tolerances_tuned.csv"
FIELDS = [
    "dataset",
    "method",
    "tolerance_m",
    "correctness",
    "coverage",
    "f1",
    "pred_len_m",
    "gt_len_m",
    # Extended metrics from evaluator
    "gt2pred_p50_m",
    "gt2pred_p95_m",
    "pred2gt_p50_m",
    "pred2gt_p95_m",
    "apls_lite",
    "correctness_ci95_low",
    "correctness_ci95_high",
    "coverage_ci95_low",
    "coverage_ci95_high",
    "f1_ci95_low",
    "f1_ci95_high",
]


def unique_path(p: Path) -> Path:
    if not p.exists():
        return p
    stem = p.stem
    suffix = p.suffix
    parent = p.parent
    i = 1
    while True:
        cand = parent / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def new_sweep_dir(base: Path) -> Path:
    """Create a unique timestamped subdirectory under base/sweeps/ and return it."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    sweeps_dir = base / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    cand = sweeps_dir / ts
    i = 0
    while cand.exists():
        i += 1
        cand = sweeps_dir / f"{ts}_{i}"
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def _auc_trapz(xy: List[Tuple[float, float]]) -> float:
    if not xy:
        return 0.0
    xy2 = sorted(xy, key=lambda t: t[0])
    if len(xy2) == 1:
        return 0.0
    area = 0.0
    for (x0, y0), (x1, y1) in zip(xy2[:-1], xy2[1:]):
        dx = x1 - x0
        if dx <= 0:
            continue
        area += dx * (y0 + y1) * 0.5
    return float(area)


def _write_csv(path: Path, header: List[str], rows: List[Dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def main():
    ap = argparse.ArgumentParser(description="Tolerance sweep evaluation for baselines (uses tuned LaneID outputs if present)")
    ap.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    ap.add_argument("--tolerances", nargs="+", type=float, default=[5.0, 7.5, 10.0, 12.5, 15.0, 20.0])
    ap.add_argument("--out-file", type=str, default=str(COMBINED_OUT_DIR / DEFAULT_NAME))
    ap.add_argument("--laneid-best-archived", action="store_true", help="Use archived best-run LaneID centerlines from tuning JSON instead of default output path")
    ap.add_argument("--methods", type=str, default=None, help="Comma-separated list of methods to evaluate (e.g., 'LaneID,Ahmed2012,DeepMG,Arman')")
    ap.add_argument("--deepmg_geojson", type=str, default=None, help="Optional explicit DeepMG GeoJSON path (LineStrings in [lon,lat])")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    targets = DATASETS if args.dataset == "all" else [args.dataset]

    COMBINED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    default_out = str(COMBINED_OUT_DIR / DEFAULT_NAME)
    if args.out_file == default_out:
        # No custom path: create a new sweep directory and place default file inside
        sweep_dir = new_sweep_dir(COMBINED_OUT_DIR)
        out_path = sweep_dir / DEFAULT_NAME
    else:
        # Respect custom path; ensure parent exists and make file path unique if needed
        p = Path(args.out_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        out_path = unique_path(p)

    def best_laneid_geojson(dataset: str):
        """Return path to archived best-run centerlines if available, else None."""
        best_json = OUTPUT_DIR_LANEID / "tuning" / f"best_params_{dataset}.json"
        if not best_json.exists():
            return None
        try:
            import json
            with open(best_json, "r") as f:
                data = json.load(f)
            run_dir = data.get("run_dir")
            if not run_dir:
                return None
            p = Path(run_dir) / "centerlines.geojson"
            return p if p.exists() else None
        except Exception:
            return None

    all_rows: List[Dict] = []
    for ds in targets:
        for tol in args.tolerances:
            if args.verbose:
                print(f"Evaluating {ds} @ tol={tol} m ...")
            try:
                kwargs = {}
                if args.laneid_best_archived:
                    p = best_laneid_geojson(ds)
                    if p:
                        kwargs["laneid_geojson_path"] = str(p)
                if args.methods:
                    kwargs["methods"] = [m.strip() for m in args.methods.split(",")]
                if args.deepmg_geojson:
                    kwargs["deepmg_geojson_path"] = args.deepmg_geojson
                rows = evaluate_dataset(ds, tol_m=float(tol), **kwargs)
                all_rows.extend(rows)
            except Exception as e:
                print(f"[WARN] {ds} tol={tol} failed: {e}")

    # Write per-tolerance results
    _write_csv(out_path, FIELDS, all_rows)
    print(f"Wrote {len(all_rows)} rows to: {out_path}")

    # Compute AUC per dataset+method
    bykey: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    for r in all_rows:
        try:
            ds = str(r.get("dataset", ""))
            m = str(r.get("method", ""))
            tol = float(r.get("tolerance_m", 0.0))
            f1 = float(r.get("f1", 0.0))
        except Exception:
            continue
        bykey.setdefault((ds, m), []).append((tol, f1))

    auc_rows: List[Dict] = []
    for (ds, m), xy in bykey.items():
        if not xy:
            continue
        xs = sorted(t for t, _ in xy)
        tol_min = xs[0]
        tol_max = xs[-1]
        if len(xy) < 2:
            print(f"[WARN] AUC not computed for {ds}/{m}: only {len(xy)} tolerance point(s)")
            auc_rows.append({
                "dataset": ds,
                "method": m,
                "tol_min": tol_min,
                "tol_max": tol_max,
                "n_points": len(xy),
                "auc_f1": "",
                "auc_f1_norm": "",
            })
            continue
        auc = _auc_trapz(xy)
        span = max(1e-6, tol_max - tol_min)
        auc_norm = auc / span
        auc_rows.append({
            "dataset": ds,
            "method": m,
            "tol_min": tol_min,
            "tol_max": tol_max,
            "n_points": len(xy),
            "auc_f1": round(auc, 6),
            "auc_f1_norm": round(auc_norm, 6),
        })

    auc_by_ds_path = unique_path(out_path.parent / "auc_by_dataset.csv")
    _write_csv(auc_by_ds_path, ["dataset", "method", "tol_min", "tol_max", "n_points", "auc_f1", "auc_f1_norm"], auc_rows)
    print(f"Wrote AUC-by-dataset summary: {auc_by_ds_path}")

    # Overall AUC per method: average F1 across datasets at each tolerance, then integrate
    # Build tolerance -> method -> [f1]
    tol_methods: Dict[float, Dict[str, List[float]]] = {}
    for (ds, m), xy in bykey.items():
        for tol, f1 in xy:
            tol_methods.setdefault(tol, {}).setdefault(m, []).append(f1)

    overall_rows: List[Dict] = []
    methods = sorted({m for _, m in bykey.keys()})
    tols_sorted = sorted(tol_methods.keys())
    for m in methods:
        xy_mean: List[Tuple[float, float]] = []
        for t in tols_sorted:
            vals = tol_methods.get(t, {}).get(m, [])
            if not vals:
                continue
            xy_mean.append((t, sum(vals) / len(vals)))
        if not xy_mean:
            continue
        tol_min = xy_mean[0][0]
        tol_max = xy_mean[-1][0]
        if len(xy_mean) < 2:
            print(f"[WARN] Overall AUC not computed for {m}: only {len(xy_mean)} tolerance point(s)")
            overall_rows.append({
                "method": m,
                "tol_min": tol_min,
                "tol_max": tol_max,
                "n_points": len(xy_mean),
                "auc_f1": "",
                "auc_f1_norm": "",
            })
            continue
        auc = _auc_trapz(xy_mean)
        span = max(1e-6, tol_max - tol_min)
        auc_norm = auc / span
        overall_rows.append({
            "method": m,
            "tol_min": tol_min,
            "tol_max": tol_max,
            "n_points": len(xy_mean),
            "auc_f1": round(auc, 6),
            "auc_f1_norm": round(auc_norm, 6),
        })

    auc_overall_path = unique_path(out_path.parent / "auc_overall.csv")
    _write_csv(auc_overall_path, ["method", "tol_min", "tol_max", "n_points", "auc_f1", "auc_f1_norm"], overall_rows)
    print(f"Wrote AUC-overall summary: {auc_overall_path}")

    # Connectivity summary (APLS-lite) per dataset+method across tolerances
    conn_rows: List[Dict] = []
    for (ds, m), xy in bykey.items():
        vals = [float(r.get("apls_lite", 0.0)) for r in all_rows if str(r.get("dataset")) == ds and str(r.get("method")) == m]
        if not vals:
            continue
        vmin = min(vals); vmax = max(vals); vmean = sum(vals) / len(vals)
        conn_rows.append({
            "dataset": ds,
            "method": m,
            "apls_lite_mean": round(vmean, 6),
            "apls_lite_min": round(vmin, 6),
            "apls_lite_max": round(vmax, 6),
            "n_points": len(vals),
        })
    conn_path = unique_path(out_path.parent / "connectivity_by_dataset.csv")
    _write_csv(conn_path, ["dataset", "method", "apls_lite_mean", "apls_lite_min", "apls_lite_max", "n_points"], conn_rows)
    print(f"Wrote connectivity summary: {conn_path}")

    # Distance stats summary per dataset+method at tol closest to 10 m (fallback to mean)
    dist_rows: List[Dict] = []
    for (ds, m), xy in bykey.items():
        # Pick rows for this ds/m
        rows_dm = [r for r in all_rows if str(r.get("dataset")) == ds and str(r.get("method")) == m]
        if not rows_dm:
            continue
        # Choose closest tolerance to 10 m
        try:
            target_row = min(rows_dm, key=lambda r: abs(float(r.get("tolerance_m", 0.0)) - 10.0))
            tol_ref = float(target_row.get("tolerance_m", 0.0))
            gt2pred_p50 = float(target_row.get("gt2pred_p50_m", 0.0))
            gt2pred_p95 = float(target_row.get("gt2pred_p95_m", 0.0))
            pred2gt_p50 = float(target_row.get("pred2gt_p50_m", 0.0))
            pred2gt_p95 = float(target_row.get("pred2gt_p95_m", 0.0))
            dist_rows.append({
                "dataset": ds,
                "method": m,
                "tol_ref_m": tol_ref,
                "gt2pred_p50_m": gt2pred_p50,
                "gt2pred_p95_m": gt2pred_p95,
                "pred2gt_p50_m": pred2gt_p50,
                "pred2gt_p95_m": pred2gt_p95,
            })
        except Exception:
            # Fallback: mean across tolerances
            gp50 = [float(r.get("gt2pred_p50_m", 0.0)) for r in rows_dm]
            gp95 = [float(r.get("gt2pred_p95_m", 0.0)) for r in rows_dm]
            pp50 = [float(r.get("pred2gt_p50_m", 0.0)) for r in rows_dm]
            pp95 = [float(r.get("pred2gt_p95_m", 0.0)) for r in rows_dm]
            tol_ref = "mean"
            dist_rows.append({
                "dataset": ds,
                "method": m,
                "tol_ref_m": tol_ref,
                "gt2pred_p50_m": round(sum(gp50)/max(1,len(gp50)), 6),
                "gt2pred_p95_m": round(sum(gp95)/max(1,len(gp95)), 6),
                "pred2gt_p50_m": round(sum(pp50)/max(1,len(pp50)), 6),
                "pred2gt_p95_m": round(sum(pp95)/max(1,len(pp95)), 6),
            })

    dist_path = unique_path(out_path.parent / "distance_by_dataset.csv")
    _write_csv(dist_path, ["dataset", "method", "tol_ref_m", "gt2pred_p50_m", "gt2pred_p95_m", "pred2gt_p50_m", "pred2gt_p95_m"], dist_rows)
    print(f"Wrote distance summary: {dist_path}")


if __name__ == "__main__":
    main()
