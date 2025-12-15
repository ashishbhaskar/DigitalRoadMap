#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Arman Baseline Hyperparameter Tuning

Runs grid search over Arman pipeline parameters (f_q_diverge, f_q_merge, s_star_threshold, 
clustering parameters), executes the Arman pipeline and evaluates F1 against GT at a given tolerance.

Outputs:
- Per-run centerlines copied to: EvalBaseline/output/arman/tuning/<dataset>/run_<params>/centerlines.geojson
- Aggregated CSV: EvalBaseline/output/arman/tuning/arman_tuning_results.csv
- Best-per-dataset JSON: EvalBaseline/output/arman/tuning/best_params_<dataset>.json

Usage example:
  python EvalBaseline/tune_arman.py --dataset all --tolerance 10 \
    --f-q-diverge 0.025 0.035 0.045 --f-q-merge 0.017 0.027 0.037 --s-star-threshold 0.5 0.6 0.7
"""

import argparse
import csv
import json
import os
import pickle
import shutil
import sys
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

# Allow running as a script directly: python EvalBaseline/tune_arman.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Add Arman baseline to path
ARMAN_ROOT = PROJECT_ROOT / "methods" / "baselines" / "arman"
if str(ARMAN_ROOT) not in sys.path:
    sys.path.insert(0, str(ARMAN_ROOT))

# Local imports
from evaluation.config import (
    DATASETS,
    DATASET_PKLS,
)
from evaluation.evaluate_against_gt import evaluate_dataset

# Arman imports
from step1_network_segmentation import detect_nodes_and_segment
from step2_centerline_construction import construct_centerline
from step3_lane_identification import identify_lanes
from utils import project_to_utm

# Tuning output directory
TUNING_DIR = PROJECT_ROOT / "evaluation" / "output" / "arman" / "tuning"
TUNING_DIR.mkdir(parents=True, exist_ok=True)
TUNING_SUMMARIES_DIR = TUNING_DIR / "summaries"
TUNING_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "dataset",
    "f_q_diverge",
    "f_q_merge", 
    "s_star_threshold",
    "clustering_threshold",
    "tolerance_m",
    "correctness",
    "coverage",
    "f1",
    "pred_len_m",
    "gt_len_m",
    "runtime_sec",
    "run_dir",
]


def run_id(f_q_diverge: float, f_q_merge: float, s_star_threshold: float, clustering_threshold: float) -> str:
    return f"fqd{f_q_diverge:g}_fqm{f_q_merge:g}_sst{s_star_threshold:g}_ct{clustering_threshold:g}"


def run_arman_pipeline(
    dataset: str,
    f_q_diverge: float = 0.035,
    f_q_merge: float = 0.027,
    s_star_threshold: float = 0.60,
    clustering_threshold: float = 20.0,
    verbose: bool = False,
    run_step3: bool = False,
    export_dir: Optional[Path] = None,
) -> Tuple[gpd.GeoDataFrame, float]:
    """Run Arman pipeline with given parameters. Returns (centerlines_gdf, runtime_sec)."""
    
    # Load trajectory data
    pkl_path = DATASET_PKLS[dataset]
    if verbose:
        print(f"Loading trajectories from: {pkl_path}")
    
    try:
        with open(pkl_path, 'rb') as f:
            lines_list = pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load pickle: {e}")
    
    # Validate and build GeoDataFrame
    records = []
    for tid, geom in enumerate(lines_list):
        if isinstance(geom, LineString) and len(geom.coords) >= 2:
            records.append({'traj_id': tid, 'geometry': geom})
    
    if not records:
        raise RuntimeError("No valid LineStrings found")
    
    trajectories_gdf = gpd.GeoDataFrame(records, crs='EPSG:4326')
    if verbose:
        print(f"Loaded {len(trajectories_gdf)} trajectories")
    
    # Project to UTM for metric computations
    trajectories_gdf, utm_crs = project_to_utm(trajectories_gdf)
    
    t0 = time.perf_counter()
    
    # Step 1: Network Segmentation
    if verbose:
        print("Step 1: Detecting nodes and segmenting network...")
    segments = detect_nodes_and_segment(
        trajectories_gdf, 
        f_q_diverge=f_q_diverge, 
        f_q_merge=f_q_merge,
        clustering_threshold=clustering_threshold
    )
    if verbose:
        print(f"Network divided into {len(segments)} segment(s)")

    # Regroup by corridor_id to combine both directions for more stable centerlines
    corridor_groups = []
    try:
        if segments and all((isinstance(seg, gpd.GeoDataFrame) and 'corridor_id' in seg.columns) for seg in segments):
            by_cid = {}
            for seg in segments:
                for cid, grp in seg.groupby('corridor_id'):
                    by_cid.setdefault(cid, []).append(grp)
            for cid, parts in by_cid.items():
                merged = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
                corridor_groups.append(merged)
        else:
            corridor_groups = segments
    except Exception:
        corridor_groups = segments
    if verbose:
        print(f"Regrouped into {len(corridor_groups)} corridor group(s)")
    
    all_centerlines = []
    
    # Process each corridor group
    for i, segment_gdf in enumerate(corridor_groups):
        # Allow relaxing this for sparse intersections via env var
        min_traj = int(os.environ.get('ARMAN_MIN_TRAJ_PER_CORRIDOR', '10'))
        if len(segment_gdf) < min_traj:
            if verbose:
                print(f"Corridor {i+1} has too few trajectories (<{min_traj}), skipping")
            continue
        
        # Step 2: Road Centerline Construction
        if verbose:
            print(f"Step 2: Constructing centerline for corridor {i+1}/{len(corridor_groups)}...")
        # Optional Step 2 controls via environment variables (defaults preserve behavior)
        step2_dx = int(float(os.environ.get('ARMAN_STEP2_DX', '10')))
        step2_topk = os.environ.get('ARMAN_STEP2_TOPK')
        step2_topk_val = int(step2_topk) if (step2_topk is not None and step2_topk != '') else None
        step2_unique = os.environ.get('ARMAN_STEP2_UNIQUE', '1') not in ('0', 'false', 'False')
        # Default to disabling z-filter per Step 2 note (retain highly dissimilar pairs)
        step2_use_z = os.environ.get('ARMAN_STEP2_USE_Z', '0') not in ('0', 'false', 'False')
        export_step2_debug = os.environ.get('ARMAN_EXPORT_STEP2_DEBUG', '0') not in ('0', 'false', 'False')

        debug_dir = None
        if export_step2_debug and export_dir is not None:
            # Place debug artifacts under run_dir/corridor_i/step2_debug
            debug_dir = export_dir / f"corridor_{i+1}" / "step2_debug"

        centerline = construct_centerline(
            segment_gdf,
            s_star_threshold=s_star_threshold,
            dx=step2_dx,
            top_k_pairs=step2_topk_val,
            unique_pair_members=step2_unique,
            use_z_filter=step2_use_z,
            debug_dir=str(debug_dir) if debug_dir is not None else None,
        )
        if centerline is None:
            if verbose:
                print(f"Could not construct centerline for corridor {i+1}")
            continue
        
        # Convert centerline to GeoDataFrame
        # construct_centerline returns a GeoSeries with a single shapely LineString.
        # Extract the shapely geometry to avoid writing a GeoSeries object as geometry.
        if isinstance(centerline, gpd.GeoSeries) and len(centerline) > 0:
            geom = centerline.iloc[0]
        else:
            geom = centerline
        centerline_gdf = gpd.GeoDataFrame(
            [{'segment_id': (segment_gdf['corridor_id'].iloc[0] if 'corridor_id' in segment_gdf.columns and len(segment_gdf) > 0 else i), 'geometry': geom}],
            crs=utm_crs
        )
        all_centerlines.append(centerline_gdf)

        # Optional Step 3: Lane Identification per corridor group
        if run_step3:
            try:
                # Build points with propagated direction labels
                points_list = []
                for _, row in segment_gdf.iterrows():
                    t_id = row['traj_id'] if 'traj_id' in row and pd.notna(row['traj_id']) else row.get('original_traj_id', None)
                    for xy in row.geometry.coords:
                        rec = {'geometry': Point(xy)}
                        if t_id is not None:
                            rec['traj_id'] = t_id
                        if 'direction' in segment_gdf.columns:
                            rec['direction'] = row['direction']
                        points_list.append(rec)
                points_gdf = gpd.GeoDataFrame(points_list, crs=utm_crs)

                lanes_gdf, lane_boundaries = identify_lanes(points_gdf, centerline)
                if lanes_gdf is None:
                    if verbose:
                        print(f"  [Step3] Lane identification returned no result for corridor {i+1}")
                else:
                    if verbose:
                        print(f"  [Step3] Identified {lanes_gdf['lane'].nunique()} lanes for corridor {i+1}")
                    # Export artifacts if requested
                    if export_dir is not None:
                        cdir = export_dir / f"corridor_{i+1}"
                        cdir.mkdir(parents=True, exist_ok=True)
                        # Save lanes points and lane boundaries in WGS84 for portability
                        try:
                            lanes_out = lanes_gdf.to_crs('EPSG:4326')
                            lanes_out.to_file(cdir / 'lanes_points.geojson', driver='GeoJSON')
                        except Exception:
                            pass
                        try:
                            if lane_boundaries:
                                lb_gdf = gpd.GeoDataFrame({'geometry': lane_boundaries}, crs=utm_crs)
                                lb_out = lb_gdf.to_crs('EPSG:4326')
                                lb_out.to_file(cdir / 'lane_boundaries.geojson', driver='GeoJSON')
                        except Exception:
                            pass
            except Exception as e:
                if verbose:
                    print(f"  [Step3] Error during lane identification for corridor {i+1}: {e}")
    
    runtime_sec = time.perf_counter() - t0
    
    # Combine all centerlines
    if all_centerlines:
        combined_centerlines = pd.concat(all_centerlines, ignore_index=True)
        # Convert back to WGS84
        combined_centerlines = combined_centerlines.to_crs('EPSG:4326')
    else:
        # Return empty GeoDataFrame with proper structure
        combined_centerlines = gpd.GeoDataFrame(
            columns=['segment_id', 'geometry'], 
            crs='EPSG:4326'
        )
    
    return combined_centerlines, runtime_sec


def write_centerlines_copy(centerlines_gdf: gpd.GeoDataFrame, dest_dir: Path) -> None:
    """Save centerlines GeoDataFrame to dest_dir for archival."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    centerlines_path = dest_dir / "centerlines.geojson"
    if len(centerlines_gdf) > 0:
        centerlines_gdf.to_file(centerlines_path, driver='GeoJSON')
    else:
        # Create empty geojson file
        empty_gdf = gpd.GeoDataFrame(columns=['geometry'], crs='EPSG:4326')
        empty_gdf.to_file(centerlines_path, driver='GeoJSON')


def evaluate_arman_row(rows: List[Dict]) -> Tuple[float, Dict]:
    """Return (f1, row) for the Arman method from evaluate_dataset rows."""
    for r in rows:
        if r.get("method") == "Arman":
            return float(r.get("f1", 0.0)), r
    return 0.0, {}


def grid_search(
    dataset: str,
    tol_m: float,
    f_q_diverge_list: List[float],
    f_q_merge_list: List[float],
    s_star_threshold_list: List[float],
    clustering_threshold_list: List[float],
    skip_existing: bool = True,
    run_step3: bool = False,
    export_step3: bool = False,
    verbose: bool = False,
    run_suffix: str = "",
) -> Tuple[Dict, List[Dict]]:
    """Run grid search for a dataset. Returns (best_record, all_records)."""
    assert dataset in DATASET_PKLS, f"Unknown dataset {dataset}"
    all_records: List[Dict] = []
    best_record: Dict = {}
    best_f1 = -1.0

    ds_tune_dir = TUNING_DIR / dataset
    ds_tune_dir.mkdir(parents=True, exist_ok=True)

    for f_q_diverge, f_q_merge, s_star_threshold, clustering_threshold in product(
        f_q_diverge_list, f_q_merge_list, s_star_threshold_list, clustering_threshold_list
    ):
        rid = run_id(f_q_diverge, f_q_merge, s_star_threshold, clustering_threshold)
        suffix = run_suffix if run_suffix else ""
        run_dir = ds_tune_dir / f"run_{rid}{suffix}"
        
        if skip_existing and (run_dir / "centerlines.geojson").exists():
            # Evaluate directly from archived output
            rows = evaluate_dataset(dataset, tol_m=tol_m, arman_geojson_path=str(run_dir / "centerlines.geojson"))
            f1, arman_row = evaluate_arman_row(rows)
            record = {
                "dataset": dataset,
                "f_q_diverge": f_q_diverge,
                "f_q_merge": f_q_merge,
                "s_star_threshold": s_star_threshold,
                "clustering_threshold": clustering_threshold,
                "tolerance_m": tol_m,
                "correctness": arman_row.get("correctness", 0.0),
                "coverage": arman_row.get("coverage", 0.0),
                "f1": f1,
                "pred_len_m": arman_row.get("pred_len_m", 0.0),
                "gt_len_m": arman_row.get("gt_len_m", 0.0),
                "runtime_sec": None,
                "run_dir": str(run_dir),
            }
            all_records.append(record)
            # Append per-iteration result immediately
            _append_result_row(record)
            if f1 > best_f1:
                best_f1 = f1
                best_record = record
            if verbose:
                print(f"[SKIP-EXISTING] {dataset} {rid}: f1={f1}")
            continue

        if verbose:
            print(f"[RUN] {dataset} {rid}")
        
        try:
            # Run Arman pipeline
            centerlines_gdf, runtime_sec = run_arman_pipeline(
                dataset,
                f_q_diverge,
                f_q_merge,
                s_star_threshold,
                clustering_threshold,
                verbose,
                run_step3=run_step3 or export_step3,
                export_dir=run_dir if (run_step3 or export_step3) else None,
            )
            
            # Copy centerlines to archival run directory
            write_centerlines_copy(centerlines_gdf, run_dir)
            
            # Evaluate
            rows = evaluate_dataset(dataset, tol_m=tol_m, arman_geojson_path=str(run_dir / "centerlines.geojson"))
            f1, arman_row = evaluate_arman_row(rows)
            
            record = {
                "dataset": dataset,
                "f_q_diverge": f_q_diverge,
                "f_q_merge": f_q_merge,
                "s_star_threshold": s_star_threshold,
                "clustering_threshold": clustering_threshold,
                "tolerance_m": tol_m,
                "correctness": arman_row.get("correctness", 0.0),
                "coverage": arman_row.get("coverage", 0.0),
                "f1": f1,
                "pred_len_m": arman_row.get("pred_len_m", 0.0),
                "gt_len_m": arman_row.get("gt_len_m", 0.0),
                "runtime_sec": round(runtime_sec, 3),
                "run_dir": str(run_dir),
            }
            all_records.append(record)
            # Append per-iteration result immediately
            _append_result_row(record)
            if f1 > best_f1:
                best_f1 = f1
                best_record = record
            if verbose:
                print(f"[DONE] {dataset} {rid}: f1={f1} (dt={runtime_sec:.2f}s)")
                
        except Exception as e:
            print(f"[ERROR] {dataset} {rid}: {e}")
            # Record failed run
            record = {
                "dataset": dataset,
                "f_q_diverge": f_q_diverge,
                "f_q_merge": f_q_merge,
                "s_star_threshold": s_star_threshold,
                "clustering_threshold": clustering_threshold,
                "tolerance_m": tol_m,
                "correctness": 0.0,
                "coverage": 0.0,
                "f1": 0.0,
                "pred_len_m": 0.0,
                "gt_len_m": 0.0,
                "runtime_sec": None,
                "run_dir": str(run_dir),
            }
            all_records.append(record)
            # Append per-iteration result immediately
            _append_result_row(record)

    return best_record, all_records


def write_results_csv(rows: List[Dict], tag: Optional[str] = None) -> Path:
    """Write a timestamped summary CSV under tuning/summaries/ without touching the append-only aggregate.

    The per-iteration aggregate file is maintained by _append_result_row at
    EvalBaseline/output/arman/tuning/arman_tuning_results.csv and is never overwritten here.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"arman_tuning_results_{ts}{('_' + tag) if tag else ''}.csv"
    out_csv = TUNING_SUMMARIES_DIR / fname
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return out_csv


def _append_result_row(record: Dict) -> None:
    """Append a single record to the aggregate CSV immediately (write header if new)."""
    out_csv = TUNING_DIR / "arman_tuning_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({k: record.get(k, "") for k in FIELDS})


def main():
    p = argparse.ArgumentParser(description="Grid search tuning for Arman baseline")
    p.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    p.add_argument("--tolerance", type=float, default=10.0, help="evaluation tolerance in meters")
    p.add_argument("--f-q-diverge", nargs="+", type=float, default=[0.025, 0.035, 0.045], help="f_Q diverge thresholds")
    p.add_argument("--f-q-merge", nargs="+", type=float, default=[0.017, 0.027, 0.037], help="f_Q merge thresholds")
    p.add_argument("--s-star-threshold", nargs="+", type=float, default=[0.5, 0.6, 0.7], help="s* thresholds for centerline construction")
    p.add_argument("--clustering-threshold", nargs="+", type=float, default=[15.0, 20.0, 25.0], help="clustering distance thresholds")
    p.add_argument("--run-step3", action="store_true", help="run Step 3 lane identification per corridor group")
    p.add_argument("--export-step3", action="store_true", help="export Step 3 artifacts (lanes points and lane boundaries) under each run dir")
    p.add_argument("--no-skip-existing", action="store_true", help="do not skip existing archived runs")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--run-suffix", type=str, default="", help="suffix to append to run directory names (e.g., _relaxed)")
    args = p.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    all_rows: List[Dict] = []
    best_map: Dict[str, Dict] = {}

    for ds in datasets:
        print(f"\n=== Tuning Arman on {ds} @ tol={args.tolerance} m ===")
        best, rows = grid_search(
            ds,
            tol_m=args.tolerance,
            f_q_diverge_list=getattr(args, 'f_q_diverge'),
            f_q_merge_list=getattr(args, 'f_q_merge'),
            s_star_threshold_list=getattr(args, 's_star_threshold'),
            clustering_threshold_list=getattr(args, 'clustering_threshold'),
            run_step3=args.run_step3 or args.export_step3,
            export_step3=args.export_step3,
            skip_existing=(not args.no_skip_existing),
            verbose=args.verbose,
            run_suffix=args.run_suffix,
        )
        all_rows.extend(rows)
        best_map[ds] = best

        # Save best params JSON for this dataset
        best_json = TUNING_DIR / f"best_params_{ds}.json"
        with open(best_json, "w") as f:
            json.dump(best, f, indent=2)
        print(f"Best for {ds}: f1={best.get('f1')} params={{'f_q_diverge': {best.get('f_q_diverge')}, 'f_q_merge': {best.get('f_q_merge')}, 's_star_threshold': {best.get('s_star_threshold')}, 'clustering_threshold': {best.get('clustering_threshold')}}}")

    out_csv = write_results_csv(all_rows)
    print(f"\nSummary written: {out_csv}")


if __name__ == "__main__":
    main()
