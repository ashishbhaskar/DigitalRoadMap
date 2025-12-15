#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepMG Hyperparameter Tuning

Runs grid search over DeepMG training parameters (learning rate, lambda, beta1, batch_size),
trains models and evaluates F1 against GT at a given tolerance.

Outputs:
- Per-run models saved to: Baselines/DeepMG/geometry_translation/checkpoints/<model_name>/
- Per-run predictions copied to: evaluation/output/deepmg/tuning/<dataset>/run_<params>/
- Aggregated CSV: evaluation/output/deepmg/tuning/deepmg_tuning_results.csv
- Best-per-dataset JSON: evaluation/output/deepmg/tuning/best_params_<dataset>.json

Usage example:
  python EvalBaseline/tune_deepmg.py --dataset all --tolerance 10 \
    --lr 0.0001 0.0002 0.0005 --lam 0.1 0.2 0.35 --beta1 0.5 0.9 --batch-size 4 8
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

# Allow running as a script directly: python EvalBaseline/tune_deepmg.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Local imports
from evaluation.config import (
    DATASETS,
    DATASET_PKLS,
)
from evaluation.evaluate_against_gt import evaluate_dataset

# DeepMG paths
DEEPMG_ROOT = PROJECT_ROOT / "methods" / "baselines" / "deepmg"
GEOMETRY_TRANSLATION_ROOT = DEEPMG_ROOT / "geometry_translation"
CHECKPOINTS_DIR = GEOMETRY_TRANSLATION_ROOT / "checkpoints"
RESULTS_DIR = GEOMETRY_TRANSLATION_ROOT / "results"

# Tuning output directory
TUNING_DIR = PROJECT_ROOT / "evaluation" / "output" / "deepmg" / "tuning"
TUNING_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "dataset",
    "lr",
    "lam",
    "beta1",
    "batch_size",
    "n_epochs",
    "tolerance_m",
    "correctness",
    "coverage",
    "f1",
    "pred_len_m",
    "gt_len_m",
    "runtime_sec",
    "model_name",
    "run_dir",
]


def run_id(lr: float, lam: float, beta1: float, batch_size: int) -> str:
    return f"lr{lr:g}_lam{lam:g}_b1{beta1:g}_bs{batch_size}"


def train_deepmg_model(
    dataset: str,
    lr: float,
    lam: float,
    beta1: float,
    batch_size: int,
    n_epochs: int = 10,
    verbose: bool = False
) -> Tuple[str, float]:
    """Train a DeepMG model with given parameters. Returns (model_name, runtime_sec)."""
    
    # Generate model name
    rid = run_id(lr, lam, beta1, batch_size)
    model_name = f"t2rnet_{dataset}_tuned_{rid}"
    
    # Check if model already exists
    model_checkpoint_dir = CHECKPOINTS_DIR / model_name
    if model_checkpoint_dir.exists() and (model_checkpoint_dir / "latest_net_Trans.pth").exists():
        if verbose:
            print(f"Model {model_name} already exists, skipping training")
        return model_name, 0.0
    
    # Prepare training command
    config_path = DEEPMG_ROOT / "data" / f"conf_{dataset}.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    # Run feature extraction first
    if verbose:
        print(f"Running feature extraction for {dataset}...")
    feat_cmd = [
        sys.executable, str(DEEPMG_ROOT / "geometry_translation" / "feature_extraction.py"),
        str(config_path)
    ]
    try:
        subprocess.run(
            feat_cmd,
            cwd=GEOMETRY_TRANSLATION_ROOT,
            capture_output=not verbose,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Feature extraction failed: {e}")
        if not verbose and e.stdout:
            print("STDOUT:", e.stdout)
        if not verbose and e.stderr:
            print("STDERR:", e.stderr)
        raise

    # Read output directory from config
    with open(config_path) as f:
        conf_data = json.load(f)
    # Handle relative path in config
    raw_out_dir = conf_data.get("dataset", {}).get("out_dir", "./data/pickle_processed")
    # Resolution assuming relative to feature_extraction execution CWD (GEOMETRY_TRANSLATION_ROOT) or ROOT?
    # Original config says "./data/pickle_processed".
    # feature_extraction runs in GEOMETRY_TRANSLATION_ROOT? No, previously I ran it there.
    # Code says: out_dir = dataset_conf.get('out_dir', './data/pickle_processed')
    # If run from where? "feature_extraction.py" uses os.path for h5 saving.
    # Ideally we resolve it relative to DEEPMG_ROOT if it starts with ./data?
    # Let's assume absolute path is best.
    if raw_out_dir.startswith("."):
        # Assuming relative to DEEPMG_ROOT/geometry_translation if run there?
        # Actually usually relative to where script is run. if cwd=GEOMETRY_TRANSLATION_ROOT
        data_dir = GEOMETRY_TRANSLATION_ROOT / raw_out_dir
    else:
        data_dir = Path(raw_out_dir)
    
    # Resolve to avoid .. in path being issues
    data_dir = data_dir.resolve()
    
    train_cmd = [
        sys.executable, "train.py",
        "--dataroot", str(data_dir),
        "--name", model_name,
        "--model", "t2rnet",
        "--dataset_mode", "pickle",
        "--lr", str(lr),
        "--lam", str(lam),
        "--beta1", str(beta1),
        "--batch_size", str(batch_size),
        "--n_epochs", str(n_epochs),
        "--sample_interval", "4",
        "--gpu_ids", "-1",
        "--no_html"
    ]
    
    if verbose:
        print(f"Training command: {' '.join(train_cmd)}")
    
    # Run training
    t0 = time.perf_counter()
    try:
        result = subprocess.run(
            train_cmd,
            cwd=GEOMETRY_TRANSLATION_ROOT,
            capture_output=not verbose,
            text=True,
            check=True
        )
        runtime_sec = time.perf_counter() - t0
        if verbose:
            print(f"Training completed in {runtime_sec:.2f}s")
        return model_name, runtime_sec
    except subprocess.CalledProcessError as e:
        print(f"Training failed: {e}")
        if not verbose and e.stdout:
            print("STDOUT:", e.stdout)
        if not verbose and e.stderr:
            print("STDERR:", e.stderr)
        raise


def test_and_stitch_model(dataset: str, model_name: str, verbose: bool = False) -> str:
    """Run testing and region stitching for a trained model. Returns path to pred_thinned.png."""
    
    config_path = DEEPMG_ROOT / "data" / f"conf_{dataset}.json"
    
    # Read output directory from config
    with open(config_path) as f:
        conf_data = json.load(f)
    raw_out_dir = conf_data.get("dataset", {}).get("out_dir", "./data/pickle_processed")
    if raw_out_dir.startswith("."):
        data_dir = GEOMETRY_TRANSLATION_ROOT / raw_out_dir
    else:
        data_dir = Path(raw_out_dir)
    data_dir = data_dir.resolve()

    # Test command
    test_cmd = [
        sys.executable, "test.py",
        "--dataroot", str(data_dir),
        "--name", model_name,
        "--model", "t2rnet",
        "--dataset_mode", "pickle",
        "--epoch", "latest",
        "--gpu_ids", "-1"
    ]
    
    # Run testing
    try:
        subprocess.run(
            test_cmd,
            cwd=GEOMETRY_TRANSLATION_ROOT,
            capture_output=not verbose,
            text=True,
            check=True
        )
        if verbose:
            print(f"Testing completed for {model_name}")
    except subprocess.CalledProcessError as e:
        print(f"Testing failed: {e}")
        raise
    
    # Region concatenation
    tile_dir = RESULTS_DIR / model_name / "test_latest" / "images"
    concat_out_dir = RESULTS_DIR / model_name / "concat"
    concat_out_dir.mkdir(parents=True, exist_ok=True)
    
    concat_cmd = [
        sys.executable, "region_concatenation.py",
        "--conf_path", str(config_path),
        "--tile_path", str(tile_dir) + "/",
        "--results_path", str(concat_out_dir) + "/"
    ]
    
    try:
        subprocess.run(
            concat_cmd,
            cwd=GEOMETRY_TRANSLATION_ROOT,
            capture_output=not verbose,
            text=True,
            check=True
        )
        if verbose:
            print(f"Region concatenation completed for {model_name}")
    except subprocess.CalledProcessError as e:
        print(f"Region concatenation failed: {e}")
        raise
    
    # Return path to prediction
    pred_path = RESULTS_DIR / model_name / "concat" / "pred_thinned.png"
    if not pred_path.exists():
        pred_path = RESULTS_DIR / model_name / "concat" / "pred.png"
    
    return str(pred_path)


def copy_prediction_for_archival(pred_path: str, dest_dir: Path) -> None:
    """Copy prediction files to archival directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if os.path.exists(pred_path):
        shutil.copy2(pred_path, dest_dir / Path(pred_path).name)


def evaluate_deepmg_row(rows: List[Dict]) -> Tuple[float, Dict]:
    """Return (f1, row) for the DeepMG method from evaluate_dataset rows."""
    for r in rows:
        if r.get("method") == "DeepMG":
            return float(r.get("f1", 0.0)), r
    return 0.0, {}


def grid_search(
    dataset: str,
    tol_m: float,
    lr_list: List[float],
    lam_list: List[float],
    beta1_list: List[float],
    batch_size_list: List[int],
    n_epochs: int = 10,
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

    for lr, lam, beta1, batch_size in product(lr_list, lam_list, beta1_list, batch_size_list):
        rid = run_id(lr, lam, beta1, batch_size)
        run_dir = ds_tune_dir / f"run_{rid}"
        model_name = f"t2rnet_{dataset}_tuned_{rid}"
        
        if skip_existing and run_dir.exists() and any(run_dir.glob("pred*.png")):
            # Evaluate from archived prediction
            pred_files = list(run_dir.glob("pred_thinned.png")) or list(run_dir.glob("pred.png"))
            if pred_files:
                pred_path = str(pred_files[0])
                rows = evaluate_dataset(dataset, tol_m=tol_m, deepmg_pred_path=pred_path)
                f1, deepmg_row = evaluate_deepmg_row(rows)
                record = {
                    "dataset": dataset,
                    "lr": lr,
                    "lam": lam,
                    "beta1": beta1,
                    "batch_size": batch_size,
                    "n_epochs": n_epochs,
                    "tolerance_m": tol_m,
                    "correctness": deepmg_row.get("correctness", 0.0),
                    "coverage": deepmg_row.get("coverage", 0.0),
                    "f1": f1,
                    "pred_len_m": deepmg_row.get("pred_len_m", 0.0),
                    "gt_len_m": deepmg_row.get("gt_len_m", 0.0),
                    "runtime_sec": None,
                    "model_name": model_name,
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
        
        # Train model
        try:
            model_name, runtime_sec = train_deepmg_model(
                dataset, lr, lam, beta1, batch_size, n_epochs, verbose
            )
            
            # Test and stitch
            pred_path = test_and_stitch_model(dataset, model_name, verbose)
            
            # Copy for archival
            copy_prediction_for_archival(pred_path, run_dir)
            
            # Evaluate
            rows = evaluate_dataset(dataset, tol_m=tol_m, deepmg_pred_path=pred_path)
            f1, deepmg_row = evaluate_deepmg_row(rows)
            
            record = {
                "dataset": dataset,
                "lr": lr,
                "lam": lam,
                "beta1": beta1,
                "batch_size": batch_size,
                "n_epochs": n_epochs,
                "tolerance_m": tol_m,
                "correctness": deepmg_row.get("correctness", 0.0),
                "coverage": deepmg_row.get("coverage", 0.0),
                "f1": f1,
                "pred_len_m": deepmg_row.get("pred_len_m", 0.0),
                "gt_len_m": deepmg_row.get("gt_len_m", 0.0),
                "runtime_sec": round(runtime_sec, 3),
                "model_name": model_name,
                "run_dir": str(run_dir),
            }
            all_records.append(record)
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
                "lr": lr,
                "lam": lam,
                "beta1": beta1,
                "batch_size": batch_size,
                "n_epochs": n_epochs,
                "tolerance_m": tol_m,
                "correctness": 0.0,
                "coverage": 0.0,
                "f1": 0.0,
                "pred_len_m": 0.0,
                "gt_len_m": 0.0,
                "runtime_sec": None,
                "model_name": model_name,
                "run_dir": str(run_dir),
            }
            all_records.append(record)

    return best_record, all_records


def write_results_csv(rows: List[Dict]) -> Path:
    out_csv = TUNING_DIR / "deepmg_tuning_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Grid search tuning for DeepMG")
    p.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    p.add_argument("--tolerance", type=float, default=10.0, help="evaluation tolerance in meters")
    p.add_argument("--lr", nargs="+", type=float, default=[0.0001, 0.0002, 0.0005], help="learning rates")
    p.add_argument("--lam", nargs="+", type=float, default=[0.1, 0.2, 0.35], help="lambda values")
    p.add_argument("--beta1", nargs="+", type=float, default=[0.5, 0.9], help="beta1 values")
    p.add_argument("--batch-size", nargs="+", type=int, default=[4, 8], help="batch sizes")
    p.add_argument("--n-epochs", type=int, default=10, help="number of training epochs")
    p.add_argument("--no-skip-existing", action="store_true", help="do not skip existing archived runs")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    all_rows: List[Dict] = []
    best_map: Dict[str, Dict] = {}

    for ds in datasets:
        print(f"\n=== Tuning DeepMG on {ds} @ tol={args.tolerance} m ===")
        best, rows = grid_search(
            ds,
            tol_m=args.tolerance,
            lr_list=args.lr,
            lam_list=args.lam,
            beta1_list=args.beta1,
            batch_size_list=getattr(args, 'batch_size'),
            n_epochs=args.n_epochs,
            skip_existing=(not args.no_skip_existing),
            verbose=args.verbose,
        )
        all_rows.extend(rows)
        best_map[ds] = best

        # Save best params JSON for this dataset
        best_json = TUNING_DIR / f"best_params_{ds}.json"
        with open(best_json, "w") as f:
            json.dump(best, f, indent=2)
        print(f"Best for {ds}: f1={best.get('f1')} params={{'lr': {best.get('lr')}, 'lam': {best.get('lam')}, 'beta1': {best.get('beta1')}, 'batch_size': {best.get('batch_size')}}}")

    out_csv = write_results_csv(all_rows)
    print(f"\nSummary written: {out_csv}")


if __name__ == "__main__":
    main()
