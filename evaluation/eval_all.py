import csv
import time
import sys
from pathlib import Path
from typing import Dict, List

# Allow running as a script: python EvalBaseline/eval_all.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import (
    DATASETS,
    DATASET_PKLS,
    WORK_DIR,
    OUTPUT_DIR,
    AHMED_EPS_METERS,
)
from evaluation.converters.pickle_to_ahmed import convert_dataset
from evaluation.runners.run_ahmed import run_for_dataset


def parse_ahmed_outputs(dataset_name: str) -> Dict[str, int]:
    out_dir = OUTPUT_DIR / dataset_name
    vertices = 0
    edges = 0
    vfile = out_dir / "graph_vertices.txt"
    efile = out_dir / "graph_edges.txt"
    if vfile.exists():
        with open(vfile, 'r') as f:
            vertices = sum(1 for _ in f)
    if efile.exists():
        with open(efile, 'r') as f:
            edges = sum(1 for _ in f)
    return {"vertices": vertices, "edges": edges}


def run_pipeline(dataset_name: str, eps: float) -> Dict:
    pkl_path = DATASET_PKLS[dataset_name]
    input_dir = convert_dataset(dataset_name, pkl_path, WORK_DIR)
    t0 = time.time()
    run_for_dataset(dataset_name, eps_m=eps, verbose=True)
    secs = time.time() - t0
    m = parse_ahmed_outputs(dataset_name)
    return {
        "dataset": dataset_name,
        "eps_m": eps,
        "trips_dir": str(input_dir),
        "out_dir": str(OUTPUT_DIR / dataset_name),
        "runtime_sec": round(secs, 3),
        **m,
    }


def write_summary(rows: List[Dict]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR / "summary_metrics.csv"
    fieldnames = [
        "dataset",
        "eps_m",
        "vertices",
        "edges",
        "runtime_sec",
        "trips_dir",
        "out_dir",
    ]
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"Summary written: {out_csv}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Ahmed baseline end-to-end on datasets")
    parser.add_argument('--dataset', choices=DATASETS + ['all'], default='all', help='Dataset to run or all')
    parser.add_argument('--eps', type=float, default=AHMED_EPS_METERS, help='Epsilon (meters)')
    args = parser.parse_args()

    targets = DATASETS if args.dataset == 'all' else [args.dataset]

    results: List[Dict] = []
    for ds in targets:
        print(f"\n=== Dataset: {ds} | eps={args.eps} ===")
        res = run_pipeline(ds, eps=args.eps)
        print(f"Result: vertices={res['vertices']} edges={res['edges']} time={res['runtime_sec']}s")
        results.append(res)

    write_summary(results)
    print("Done.")
