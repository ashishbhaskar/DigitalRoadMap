import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

# Allow running as a script directly: python EvalBaseline/eval_laneid.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import (
    DATASETS,
    DATASET_PKLS,
    OUTPUT_DIR_LANEID,
)

# Import LaneID pipeline
from methods.proposed_method.src.main import process_trajectories


def centerline_length(cl: "np.ndarray") -> float:
    if cl is None or len(cl) < 2:
        return 0.0
    diffs = np.diff(cl, axis=0)
    seglens = (diffs[:, 0] ** 2 + diffs[:, 1] ** 2) ** 0.5
    return float(seglens.sum())


essential_fields = [
    "dataset",
    "num_clusters",
    "cluster_sizes",
    "total_centerline_length",
    "output_dir",
]


def run_laneid(
    dataset: str,
    min_samples: int = 5,
    max_level: int = 3,
    min_distance: float = 0.1,
    verbose: bool = False,
    show_plots: Optional[bool] = None,
) -> Dict:
    if dataset not in DATASET_PKLS:
        raise ValueError(f"Unknown dataset: {dataset}")
    pkl = DATASET_PKLS[dataset]
    if not pkl.exists():
        raise FileNotFoundError(f"Pickle not found: {pkl}")

    out_dir = OUTPUT_DIR_LANEID / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run pipeline
    clusters, centerlines = process_trajectories(
        str(pkl),
        min_samples=min_samples,
        max_level=max_level,
        min_distance=min_distance,
        verbose=verbose,
        show_plots=show_plots,
    )

    # Metrics
    num_clusters = len(centerlines)
    cluster_sizes = [len(c) for c in clusters]
    total_centerline_length = sum(centerline_length(cl) for cl in centerlines)

    # Save centerlines as GeoJSON
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"cluster_index": i},
                # Assuming centerlines are [lat, lon]; if reversed, swap below
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(pt[1]), float(pt[0])] for pt in cl],
                },
            }
            for i, cl in enumerate(centerlines)
        ],
    }
    geojson_path = out_dir / "centerlines.geojson"
    with open(geojson_path, "w") as f:
        json.dump(fc, f)

    # Save a simple CSV of cluster sizes
    sizes_csv = out_dir / "cluster_sizes.csv"
    with open(sizes_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster_index", "num_trajectories"])
        for i, n in enumerate(cluster_sizes):
            w.writerow([i, n])

    return {
        "dataset": dataset,
        "num_clusters": num_clusters,
        "cluster_sizes": json.dumps(cluster_sizes),
        "total_centerline_length": round(total_centerline_length, 6),
        "output_dir": str(out_dir),
    }


def write_summary(rows: List[Dict]):
    OUTPUT_DIR_LANEID.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR_LANEID / "summary_metrics.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=essential_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in essential_fields})
    print(f"Summary written: {out_csv}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run LaneID pipeline across datasets and summarize")
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--max-level", type=int, default=3)
    parser.add_argument("--min-distance", type=float, default=0.1)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--show-plots", dest="show_plots", action="store_true", help="enable plotting (may block)")
    parser.add_argument("--no-show-plots", dest="show_plots", action="store_false", help="disable plotting")
    parser.set_defaults(show_plots=None)
    args = parser.parse_args()

    targets = DATASETS if args.dataset == "all" else [args.dataset]

    results: List[Dict] = []
    for ds in targets:
        print(f"\n=== LaneID | Dataset: {ds} ===")
        res = run_laneid(
            ds,
            min_samples=args.min_samples,
            max_level=args.max_level,
            min_distance=args.min_distance,
            verbose=args.verbose,
            show_plots=args.show_plots,
        )
        print(f"Result: clusters={res['num_clusters']} sizes={res['cluster_sizes']} length={res['total_centerline_length']}")
        results.append(res)

    write_summary(results)
    print("Done.")
