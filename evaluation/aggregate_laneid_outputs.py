import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

# Allow running as: python EvalBaseline/aggregate_laneid_outputs.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from evaluation.config import DATASETS, OUTPUT_DIR_LANEID


def centerline_length_from_geojson(geojson_path: Path) -> float:
    if not geojson_path.exists():
        return 0.0
    with open(geojson_path, 'r') as f:
        fc = json.load(f)
    total = 0.0
    for feat in fc.get('features', []):
        if feat.get('geometry', {}).get('type') != 'LineString':
            continue
        coords = feat['geometry'].get('coordinates') or []  # [ [lon, lat], ... ]
        if len(coords) < 2:
            continue
        # Convert to [lat, lon] shape like eval_laneid.centerline_length expects
        arr = np.array([[c[1], c[0]] for c in coords], dtype=float)
        diffs = np.diff(arr, axis=0)
        seglens = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)
        total += float(seglens.sum())
    return total


def read_cluster_sizes(csv_path: Path) -> List[int]:
    sizes: List[int] = []
    if not csv_path.exists():
        return sizes
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                sizes.append(int(row['num_trajectories']))
            except Exception:
                continue
    return sizes


def aggregate() -> List[Dict]:
    rows: List[Dict] = []
    for ds in DATASETS:
        out_dir = OUTPUT_DIR_LANEID / ds
        geojson = out_dir / 'centerlines.geojson'
        sizes_csv = out_dir / 'cluster_sizes.csv'
        if not out_dir.exists():
            continue
        sizes = read_cluster_sizes(sizes_csv)
        total_len = centerline_length_from_geojson(geojson)
        rows.append({
            'dataset': ds,
            'num_clusters': len(sizes),
            'cluster_sizes': json.dumps(sizes),
            'total_centerline_length': round(total_len, 6),
            'output_dir': str(out_dir),
        })
    return rows


def write_summary(rows: List[Dict]) -> Path:
    OUTPUT_DIR_LANEID.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR_LANEID / 'summary_metrics.csv'
    fields = ['dataset', 'num_clusters', 'cluster_sizes', 'total_centerline_length', 'output_dir']
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    return out_csv


if __name__ == '__main__':
    rows = aggregate()
    out = write_summary(rows)
    print(f'LaneID aggregated summary written: {out}')
