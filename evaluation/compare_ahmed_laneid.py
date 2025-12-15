import csv
import sys
from pathlib import Path
from typing import Dict, List

# Allow running as: python EvalBaseline/compare_ahmed_laneid.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import OUTPUT_DIR as OUTPUT_DIR_AHMED
from evaluation.config import OUTPUT_DIR_LANEID


def read_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with open(csv_path, 'r') as f:
        return list(csv.DictReader(f))


def index_by_dataset(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {r.get('dataset', ''): r for r in rows if r.get('dataset')}


def combine() -> List[Dict[str, str]]:
    ahmed_csv = OUTPUT_DIR_AHMED / 'summary_metrics.csv'
    laneid_csv = OUTPUT_DIR_LANEID / 'summary_metrics.csv'

    ahmed_rows = index_by_dataset(read_rows(ahmed_csv))
    laneid_rows = index_by_dataset(read_rows(laneid_csv))

    datasets = sorted(set(ahmed_rows.keys()) | set(laneid_rows.keys()))

    combined: List[Dict[str, str]] = []
    for ds in datasets:
        a = ahmed_rows.get(ds, {})
        l = laneid_rows.get(ds, {})
        combined.append({
            'dataset': ds,
            'laneid_num_clusters': l.get('num_clusters', ''),
            'laneid_cluster_sizes': l.get('cluster_sizes', ''),
            'laneid_total_centerline_length': l.get('total_centerline_length', ''),
            'ahmed_eps_m': a.get('eps_m', ''),
            'ahmed_vertices': a.get('vertices', ''),
            'ahmed_edges': a.get('edges', ''),
            'ahmed_runtime_sec': a.get('runtime_sec', ''),
        })
    return combined


def write_combined(rows: List[Dict[str, str]]) -> Path:
    out_dir = OUTPUT_DIR_LANEID.parent / 'combined'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / 'ahmed_laneid_summary.csv'
    fields = [
        'dataset',
        'laneid_num_clusters', 'laneid_cluster_sizes', 'laneid_total_centerline_length',
        'ahmed_eps_m', 'ahmed_vertices', 'ahmed_edges', 'ahmed_runtime_sec',
    ]
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    return out_csv


if __name__ == '__main__':
    rows = combine()
    out = write_combined(rows)
    print(f'Combined summary written: {out}')
