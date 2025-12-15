import csv
import sys
from pathlib import Path
from typing import Dict, List

# Allow running as: python EvalBaseline/aggregate_ahmed_outputs.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import DATASETS, OUTPUT_DIR as OUTPUT_DIR_AHMED, AHMED_EPS_METERS


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    n = 0
    with open(p, 'r') as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def aggregate() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for ds in DATASETS:
        out_dir = OUTPUT_DIR_AHMED / ds
        v_file = out_dir / 'graph_vertices.txt'
        e_file = out_dir / 'graph_edges.txt'
        if not out_dir.exists():
            continue
        vertices = count_lines(v_file)
        edges = count_lines(e_file)
        rows.append({
            'dataset': ds,
            'eps_m': str(AHMED_EPS_METERS),
            'vertices': str(vertices),
            'edges': str(edges),
            'runtime_sec': '',
            'trips_dir': '',
            'out_dir': str(out_dir),
        })
    return rows


def write_summary(rows: List[Dict[str, str]]) -> Path:
    OUTPUT_DIR_AHMED.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR_AHMED / 'summary_metrics.csv'
    fields = ['dataset', 'eps_m', 'vertices', 'edges', 'runtime_sec', 'trips_dir', 'out_dir']
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    return out_csv


if __name__ == '__main__':
    rows = aggregate()
    out = write_summary(rows)
    print(f'Ahmed aggregated summary written: {out}')
