#!/usr/bin/env python3
import argparse
import csv
import os
import sys
from typing import List, Dict, Any, Tuple, DefaultDict
from collections import defaultdict

DEFAULT_SWEEP_CSV_TUNED = "coverage_correctness_f1_all_tolerances_tuned.csv"
DEFAULT_SWEEP_CSV = "coverage_correctness_f1_all_tolerances.csv"

METHOD_ORDER = ["LaneID", "Ahmed2012", "DeepMG", "Arman"]
DATASET_ORDER = ["intersection", "curved", "merge"]
DEFAULT_TOLS = [5.0, 7.5, 10.0, 12.5, 15.0, 20.0]


def _find_input_csv(sweep_dir: str) -> str:
    cand1 = os.path.join(sweep_dir, DEFAULT_SWEEP_CSV_TUNED)
    cand2 = os.path.join(sweep_dir, DEFAULT_SWEEP_CSV)
    if os.path.exists(cand1):
        return cand1
    if os.path.exists(cand2):
        return cand2
    raise FileNotFoundError(f"Neither {DEFAULT_SWEEP_CSV_TUNED} nor {DEFAULT_SWEEP_CSV} found in {sweep_dir}")


def read_sweep_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            # Normalize numeric types when present
            for k in ("tolerance_m", "tolerance", "f1", "f1_ci95_low", "f1_ci95_high"):
                if k in r and r[k] not in (None, ""):
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        pass
            # Backward compat for tolerance key
            if "tolerance_m" not in r and "tolerance" in r:
                r["tolerance_m"] = r["tolerance"]
            rows.append(r)
    return rows


def _sort_key_method(m: str) -> int:
    return METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER)


def _sort_key_dataset(ds: str) -> int:
    return DATASET_ORDER.index(ds) if ds in DATASET_ORDER else len(DATASET_ORDER)


def build_series(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, List[Tuple[float, float, float, float]]]]:
    # dataset -> method -> list of (tol, f1, ci_low, ci_high)
    series: Dict[str, Dict[str, List[Tuple[float, float, float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ds = r["dataset"]
        method = r["method"]
        tol = float(r["tolerance_m"])
        f1 = float(r["f1"]) if r.get("f1") not in (None, "") else None
        lo = float(r["f1_ci95_low"]) if r.get("f1_ci95_low") not in (None, "") else None
        hi = float(r["f1_ci95_high"]) if r.get("f1_ci95_high") not in (None, "") else None
        if f1 is None:
            continue
        series[ds][method].append((tol, f1, lo if lo is not None else f1, hi if hi is not None else f1))

    # sort by tolerance
    for ds, m_map in series.items():
        for m, lst in m_map.items():
            lst.sort(key=lambda t: t[0])
    return series


def plot_all(series: Dict[str, Dict[str, List[Tuple[float, float, float, float]]]], out_dir: str) -> List[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print("Matplotlib is required to plot. Please install it, e.g.: pip install matplotlib", file=sys.stderr)
        raise

    os.makedirs(out_dir, exist_ok=True)

    outputs: List[str] = []
    for ds in sorted(series.keys(), key=_sort_key_dataset):
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
        for method in sorted(series[ds].keys(), key=_sort_key_method):
            points = series[ds][method]
            tols = [p[0] for p in points]
            f1s = [p[1] for p in points]
            los = [p[2] for p in points]
            his = [p[3] for p in points]

            ax.plot(tols, f1s, marker='o', linewidth=2.0, label=method)
            # Shaded CI band if available
            if los and his:
                ax.fill_between(tols, los, his, alpha=0.15)

        ax.set_title(f"F1 vs Tolerance — {ds}")
        ax.set_xlabel("Tolerance (m)")
        ax.set_ylabel("F1")
        ax.set_xlim(min(DEFAULT_TOLS), max(DEFAULT_TOLS))
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks(DEFAULT_TOLS)
        ax.grid(True, linestyle='--', alpha=0.4)
        # Vertical reference at 10 m
        ax.axvline(10.0, color='k', linestyle=':', alpha=0.6)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()

        out_png = os.path.join(out_dir, f"f1_vs_tolerance_{ds}.png")
        fig.savefig(out_png)
        outputs.append(out_png)
        # Optional PDF for vector graphics
        out_pdf = os.path.join(out_dir, f"f1_vs_tolerance_{ds}.pdf")
        try:
            fig.savefig(out_pdf)
            outputs.append(out_pdf)
        except Exception:
            pass
        plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Plot F1 vs tolerance per dataset from a tolerance sweep CSV")
    parser.add_argument("--sweep_dir", required=True, help="Directory containing the sweep CSV outputs")
    parser.add_argument("--out_dir", default=None, help="Directory to write plots (default: sweep_dir)")
    args = parser.parse_args()

    in_csv = _find_input_csv(args.sweep_dir)
    rows = read_sweep_rows(in_csv)
    series = build_series(rows)

    out_dir = args.out_dir or args.sweep_dir
    outputs = plot_all(series, out_dir)
    for p in outputs:
        print(f"Wrote: {p}")


if __name__ == "__main__":
    main()
