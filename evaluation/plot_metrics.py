#!/usr/bin/env python3
"""
Publication-quality plotting for lane reconstruction benchmarking.

Reads the aggregated CSV at EvalBaseline/output/combined/coverage_correctness_f1_all_tolerances.csv
and produces:
- Per-dataset 3-panel (Correctness, Coverage, F1 vs tolerance)
- Per-dataset F1 vs tolerance
- F1 vs tolerance grid (all datasets, 1x3)
- Grouped bar chart at 10 m (F1 per method per dataset)

Outputs saved (PNG and PDF) to EvalBaseline/output/combined/plots/.
"""
from __future__ import annotations
import os
import csv
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# Visual style tuned for print-friendly, journal standards
mpl.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'lines.linewidth': 2.0,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'pdf.fonttype': 42,   # embed TrueType fonts (avoid Type 3)
    'ps.fonttype': 42,
    'text.usetex': False,
})

METHOD_ORDER = ["LaneID", "Ahmed2012", "DeepMG", "Arman"]
COLORS = {
    "LaneID": "#1f77b4",      # blue
    "Ahmed2012": "#ff7f0e",   # orange
    "DeepMG": "#2ca02c",     # green
    "Arman": "#d62728",       # red
}
MARKERS = {
    "LaneID": "o",
    "Ahmed2012": "s",
    "DeepMG": "^",
    "Arman": "D",
}
LINESTYLES = {
    "LaneID": "-",
    "Ahmed2012": "--",
    "DeepMG": ":",
    "Arman": "-.",
}
HATCHES = {
    "LaneID": "//",
    "Ahmed2012": "\\\\",
    "DeepMG": "..",
    "Arman": "xx",
}

PRETTY_DATASET = {
    "intersection": "Intersection",
    "curved": "Curved",
    "merge": "Merge",
}

METRICS = ["correctness", "coverage", "f1"]


def read_aggregated_csv(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def group_by_dataset(rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        grouped[r["dataset"]].append(r)
    return grouped


def get_sorted_tolerances(rows: List[Dict[str, str]]) -> List[float]:
    tols = sorted({float(r["tolerance_m"]) for r in rows})
    return tols


def build_series(rows: List[Dict[str, str]], metric: str) -> Dict[str, Tuple[List[float], List[float]]]:
    """Returns series per method: { method: (tolerances, values) }.
    Missing tolerances are filled with np.nan to keep aligned x across methods.
    """
    assert metric in METRICS
    tols = get_sorted_tolerances(rows)
    # Map (method, tol) -> value
    val_map: Dict[Tuple[str, float], float] = {}
    methods = set()
    for r in rows:
        m = r["method"]
        methods.add(m)
        t = float(r["tolerance_m"])
        try:
            val = float(r[metric])
        except ValueError:
            val = np.nan
        val_map[(m, t)] = val

    out: Dict[str, Tuple[List[float], List[float]]] = {}
    for m in sorted(methods, key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 999):
        ys = [val_map.get((m, t), np.nan) for t in tols]
        out[m] = (tols, ys)
    return out


def ensure_outdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_dataset_panel(dataset: str, rows: List[Dict[str, str]], outdir: str) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharex=True, sharey=True, constrained_layout=True)
    for ax, metric, title in zip(axs, METRICS, ["Correctness", "Coverage", "F1 score"]):
        series = build_series(rows, metric)
        for method, (tols, vals) in series.items():
            ax.plot(
                tols, vals,
                label=method,
                color=COLORS.get(method),
                marker=MARKERS.get(method, "o"),
                markersize=4,
                linestyle=LINESTYLES.get(method, "-"),
            )
        ax.set_title(title)
        ax.set_xlabel("Tolerance (m)")
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks(np.linspace(0, 1, 6))
    axs[0].set_ylabel("Score")
    # One legend for all
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(f"{PRETTY_DATASET.get(dataset, dataset)}: Metrics vs Tolerance", y=1.18, fontsize=12)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{dataset}_panel_metrics_vs_tolerance.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_dataset_f1(dataset: str, rows: List[Dict[str, str]], outdir: str) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
    series = build_series(rows, "f1")
    for method, (tols, vals) in series.items():
        ax.plot(
            tols, vals,
            label=method,
            color=COLORS.get(method),
            marker=MARKERS.get(method, "o"),
            markersize=4,
            linestyle=LINESTYLES.get(method, "-"),
        )
    ax.set_title(f"{PRETTY_DATASET.get(dataset, dataset)}")
    ax.set_xlabel("Tolerance (m)")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="lower right", frameon=False)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"f1_vs_tolerance_{dataset}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_f1_grid(all_rows: Dict[str, List[Dict[str, str]]], outdir: str) -> None:
    datasets = [d for d in ("intersection", "curved", "merge") if d in all_rows]
    if not datasets:
        return
    fig, axs = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.2), sharey=True, constrained_layout=True)
    if len(datasets) == 1:
        axs = [axs]
    for ax, d in zip(axs, datasets):
        series = build_series(all_rows[d], "f1")
        for method, (tols, vals) in series.items():
            ax.plot(
                tols, vals,
                label=method,
                color=COLORS.get(method),
                marker=MARKERS.get(method, "o"),
                markersize=4,
                linestyle=LINESTYLES.get(method, "-"),
            )
        ax.set_title(PRETTY_DATASET.get(d, d))
        ax.set_xlabel("Tolerance (m)")
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks(np.linspace(0, 1, 6))
    axs[0].set_ylabel("F1 score")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("F1 vs Tolerance Across Datasets", y=1.16, fontsize=12)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"f1_vs_tolerance_grid.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_bar_10m(all_rows: Dict[str, List[Dict[str, str]]], outdir: str, tol: float = 10.0) -> None:
    # Build matrix: rows=datasets, cols=methods
    datasets = [d for d in ("intersection", "curved", "merge") if d in all_rows]
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for d in datasets for r in all_rows[d])]

    values = np.full((len(datasets), len(methods)), np.nan)
    for i, d in enumerate(datasets):
        # Find F1 at specified tolerance (exact float match). Allow small epsilon matching.
        eps = 1e-6
        for j, m in enumerate(methods):
            f1 = np.nan
            for r in all_rows[d]:
                if r["method"] == m and abs(float(r["tolerance_m"]) - tol) < eps:
                    try:
                        f1 = float(r["f1"])
                    except ValueError:
                        f1 = np.nan
            values[i, j] = f1

    # Plot
    fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(methods))
    for j, m in enumerate(methods):
        ax.bar(
            x + (j - (len(methods)-1)/2) * width,
            values[:, j],
            width=width,
            label=m,
            color=COLORS.get(m),
            hatch=HATCHES.get(m, None),
            edgecolor='black',
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY_DATASET.get(d, d) for d in datasets])
    ax.set_ylabel("F1 score @ 10 m")
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"f1_bar_{int(tol)}m.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot benchmarking metrics from aggregated CSV.")
    parser.add_argument(
        "--input",
        default="EvalBaseline/output/combined/coverage_correctness_f1_all_tolerances.csv",
        help="Path to aggregated CSV",
    )
    parser.add_argument(
        "--outdir",
        default="EvalBaseline/output/combined/plots",
        help="Directory to write figures",
    )
    args = parser.parse_args()

    ensure_outdir(args.outdir)

    rows = read_aggregated_csv(args.input)
    if not rows:
        raise SystemExit(f"No rows found in {args.input}. Run evaluator first.")

    grouped = group_by_dataset(rows)

    # Per-dataset panels and F1 lines
    for dataset, drows in grouped.items():
        plot_dataset_panel(dataset, drows, args.outdir)
        plot_dataset_f1(dataset, drows, args.outdir)

    # Grid of F1 across datasets
    plot_f1_grid(grouped, args.outdir)

    # Bar at 10 m
    plot_bar_10m(grouped, args.outdir, tol=10.0)

    print(f"Figures written to: {args.outdir}")


if __name__ == "__main__":
    main()
