#!/usr/bin/env python3
import argparse
import csv
import os
import sys
from typing import List, Dict, Any

DEFAULT_SWEEP_CSV_TUNED = "coverage_correctness_f1_all_tolerances_tuned.csv"
DEFAULT_SWEEP_CSV = "coverage_correctness_f1_all_tolerances.csv"

METHOD_ORDER = ["LaneID", "Ahmed2012", "DeepMG", "Arman"]
DATASET_ORDER = ["intersection", "curved", "merge"]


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
            # Normalize types
            try:
                r["tolerance_m"] = float(r["tolerance_m"]) if r.get("tolerance_m") not in (None, "") else None
            except Exception:
                # Older files may have 'tolerance' as key
                if "tolerance" in r:
                    r["tolerance_m"] = float(r["tolerance"]) if r.get("tolerance") not in (None, "") else None
                else:
                    raise
            for k in (
                "f1", "f1_ci95_low", "f1_ci95_high",
                "coverage", "coverage_ci95_low", "coverage_ci95_high",
                "correctness", "correctness_ci95_low", "correctness_ci95_high",
            ):
                if k in r and r[k] not in (None, ""):
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        pass
            rows.append(r)
    return rows


def write_10m_table(rows: List[Dict[str, Any]], tol: float, out_path: str, include_extra: bool = False) -> None:
    # Filter to requested tolerance
    filtered = [r for r in rows if abs(float(r.get("tolerance_m", -1.0)) - tol) < 1e-6]
    if not filtered:
        raise RuntimeError(f"No rows found at tolerance {tol} in input CSV")

    # Sort rows by dataset, then by method order
    def dataset_key(ds: str) -> int:
        return DATASET_ORDER.index(ds) if ds in DATASET_ORDER else len(DATASET_ORDER)

    def method_key(m: str) -> int:
        return METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER)

    filtered.sort(key=lambda r: (dataset_key(r["dataset"]), method_key(r["method"])) )

    base_fields = ["dataset", "method", "f1", "f1_ci95_low", "f1_ci95_high"]
    extra_fields = [
        "coverage", "coverage_ci95_low", "coverage_ci95_high",
        "correctness", "correctness_ci95_low", "correctness_ci95_high",
    ]
    fieldnames = base_fields + (extra_fields if include_extra else [])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in filtered:
            row = {k: r.get(k, "") for k in fieldnames}
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Export a 10 m table (dataset × method) with F1 and 95% CIs from a tolerance sweep CSV.")
    parser.add_argument("--sweep_dir", required=True, help="Path to the sweep directory containing the CSV outputs")
    parser.add_argument("--tol", type=float, default=10.0, help="Tolerance to filter (meters). Default: 10.0")
    parser.add_argument("--out", default=None, help="Output CSV path. Default: <sweep_dir>/ten_meter_table.csv")
    parser.add_argument("--include-extra", action="store_true", help="Include coverage/correctness and their CIs in the table")
    args = parser.parse_args()

    try:
        in_csv = _find_input_csv(args.sweep_dir)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    rows = read_sweep_rows(in_csv)
    out_path = args.out or os.path.join(args.sweep_dir, "ten_meter_table.csv")
    write_10m_table(rows, tol=args.tol, out_path=out_path, include_extra=args.include_extra)

    print(f"Wrote 10 m table to: {out_path}")


if __name__ == "__main__":
    main()
