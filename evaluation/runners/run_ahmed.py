import subprocess
import sys
from pathlib import Path
from typing import Optional

from evaluation.config import AHMED_DIR, OUTPUT_DIR, WORK_DIR, AHMED_EPS_METERS, AHMED_HAS_ALTITUDE, AHMED_ALT_EPS


def compile_ahmed(verbose: bool = True) -> None:
    """Compile Ahmed Java sources into bin/ under the Ahmed directory."""
    src_dir = AHMED_DIR / "src" / "mapconstruction2"
    bin_dir = AHMED_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    java_files = list(src_dir.glob("*.java"))
    if not java_files:
        raise FileNotFoundError(f"No Java sources found under {src_dir}")

    cmd = [
        "javac",
        "-d",
        str(bin_dir),
        *[str(f) for f in java_files]
    ]
    if verbose:
        print("Compiling Ahmed sources:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(AHMED_DIR), check=True)


def run_ahmed(input_dir: Path, output_prefix: Path, eps_m: float = AHMED_EPS_METERS,
              has_altitude: bool = AHMED_HAS_ALTITUDE, alt_eps: float = AHMED_ALT_EPS,
              verbose: bool = True) -> None:
    """
    Run Ahmed MapConstruction.

    input_dir: directory containing trip_*.txt files in Ahmed format
    output_prefix: prefix path for output files (e.g., /out/graph_)
    """
    # Ensure bin exists by compiling
    compile_ahmed(verbose=verbose)

    bin_dir = AHMED_DIR / "bin"
    # Class name
    main_class = "mapconstruction2.MapConstruction"

    # Ensure parent out dir exists
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "java",
        "-cp",
        str(bin_dir),
        main_class,
        str(input_dir),
        str(output_prefix),
        str(float(eps_m)),
        str(bool(has_altitude)).lower(),  # 'true' or 'false'
        str(float(alt_eps)),
    ]
    if verbose:
        print("Running Ahmed:", " ".join(cmd))

    subprocess.run(cmd, cwd=str(AHMED_DIR), check=True)


def run_for_dataset(dataset_name: str, eps_m: float = AHMED_EPS_METERS, verbose: bool = True) -> Path:
    """
    Run Ahmed for a dataset. Expects input to already be prepared under WORK_DIR/dataset/trips/.
    Returns the dataset-specific output directory.
    """
    input_dir = WORK_DIR / dataset_name / "trips"
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}\nRun the converter first.")

    out_dir = OUTPUT_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = out_dir / "graph_"

    run_ahmed(input_dir=input_dir, output_prefix=output_prefix, eps_m=eps_m, verbose=verbose)

    return out_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compile and run Ahmed baseline for a dataset")
    parser.add_argument('--dataset', required=True, help='Dataset name (intersection|curved|merge)')
    parser.add_argument('--eps', type=float, default=AHMED_EPS_METERS, help='Epsilon (meters)')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    out_path = run_for_dataset(args.dataset, eps_m=args.eps, verbose=args.verbose)
    print(f"Ahmed run complete. Outputs in: {out_path}")
