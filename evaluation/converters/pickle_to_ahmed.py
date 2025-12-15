import os
import pickle
from pathlib import Path
from typing import Iterable, Tuple, List

# Simple Web Mercator projection (EPSG:3857) without external deps
# x = R * lon_rad; y = R * ln(tan(pi/4 + lat_rad/2))
# Good enough for local-scale meter distances
from math import pi, tan, log, radians

R = 6378137.0

def wgs84_to_web_mercator(lat: float, lon: float) -> Tuple[float, float]:
    lon_rad = radians(lon)
    lat_rad = radians(lat)
    x = R * lon_rad
    # clamp latitude to prevent overflow near poles
    lat_rad = max(min(lat_rad, pi / 2 - 1e-10), -pi / 2 + 1e-10)
    y = R * log(tan(pi / 4 + lat_rad / 2))
    return x, y


def load_pickled_trajectories(pkl_path: Path) -> List:
    with open(pkl_path, 'rb') as f:
        trajectories = pickle.load(f)
    return trajectories


def convert_trajectory_to_lines(traj, timestamp_start: int = 0) -> List[str]:
    """
    Convert a single trajectory object with `.coords` (assumed (lon, lat))
    to Ahmed format lines: "x y timestamp" with x,y in meters (Web Mercator).
    """
    lines: List[str] = []
    t = timestamp_start
    # Many modules in this repo treat traj.coords as (lon, lat), so swap.
    coords = getattr(traj, 'coords', None)
    if coords is None or len(coords) < 2:
        return lines

    for (lon, lat) in coords:
        x, y = wgs84_to_web_mercator(lat, lon)
        lines.append(f"{x:.6f} {y:.6f} {t}")
        t += 1  # 1-second increments to avoid >120s gaps
    return lines


def write_trips_for_dataset(pkl_path: Path, out_dir: Path) -> int:
    """
    Load trajectories from pickle and write each trajectory to a separate file
    under out_dir as trip_<idx>.txt with Ahmed format lines.
    Returns the number of trips written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    trajectories = load_pickled_trajectories(pkl_path)

    n_written = 0
    for idx, traj in enumerate(trajectories):
        lines = convert_trajectory_to_lines(traj, timestamp_start=0)
        if len(lines) < 2:
            continue
        trip_file = out_dir / f"trip_{idx}.txt"
        with open(trip_file, 'w') as f:
            f.write("\n".join(lines) + "\n")
        n_written += 1
    return n_written


def convert_dataset(dataset_name: str, pkl_path: Path, work_root: Path) -> Path:
    """
    Create input folder for Ahmed for a given dataset and populate with trips.
    Returns the input folder path.
    """
    input_dir = work_root / dataset_name / "trips"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Optionally clear existing trip files to avoid mixing runs
    for p in input_dir.glob('trip_*.txt'):
        try:
            p.unlink()
        except Exception:
            pass

    trips_count = write_trips_for_dataset(pkl_path, input_dir)
    print(f"[{dataset_name}] Wrote {trips_count} trips to {input_dir}")
    return input_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert pickle trajectories to Ahmed input format")
    parser.add_argument('--dataset', required=True, help='Dataset name (e.g., intersection)')
    parser.add_argument('--pkl', required=True, help='Path to trajectory.pkl')
    parser.add_argument('--work-root', required=True, help='Root work dir to place trips/')
    args = parser.parse_args()

    input_dir = convert_dataset(args.dataset, Path(args.pkl), Path(args.work_root))
    print(f"Input prepared at: {input_dir}")
