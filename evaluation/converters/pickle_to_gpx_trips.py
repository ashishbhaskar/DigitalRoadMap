import pickle
from pathlib import Path
from typing import List, Tuple


def load_pickled_trajectories(pkl_path: Path) -> List:
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def convert_traj_to_trip_lines(traj, timestamp_start: int = 0) -> List[str]:
    """
    Convert a trajectory with `.coords` (assumed (lon, lat)) into gpx_to_road_map
    trip format lines:
        id,latitude,longitude,time,prev_id,next_id
    Uses synthetic monotonically increasing integer timestamps.
    """
    coords = getattr(traj, 'coords', None)
    if not coords or len(coords) < 2:
        return []

    lines: List[str] = []
    n = len(coords)
    t = timestamp_start
    for idx, (lon, lat) in enumerate(coords):
        prev_id = str(idx - 1) if idx > 0 else "None"
        next_id = str(idx + 1) if idx < n - 1 else "None"
        # Note: edelkamp expects lat,lon in degrees
        lines.append(f"{idx},{lat},{lon},{t},{prev_id},{next_id}")
        t += 1
    return lines


def write_trips(pkl_path: Path, trips_dir: Path) -> int:
    """
    Writes trip_*.txt files under trips_dir in the expected format.
    Returns number of trips written (skips trajectories with <2 points).
    """
    trips_dir.mkdir(parents=True, exist_ok=True)

    trajectories = load_pickled_trajectories(pkl_path)
    count = 0
    for i, traj in enumerate(trajectories):
        lines = convert_traj_to_trip_lines(traj, timestamp_start=0)
        if not lines:
            continue
        out_file = trips_dir / f"trip_{i}.txt"
        with open(out_file, 'w') as f:
            f.write("\n".join(lines) + "\n")
        count += 1
    return count


def convert_dataset(dataset_name: str, pkl_path: Path, work_root: Path) -> Path:
    """
    Prepare work directory for a dataset with a 'trips/' subfolder and populate it.
    Returns the dataset work directory path (containing trips/).
    """
    ds_work_dir = work_root / dataset_name
    trips_dir = ds_work_dir / "trips"

    # cleanup existing trip files to avoid mixing runs
    trips_dir.mkdir(parents=True, exist_ok=True)
    for p in trips_dir.glob('trip_*.txt'):
        try:
            p.unlink()
        except Exception:
            pass

    n = write_trips(pkl_path, trips_dir)
    print(f"[{dataset_name}] Wrote {n} trips to {trips_dir}")
    return ds_work_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert pickle trajectories to gpx_to_road_map trips format")
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--pkl', required=True)
    parser.add_argument('--work-root', required=True)
    args = parser.parse_args()

    ds_dir = convert_dataset(args.dataset, Path(args.pkl), Path(args.work_root))
    print(f"Dataset work dir prepared at: {ds_dir}")
