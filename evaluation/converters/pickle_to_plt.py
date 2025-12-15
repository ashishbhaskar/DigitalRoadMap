import pickle
from pathlib import Path
from typing import List

HEADER_LINES = [
    "Geolife Trajectory",
    "WGS 84",
    "Altitude is in Feet",
    "Reserved 3",
    "0,0,255,My Tracks,0,0,0",
]


def load_pickled_trajectories(pkl_path: Path) -> List:
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def write_geolife_plt(trajs: List, out_file: Path) -> int:
    """
    Write a single .plt combining all trajectories.
    Each data row: lat,lon,started,alt,time_serial
    where time_serial is Excel days since 1899-12-30 (as used by Geolife).
    """
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Count total rows first
    total_points = sum(len(getattr(t, 'coords', []) or []) for t in trajs)

    with open(out_file, 'w') as f:
        for line in HEADER_LINES:
            f.write(line + "\n")
        f.write(str(total_points) + "\n")

        # Synthesize times: start at Unix epoch by using serial 25569.0
        # Increment by 1 second per point => 1/86400 per row
        serial = 25569.0
        for traj in trajs:
            coords = getattr(traj, 'coords', []) or []
            if not coords:
                continue
            first = True
            for (lon, lat) in coords:
                started = 1 if first else 0
                first = False
                alt = 0.0
                f.write(f"{lat:.6f},{lon:.6f},{started},{alt:.1f},{serial:.10f}\n")
                serial += 1.0 / 86400.0
    return total_points


def convert_dataset_to_plt(dataset_name: str, pkl_path: Path, work_root: Path) -> Path:
    """
    Convert pickled trajectories to a single .plt file located at:
    work_root/<dataset>/dataset.plt
    Returns the path to the .plt file.
    """
    ds_dir = work_root / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    plt_path = ds_dir / f"{dataset_name}.plt"

    trajs = load_pickled_trajectories(pkl_path)
    total = write_geolife_plt(trajs, plt_path)
    print(f"[{dataset_name}] Wrote {total} points to {plt_path}")
    return plt_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert pickle trajectories to a Geolife .plt file")
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--pkl', required=True)
    parser.add_argument('--work-root', required=True)
    args = parser.parse_args()

    p = convert_dataset_to_plt(args.dataset, Path(args.pkl), Path(args.work_root))
    print(f"PLT written: {p}")
