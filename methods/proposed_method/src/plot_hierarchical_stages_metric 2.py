#!/usr/bin/env python
"""Generate sequential hierarchical clustering plots for the merged dataset.

This script reproduces the three-stage visualization of the LaneID hierarchical
clustering pipeline while ensuring that the Frenet coordinates are expressed in
metres. It saves the resulting figure to `LaneID/output/merged_hierarchical_stages_metric.png`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from dtaidistance import dtw
import sys
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import savgol_filter
from shapely.geometry import LineString

CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CURRENT_DIR.parent
REPO_ROOT = PACKAGE_ROOT.parent
for path in (PACKAGE_ROOT, REPO_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.append(path_str)

try:
    from methods.proposed_method.src.main import (
        extract_centerline,
        find_optimal_threshold,
        filter_trajectories_by_bearing,
        load_trajectory_data,
    )
    from methods.proposed_method.utils._metrics import frenet_coord
except ModuleNotFoundError:  # pragma: no cover - fallback when package not installed
    raise

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_odd_window_length(length: int, fallback: int) -> int:
    """Return a valid odd Savitzky-Golay window length for the given sequence."""
    window = min(length, fallback)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        window = 3 if length >= 3 else length
    if window % 2 == 0 and window > 1:
        window -= 1
    return max(window, 1)


def _smooth_coords(coords: np.ndarray, fallback: int, polyorder: int) -> np.ndarray:
    if len(coords) < polyorder + 2:
        return coords
    window = _ensure_odd_window_length(len(coords), fallback)
    if window < polyorder + 2:
        return coords
    return savgol_filter(coords, window_length=window, polyorder=polyorder, axis=0, mode="nearest")


def _compute_scale_factors(trajectories: Iterable[LineString]) -> Tuple[float, float]:
    """Compute metres-per-degree scale factors at the dataset's centroid.
    
    Returns (m_per_deg_lon, m_per_deg_lat)
    """
    all_coords = []
    for traj in trajectories:
        all_coords.extend(traj.coords)
    coords_array = np.array(all_coords)
    center_lon = np.mean(coords_array[:, 0])
    center_lat = np.mean(coords_array[:, 1])
    
    # Metres per degree at this latitude
    lat_rad = np.radians(center_lat)
    m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * lat_rad) + 1.175 * np.cos(4 * lat_rad)
    m_per_deg_lon = 111412.84 * np.cos(lat_rad) - 93.5 * np.cos(3 * lat_rad)
    
    return m_per_deg_lon, m_per_deg_lat


def _extract_centerline(filtered_lines: Sequence[LineString], num_samples: int = 1000) -> np.ndarray:
    """Extract centerline from filtered trajectories (in lat/lon)."""
    coord_list: List[np.ndarray] = []
    for traj in filtered_lines:
        coords = np.asarray(traj.coords)
        if len(coords) < 5:
            continue
        # Swap x,y to match main.py behavior
        swapped = np.column_stack((coords[:, 1], coords[:, 0]))
        smooth = _smooth_coords(swapped, fallback=5, polyorder=3)
        coord_list.extend(smooth)
    if not coord_list:
        raise RuntimeError("No coordinates available to fit the centerline.")
    coord_array = np.asarray(coord_list)
    n_samples = min(num_samples, len(coord_array))
    indices = np.random.choice(len(coord_array), n_samples, replace=False)
    X = coord_array[indices, 0].reshape(-1, 1)
    y = coord_array[indices, 1].reshape(-1, 1)

    inp, mean, _ = extract_centerline_fit(X, y)
    centerline = np.column_stack((inp, mean))
    return _smooth_coords(centerline, fallback=10, polyorder=1)


def extract_centerline_fit(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from methods.proposed_method.utils._gpr import fit_ridge

    return fit_ridge(X, y)


def _project_to_frenet(trajectories: Sequence[LineString], centerline: np.ndarray, 
                        scale_lon: float, scale_lat: float) -> List[np.ndarray]:
    """Project trajectories to Frenet coordinates and convert to metres."""
    frenet_curves: List[np.ndarray] = []
    for traj in trajectories:
        coords = np.asarray(traj.coords)
        if len(coords) < 5:
            continue
        # Swap x,y to match main.py
        swapped = np.column_stack((coords[:, 1], coords[:, 0]))
        smooth = _smooth_coords(swapped, fallback=10, polyorder=2)
        
        # Compute Frenet coordinates (in degrees)
        frenet = np.array([frenet_coord(tuple(pt), centerline) for pt in smooth])
        
        # Convert to metres: s is along-track, d is lateral
        # Use average scale factor for both directions (approximation)
        avg_scale = (scale_lon + scale_lat) / 2.0
        frenet_m = frenet * avg_scale
        frenet_curves.append(frenet_m)
    
    return sorted(frenet_curves, key=lambda curve: len(curve), reverse=True)


def _compute_hierarchical_clusters(
    curves: Sequence[np.ndarray], target_clusters: int = 2
) -> Tuple[np.ndarray, Sequence[np.ndarray]]:
    """Perform hierarchical clustering on curves and return cluster labels."""
    curve_data = [curve[:, 1] for curve in curves]
    dist_matrix = dtw.distance_matrix_fast(curve_data)
    Z = linkage(dist_matrix, method="ward")
    threshold, _ = find_optimal_threshold(Z, target_n_clusters=target_clusters)
    if threshold is None:
        raise RuntimeError(f"Failed to determine threshold for {target_clusters} clusters.")
    return fcluster(Z, threshold, criterion="distance"), curve_data


def _recursive_split_clusters(
    curves: Sequence[np.ndarray],
    current_labels: np.ndarray,
    curves_data: Sequence[np.ndarray],
) -> np.ndarray:
    """Split the largest cluster recursively to create next stage."""
    unique, counts = np.unique(current_labels, return_counts=True)
    if len(unique) <= 1:
        return current_labels
    
    # Find largest cluster
    largest_cluster = unique[np.argmax(counts)]
    indices = [idx for idx, label in enumerate(current_labels) if label == largest_cluster]
    
    if len(indices) < 10:  # Need enough samples to split
        return current_labels
    
    # Extract subset and perform clustering
    subset_data = [curves_data[idx] for idx in indices]
    dist_matrix = dtw.distance_matrix_fast(subset_data)
    Z = linkage(dist_matrix, method="ward")
    threshold, _ = find_optimal_threshold(Z, target_n_clusters=2)
    
    if threshold is None:
        return current_labels
    
    sub_labels = fcluster(Z, threshold, criterion="distance")
    
    # Remap labels
    new_labels = current_labels.copy()
    next_label = current_labels.max() + 1
    for idx, sub_label in zip(indices, sub_labels):
        if sub_label == 2:  # Keep one cluster with original label, reassign the other
            new_labels[idx] = next_label
    
    return new_labels


def _plot_stage(ax, curves: Sequence[np.ndarray], labels: Sequence[int], title: str) -> None:
    unique_labels = sorted(np.unique(labels))
    cmap = plt.colormaps.get_cmap("tab20").resampled(len(unique_labels))
    label_to_color = {label: cmap(i) for i, label in enumerate(unique_labels)}
    for curve, label in zip(curves, labels):
        color = label_to_color[label]
        ax.plot(curve[:, 0], curve[:, 1], color=color, linewidth=0.6, alpha=0.8)
    ax.set_xlabel("s (m)")
    ax.set_ylabel("d (m)")
    ax.set_title(title)
    ax.grid(False)


def main() -> None:
    data_path = Path("polys/traj_data/merge/trajectory.pkl")
    output_path = Path("methods/proposed_method/output/merged_hierarchical_stages_metric.png")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")

    trajectories = load_trajectory_data(str(data_path))
    filtered = filter_trajectories_by_bearing(trajectories)

    # Compute scale factors for converting degrees to metres
    scale_lon, scale_lat = _compute_scale_factors(trajectories)
    print(f"Scale factors: {scale_lon:.1f} m/deg (lon), {scale_lat:.1f} m/deg (lat)")

    centerline = _extract_centerline(filtered)
    frenet_curves = _project_to_frenet(trajectories, centerline, scale_lon, scale_lat)

    if not frenet_curves:
        raise RuntimeError("No trajectories were projected to Frenet coordinates.")

    max_curves = min(400, len(frenet_curves))
    frenet_subset = frenet_curves[:max_curves]

    # Stage 1: All trajectories (each gets unique label for visualization)
    stage1_labels = np.arange(max_curves) % 20  # Cycle through 20 colors
    
    # Stage 2: First hierarchical split (2 clusters)
    stage2_labels, curve_data = _compute_hierarchical_clusters(frenet_subset, target_clusters=2)
    print(f"Stage 2: {len(np.unique(stage2_labels))} clusters")
    
    # Stage 3: Split largest cluster again (aiming for 3+ clusters)
    stage3_labels = _recursive_split_clusters(frenet_subset, stage2_labels, curve_data)
    print(f"Stage 3: {len(np.unique(stage3_labels))} clusters")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    _plot_stage(axes[0], frenet_subset, stage1_labels, "Stage 1")
    _plot_stage(axes[1], frenet_subset, stage2_labels, "Stage 2")
    _plot_stage(axes[2], frenet_subset, stage3_labels, "Stage 3")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved hierarchical clustering stages to {output_path}")


if __name__ == "__main__":
    main()
