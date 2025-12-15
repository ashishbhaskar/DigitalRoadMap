#!/usr/bin/env python
"""Generate three-stage hierarchical clustering visualization with metre axes.

This script reproduces the hierarchical clustering plots showing all trajectories
at each stage with proper cluster colors.
"""

from pathlib import Path
from typing import List, Tuple
import sys

import matplotlib.pyplot as plt
import numpy as np
from dtaidistance import dtw
from matplotlib.ticker import FuncFormatter
from scipy.cluster.hierarchy import fcluster, linkage

# Add package to path
CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CURRENT_DIR.parent
REPO_ROOT = PACKAGE_ROOT.parent
for path in (PACKAGE_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from methods.proposed_method.src.main import (
    load_trajectory_data,
    filter_trajectories_by_bearing,
    extract_centerline,
    project_trajectories_to_frenet,
    find_optimal_threshold,
)

# Global state to track cluster assignments
GLOBAL_CLUSTER_STATES = []


def recursive_clustering_with_indices(
    indexed_curves: List[Tuple[int, np.ndarray]],
    n_total: int,
    level: int = 0,
    min_samples: int = 5,
    max_level: int = 6,
    min_distance: float = 0.1,
) -> List[List[Tuple[int, np.ndarray]]]:
    """Recursive clustering that maintains trajectory indices."""
    global GLOBAL_CLUSTER_STATES
    
    # Stopping criteria
    if level > max_level or len(indexed_curves) < min_samples:
        return [indexed_curves]
    
    # Extract curve data for clustering
    curves = [c[1] for c in indexed_curves]
    curve_data = [np.array([x[1] for x in curve]) for curve in curves]
    
    # Cluster
    dist_matrix = dtw.distance_matrix_fast(curve_data)
    Z = linkage(dist_matrix, 'ward')
    best_d, _ = find_optimal_threshold(Z, target_n_clusters=2)
    
    if best_d is None or best_d < min_distance:
        return [indexed_curves]
    
    clusters = fcluster(Z, best_d, criterion='distance')
    
    if len(np.unique(clusters)) <= 1:
        return [indexed_curves]
    
    # Update global cluster assignments
    update_global_clusters(indexed_curves, clusters, n_total, level)
    
    # Group and recurse
    clustered_curves = []
    for cluster_id in range(1, len(np.unique(clusters)) + 1):
        cluster_group = [indexed_curves[j] for j in range(len(indexed_curves)) if clusters[j] == cluster_id]
        clustered_curves.append(cluster_group)
    
    final_clusters = []
    for cluster_group in clustered_curves:
        sub_clusters = recursive_clustering_with_indices(
            cluster_group, n_total, level + 1, min_samples, max_level, min_distance
        )
        final_clusters.extend(sub_clusters)
    
    return final_clusters


def update_global_clusters(indexed_curves: List[Tuple[int, np.ndarray]], 
                          local_clusters: np.ndarray, n_total: int, level: int) -> None:
    """Update global cluster assignments."""
    global GLOBAL_CLUSTER_STATES
    
    # Start from previous state or initialize
    if GLOBAL_CLUSTER_STATES:
        global_clusters = GLOBAL_CLUSTER_STATES[-1].copy()
    else:
        global_clusters = np.zeros(n_total, dtype=int)
    
    # Determine parent cluster and next available ID
    indices = [idx for idx, _ in indexed_curves]
    parent_cluster = global_clusters[indices[0]] if indices else 0
    next_cluster_id = np.max(global_clusters) + 1
    
    # Assign new cluster IDs
    unique_local = np.unique(local_clusters)
    if len(unique_local) > 1:
        for local_idx, (global_idx, _) in enumerate(indexed_curves):
            local_cluster = local_clusters[local_idx]
            if local_cluster == 1:
                # First sub-cluster keeps parent ID
                global_clusters[global_idx] = parent_cluster
            else:
                # Second sub-cluster gets new ID
                global_clusters[global_idx] = next_cluster_id
    
    GLOBAL_CLUSTER_STATES.append(global_clusters.copy())
    print(f"Level {level}: {len(indexed_curves)} curves split into {len(unique_local)} clusters, "
          f"total clusters in system: {len(np.unique(global_clusters))}")


def estimate_metre_scale(centerline: np.ndarray) -> float:
    """Estimate metres-per-degree scale using the centerline latitude."""
    mean_lat = np.mean(centerline[:, 0])
    lat_rad = np.radians(mean_lat)
    m_per_deg_lat = 111_132.92 - 559.82 * np.cos(2 * lat_rad) + 1.175 * np.cos(4 * lat_rad)
    m_per_deg_lon = (111_412.84 * np.cos(lat_rad)) - (93.5 * np.cos(3 * lat_rad))
    return float((m_per_deg_lat + m_per_deg_lon) / 2.0)


def apply_metre_ticks(ax: plt.Axes, scale_factor: float) -> None:
    """Apply tick formatter converting degrees to metres."""

    def _formatter(value: float, _: int) -> str:
        metres = value * scale_factor
        if metres >= 100:
            return f"{metres:.0f}"
        if metres >= 10:
            return f"{metres:.1f}"
        return f"{metres:.2f}"

    formatter = FuncFormatter(_formatter)
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)


def plot_stage(ax, curves: List[np.ndarray], clusters: np.ndarray, title: str, font_size: int) -> None:
    """Plot all trajectories colored by cluster assignment."""
    unique_clusters = np.unique(clusters)

    # Use multiple colors for stage 1 with higher saturation
    if len(unique_clusters) == 1:
        base_cmap = plt.colormaps.get_cmap("tab20").resampled(20)
        saturated_colors = [
            (min(1.0, c[0] * 1.2), min(1.0, c[1] * 1.2), min(1.0, c[2] * 1.2), 0.7)
            for c in base_cmap(np.linspace(0, 1, 20))
        ]
        for idx, curve in enumerate(curves):
            color = saturated_colors[idx % 20]
            curve_array = np.array(curve)
            ax.plot(curve_array[:, 0], curve_array[:, 1], color=color, linewidth=0.7)
    else:
        colors = {0: 'gray', 1: 'red', 2: 'green', 3: 'blue', 4: 'purple', 5: 'orange'}
        for cluster_id in unique_clusters:
            mask = clusters == cluster_id
            color = colors.get(cluster_id, 'gray')
            for idx in np.where(mask)[0]:
                curve_array = np.array(curves[idx])
                ax.plot(curve_array[:, 0], curve_array[:, 1], color=color, linewidth=0.6, alpha=0.7)

    ax.set_xlabel('s (m)', fontsize=font_size)
    ax.set_ylabel('d (m)', fontsize=font_size)
    ax.set_title(title, fontsize=font_size + 2)
    ax.tick_params(axis='both', labelsize=font_size - 1)
    ax.grid(False)


def main() -> None:
    global GLOBAL_CLUSTER_STATES
    
    data_path = Path("polys/traj_data/merge/trajectory.pkl")
    output_path = Path("methods/proposed_method/output/merged_hierarchical_stages_metric.png")
    
    # Load and preprocess
    print("Loading trajectories...")
    trajectories = load_trajectory_data(str(data_path))
    filtered = filter_trajectories_by_bearing(trajectories)
    centerline = extract_centerline(filtered)
    metre_scale = estimate_metre_scale(centerline)
    frenet_trajectories = project_trajectories_to_frenet(trajectories, centerline)
    
    # Create indexed curves
    indexed_curves = [(i, curve) for i, curve in enumerate(frenet_trajectories)]
    
    # Initialize global state
    GLOBAL_CLUSTER_STATES = [np.zeros(len(frenet_trajectories), dtype=int)]
    
    # Run clustering
    print("Running hierarchical clustering...")
    _ = recursive_clustering_with_indices(
        indexed_curves, len(frenet_trajectories),
        min_samples=5, max_level=6, min_distance=0.1
    )
    
    print(f"\nCaptured {len(GLOBAL_CLUSTER_STATES)} states")
    
    # Select 3 stages
    stage1 = GLOBAL_CLUSTER_STATES[0]  # All in one cluster
    stage2_idx = next((i for i, s in enumerate(GLOBAL_CLUSTER_STATES) 
                       if len(np.unique(s)) == 2), 1)
    stage3_idx = next((i for i, s in enumerate(GLOBAL_CLUSTER_STATES) 
                       if len(np.unique(s)) >= 3), len(GLOBAL_CLUSTER_STATES) - 1)
    
    stage2 = GLOBAL_CLUSTER_STATES[stage2_idx]
    stage3 = GLOBAL_CLUSTER_STATES[stage3_idx]
    
    print(f"Selected stages: 1 cluster, {len(np.unique(stage2))} clusters, {len(np.unique(stage3))} clusters")
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    font_size = 14

    plot_stage(axes[0], frenet_trajectories, stage1, "Stage 1", font_size)
    plot_stage(axes[1], frenet_trajectories, stage2, "Stage 2", font_size)
    plot_stage(axes[2], frenet_trajectories, stage3, "Stage 3", font_size)

    for ax in axes:
        apply_metre_ticks(ax, metre_scale)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
