#!/usr/bin/env python
"""Generate three-stage hierarchical clustering visualization with metre axes.

This script recreates the plots from main.py showing the progression of
hierarchical clustering across all trajectories, with axes properly labeled in metres.
"""

from pathlib import Path
from typing import List, Dict
import sys

import matplotlib.pyplot as plt
import numpy as np
from dtaidistance import dtw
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

# Global state to track cluster assignments across all trajectories
GLOBAL_CLUSTER_STATES = []
TRAJECTORY_TO_INDEX = {}  # Map trajectory to its index in the full list


def build_trajectory_index(trajectories: List[np.ndarray]) -> None:
    """Build a mapping from trajectory identity to global index."""
    global TRAJECTORY_TO_INDEX
    TRAJECTORY_TO_INDEX = {id(traj): idx for idx, traj in enumerate(trajectories)}


def capture_global_clusters(all_curves: List[np.ndarray], current_curves: List[np.ndarray], 
                           local_clusters: np.ndarray, level: int) -> None:
    """Capture cluster assignments in global coordinate system."""
    global GLOBAL_CLUSTER_STATES
    
    # Start from previous state
    if GLOBAL_CLUSTER_STATES:
        global_clusters = GLOBAL_CLUSTER_STATES[-1]['clusters'].copy()
    else:
        global_clusters = np.zeros(len(all_curves), dtype=int)
    
    # Find what cluster these curves belonged to before this split
    parent_cluster = None
    if len(current_curves) < len(all_curves) and len(GLOBAL_CLUSTER_STATES) >= 1:
        # Check multiple curves to find parent cluster
        cluster_samples = []
        for curve in current_curves[:min(10, len(current_curves))]:
            idx = TRAJECTORY_TO_INDEX.get(id(curve))
            if idx is not None:
                candidate = global_clusters[idx]
                cluster_samples.append(candidate)
                if parent_cluster is None:
                    parent_cluster = candidate
        print(f"  Parent cluster detection: len(GLOBAL_CLUSTER_STATES)={len(GLOBAL_CLUSTER_STATES)}, samples={cluster_samples[:5]}, parent={parent_cluster}")
    
    # Assign new cluster IDs for the split
    next_cluster_id = np.max(global_clusters) + 1
    unique_local = np.unique(local_clusters)
    
    if len(unique_local) > 1 and len(current_curves) < len(all_curves):
        # This is a split of a subset - assign new IDs
        print(f"  Level {level}: Splitting {len(current_curves)} curves (parent cluster {parent_cluster}) into {len(unique_local)} sub-clusters")
        
        for local_idx, curve in enumerate(current_curves):
            global_idx = TRAJECTORY_TO_INDEX.get(id(curve))
            if global_idx is not None:
                local_cluster = local_clusters[local_idx]
                if local_cluster == 1:
                    # First sub-cluster keeps parent ID
                    global_clusters[global_idx] = parent_cluster if parent_cluster is not None else local_cluster - 1
                else:
                    # Second sub-cluster gets new ID
                    global_clusters[global_idx] = next_cluster_id
    elif len(unique_local) > 1:
        # Initial split of all data
        print(f"  Level {level}: Initial split of {len(current_curves)} curves into {len(unique_local)} clusters")
        for local_idx, curve in enumerate(current_curves):
            global_idx = TRAJECTORY_TO_INDEX.get(id(curve))
            if global_idx is not None:
                local_cluster = local_clusters[local_idx]
                global_clusters[global_idx] = local_cluster - 1
    
    GLOBAL_CLUSTER_STATES.append({
        'clusters': global_clusters.copy(),
        'level': level,
        'n_clusters': len(np.unique(global_clusters))
    })


def recursive_clustering_with_global_tracking(
    all_curves: List[np.ndarray],
    curves: List[np.ndarray],
    curve_data: List[np.ndarray],
    level: int = 0,
    min_samples: int = 5,
    max_level: int = 3,
    min_distance: float = 0.1,
) -> List[List[np.ndarray]]:
    """Modified recursive clustering that tracks global cluster assignments."""
    
    # Stopping criteria
    if level > max_level or len(curves) < min_samples:
        return [curves]
    
    # Calculate distance matrix and cluster
    dist_matrix = dtw.distance_matrix_fast(curve_data)
    Z = linkage(dist_matrix, 'ward')
    best_d, _ = find_optimal_threshold(Z, target_n_clusters=2)
    
    if best_d is None or best_d < min_distance:
        return [curves]
    
    clusters = fcluster(Z, best_d, criterion='distance')
    
    # Capture global state
    capture_global_clusters(all_curves, curves, clusters, level)
    
    if len(np.unique(clusters)) <= 1:
        return [curves]
    
    # Group and recurse
    clustered_curves = []
    for i in range(1, len(np.unique(clusters)) + 1):
        clustered_curves.append([np.array(curves[j]) for j in range(len(curves)) if clusters[j] == i])
    
    final_clusters = []
    for cluster in clustered_curves:
        sub_curve_data = [np.array([x[1] for x in p]) for p in cluster]
        sub_clusters = recursive_clustering_with_global_tracking(
            all_curves, cluster, sub_curve_data, level + 1, 
            min_samples, max_level, min_distance
        )
        final_clusters.extend(sub_clusters)
    
    return final_clusters


def plot_stage(ax, curves: List[np.ndarray], clusters: np.ndarray, title: str) -> None:
    """Plot all trajectories colored by cluster assignment."""
    unique_clusters = np.unique(clusters)
    
    # Use multiple colors for stage 1, fixed colors for later stages
    if len(unique_clusters) == 1:
        # Stage 1: cycle through colors
        cmap = plt.colormaps.get_cmap("tab20")
        for idx, curve in enumerate(curves):
            color = cmap(idx % 20 / 20.0)
            curve_array = np.array(curve)
            ax.plot(curve_array[:, 0], curve_array[:, 1], color=color, alpha=0.5, linewidth=0.6)
    else:
        # Later stages: fixed colors per cluster
        colors = {0: 'gray', 1: 'red', 2: 'green', 3: 'blue', 4: 'purple', 5: 'orange', 6: 'brown'}
        for cluster_id in unique_clusters:
            mask = clusters == cluster_id
            color = colors.get(cluster_id, 'gray')
            for idx in np.where(mask)[0]:
                curve_array = np.array(curves[idx])
                ax.plot(curve_array[:, 0], curve_array[:, 1], color=color, alpha=0.5, linewidth=0.6)
    
    ax.set_xlabel('s(m)')
    ax.set_ylabel('d(m)')
    ax.set_title(title)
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
    frenet_trajectories = project_trajectories_to_frenet(trajectories, centerline)
    
    # Build index
    build_trajectory_index(frenet_trajectories)
    
    # Initial state: all in cluster 0
    GLOBAL_CLUSTER_STATES = [{
        'clusters': np.zeros(len(frenet_trajectories), dtype=int),
        'level': -1,
        'n_clusters': 1
    }]
    
    # Run clustering
    print("Running hierarchical clustering...")
    data = [np.array([x[1] for x in p]) for p in frenet_trajectories]
    _ = recursive_clustering_with_global_tracking(
        frenet_trajectories, frenet_trajectories, data,
        min_samples=5, max_level=6, min_distance=0.1
    )
    
    print(f"\nCaptured {len(GLOBAL_CLUSTER_STATES)} global states:")
    for i, state in enumerate(GLOBAL_CLUSTER_STATES):
        print(f"  State {i} (level {state['level']}): {state['n_clusters']} clusters")
    
    # Select 3 stages: initial (1 cluster), after first split (2 clusters), after second split (3 clusters)
    stage1_idx = 0  # All in one cluster
    stage2_idx = next((i for i, s in enumerate(GLOBAL_CLUSTER_STATES) if s['n_clusters'] == 2), 1)
    stage3_idx = next((i for i, s in enumerate(GLOBAL_CLUSTER_STATES) if s['n_clusters'] == 3), -1)
    
    stage1 = GLOBAL_CLUSTER_STATES[stage1_idx]
    stage2 = GLOBAL_CLUSTER_STATES[stage2_idx]
    stage3 = GLOBAL_CLUSTER_STATES[stage3_idx]
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    plot_stage(axes[0], frenet_trajectories, stage1['clusters'], "Stage 1")
    plot_stage(axes[1], frenet_trajectories, stage2['clusters'], "Stage 2")
    plot_stage(axes[2], frenet_trajectories, stage3['clusters'], "Stage 3")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
