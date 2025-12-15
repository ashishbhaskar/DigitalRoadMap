#!/usr/bin/env python
"""Generate sequential hierarchical clustering plots for merged dataset.

This script reproduces the three-stage visualization showing the recursive
hierarchical clustering progression exactly as shown in the reference image.
"""

from pathlib import Path
from typing import List, Tuple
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


# Global list to capture plot states during recursion
PLOT_STATES = []


def plot_clustered_data_capture(curves: List[np.ndarray], clusters: np.ndarray, level: int, is_before_split: bool = False) -> None:
    """Capture plot state instead of displaying it."""
    global PLOT_STATES
    PLOT_STATES.append({
        'curves': [c.copy() for c in curves],
        'clusters': clusters.copy(),
        'level': level,
        'is_before_split': is_before_split
    })


def recursive_hierarchical_clustering_with_capture(
    curves: List[np.ndarray],
    curve_data: List[np.ndarray],
    level: int = 0,
    min_samples: int = 5,
    max_level: int = 3,
    min_distance: float = 0.1,
) -> List[List[np.ndarray]]:
    """Modified recursive clustering that captures intermediate states."""
    
    # Check stopping criteria
    if level > max_level:
        return [curves]
    
    if len(curves) < min_samples:
        return [curves]
    
    # Capture BEFORE split (all curves as one cluster)
    pre_split_clusters = np.ones(len(curves), dtype=int)  # All in cluster 1
    plot_clustered_data_capture(curves, pre_split_clusters, level, is_before_split=True)
    
    # Calculate distance matrix
    dist_matrix = dtw.distance_matrix_fast(curve_data)
    
    # Perform hierarchical clustering
    Z = linkage(dist_matrix, 'ward')
    
    # Find optimal threshold
    best_d, best_n_clusters = find_optimal_threshold(Z, target_n_clusters=2)
    
    if best_d is None or best_d < min_distance:
        return [curves]
    
    # Apply clustering
    clusters = fcluster(Z, best_d, criterion='distance')
    
    # Capture AFTER split
    plot_clustered_data_capture(curves, clusters, level, is_before_split=False)
    
    # If only one cluster, stop
    if len(np.unique(clusters)) <= 1:
        return [curves]
    
    # Group curves by cluster
    clustered_curves = []
    for i in range(1, len(np.unique(clusters)) + 1):
        clustered_curves.append([np.array(curves[j]) for j in range(len(curves)) if clusters[j] == i])
    
    # Recursively cluster each group
    final_clusters = []
    for cluster in clustered_curves:
        sub_curve_data = [np.array([x[1] for x in p]) for p in cluster]
        sub_clusters = recursive_hierarchical_clustering_with_capture(
            cluster,
            sub_curve_data,
            level=level + 1,
            min_samples=min_samples,
            max_level=max_level,
            min_distance=min_distance,
        )
        final_clusters.extend(sub_clusters)
    
    return final_clusters


def plot_stage(ax, curves: List[np.ndarray], clusters: np.ndarray, title: str) -> None:
    """Plot a single stage."""
    unique_clusters = np.unique(clusters)
    
    # Use colormap for many clusters, fixed colors for few
    if len(unique_clusters) > 6:
        cmap = plt.colormaps.get_cmap("tab20").resampled(len(unique_clusters))
        clrs = {label: cmap(i) for i, label in enumerate(unique_clusters)}
    else:
        clrs = {1: 'red', 2: 'green', 3: 'blue', 4: 'black', 5: 'purple', 6: 'orange'}
    
    for cluster_id in unique_clusters:
        cluster_data = [np.array(curves[j]) for j in range(len(curves)) if clusters[j] == cluster_id]
        color = clrs.get(cluster_id, 'gray')
        for curve in cluster_data:
            ax.plot(curve[:, 0], curve[:, 1], color=color, alpha=0.5, linewidth=0.6)
    
    ax.set_xlabel('s(m)')
    ax.set_ylabel('d(m)')
    ax.set_title(title)
    ax.grid(False)


def main() -> None:
    global PLOT_STATES
    
    data_path = Path("polys/traj_data/merge/trajectory.pkl")
    output_path = Path("methods/proposed_method/output/merged_hierarchical_stages_metric.png")
    
    # Load and preprocess
    trajectories = load_trajectory_data(str(data_path))
    filtered = filter_trajectories_by_bearing(trajectories)
    centerline = extract_centerline(filtered)
    frenet_trajectories = project_trajectories_to_frenet(trajectories, centerline)
    
    # Prepare data for clustering (extract d-values)
    data = [np.array([x[1] for x in p]) for p in frenet_trajectories]
    
    # Run recursive clustering and capture states
    PLOT_STATES = []
    _ = recursive_hierarchical_clustering_with_capture(
        frenet_trajectories,
        data,
        min_samples=5,
        max_level=6,  # Use same as main.py
        min_distance=0.1,
    )
    
    print(f"Captured {len(PLOT_STATES)} plot states")
    for i, state in enumerate(PLOT_STATES):
        tag = "[BEFORE]" if state['is_before_split'] else "[AFTER]"
        print(f"  {tag} Level {state['level']}: {len(state['curves'])} curves, "
              f"{len(np.unique(state['clusters']))} clusters")
    
    # Select 3 stages to plot following the recursion path:
    # Stage 1: All trajectories before any clustering
    # Stage 2: A cluster BEFORE being split (from level 1+)
    # Stage 3: That same cluster AFTER being split
    
    # Create Stage 1: all trajectories with many colors
    stage1_curves = frenet_trajectories
    stage1_clusters = np.arange(len(stage1_curves)) % 20
    
    # Find a good before/after pair from level 1+ (not the initial split)
    # Look for consecutive before/after states at level > 0
    stage2_state = None
    stage3_state = None
    
    for i in range(len(PLOT_STATES) - 1):
        state_before = PLOT_STATES[i]
        state_after = PLOT_STATES[i + 1]
        
        # Find a pair where we have before/after at level > 0
        if (state_before['is_before_split'] and 
            not state_after['is_before_split'] and
            state_before['level'] > 0 and
            state_before['level'] == state_after['level']):
            stage2_state = state_before
            stage3_state = state_after
            break
    
    # Fallback: use level 0 if we can't find level 1
    if stage2_state is None:
        for i in range(len(PLOT_STATES) - 1):
            state_before = PLOT_STATES[i]
            state_after = PLOT_STATES[i + 1]
            if (state_before['is_before_split'] and 
                not state_after['is_before_split'] and
                state_before['level'] == state_after['level']):
                stage2_state = state_before
                stage3_state = state_after
                break
    
    if stage2_state is None or stage3_state is None:
        raise RuntimeError("Could not find suitable before/after clustering pair")
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    plot_stage(axes[0], stage1_curves, stage1_clusters, "Stage 1")
    plot_stage(axes[1], stage2_state['curves'], stage2_state['clusters'], "Stage 2")
    plot_stage(axes[2], stage3_state['curves'], stage3_state['clusters'], "Stage 3")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    
    print(f"Saved hierarchical clustering stages to {output_path}")


if __name__ == "__main__":
    main()
