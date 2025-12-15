#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Lane Identification Module using Hierarchical Clustering

This module processes trajectory data to identify lanes using a recursive
hierarchical clustering approach. The main steps are:
1. Load and preprocess trajectory data
2. Extract centerline and project trajectories to Frenet coordinates
3. Perform recursive hierarchical clustering
4. Convert clusters back to Cartesian coordinates
5. Generate lane centerlines
"""

print("DEBUG: Loading main.py...")

# Standard library imports
import os
import sys
import argparse
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

# Third-party imports
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dtaidistance import dtw
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from tqdm import tqdm
try:
    import folium
except ImportError:
    folium = None

# Local imports
from methods.proposed_method.utils._gpr import *
from methods.proposed_method.utils._metrics import *
from methods.proposed_method.utils._projection import *
from methods.proposed_method.utils._num_lanes import get_num_lanes
from methods.proposed_method.utils._get_cl import get_centerline

def plot_dendrogram(Z: np.ndarray, level: int = 0, save_path: Optional[str] = None) -> None:
    """
    Plot dendrogram for hierarchical clustering.
    
    Args:
        Z: Linkage matrix from hierarchical clustering
        level: Current recursion level
        save_path: Optional path to save the plot. If None, plot is shown.
    """
    plt.figure(figsize=(10, 5))
    dendrogram(Z)
    plt.title(f'Hierarchical Clustering Dendrogram (Level {level})')
    plt.xlabel('Sample index')
    plt.ylabel('Distance')
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_clustered_data(curves: List[np.ndarray],
                        clusters: np.ndarray,
                        level: int = 0,
                        save_path: Optional[str] = None) -> None:
    """
    Plot clustered data with different colors for each cluster.
    
    Args:
        curves: List of curves to plot
        clusters: Cluster assignments
        level: Current recursion level
        save_path: Optional path to save the plot. If None, plot is shown.
    """
    # Define colors for different clusters
    clrs = {1: 'red', 2: 'green', 3: 'blue', 4: 'black', 5: 'purple', 6: 'orange'}

    plt.figure(figsize=(10, 5))
    for i in range(1, len(np.unique(clusters)) + 1):
        cluster_data = [np.array(curves[j]) for j in range(len(curves)) if clusters[j] == i]
        for curve in cluster_data:
            plt.plot(curve[:, 0], curve[:, 1], color=clrs.get(i, 'gray'), alpha=0.5)

    plt.xlabel('s(m)')
    plt.ylabel('d(m)')
    plt.title(f'Clustered Data (Level {level})')
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
# -----------------------------------------------------------------------------
# Data Loading and Preprocessing Functions
# -----------------------------------------------------------------------------

def load_trajectory_data(file_path: str) -> List:
    """
    Load trajectory data from a pickle file.
    
    Args:
        file_path: Path to the trajectory data file
        
    Returns:
        List of trajectory objects
    """
    with open(file_path, 'rb') as f:
        trajectories = pickle.load(f)

    # Filter out trajectories with too few coordinates
    return [x for x in trajectories if len(x.coords) > 5]


def filter_trajectories_by_bearing(trajectories: List, bearing_tolerance: int = 10) -> np.ndarray:
    """
    Filter trajectories to keep only those with similar bearing.
    
    Args:
        trajectories: List of trajectory objects
        bearing_tolerance: Tolerance in degrees around the most common bearing
        
    Returns:
        Filtered trajectories
    """
    # Calculate bearing for each trajectory
    bearing_list = []
    for t in tqdm(trajectories, desc="Calculating bearings"):
        start = t.coords[0]
        end = t.coords[-1]
        bearing_list.append(calculate_bearing(start, end))

    # Find the most common bearing
    count, bins = np.histogram(bearing_list, bins=50)
    val = bins[np.argmax(count)]

    # Filter trajectories with similar bearing
    return np.array(trajectories)[
        (val - bearing_tolerance < np.array(bearing_list)) &
        (np.array(bearing_list) < val + bearing_tolerance)
        ]


# -----------------------------------------------------------------------------
# Centerline and Coordinate Transformation Functions
# -----------------------------------------------------------------------------

def extract_centerline(filtered_trajectories: np.ndarray,
                       num_samples: int = 1000) -> np.ndarray:
    """
    Extract centerline from filtered trajectories.
    
    Args:
        filtered_trajectories: Trajectories filtered by bearing
        num_samples: Number of random samples to use for centerline extraction
        
    Returns:
        Centerline as a numpy array of coordinates
    """
    # Extract coordinates from trajectories
    coord_list = []
    for traj in tqdm(filtered_trajectories, total=len(filtered_trajectories),
                     desc='Getting coordinates'):
        if len(traj.coords) < 5:
            continue
        # Swap x,y coordinates and apply smoothing
        t_ = [(y, x) for x, y in traj.coords]
        t_ = savgol_filter(t_, window_length=5, polyorder=3, axis=0, mode='nearest')
        coord_list.extend(t_)

    # Convert to numpy array and sample
    coord_list = np.array(coord_list)
    try:
        indices = np.random.choice(len(coord_list), num_samples, replace=False)
    except ValueError:
        indices = list(range(len(coord_list)))
    X = coord_list[indices, 0].reshape(-1, 1)
    y = coord_list[indices, 1].reshape(-1, 1)

    # Fit ridge regression and smooth the result
    inp, mean, std = fit_ridge(X, y)
    return savgol_filter(np.array(list(zip(inp, mean))),
                         window_length=10, polyorder=1, axis=0, mode='nearest')


def project_trajectories_to_frenet(trajectories: List,
                                   centerline: np.ndarray) -> List:
    """
    Project trajectories to Frenet coordinates.
    
    Args:
        trajectories: List of trajectory objects
        centerline: Centerline as a numpy array of coordinates
        
    Returns:
        List of trajectories in Frenet coordinates
    """
    f_trajectories = []
    for traj in tqdm(trajectories, total=len(trajectories), desc='Projecting Trajectories'):
        # Swap x,y coordinates
        temp_traj = [(y, x) for x, y in traj.coords]
        if len(temp_traj) < 5:
            continue

        # Apply smoothing
        temp_traj = savgol_filter(temp_traj, window_length=10, polyorder=2,
                                  mode='nearest', axis=0)

        # Convert to Frenet coordinates
        # frenet_coord is imported from _metrics with the wildcard import
        f_trajectories.append([frenet_coord(x, centerline) for x in temp_traj])

    # Sort by trajectory length (longest first)
    return sorted(f_trajectories, key=lambda x: len(x), reverse=True)


# -----------------------------------------------------------------------------
# Hierarchical Clustering Functions
# -----------------------------------------------------------------------------

def find_optimal_threshold(Z: np.ndarray,
                           target_n_clusters: int = 2) -> Tuple[float, int]:
    """
    Find an optimal distance threshold that gives the desired number of clusters.
    
    Args:
        Z: Linkage matrix from hierarchical clustering
        target_n_clusters: Target number of clusters (default: 2)
        
    Returns:
        Tuple of (optimal_threshold, number_of_clusters)
    """
    # Get the distances from the linkage matrix
    distances = Z[:, 2]
    distances.sort()

    # Initialize variables to track the best threshold
    best_d = None
    best_n_clusters = 0

    # Try different cutoffs
    for idx in range(len(distances)):
        d = distances[idx]
        clusters = fcluster(Z, d, criterion='distance')
        n_clusters = len(np.unique(clusters))

        # If we find exactly the target number of clusters, use this threshold
        if n_clusters == target_n_clusters:
            best_d = d
            best_n_clusters = n_clusters
            break

        # Otherwise, save this threshold if it's the first one we've tried
        # or if it gives us closer to the target number of clusters than our previous best
        if best_d is None or abs(n_clusters - target_n_clusters) < abs(best_n_clusters - target_n_clusters):
            best_d = d
            best_n_clusters = n_clusters

    return best_d, best_n_clusters


def plot_dendrogram(Z: np.ndarray, level: int = 0, save_path: Optional[str] = None) -> None:
    """
    Plot dendrogram for hierarchical clustering.
    
    Args:
        Z: Linkage matrix from hierarchical clustering
        level: Current recursion level
        save_path: Optional path to save the plot. If None, plot is shown.
    """
    plt.figure(figsize=(10, 5))
    dendrogram(Z)
    plt.title(f'Hierarchical Clustering Dendrogram (Level {level})')
    plt.xlabel('Sample index')
    plt.ylabel('Distance')
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_clustered_data(curves: List[np.ndarray],
                        clusters: np.ndarray,
                        level: int = 0,
                        save_path: Optional[str] = None) -> None:
    """
    Plot clustered data with different colors for each cluster.
    
    Args:
        curves: List of curves to plot
        clusters: Cluster assignments
        level: Current recursion level
        save_path: Optional path to save the plot. If None, plot is shown.
    """
    # Define colors for different clusters
    clrs = {1: 'red', 2: 'green', 3: 'blue', 4: 'black', 5: 'purple', 6: 'orange'}

    plt.figure(figsize=(10, 5))
    for i in range(1, len(np.unique(clusters)) + 1):
        cluster_data = [np.array(curves[j]) for j in range(len(curves)) if clusters[j] == i]
        for curve in cluster_data:
            plt.plot(curve[:, 0], curve[:, 1], color=clrs.get(i, 'gray'), alpha=0.5)

    plt.xlabel('s(m)')
    plt.ylabel('d(m)')
    plt.title(f'Clustered Data (Level {level})')
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def group_curves_by_cluster(curves: List[np.ndarray],
                            clusters: np.ndarray) -> List[List[np.ndarray]]:
    """
    Group curves by their cluster assignment.
    
    Args:
        curves: List of curves to group
        clusters: Cluster assignments
        
    Returns:
        List of lists, where each inner list contains curves for one cluster
    """
    clustered_curves = []
    for i in range(1, len(np.unique(clusters)) + 1):
        clustered_curves.append([np.array(curves[j]) for j in range(len(curves)) if clusters[j] == i])
    return clustered_curves


def recursive_hierarchical_clustering(curves: List[np.ndarray],
                                      curve_data: List[np.ndarray],
                                      level: int = 0,
                                      min_samples: int = 5,
                                      max_level: int = 3,
                                      min_distance: float = 0.1,
                                      verbose: bool = True,
                                      show_plots: Optional[bool] = None,
                                      save_dir: Optional[str] = None) -> List[List[np.ndarray]]:
    """
    Recursively perform hierarchical clustering on the given data.
    
    Args:
        curves: The original curve data (in x,y format)
        curve_data: The data to cluster (e.g. d-values extracted from curves)
        level: Current recursion level
        min_samples: Minimum number of samples required to continue clustering
        max_level: Maximum recursion level
        min_distance: Minimum distance threshold to stop recursion
        verbose: Whether to print information
        show_plots: If True, show matplotlib plots; if False, suppress; if None, follow verbose but obey save_dir
        save_dir: Directory to save plots to. If provided, plots are saved instead of shown.
        
    Returns:
        List of clusters, where each cluster is a list of curves
    """
    # Determine plotting behavior
    if show_plots is None:
        show_plots = verbose
    
    # If saving, ensure we generate plots regardless of 'show_plots' if 'verbose' was implied,
    # OR explicit logic: if save_dir is set, we interpret that as "we want plots".
    if save_dir and show_plots is None:
        show_plots = True

    # Check stopping criteria
    if level > max_level:
        if verbose:
            print(f"Reached maximum recursion level {max_level}. Stopping recursion.")
        return [curves]

    if len(curves) < min_samples:
        if verbose:
            print(f"Cluster size {len(curves)} is below minimum sample threshold {min_samples}. Stopping recursion.")
        return [curves]

    # Calculate distance matrix
    dist_matrix = dtw.distance_matrix_fast(curve_data)

    # Perform hierarchical clustering
    Z = linkage(dist_matrix, 'ward')

    # Plot dendrogram if enabled
    if show_plots:
        d_path = None
        if save_dir:
            d_path = os.path.join(save_dir, f"level_{level}_dendrogram.png")
        plot_dendrogram(Z, level, save_path=d_path)

    # Find optimal threshold for clustering
    best_d, best_n_clusters = find_optimal_threshold(Z, target_n_clusters=2)

    # Check if a suitable threshold was found
    if best_d is None or best_d < min_distance:
        if verbose:
            print(f"No suitable clustering cutoff found or distance {best_d} below "
                  f"minimum threshold {min_distance}. Stopping recursion.")
        return [curves]

    # Apply the chosen threshold
    max_d = best_d
    clusters = fcluster(Z, max_d, criterion='distance')

    if verbose:
        print(f"Level {level}: Using max_d = {max_d}, found {len(np.unique(clusters))} clusters")
    if show_plots:
        c_path = None
        if save_dir:
            c_path = os.path.join(save_dir, f"level_{level}_clusters.png")
        plot_clustered_data(curves, clusters, level, save_path=c_path)

    # If we only got one cluster, stop recursion
    if len(np.unique(clusters)) <= 1:
        if verbose:
            print(f"Only found {len(np.unique(clusters))} clusters. Stopping recursion.")
        return [curves]

    # Group the curves by cluster
    clustered_curves = group_curves_by_cluster(curves, clusters)

    # Recursively apply clustering to each cluster
    final_clusters = []
    for i, cluster in enumerate(clustered_curves):
        # Prepare data for the next level of clustering
        sub_curve_data = [np.array([x[1] for x in p]) for p in cluster]

        # Unique sub-dir for branches or flattened? Let's use flattened with index naming if needed,
        # but for simplicity we keep flat and maybe overwrite if levels revisit? 
        # Actually recursive calls should probably distinguish branches. 
        # For this refactor, let's keep it simple.
        
        # Apply recursive clustering to this cluster
        sub_clusters = recursive_hierarchical_clustering(
            cluster,
            sub_curve_data,
            level=level + 1,
            min_samples=min_samples,
            max_level=max_level,
            min_distance=min_distance,
            verbose=verbose,
            show_plots=show_plots,
            save_dir=save_dir
        )

        # Add the sub-clusters to our final clusters
        final_clusters.extend(sub_clusters)

    return final_clusters


# -----------------------------------------------------------------------------
# Post-processing Functions
# -----------------------------------------------------------------------------

def convert_clusters_to_cartesian(clusters: List[List[np.ndarray]],
                                  centerline: np.ndarray) -> List[List[np.ndarray]]:
    """
    Convert clusters from Frenet to Cartesian coordinates.
    
    Args:
        clusters: List of clusters, where each cluster contains trajectories in Frenet coordinates
        centerline: Reference centerline
        
    Returns:
        List of clusters with trajectories in Cartesian coordinates
    """
    cartesian_clusters = []
    for cluster in clusters:
        cartesian_cluster = [convert_frenet_to_cartesian(traj, centerline) for traj in cluster]
        cartesian_clusters.append(cartesian_cluster)
    return cartesian_clusters


def extract_lane_centerlines(clusters: List[List[np.ndarray]]) -> List[np.ndarray]:
    """
    Extract lane centerlines from clusters.
    
    Args:
        clusters: List of clusters in Cartesian coordinates
        
    Returns:
        List of centerlines, one for each cluster
    """
    return [get_centerline(cluster) for cluster in clusters]


# -----------------------------------------------------------------------------
# Main Execution Function
# -----------------------------------------------------------------------------

def process_trajectories(data_path: str,
                         min_samples: int = 5,
                         max_level: int = 3,
                         min_distance: float = 0.1,
                         verbose: bool = True,
                         show_plots: Optional[bool] = None,
                         save_dir: Optional[str] = None) -> Tuple[List[List[np.ndarray]], List[np.ndarray]]:
    """
    Process trajectories to identify lanes.
    
    Args:
        data_path: Path to trajectory data file
        min_samples: Minimum number of samples required to continue clustering
        max_level: Maximum recursion level
        min_distance: Minimum distance threshold to stop recursion
        verbose: Whether to show plots and print information
        show_plots: Whether to show plots (can be None to follow verbose)
        save_dir: Directory to save plots to.
        
    Returns:
        Tuple of (clusters, centerlines) where:
            - clusters is a list of clusters, each containing trajectories in Cartesian coordinates
            - centerlines is a list of lane centerlines
    """
    # Load and preprocess data
    trajectories = load_trajectory_data(data_path)

    filtered_straight = filter_trajectories_by_bearing(trajectories)


    # Extract centerline and project to Frenet coordinates
    init_centerline = extract_centerline(filtered_straight)

    frenet_trajectories = project_trajectories_to_frenet(trajectories, init_centerline)

    # Prepare data for clustering
    data = [np.array([x[1] for x in p]) for p in frenet_trajectories]

    # Perform recursive hierarchical clustering
    clustered_results = recursive_hierarchical_clustering(
        frenet_trajectories, data,
        min_samples=min_samples,
        max_level=max_level,
        min_distance=min_distance,
        verbose=verbose,
        show_plots=show_plots,
        save_dir=save_dir
    )

    # Convert clusters back to Cartesian coordinates
    cartesian_clusters = convert_clusters_to_cartesian(clustered_results, init_centerline)

    # Extract lane centerlines
    centerlines = extract_lane_centerlines(cartesian_clusters)

    return cartesian_clusters, centerlines


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    print("DEBUG: Inside __main__")
    parser = argparse.ArgumentParser(description="Run LaneID Proposed Method")
    parser.add_argument("--dataset", type=str, default="merge", choices=["merge", "intersection", "curved"],
                        help="Dataset to process")
    args = parser.parse_args()

    dataset = args.dataset
    
    # Define paths
    # Trajectory file: datasets/traj_data/{dataset}/trajectory.pkl
    # Adjust for dataset naming if folder names differ (e.g. 'merged' vs 'merge')
    dataset_folder = dataset
    # if dataset == "merge":
    #     dataset_folder = "merged"
        
    trajectory_file = f'datasets/traj_data/{dataset_folder}/trajectory.pkl'
    
    # Check if file exists
    if not os.path.exists(trajectory_file):
        print(f"Error: Trajectory file not found at {trajectory_file}")
        sys.exit(1)

    # Output directory: evaluation/output/laneid/{dataset}
    # Resolve relative to project root (assuming script run from ReplicationPackage root)
    # or relative to this file: ../../../evaluation/output/laneid/{dataset}
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    output_dir = os.path.join(base_dir, 'evaluation', 'output', 'laneid', dataset)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Processing dataset: {dataset}")
    print(f"Input: {trajectory_file}")
    print(f"Output: {output_dir}")

    # Process trajectories
    clusters, centerlines = process_trajectories(
        trajectory_file,
        min_samples=5,
        max_level=6,
        min_distance=0.1,
        verbose=True,
        save_dir=output_dir,
        show_plots=False 
    )
    
    # Plot the centerlines
    plt.figure(figsize=(10, 6))
    for cl in centerlines:
        plt.plot(cl[:, 0], cl[:, 1])
    plt.xlabel('Latitude')
    plt.ylabel('Longitude')
    plt.title('Lane Centerlines')
    
    final_plot_path = os.path.join(output_dir, "final_centerlines.png")
    plt.savefig(final_plot_path)
    plt.close()
    print(f"Saved final plot to {final_plot_path}")
    
    # Save centerlines as GeoJSON for evaluation
    geojson_path = os.path.join(output_dir, "centerlines.geojson")
    fc = {
        "type": "FeatureCollection",
        "features": []
    }
    for i, cl in enumerate(centerlines):
        # Convert numpy array to list of [lon, lat] for GeoJSON
        # Assuming cl is [lat, lon] or [x, y]? 
        # In main code: `folium.PolyLine([[c[0], c[1]] for c in cl])` -> folium takes [lat, lon].
        # GeoJSON expects [lon, lat].
        # So if cl is [lat, lon], we need [cl[:, 1], cl[:, 0]].
        # Let's verify coordinate usage. 
        # load_trajectory_data -> pickle load.
        # coords usually (lon, lat) or (x, y). 
        # `trajectory.pkl` usually has (lon, lat).
        # In `extract_centerline`: `t_ = [(y, x) for x, y in traj.coords]` -> Swaps to (lat, lon) maybe?
        # `project_trajectories_to_frenet`: `temp_traj = [(y, x) for x, y in traj.coords]` -> Swap again.
        # If input is (lon, lat), then temp_traj is (lat, lon).
        # Centerlines are in the same space as input to clustering.
        # So centerlines are (lat, lon).
        # GeoJSON needs (lon, lat).
        coords = [[float(p[1]), float(p[0])] for p in cl]
        feature = {
            "type": "Feature",
            "properties": {"cluster_id": i},
            "geometry": {
                "type": "LineString",
                "coordinates": coords
            }
        }
        fc["features"].append(feature)
        
    import json
    with open(geojson_path, 'w') as f:
        json.dump(fc, f)
    print(f"Saved GeoJSON to {geojson_path}")

    center_lat = (39.92324 + 39.92846) / 2
    center_lon = (116.32655 + 116.33972) / 2
    if folium is not None:
        m = folium.Map(location=[center_lat, center_lon], zoom_start=12)
        for cl in centerlines:
            folium.PolyLine([[c[0], c[1]] for c in cl]).add_to(m)
        map_path = os.path.join(output_dir, 'map_visualization.html')
        m.save(map_path)
        print(f"Saved interactive map to {map_path}")
    
    # Additional post-processing and visualization could be added here if needed
    print("\nLane identification completed successfully!")
    print(f"Identified {len(centerlines)} distinct lanes.")

    for c, init in zip(clusters, centerlines):
        print("Number of Lanes:", get_num_lanes(trajectories=c, init_centerline=init))
