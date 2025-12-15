import geopandas as gpd
import numpy as np
from shapely.geometry import Point, LineString, MultiPoint
from shapely.ops import split, substring
try:
    from dipy.segment.clustering import QuickBundles
    from dipy.segment.featurespeed import ResampleFeature
    from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric
except ImportError:
    QuickBundles = None # Placeholder if dipy is not installed
import warnings
warnings.filterwarnings('ignore')

def trajectory_to_streamline(trajectory):
    """Convert a Shapely LineString to a 3D NumPy array for QuickBundles."""
    coords = np.array(trajectory.coords)
    if coords.shape[1] == 2:
        coords = np.column_stack([coords, np.zeros(coords.shape[0])])
    return coords

def calculate_incidences_in_window(bundle1_trajs, bundle2_trajs, start_dist, end_dist):
    """
    Calculates the number of trajectory intersections within a specific distance window
    using actual geometric intersection checks.
    """
    intersections = 0
    for traj1 in bundle1_trajs:
        for traj2 in bundle2_trajs:
            # Ensure trajectories are long enough to have a segment in this window
            if traj1.length < end_dist or traj2.length < end_dist:
                continue
            
            # Extract the portion of each trajectory within the window
            sub_traj1 = substring(traj1, start_dist, end_dist)
            sub_traj2 = substring(traj2, start_dist, end_dist)
            
            # Check for actual geometric intersection
            if not sub_traj1.is_empty and not sub_traj2.is_empty and sub_traj1.intersects(sub_traj2):
                intersections += 1
    return intersections

def detect_nodes_with_incidence_analysis(
    bundles,
    trajectories_gdf,
    f_q_diverge=0.035,
    f_q_merge=0.027,
    window_size=50.0,
    max_traj_per_bundle=100,
):
    """
    Detects nodes by precisely implementing the incidence rate analysis from the paper.
    """
    nodes = []
    # Build trajectory lists per bundle and apply sampling cap for performance
    rng = np.random.default_rng(42)
    bundle_trajectories = []
    for b in bundles:
        trajs = [trajectories_gdf.geometry.iloc[idx] for idx in b.indices]
        if len(trajs) > max_traj_per_bundle:
            # Uniform sample without replacement for speed
            sel = rng.choice(len(trajs), size=max_traj_per_bundle, replace=False)
            trajs = [trajs[i] for i in sel]
        bundle_trajectories.append(trajs)

    for i in range(len(bundle_trajectories)):
        for j in range(i + 1, len(bundle_trajectories)):
            bundle1 = bundle_trajectories[i]
            bundle2 = bundle_trajectories[j]

            avg_len1 = np.mean([t.length for t in bundle1])
            avg_len2 = np.mean([t.length for t in bundle2])
            interaction_length = min(avg_len1, avg_len2)
            
            if interaction_length < 100:
                continue

            stable_zone_start = interaction_length / 3
            stable_zone_end = 2 * interaction_length / 3
            stable_incidences = calculate_incidences_in_window(bundle1, bundle2, stable_zone_start, stable_zone_end)
            
            if (stable_zone_end - stable_zone_start) <= 0: continue
            stable_rate_q = stable_incidences / (stable_zone_end - stable_zone_start)

            if stable_rate_q < 1e-6: # Effectively zero
                continue

            merge_threshold = stable_rate_q * f_q_merge
            diverge_threshold = stable_rate_q * f_q_diverge
            
            # Scan for Merge Node (forward)
            for dist in np.arange(0, interaction_length - window_size, window_size):
                window_incidences = calculate_incidences_in_window(bundle1, bundle2, dist, dist + window_size)
                window_rate = window_incidences / window_size
                
                if window_rate > merge_threshold:
                    p1 = bundle1[0].interpolate(dist + window_size / 2)
                    p2 = bundle2[0].interpolate(dist + window_size / 2)
                    node_point = Point((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)
                    nodes.append(node_point)
                    break

            # Scan for Diverge Node (backward)
            for dist in np.arange(interaction_length, window_size, -window_size):
                window_incidences = calculate_incidences_in_window(bundle1, bundle2, dist - window_size, dist)
                window_rate = window_incidences / window_size

                if window_rate > diverge_threshold:
                    p1 = bundle1[0].interpolate(dist - window_size / 2)
                    p2 = bundle2[0].interpolate(dist - window_size / 2)
                    node_point = Point((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)
                    nodes.append(node_point)
                    break

    filtered_nodes = []
    for node in nodes:
        if not any(node.distance(existing_node) < 100 for existing_node in filtered_nodes):
            filtered_nodes.append(node)
            
    return filtered_nodes

def segment_trajectories_at_nodes(trajectories_gdf, nodes):
    """Segments trajectories precisely at the detected node points."""
    if not nodes:
        return [trajectories_gdf]
    
    segmented_trajectories = []
    for _, row in trajectories_gdf.iterrows():
        line = row.geometry
        
        split_points_on_line = []
        for p in nodes:
            dist = line.project(p)
            if 0 < dist < line.length:
                split_points_on_line.append(line.interpolate(dist))
        
        if not split_points_on_line:
            segmented_trajectories.append({'geometry': line, 'original_traj_id': row['traj_id']})
            continue

        splitter = MultiPoint([p for p in split_points_on_line])
        
        try:
            split_geoms = split(line, splitter)
            for geom in split_geoms.geoms:
                if geom.length > 50: # Filter out tiny segments
                    segmented_trajectories.append({'geometry': geom, 'original_traj_id': row['traj_id']})
        except Exception:
             segmented_trajectories.append({'geometry': line, 'original_traj_id': row['traj_id']})

    if not segmented_trajectories:
        return [trajectories_gdf]
    
    segments_gdf = gpd.GeoDataFrame(segmented_trajectories, crs=trajectories_gdf.crs)
    segments_gdf['traj_id'] = range(len(segments_gdf))
    
    # A more advanced implementation would group segments topologically.
    # For now, we return one GDF of all pieces.
    return [segments_gdf]

def group_segments_topologically(segments_gdf, nodes, max_snap_dist=50.0):
    """
    Group split trajectory pieces into true road segments between consecutive nodes
    and annotate direction.

    Each piece is assigned to a corridor defined by the unordered pair of nearest
    nodes to its endpoints: corridor_id = f"{min_id}_{max_id}". Direction is then
    labeled relative to the corridor vector from lower-id node to higher-id node
    as 'ab' (aligned) or 'ba' (opposite).

    Returns a list[GeoDataFrame], one per (corridor_id, direction) group, each
    containing columns: ['geometry', 'original_traj_id', 'start_node', 'end_node',
    'corridor_id', 'direction', 'segment_id'].
    """
    if segments_gdf is None or segments_gdf.empty or not nodes:
        return [segments_gdf]

    def _nearest_node_id(pt, nodes_list):
        dists = [pt.distance(n) for n in nodes_list]
        if not dists:
            return None, float('inf')
        j = int(np.argmin(dists))
        return j, dists[j]

    grouped_rows = []
    for _, row in segments_gdf.iterrows():
        line = row.geometry
        if line is None or line.is_empty or len(line.coords) < 2:
            continue
        start_pt = Point(line.coords[0])
        end_pt = Point(line.coords[-1])

        sid, ds = _nearest_node_id(start_pt, nodes)
        eid, de = _nearest_node_id(end_pt, nodes)

        # Require both endpoints to snap to (distinct) nodes within tolerance
        if sid is None or eid is None or sid == eid or ds > max_snap_dist or de > max_snap_dist:
            continue

        # Corridor and direction labeling
        a, b = (sid, eid) if sid < eid else (eid, sid)
        corridor_id = f"{a}_{b}"
        na, nb = nodes[a], nodes[b]
        corr_vec = np.array([nb.x - na.x, nb.y - na.y], dtype=float)
        seg_vec = np.array([end_pt.x - start_pt.x, end_pt.y - start_pt.y], dtype=float)
        if np.linalg.norm(corr_vec) < 1e-6 or np.linalg.norm(seg_vec) < 1e-6:
            continue
        # If piece vector is aligned with corridor (from lower id to higher id) it's 'ab'; else 'ba'
        direction = 'ab' if np.dot(corr_vec, seg_vec) >= 0 else 'ba'

        grouped_rows.append({
            'geometry': line,
            'original_traj_id': row.get('original_traj_id', None),
            'start_node': sid,
            'end_node': eid,
            'corridor_id': corridor_id,
            'direction': direction,
        })

    if not grouped_rows:
        # Fallback: return the ungrouped pieces as a single segment
        return [segments_gdf]

    pieces_gdf = gpd.GeoDataFrame(grouped_rows, crs=segments_gdf.crs)

    segment_groups = []
    for (cid, dlab), grp in pieces_gdf.groupby(['corridor_id', 'direction']):
        grp_sorted = grp.reset_index(drop=True).copy()
        grp_sorted['segment_id'] = f"{cid}_{dlab}"
        segment_groups.append(grp_sorted)

    return segment_groups

def detect_nodes_and_segment(
    trajectories_gdf,
    f_q_diverge=0.035,
    f_q_merge=0.027,
    clustering_threshold=20.0,
    min_bundle_size=3,
    window_size=50.0,
    max_traj_per_bundle=100,
):
    """
    Detects network nodes using QuickBundles and segments the network.

    Parameters
    ----------
    trajectories_gdf : GeoDataFrame
        Input trajectories in projected CRS.
    f_q_diverge : float
        Diverge threshold multiplier used in incidence analysis.
    f_q_merge : float
        Merge threshold multiplier used in incidence analysis.
    clustering_threshold : float
        QuickBundles clustering threshold (in trajectory units) controlling bundle formation.
    min_bundle_size : int
        Minimum trajectories per bundle to be considered for incidence analysis.
    """
    print("Detecting nodes and segmenting network using QuickBundles and incidence analysis...")

    if trajectories_gdf.empty or QuickBundles is None:
        print("Warning: DiPy not installed or trajectories empty. Skipping segmentation.")
        return [trajectories_gdf]

    streamlines = [trajectory_to_streamline(t) for t in trajectories_gdf.geometry if len(t.coords) >= 2]
    valid_indices = [i for i, t in enumerate(trajectories_gdf.geometry) if len(t.coords) >= 2]

    if len(streamlines) < 2:
        return [trajectories_gdf]

    feature = ResampleFeature(nb_points=20)
    metric = AveragePointwiseEuclideanMetric(feature)
    qb = QuickBundles(threshold=clustering_threshold, metric=metric)
    clusters = qb.cluster(streamlines)
    print(f"QuickBundles found {len(clusters)} trajectory bundles.")

    valid_bundles = [c for c in clusters if len(c) >= min_bundle_size]
    if len(valid_bundles) < 2:
        print("Warning: Not enough valid bundles for incidence analysis.")
        return [trajectories_gdf]

    print(f"Found {len(valid_bundles)} valid bundles for analysis.")

    for bundle in valid_bundles:
        bundle.indices = [valid_indices[i] for i in bundle.indices]

    nodes = detect_nodes_with_incidence_analysis(
        valid_bundles,
        trajectories_gdf,
        f_q_diverge=f_q_diverge,
        f_q_merge=f_q_merge,
        window_size=window_size,
        max_traj_per_bundle=max_traj_per_bundle,
    )
    print(f"Detected {len(nodes)} potential nodes.")

    # Split trajectories at nodes, then group pieces into true segments with direction
    pieces_list = segment_trajectories_at_nodes(trajectories_gdf, nodes)
    pieces_gdf = pieces_list[0] if pieces_list else trajectories_gdf
    grouped_segments = group_segments_topologically(pieces_gdf, nodes)

    print(f"Network segmented into {len(grouped_segments)} segment(s).")
    return grouped_segments
