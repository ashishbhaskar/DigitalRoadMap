import numpy as np
import geopandas as gpd
from shapely.geometry import LineString, Point
from scipy.stats import zscore
import concurrent.futures
from tqdm import tqdm
import itertools
import os

# --- Robust Fréchet distance with fallbacks ---
def _get_frechet_fn():
    """Return a callable f(a, b) computing Fréchet distance between Nx2 arrays.

    Tries similaritymeasures.frechet_dist, then frechetdist.frechetdist. If neither
    is available, falls back to a discrete Fréchet implementation.
    """
    try:
        import similaritymeasures as _sm  # type: ignore

        def _f(a, b):
            return float(_sm.frechet_dist(a, b))

        return _f
    except Exception:
        pass
    try:
        from frechetdist import frechetdist as _fd  # type: ignore

        def _f(a, b):
            return float(_fd(a.tolist(), b.tolist()))

        return _f
    except Exception:
        pass

    # Discrete Fréchet fallback (no external deps)
    def _discrete_frechet(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        n, m = len(a), len(b)
        if n == 0 or m == 0:
            return float("inf")
        ca = np.full((n, m), np.inf, dtype=float)

        def _dist(p, q):
            dx = p[0] - q[0]
            dy = p[1] - q[1]
            return float(np.hypot(dx, dy))

        for i in range(n):
            for j in range(m):
                d = _dist(a[i], b[j])
                if i == 0 and j == 0:
                    ca[i, j] = d
                elif i == 0:
                    ca[i, j] = max(ca[i, j - 1], d)
                elif j == 0:
                    ca[i, j] = max(ca[i - 1, j], d)
                else:
                    ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d)
        return float(ca[n - 1, m - 1])

    return _discrete_frechet

_FRECHET = _get_frechet_fn()

# --- Helper function for parallel processing with chunking ---
def calculate_frechet_distance_chunk(p):
    """Calculates Fréchet distance for a chunk of trajectory pairs."""
    chunk_of_pairs, traj_coords = p
    results = []
    for i, j in chunk_of_pairs:
        distance = _FRECHET(traj_coords[i], traj_coords[j])
        results.append((i, j, distance))
    return results

def apply_smoother_algorithm(points, epsilon_threshold=1e-5, max_iterations=100):
    """
    Applies the smoother algorithm from Pseudo Code 1 in the paper.
    This implementation correctly identifies zig-zags by analyzing the change
    in heading (turn direction) at each point.

    Args:
        points (list): A list of shapely Point objects for the centerline.
        epsilon_threshold (float): Convergence threshold for the max adjustment in one pass.
        max_iterations (int): Safety limit for the number of iterations.

    Returns:
        shapely.geometry.LineString: The smoothed centerline.
    """
    if len(points) < 4: # Need at least 4 points to detect a zig-zag
        return LineString(points)

    W = points[:]  # Make a mutable copy of the points list
    
    for iteration in range(max_iterations):
        max_adjustment = 0.0
        headings = [np.arctan2(W[i+1].y - W[i].y, W[i+1].x - W[i].x) for i in range(len(W) - 1)]
        W_original_iter = W[:]

        for w in range(2, len(W) - 1):
            h_in_prev = headings[w-2]
            h_out_prev = headings[w-1]
            h_out_curr = headings[w]
            turn_prev = np.arctan2(np.sin(h_out_prev - h_in_prev), np.cos(h_out_prev - h_in_prev))
            turn_curr = np.arctan2(np.sin(h_out_curr - h_out_prev), np.cos(h_out_curr - h_out_prev))

            if np.sign(turn_prev) != 0 and np.sign(turn_curr) != 0 and np.sign(turn_prev) != np.sign(turn_curr):
                mid_x = (W_original_iter[w-1].x + W_original_iter[w+1].x) / 2
                mid_y = (W_original_iter[w-1].y + W_original_iter[w+1].y) / 2
                new_x = (W_original_iter[w].x + mid_x) / 2
                new_y = (W_original_iter[w].y + mid_y) / 2
                adjustment = np.sqrt((new_x - W[w].x)**2 + (new_y - W[w].y)**2)
                max_adjustment = max(max_adjustment, adjustment)
                W[w] = Point(new_x, new_y)

        if max_adjustment < epsilon_threshold:
            print(f"Smoother converged after {iteration + 1} iterations.")
            break
    else:
        print(f"Smoother reached max iterations ({max_iterations}).")

    return LineString(W)


def construct_centerline(
    trajectories_gdf,
    s_star_threshold=0.60,
    dx=10,
    max_trajectories_for_matrix=10000,
    *,
    # Pair selection controls (defaults preserve previous behavior)
    top_k_pairs=None,
    unique_pair_members=True,
    use_z_filter=True,
    # Fallback: aggregate over all trajectories if pair selection yields nothing
    fallback_all_trajs=True,
    # Optional debug export directory for artifacts
    debug_dir=None,
):
    """
    Constructs a smooth road centerline from a set of trajectories in a segment.

    Args:
        trajectories_gdf (geopandas.GeoDataFrame): Trajectories for a single road segment.
        s_star_threshold (float): Minimum dissimilarity score to select trajectory pairs.
        dx (int): The longitudinal interval (in meters) for sampling midpoints.
        max_trajectories_for_matrix (int): Max trajectories to use for the O(n^2) matrix calculation.
                                           If more are provided, a random sample is taken.
    Returns:
        geopandas.GeoSeries: A GeoSeries containing the smoothed centerline.
        If no qualifying dissimilar pairs are found and fallback is enabled, the
        centerline is constructed by aggregating midpoints across all trajectories
        with orientation alignment.
    """
    # --- Pre-filter the data to remove invalid trajectories ---
    original_count = len(trajectories_gdf)
    trajectories_gdf = trajectories_gdf[trajectories_gdf.geometry.apply(lambda g: g and len(g.coords) >= 2)].copy()
    
    if original_count > len(trajectories_gdf):
        print(f"Warning: Removed {original_count - len(trajectories_gdf)} invalid (single-point or empty) trajectories.")

    if len(trajectories_gdf) < 10:
        print("Warning: Not enough valid trajectories to construct a reliable centerline.")
        return None

    # --- OPTIMIZATION: Sample trajectories if the set is too large ---
    # Create a separate variable for the sampled GDF to avoid confusion.
    sampled_gdf = trajectories_gdf
    if len(trajectories_gdf) > max_trajectories_for_matrix:
        print(f"Warning: Too many trajectories ({len(trajectories_gdf)}). Taking a random sample of {max_trajectories_for_matrix} to optimize performance.")
        sampled_gdf = trajectories_gdf.sample(n=max_trajectories_for_matrix, random_state=42)

    # --- 1. Compute Dissimilarity Matrix using Fréchet Distance (in parallel) ---
    num_traj = len(sampled_gdf)
    dist_matrix = np.zeros((num_traj, num_traj))
    
    traj_coords = [np.array(t.coords)[:, :2] for t in sampled_gdf.geometry]
    # Precompute direction vectors (end - start) for each trajectory to detect opposite headings
    dir_vecs = [coords[-1] - coords[0] for coords in traj_coords]

    index_pairs = list(itertools.combinations(range(num_traj), 2))
    
    print(f"Calculating {len(index_pairs)} pairwise Fréchet distances in parallel...")
    
    num_workers = os.cpu_count() or 1
    chunk_size = max(1, len(index_pairs) // (num_workers * 4))
    
    tasks = []
    for i in range(0, len(index_pairs), chunk_size):
        chunk = index_pairs[i:i + chunk_size]
        tasks.append((chunk, traj_coords))

    all_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        for chunk_result in tqdm(executor.map(calculate_frechet_distance_chunk, tasks), total=len(tasks)):
            all_results.extend(chunk_result)

    for i, j, distance in all_results:
        dist_matrix[i, j] = distance
        dist_matrix[j, i] = distance

    # --- 2. Normalize and (optionally) Filter Outliers ---
    upper_triangle = dist_matrix[np.triu_indices(num_traj, k=1)]
    if len(upper_triangle) == 0:
        return None
        
    min_dist, max_dist = np.min(upper_triangle), np.max(upper_triangle)
    if max_dist == min_dist:
        return None
        
    s_fd = (dist_matrix - min_dist) / (max_dist - min_dist)
    # Note: For selecting "highly dissimilar" pairs, excluding high z-scores may be undesirable.
    # Keep the previous behavior behind a flag and allow disabling it.
    if use_z_filter:
        z_scores = zscore(upper_triangle)
        outlier_mask_upper = np.abs(z_scores) < 1.96
    else:
        outlier_mask_upper = None

    # --- 3. Select Highly Dissimilar Pairs ---
    pairs = []
    used_indices = set()
    
    # The indices (i, j) refer to the integer positions in the sampled GeoDataFrame.
    indices = np.triu_indices(num_traj, k=1)
    # Sort pairs by descending normalized Fréchet distance
    sorted_pair_indices = np.argsort(s_fd[indices])[::-1]

    selected = 0
    max_select = int(top_k_pairs) if top_k_pairs is not None else None
    for idx in sorted_pair_indices:
        # Skip outlier pairs according to z-score mask (if enabled)
        if outlier_mask_upper is not None and not outlier_mask_upper[idx]:
            continue
        i, j = indices[0][idx], indices[1][idx]
        
        if s_fd[i, j] < s_star_threshold:
            break
        # Enforce unique index membership if requested; else allow reuse for more pairs
        if unique_pair_members:
            if i in used_indices or j in used_indices:
                continue
            used_indices.add(i)
            used_indices.add(j)

        # Add the integer positions (indices) of the pair.
        pairs.append((i, j))
        selected += 1

        if max_select is not None and selected >= max_select:
            break

    if not pairs:
        print("Warning: No dissimilar pairs found above the threshold.")
        if not fallback_all_trajs:
            return None
        # --- Fallback path: aggregate midpoints from ALL trajectories with orientation alignment ---
        lengths_fb = [t.length for t in sampled_gdf.geometry]
        if not lengths_fb:
            return None
        max_length_fb = max(lengths_fb)
        distances_fb = np.arange(0, max_length_fb, dx)

        # Build a reference direction from normalized direction vectors
        norms = [np.linalg.norm(v) for v in dir_vecs]
        normed = [ (v / n if n > 0 else v) for v, n in zip(dir_vecs, norms) ]
        try:
            ref = np.sum(normed, axis=0)
        except Exception:
            ref = np.array([1.0, 0.0])
        if not isinstance(ref, np.ndarray):
            ref = np.array(ref)
        if np.linalg.norm(ref) == 0 and len(normed) > 0:
            v0 = normed[0]
            ref = v0 if isinstance(v0, np.ndarray) else np.array(v0)

        all_midpoints_fb = []
        agg_fb = (os.environ.get('ARMAN_STEP2_AGG', 'median') or 'median').lower()
        for dist in distances_fb:
            pts = []
            for k, traj in enumerate(sampled_gdf.geometry):
                if dist > traj.length:
                    continue
                dv = dir_vecs[k] if k < len(dir_vecs) else np.array([1.0, 0.0])
                same_dir = (dv[0] * ref[0] + dv[1] * ref[1]) >= 0
                p = traj.interpolate(dist) if same_dir else traj.interpolate(traj.length - dist)
                pts.append(p)
            if not pts:
                continue
            xs = [p.x for p in pts]
            ys = [p.y for p in pts]
            if agg_fb == 'mean':
                cx = float(np.mean(xs)); cy = float(np.mean(ys))
            else:
                cx = float(np.median(xs)); cy = float(np.median(ys))
            all_midpoints_fb.append(Point(cx, cy))

        if len(all_midpoints_fb) < 2:
            print("Warning: Fallback produced insufficient midpoints.")
            return None

        smoothed_centerline_fb = apply_smoother_algorithm(all_midpoints_fb)
        print(f"Smoothed centerline length (fallback): {smoothed_centerline_fb.length:.2f} m.")

        if debug_dir is not None:
            try:
                os.makedirs(debug_dir, exist_ok=True)
                mid_gdf = gpd.GeoDataFrame({'idx': list(range(len(all_midpoints_fb)))},
                                            geometry=gpd.GeoSeries(all_midpoints_fb, crs=sampled_gdf.crs))
                mid_gdf.to_file(os.path.join(debug_dir, 'step2_midpoints.geojson'), driver='GeoJSON')
                cl_gs = gpd.GeoSeries([smoothed_centerline_fb], crs=sampled_gdf.crs)
                cl_gs.to_file(os.path.join(debug_dir, 'step2_centerline.geojson'), driver='GeoJSON')
                print(f"Exported Step 2 debug artifacts to {debug_dir}")
            except Exception as e:
                print(f"Warning: Failed to export Step 2 debug artifacts: {e}")

        return gpd.GeoSeries([smoothed_centerline_fb], crs=sampled_gdf.crs)
    else:
        print(
            f"Selected {len(pairs)} trajectory pairs for midpoint computation "
            f"(unique_pair_members={unique_pair_members}, use_z_filter={use_z_filter}, "
            f"top_k_pairs={top_k_pairs}, from {len(sorted_pair_indices)} candidates)."
        )

    # --- 4. Compute Midpoints ---
    lengths = [t.length for t in sampled_gdf.geometry]
    max_length = max(lengths)
    distances = np.arange(0, max_length, dx)
    
    all_midpoints = []
    agg = (os.environ.get('ARMAN_STEP2_AGG', 'median') or 'median').lower()
    for dist in distances:
        midpoints_at_dist = []
        for i, j in pairs:
            # Use robust integer-location based .iloc to get trajectories from the sampled GDF.
            traj1 = sampled_gdf.iloc[i].geometry
            traj2 = sampled_gdf.iloc[j].geometry

            # Only compute midpoints within the common support of the pair
            common_len = min(traj1.length, traj2.length)
            if dist > common_len:
                continue

            p1 = traj1.interpolate(dist)
            # If two trajectories have opposite overall heading, sample the second from its end
            # so that both points advance consistently along the corridor.
            same_dir = (dir_vecs[i][0] * dir_vecs[j][0] + dir_vecs[i][1] * dir_vecs[j][1]) >= 0
            if same_dir:
                p2 = traj2.interpolate(dist)
            else:
                p2 = traj2.interpolate(traj2.length - dist)

            midpoint = Point((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)
            midpoints_at_dist.append(midpoint)
        
        if midpoints_at_dist:
            xs = [p.x for p in midpoints_at_dist]
            ys = [p.y for p in midpoints_at_dist]
            if agg == 'mean':
                cx = float(np.mean(xs))
                cy = float(np.mean(ys))
            else:  # median (robust default)
                cx = float(np.median(xs))
                cy = float(np.median(ys))
            all_midpoints.append(Point(cx, cy))

    if len(all_midpoints) < 2:
        print("Warning: Could not generate enough points for the centerline.")
        if not fallback_all_trajs:
            return None
        # Retry with fallback aggregation over all trajectories
        lengths_fb = [t.length for t in sampled_gdf.geometry]
        if not lengths_fb:
            return None
        max_length_fb = max(lengths_fb)
        distances_fb = np.arange(0, max_length_fb, dx)

        norms = [np.linalg.norm(v) for v in dir_vecs]
        normed = [ (v / n if n > 0 else v) for v, n in zip(dir_vecs, norms) ]
        try:
            ref = np.sum(normed, axis=0)
        except Exception:
            ref = np.array([1.0, 0.0])
        if not isinstance(ref, np.ndarray):
            ref = np.array(ref)
        if np.linalg.norm(ref) == 0 and len(normed) > 0:
            v0 = normed[0]
            ref = v0 if isinstance(v0, np.ndarray) else np.array(v0)

        all_midpoints_fb = []
        agg_fb = (os.environ.get('ARMAN_STEP2_AGG', 'median') or 'median').lower()
        for dist in distances_fb:
            pts = []
            for k, traj in enumerate(sampled_gdf.geometry):
                if dist > traj.length:
                    continue
                dv = dir_vecs[k] if k < len(dir_vecs) else np.array([1.0, 0.0])
                same_dir = (dv[0] * ref[0] + dv[1] * ref[1]) >= 0
                p = traj.interpolate(dist) if same_dir else traj.interpolate(traj.length - dist)
                pts.append(p)
            if not pts:
                continue
            xs = [p.x for p in pts]
            ys = [p.y for p in pts]
            if agg_fb == 'mean':
                cx = float(np.mean(xs)); cy = float(np.mean(ys))
            else:
                cx = float(np.median(xs)); cy = float(np.median(ys))
            all_midpoints_fb.append(Point(cx, cy))

        if len(all_midpoints_fb) < 2:
            print("Warning: Fallback produced insufficient midpoints.")
            return None

        smoothed_centerline_fb = apply_smoother_algorithm(all_midpoints_fb)
        print(f"Smoothed centerline length (fallback): {smoothed_centerline_fb.length:.2f} m.")

        if debug_dir is not None:
            try:
                os.makedirs(debug_dir, exist_ok=True)
                mid_gdf = gpd.GeoDataFrame({'idx': list(range(len(all_midpoints_fb)))},
                                            geometry=gpd.GeoSeries(all_midpoints_fb, crs=sampled_gdf.crs))
                mid_gdf.to_file(os.path.join(debug_dir, 'step2_midpoints.geojson'), driver='GeoJSON')
                cl_gs = gpd.GeoSeries([smoothed_centerline_fb], crs=sampled_gdf.crs)
                cl_gs.to_file(os.path.join(debug_dir, 'step2_centerline.geojson'), driver='GeoJSON')
                print(f"Exported Step 2 debug artifacts to {debug_dir}")
            except Exception as e:
                print(f"Warning: Failed to export Step 2 debug artifacts: {e}")

        return gpd.GeoSeries([smoothed_centerline_fb], crs=sampled_gdf.crs)
    else:
        print(f"Generated {len(all_midpoints)} centerline midpoints at dx={dx} m over max_length={max_length:.2f} m.")

    # --- 5. Smooth the Centerline ---
    smoothed_centerline = apply_smoother_algorithm(all_midpoints)
    print(f"Smoothed centerline length: {smoothed_centerline.length:.2f} m.")

    # --- Optional: export debug artifacts ---
    if debug_dir is not None:
        try:
            os.makedirs(debug_dir, exist_ok=True)
            # Export midpoints
            mid_gdf = gpd.GeoDataFrame({'idx': list(range(len(all_midpoints)))}, geometry=gpd.GeoSeries(all_midpoints, crs=sampled_gdf.crs))
            mid_gdf.to_file(os.path.join(debug_dir, 'step2_midpoints.geojson'), driver='GeoJSON')
            # Export centerline
            cl_gs = gpd.GeoSeries([smoothed_centerline], crs=sampled_gdf.crs)
            cl_gs.to_file(os.path.join(debug_dir, 'step2_centerline.geojson'), driver='GeoJSON')
            print(f"Exported Step 2 debug artifacts to {debug_dir}")
        except Exception as e:
            print(f"Warning: Failed to export Step 2 debug artifacts: {e}")

    return gpd.GeoSeries([smoothed_centerline], crs=sampled_gdf.crs)
