import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString, MultiLineString
from shapely.ops import linemerge
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, KernelDensity
from sklearn.metrics import calinski_harabasz_score
from scipy.stats import kstest
import warnings
from tqdm import tqdm
from typing import Optional
import os

warnings.filterwarnings('ignore', category=RuntimeWarning)

def _kde_density(x_grid: np.ndarray, samples: np.ndarray, bandwidth='scott') -> np.ndarray:
    """Fit KDE on 1D samples (>=1) and evaluate exp(logpdf) on x_grid."""
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
    kde.fit(samples)
    log_d = kde.score_samples(x_grid.reshape(-1, 1))
    return np.exp(log_d)

def _find_last_intersection(x: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> Optional[float]:
    """Return x at the last intersection (sign change of y1 - y2). If none, return None."""
    diff = y1 - y2
    signs = np.sign(diff)
    # indices where sign changes
    idx = np.where(np.diff(signs) != 0)[0]
    if len(idx) == 0:
        return None
    return float(x[idx[-1]])

def _opposing_direction_intersection_threshold(points_gdf: pd.DataFrame, min_per_dir: int = 50) -> Optional[float]:
    """
    Compute absolute-distance threshold by KDE intersection of opposing directions.
    Returns a single symmetric threshold (meters) or None if not computable.
    """
    if 'direction' not in points_gdf.columns:
        return None
    dirs = points_gdf['direction'].dropna().unique()
    if len(dirs) < 2:
        return None
    # Use the first two unique direction labels
    d0, d1 = dirs[:2]
    d0_abs = np.abs(points_gdf.loc[points_gdf['direction'] == d0, 'distance'].values)
    d1_abs = np.abs(points_gdf.loc[points_gdf['direction'] == d1, 'distance'].values)
    if len(d0_abs) < min_per_dir or len(d1_abs) < min_per_dir:
        return None

    # Build grid on the bulk (up to 99th percentile of combined abs distances)
    all_abs = np.concatenate([d0_abs, d1_abs])
    upper = np.quantile(all_abs, 0.99)
    if upper <= 0:
        return None
    x_grid = np.linspace(0.0, upper, 512)
    d0_den = _kde_density(x_grid, d0_abs)
    d1_den = _kde_density(x_grid, d1_abs)
    x_star = _find_last_intersection(x_grid, d0_den, d1_den)
    if x_star is None or not np.isfinite(x_star) or x_star <= 0:
        return None
    return x_star

def _normalize_scores(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    lo, hi = np.min(a), np.max(a)
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)

def _elbow_threshold(scores: np.ndarray, max_frac: float = 0.2) -> float:
    """
    Compute knee/elbow on descending scores via distance-to-chord method.
    Returns the score threshold above which points are considered outliers.
    Limits outliers to at most max_frac of points.
    """
    n = len(scores)
    if n < 10:
        # For tiny samples, be conservative
        return np.inf  # no outliers
    s = np.sort(scores)[::-1]  # descending
    x = np.arange(n)
    # line from first to last point
    p1 = np.array([0, s[0]], dtype=float)
    p2 = np.array([n - 1, s[-1]], dtype=float)
    v = p2 - p1
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-12:
        return np.inf
    # distances of each point to the line
    dists = np.abs(np.cross(v, np.column_stack([x, s]) - p1)) / v_norm
    knee_idx = int(np.argmax(dists))
    max_outliers = int(np.floor(max_frac * n))
    out_count = min(max(0, knee_idx + 1), max_outliers)
    if out_count <= 0:
        return np.inf
    return float(s[out_count - 1])

def _lof_k_stabilized_filter(points_gdf: pd.DataFrame, feature_col: str = 'distance') -> pd.DataFrame:
    """
    Apply LOF across a stabilized range of k and remove outliers using an elbow on
    the averaged normalized outlier scores.
    """
    X = points_gdf[[feature_col]].values
    n = len(X)
    if n < 25:
        # Fallback to simple LOF keeping most points
        n_neighbors = max(5, min(10, n - 1))
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination='auto')
        preds = lof.fit_predict(X)
        return points_gdf[preds == 1].copy()

    k_min, k_max = 5, 35
    k_max = min(k_max, n - 1)
    if k_max <= k_min:
        k_min = max(5, min(10, n - 1))
        lof = LocalOutlierFactor(n_neighbors=k_min, contamination='auto')
        preds = lof.fit_predict(X)
        return points_gdf[preds == 1].copy()

    ks = list(range(k_min, k_max + 1))
    all_scores = []  # shape: (len(ks), n)
    for k in ks:
        lof = LocalOutlierFactor(n_neighbors=k, contamination=0.1)
        lof.fit(X)
        # More negative => more outlier; make positive score where higher => more outlier
        s = -lof.negative_outlier_factor_.ravel()
        all_scores.append(_normalize_scores(s))
    avg_scores = np.mean(np.vstack(all_scores), axis=0)
    thr = _elbow_threshold(avg_scores, max_frac=0.2)
    # Keep points with score below threshold (i.e., inliers)
    mask_inlier = avg_scores < thr
    # Ensure we don't drop everything
    if mask_inlier.sum() < max(10, int(0.6 * n)):
        # Too aggressive: relax by keeping top 80% least-outlier scores
        cutoff = np.quantile(avg_scores, 0.8)
        mask_inlier = avg_scores <= cutoff
    return points_gdf[mask_inlier].copy()

def two_stage_outlier_removal(points_gdf):
    """
    Implements a more robust two-stage outlier removal process.
    Stage 1: A more stable distribution-based filter.
    Stage 2: Local Outlier Factor (LOF).
    """
    distances = points_gdf['distance'].values

    # --- Stage 1: Opposing-direction KDE intersection (paper fidelity) ---
    # If we can compute intersection threshold using direction labels, do so; else fall back.
    thr = _opposing_direction_intersection_threshold(points_gdf)
    if thr is not None and np.isfinite(thr) and thr > 0:
        points_stage1 = points_gdf[np.abs(points_gdf['distance']) <= thr].copy()
    else:
        # Fallback: percentile-based symmetric clipping
        print("  Warning: Using percentile fallback for Stage 1 filter.")
        abs_d = np.abs(points_gdf['distance'].values)
        sym_thr = np.quantile(abs_d, 0.95) if len(abs_d) > 0 else 0
        points_stage1 = points_gdf[np.abs(points_gdf['distance']) <= sym_thr].copy()

    if points_stage1.empty:
        return points_stage1

    # --- Stage 2: LOF with k-stabilization and elbow threshold ---
    points_filtered = _lof_k_stabilized_filter(points_stage1, feature_col='distance')
    return points_filtered

class ConstrainedGMM(GaussianMixture):
    """
    A custom GMM that enforces standard deviation constraints and zero covariance.
    """
    def __init__(self, n_components, min_std=0.90, max_std=1.02, **kwargs):
        super().__init__(n_components=n_components, **kwargs)
        self.min_std = min_std
        self.max_std = max_std
        self.covariance_type = 'diag'

    def _m_step(self, X, log_resp):
        """Modified M-step to enforce standard deviation constraints."""
        super()._m_step(X, log_resp)
        std_devs = np.sqrt(self.covariances_)
        clipped_std_devs = np.clip(std_devs, self.min_std, self.max_std)
        self.covariances_ = clipped_std_devs ** 2

def kolmogorov_smirnov_test(labels, X):
    """
    Performs Kolmogorov-Smirnov test for normality validation.
    """
    ks_results = []
    for lane_id in np.unique(labels):
        lane_data = X[labels == lane_id].flatten()
        if len(lane_data) > 3:
            mean, std = np.mean(lane_data), np.std(lane_data)
            if std > 1e-6:
                ks_stat, p_value = kstest(lane_data, 'norm', args=(mean, std))
                ks_results.append({'lane_id': lane_id, 'p_value': p_value, 'is_normal': p_value > 0.05})
    return ks_results

def identify_lanes(
    points_gdf,
    centerline,
    max_iter_corr=10,
    conv_thresh=0.01,
    max_points_for_gmm=100000,
    *,
    max_lanes: Optional[int] = None,
    min_lane_spacing_m: float = None,
    min_cluster_frac: float = None,
):
    """
    Orchestrates the full lane identification process, including iterative centerline correction.
    """
    initial_centerline = centerline.iloc[0]
    # Ensure we start with a LineString (not MultiLineString)
    if isinstance(initial_centerline, MultiLineString):
        # pick the longest component
        parts = list(initial_centerline.geoms)
        initial_centerline = max(parts, key=lambda g: g.length) if parts else LineString([])
    best_gmm = None

    # --- Step 1: Initial Distance Calculation and Outlier Removal (Performed ONCE) ---
    print("\n--- Performing Initial Data Filtering (as per paper) ---")
    initial_distances = []
    for point in tqdm(points_gdf.geometry, desc="  Calculating initial distances", unit="point", leave=False):
        dist_along = initial_centerline.project(point)
        proj_point = initial_centerline.interpolate(dist_along)
        lat_dist = point.distance(proj_point)
        p1 = initial_centerline.interpolate(max(0, dist_along - 0.1))
        p2 = initial_centerline.interpolate(min(initial_centerline.length, dist_along + 0.1))
        cross_prod = (p2.x - p1.x) * (point.y - p1.y) - (p2.y - p1.y) * (point.x - p1.x)
        sign = np.sign(cross_prod) if cross_prod != 0 else 1
        initial_distances.append(sign * lat_dist)
    
    points_gdf['distance'] = initial_distances

    print("  Applying two-stage outlier removal...")
    points_filtered = two_stage_outlier_removal(points_gdf.copy())
    if points_filtered.empty:
        print("  Warning: No points remaining after initial outlier removal. Cannot proceed.")
        return None, None
    print(f"  Removed {len(points_gdf) - len(points_filtered)} outlier points. Proceeding with {len(points_filtered)} points.")

    # --- Step 2: Iterative Centerline Correction ---
    current_centerline = initial_centerline
    # Constraints with env overrides (defaults chosen conservatively)
    if max_lanes is None:
        try:
            max_lanes = int(os.environ.get('ARMAN_MAX_LANES', '6'))
        except Exception:
            max_lanes = 6
    if min_lane_spacing_m is None:
        try:
            min_lane_spacing_m = float(os.environ.get('ARMAN_MIN_LANE_SPACING_M', '2.7'))
        except Exception:
            min_lane_spacing_m = 2.7
    if min_cluster_frac is None:
        try:
            min_cluster_frac = float(os.environ.get('ARMAN_MIN_CLUSTER_FRAC', '0.03'))
        except Exception:
            min_cluster_frac = 0.03

    for iteration in range(max_iter_corr):
        print(f"\n--- Centerline Correction Iteration {iteration + 1}/{max_iter_corr} ---")
        
        distances = []
        for point in tqdm(points_filtered.geometry, desc="  Recalculating distances", unit="point", leave=False):
            dist_along = current_centerline.project(point)
            proj_point = current_centerline.interpolate(dist_along)
            lat_dist = point.distance(proj_point)
            p1 = current_centerline.interpolate(max(0, dist_along - 0.1))
            p2 = current_centerline.interpolate(min(current_centerline.length, dist_along + 0.1))
            cross_prod = (p2.x - p1.x) * (point.y - p1.y) - (p2.y - p1.y) * (point.x - p1.x)
            sign = np.sign(cross_prod) if cross_prod != 0 else 1
            distances.append(sign * lat_dist)
        
        points_filtered['distance'] = distances

        max_width = points_filtered['distance'].max() - points_filtered['distance'].min()
        # Estimate lane count from corridor width, then clamp to [2, max_lanes]
        initial_c = max(2, int(round(max_width / 3.75)))
        initial_c = min(max(initial_c, 2), max_lanes)
        X = points_filtered[['distance']].values

        X_sample = X
        if len(X) > max_points_for_gmm:
            print(f"  Dataset is large ({len(X)} points). Fitting GMM on a sample of {max_points_for_gmm}.")
            sample_indices = np.random.choice(X.shape[0], max_points_for_gmm, replace=False)
            X_sample = X[sample_indices]

        # Model selection with plausibility constraints
        best_bic = np.inf
        best_c = 0
        temp_gmm = None
        
        lo_c = max(2, initial_c - 1)
        hi_c = min(max_lanes, initial_c + 1)
        cluster_range = range(lo_c, hi_c + 1)
        for c in tqdm(cluster_range, desc="  Finding optimal lane count", leave=False):
            # Initialize with equal component weights as per paper
            weights = np.full(c, 1.0 / c)
            gmm = ConstrainedGMM(
                n_components=c,
                random_state=42,
                covariance_type='diag',
                weights_init=weights,
            )
            gmm.fit(X_sample)
            labels = gmm.predict(X_sample)
            # Plausibility checks
            if len(np.unique(labels)) <= 1:
                continue
            # Minimum support per cluster
            counts = np.bincount(labels, minlength=c)
            frac = counts / counts.sum()
            if np.min(frac) < min_cluster_frac:
                continue
            # Minimum spacing between adjacent lane means
            means = np.sort(gmm.means_.flatten())
            if len(means) >= 2:
                min_spacing = float(np.min(np.diff(means)))
                if min_spacing < min_lane_spacing_m:
                    continue
            # BIC-based selection (lower is better)
            bic = gmm.bic(X_sample)
            if bic < best_bic:
                best_bic = bic
                temp_gmm = gmm
                best_c = c
        
        if temp_gmm is None:
            print("  Warning: No plausible GMM found under constraints. Falling back to unconstrained selection.")
            # Fallback: try best by Calinski-Harabasz within [2, max_lanes]
            fallback_best = None
            fallback_score = -np.inf
            for c in range(max(2, lo_c), min(max_lanes, hi_c) + 1):
                weights = np.full(c, 1.0 / c)
                gmm = ConstrainedGMM(
                    n_components=c,
                    random_state=42,
                    covariance_type='diag',
                    weights_init=weights,
                )
                gmm.fit(X_sample)
                labels = gmm.predict(X_sample)
                if len(np.unique(labels)) <= 1:
                    continue
                score = calinski_harabasz_score(X_sample, labels)
                if score > fallback_score:
                    fallback_score = score
                    fallback_best = (gmm, c)
            if fallback_best is None:
                print("  Warning: Could not fit GMM. Stopping.")
                break
            temp_gmm, best_c = fallback_best
        best_gmm = temp_gmm
        print(f"  Optimal number of lanes found (constrained): {best_c}")

        lane_means = best_gmm.means_.flatten()
        true_center_offset = np.mean(lane_means)
        
        # Robust parallel offset that may return MultiLineString; reduce to a LineString
        side = 'left' if true_center_offset > 0 else 'right'
        try:
            offset_geom = current_centerline.parallel_offset(true_center_offset, side)
        except Exception:
            # If current_centerline somehow not a LineString, try merging
            if isinstance(current_centerline, MultiLineString):
                merged = linemerge(current_centerline)
                offset_geom = merged.parallel_offset(true_center_offset, side)
            else:
                raise
        # If offset returns MultiLineString, pick the longest part
        if isinstance(offset_geom, MultiLineString):
            parts = list(offset_geom.geoms)
            offset_geom = max(parts, key=lambda g: g.length) if parts else LineString([])
        new_centerline = offset_geom
        
        max_shift = abs(true_center_offset)
        print(f"  Centerline shift for this iteration: {max_shift:.4f} meters")
        
        current_centerline = new_centerline
        if max_shift < conv_thresh:
            print(f"Centerline correction converged after {iteration + 1} iterations.")
            break
    
    if best_gmm is None:
        return None, None
        
    points_with_lanes = points_filtered.copy()
    points_with_lanes['lane'] = best_gmm.predict(points_with_lanes[['distance']].values)

    print("\n--- Final Validation ---")
    ks_results = kolmogorov_smirnov_test(points_with_lanes['lane'].values, points_with_lanes[['distance']].values)
    for res in ks_results:
        print(f"  Lane {res['lane_id']}: p-value={res['p_value']:.4f} -> Normal Distribution: {res['is_normal']}")

    final_means = best_gmm.means_.flatten()
    sorted_indices = np.argsort(final_means)
    sorted_means = final_means[sorted_indices]
    
    boundaries = []
    for i in range(len(sorted_means) - 1):
        boundary_dist = (sorted_means[i] + sorted_means[i+1]) / 2
        boundaries.append(boundary_dist)

    lane_boundary_lines = []
    for b_dist in boundaries:
        side = 'left' if b_dist > 0 else 'right'
        try:
            bgeom = current_centerline.parallel_offset(b_dist, side)
        except Exception:
            if isinstance(current_centerline, MultiLineString):
                merged = linemerge(current_centerline)
                bgeom = merged.parallel_offset(b_dist, side)
            else:
                raise
        if isinstance(bgeom, MultiLineString):
            parts = list(bgeom.geoms)
            bgeom = max(parts, key=lambda g: g.length) if parts else LineString([])
        lane_boundary_lines.append(bgeom)
        
    return points_with_lanes, lane_boundary_lines
