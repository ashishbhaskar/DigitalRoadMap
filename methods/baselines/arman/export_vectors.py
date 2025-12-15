import os
import glob
import pickle
import argparse
import os

# Paper-specified default parameters (Arman et al. 2021)
# Section 3.1: Network Segmentation
DEFAULT_F_Q_DIVERGE = 0.035  # Diverge threshold (3.5%)
DEFAULT_F_Q_MERGE = 0.027    # Merge threshold (2.7%)
# Section 3.2: Centerline Construction
DEFAULT_S_STAR_THRESHOLD = 0.60  # Dissimilarity threshold for pair selection
DEFAULT_DX = 10  # Longitudinal sampling interval (meters)
# Section 3.3: Lane Identification
DEFAULT_MAX_LANES = 6  # Maximum number of lanes to consider
DEFAULT_MIN_LANE_SPACING_M = 2.7  # Minimum spacing between adjacent lanes (meters)
DEFAULT_MIN_CLUSTER_FRAC = 0.03  # Minimum cluster support fraction

# Environment variable overrides:
# ARMAN_MAX_LANES - Override maximum lane count
# ARMAN_MIN_LANE_SPACING_M - Override minimum lane spacing
# ARMAN_MIN_CLUSTER_FRAC - Override minimum cluster fraction
# ARMAN_STEP2_AGG - Aggregation method ('median' or 'mean')

from typing import List, Optional

import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from pyproj import Transformer
import json

from step1_network_segmentation import detect_nodes_and_segment
from step2_centerline_construction import construct_centerline
# Step 3 is optional and heavier; keep it importable behind a flag
try:
    from step3_lane_identification import identify_lanes
except Exception:
    identify_lanes = None  # type: ignore
from utils import project_to_utm


def find_pickle_file(section_dir: str) -> str:
    """Prefer 'trajectory.pkl'; fallback to first *.pkl or *.pickle."""
    pref = os.path.join(section_dir, 'trajectory.pkl')
    if os.path.exists(pref):
        return pref
    cands = glob.glob(os.path.join(section_dir, '*.pkl')) + glob.glob(os.path.join(section_dir, '*.pickle'))
    if not cands:
        raise FileNotFoundError(f"No pickle files in {section_dir}")
    return sorted(cands)[0]


def load_trajectories_wgs84(pkl_path: str) -> gpd.GeoDataFrame:
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    records = []
    if isinstance(data, list):
        it = data
    elif isinstance(data, dict):
        it = list(data.values())
    else:
        it = [data]
    tid = 0
    for geom in it:
        if isinstance(geom, LineString) and len(geom.coords) >= 2:
            records.append({'traj_id': tid, 'geometry': geom})
            tid += 1
    if not records:
        raise RuntimeError(f"No valid LineStrings found in {pkl_path}")
    return gpd.GeoDataFrame(records, crs='EPSG:4326')


def export_geojson(geoms: List[BaseGeometry], crs, out_path: str):
    if not geoms:
        return False
    # Transform coordinates from provided CRS to WGS84 lon/lat
    try:
        transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    except Exception:
        transformer = None

    def to_lonlat_coords(ls: LineString):
        coords = []
        for x, y in ls.coords:
            if transformer is not None:
                lon, lat = transformer.transform(x, y)
            else:
                # Assume already lon/lat
                lon, lat = x, y
            coords.append([float(lon), float(lat)])
        return coords

    features = []
    for g in geoms:
        if isinstance(g, LineString) and len(g.coords) >= 2:
            features.append({
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "LineString",
                    "coordinates": to_lonlat_coords(g)
                }
            })
    if not features:
        return False
    fc = {"type": "FeatureCollection", "features": features}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(fc, f)
    return True


essential_min_trajs = 10


def run_export_for_dataset(
    dataset: str,
    with_lanes: bool = False,
    max_trajs: int = 800,
    s_star: float = 0.60,
    *,
    # Pair selection flags
    top_k_pairs: Optional[int] = None,
    unique_pair_members: bool = True,
    use_z_filter: bool = True,
    # Fallback aggregation
    fallback_all_trajs: bool = True,
    # Debug
    debug_step2: bool = False,
) -> None:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    sections_root = os.path.join(project_root, 'polys', 'traj_data')
    section_dir = os.path.join(sections_root, dataset)
    if not os.path.isdir(section_dir):
        raise FileNotFoundError(f"Missing dataset dir: {section_dir}")

    pkl_path = find_pickle_file(section_dir)
    print(f"[Arman Export] Loading trajectories: {pkl_path}")
    traj_wgs84 = load_trajectories_wgs84(pkl_path)
    traj_utm, utm_crs = project_to_utm(traj_wgs84)

    print("[Arman Export] Segmenting network (may skip if DiPy missing)...")
    segments = detect_nodes_and_segment(traj_utm)
    print(f"[Arman Export] {len(segments)} segment(s) to process")

    all_centerlines = []
    all_lane_boundaries = []

    for i, seg in enumerate(segments):
        print(f"  - Segment {i+1}/{len(segments)}: {len(seg)} trajectories")
        if len(seg) < essential_min_trajs:
            print("    Skipping (too few trajectories)")
            continue
        print(f"    Constructing centerline (max_trajs={max_trajs}, s*={s_star})...")
        debug_dir = None
        if debug_step2:
            # Write under the final output directory for easy inspection
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            out_dir = os.path.join(project_root, 'Baselines', 'arman', 'output', 'vectors', dataset)
            debug_dir = os.path.join(out_dir, 'step2_debug', f'segment_{i+1}')

        centerline = construct_centerline(
            seg,
            s_star_threshold=s_star,
            max_trajectories_for_matrix=max_trajs,
            top_k_pairs=top_k_pairs,
            unique_pair_members=unique_pair_members,
            use_z_filter=use_z_filter,
            fallback_all_trajs=fallback_all_trajs,
            debug_dir=debug_dir,
        )
        if centerline is None or centerline.empty:
            print("    Centerline construction failed; skipping")
            continue
        all_centerlines.append(centerline.iloc[0])

        if with_lanes and identify_lanes is not None:
            print("    Identifying lanes (heavier)...")
            pts = []
            for _, row in seg.iterrows():
                for xy in row.geometry.coords:
                    pts.append({'geometry': Point(xy), 'traj_id': row['traj_id']})
            points_gdf = gpd.GeoDataFrame(pts, crs=utm_crs)
            lanes_gdf, lane_boundaries = identify_lanes(points_gdf, centerline)
            if lane_boundaries:
                all_lane_boundaries.extend(lane_boundaries)

    out_dir = os.path.join(project_root, 'Baselines', 'arman', 'output', 'vectors', dataset)
    centerlines_path = os.path.join(out_dir, 'centerlines.geojson')
    lane_bounds_path = os.path.join(out_dir, 'lane_boundaries.geojson')

    wrote_center = export_geojson(all_centerlines, utm_crs, centerlines_path)
    if wrote_center:
        print(f"[Arman Export] Wrote centerlines -> {centerlines_path}")
    else:
        print("[Arman Export] No centerlines to write")

    if with_lanes and all_lane_boundaries:
        if export_geojson(all_lane_boundaries, utm_crs, lane_bounds_path):
            print(f"[Arman Export] Wrote lane boundaries -> {lane_bounds_path}")


def main():
    parser = argparse.ArgumentParser(description='Export Arman vectors (GeoJSON) for polys datasets')
    parser.add_argument('--dataset', choices=['intersection', 'curved', 'merge', 'all'], default='all')
    parser.add_argument('--with-lanes', action='store_true', help='Also export lane boundary lines (heavier)')
    parser.add_argument('--max-trajs', type=int, default=800, help='Max trajectories sampled for O(n^2) matrix')
    parser.add_argument('--s-star', type=float, default=0.60, help='Dissimilarity threshold s* for pair selection [0-1]')
    # Pair selection + fallback controls
    parser.add_argument('--top-k-pairs', type=int, default=None, help='Cap the number of dissimilar pairs (None for unlimited)')
    parser.add_argument('--no-unique-pair-members', action='store_true', help='Allow trajectories to appear in multiple selected pairs')
    parser.add_argument('--no-z-filter', action='store_true', help='Disable z-score outlier filtering of pair distances')
    parser.add_argument('--no-fallback-all-trajs', action='store_true', help='Disable fallback aggregation across all trajectories')
    parser.add_argument('--debug-step2', action='store_true', help='Export Step 2 debug artifacts (midpoints and centerline) per segment')
    args = parser.parse_args()

    targets = ['intersection', 'curved', 'merge'] if args.dataset == 'all' else [args.dataset]
    for ds in targets:
        try:
            run_export_for_dataset(
                ds,
                with_lanes=args.with_lanes,
                max_trajs=args.max_trajs,
                s_star=args.s_star,
                top_k_pairs=args.top_k_pairs,
                unique_pair_members=not args.no_unique_pair_members,
                use_z_filter=not args.no_z_filter,
                fallback_all_trajs=not args.no_fallback_all_trajs,
                debug_step2=args.debug_step2,
            )
        except Exception as e:
            print(f"[Arman Export] {ds} failed: {e}")


if __name__ == '__main__':
    main()
