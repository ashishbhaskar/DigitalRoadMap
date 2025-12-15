import os
import glob
import pickle
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
import matplotlib.pyplot as plt

from step1_network_segmentation import detect_nodes_and_segment
from step2_centerline_construction import construct_centerline
from step3_lane_identification import identify_lanes
from utils import project_to_utm, plot_results

def main():
    """
    Main function to run the entire lane-level map reconstruction pipeline.
    """
    print("Starting Lane-Level Map Reconstruction Pipeline...")

    # --- Configuration ---
    # Pre-processed road sections live under datasets/traj_data/<section_name>/<pickle_file>
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    sections_root = os.path.join(project_root, 'polys', 'traj_data')
    output_dir = './output'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- Discover section folders ---
    if not os.path.isdir(sections_root):
        print(f"Error: Sections root not found at {sections_root}")
        return

    section_names = [d for d in os.listdir(sections_root) if os.path.isdir(os.path.join(sections_root, d))]
    if not section_names:
        print(f"No section subfolders found in {sections_root}")
        return

    for section in section_names:
        print(f"\n==============================")
        print(f"Processing section: {section}")
        print(f"==============================")

        section_dir = os.path.join(sections_root, section)
        pickle_files = glob.glob(os.path.join(section_dir, '*.pkl')) + glob.glob(os.path.join(section_dir, '*.pickle'))
        if not pickle_files:
            print(f"  No pickle files found in {section_dir}. Skipping section.")
            continue

        pkl_path = pickle_files[0]
        print(f"  Loading trajectories from: {pkl_path}")
        try:
            with open(pkl_path, 'rb') as f:
                lines_list = pickle.load(f)  # Expect list[LineString]
        except Exception as e:
            print(f"  Failed to load pickle: {e}")
            continue

        # Validate and build GeoDataFrame
        records = []
        for tid, geom in enumerate(lines_list):
            if isinstance(geom, LineString) and len(geom.coords) >= 2:
                records.append({'traj_id': tid, 'geometry': geom})
        if not records:
            print("  No valid LineStrings found. Skipping section.")
            continue

        trajectories_gdf = gpd.GeoDataFrame(records, crs='EPSG:4326')
        print(f"  Loaded {len(trajectories_gdf)} trajectories.")

        # Project to UTM for metric computations
        trajectories_gdf, utm_crs = project_to_utm(trajectories_gdf)
        print(f"  Projected to CRS: {getattr(utm_crs, 'name', 'unknown')}")

        # --- Step 1: Network Segmentation ---
        print("\n  Step 1: Detecting nodes and segmenting network...")
        segments = detect_nodes_and_segment(trajectories_gdf)
        print(f"  Network divided into {len(segments)} segment(s).")

        # Regroup by corridor_id to combine both directions for Step 3 (opposing-direction KDE)
        corridor_groups = []
        try:
            if segments and all((isinstance(seg, gpd.GeoDataFrame) and 'corridor_id' in seg.columns) for seg in segments):
                by_cid = {}
                for seg in segments:
                    # Group robustly in case a segment GDF contains multiple corridor_ids
                    for cid, grp in seg.groupby('corridor_id'):
                        by_cid.setdefault(cid, []).append(grp)
                for cid, parts in by_cid.items():
                    merged = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
                    corridor_groups.append(merged)
            else:
                corridor_groups = segments
        except Exception:
            corridor_groups = segments
        print(f"  Regrouped into {len(corridor_groups)} corridor group(s) for lane identification.")

        # --- Process each segment individually ---
        for i, segment_gdf in enumerate(corridor_groups):
            print(f"\n  --- Processing Segment {i+1}/{len(corridor_groups)} ---")
            if len(segment_gdf) < 10:
                print("  Segment has too few trajectories to process. Skipping.")
                continue

            # --- Step 2: Road Centerline Construction ---
            print("  Step 2: Constructing road centerline...")
            centerline = construct_centerline(segment_gdf, s_star_threshold=0.60)
            if centerline is None:
                print("  Could not construct centerline for this segment. Skipping.")
                continue
            print("  Centerline constructed successfully.")

            # --- Step 3: Lane Identification ---
            print("  Step 3: Identifying lanes...")
            points_list = []
            for _, row in segment_gdf.iterrows():
                # Determine trajectory id field robustly
                t_id = row['traj_id'] if 'traj_id' in row and pd.notna(row['traj_id']) else row.get('original_traj_id', None)
                for point in row.geometry.coords:
                    rec = {'geometry': Point(point)}
                    if t_id is not None:
                        rec['traj_id'] = t_id
                    # Pass through direction if available so Stage 1 opposing-KDE can be used
                    if 'direction' in segment_gdf.columns:
                        rec['direction'] = row['direction']
                    points_list.append(rec)
            points_gdf = gpd.GeoDataFrame(points_list, crs=utm_crs)

            lanes_gdf, lane_boundaries = identify_lanes(points_gdf, centerline)
            if lanes_gdf is None:
                print("  Could not identify lanes for this segment.")
                continue
            print(f"  Identified {lanes_gdf['lane'].nunique()} lanes.")

            # --- Step 4: Visualization ---
            print("  Step 4: Generating and saving visualization...")
            sec_safe = section.replace(' ', '_')
            output_path = os.path.join(output_dir, f'reconstructed_map_{sec_safe}_segment_{i+1}.png')
            plot_results(segment_gdf, centerline, lanes_gdf, lane_boundaries, output_path)
            print(f"  Results for section '{section}', segment {i+1} saved to {output_path}")

    print("\nAll sections processed. Pipeline finished successfully!")


if __name__ == '__main__':
    main()
