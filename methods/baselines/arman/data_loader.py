import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString

def load_geolife_data(data_dir, bbox=None, num_users=None):
    """
    Loads GPS trajectories from the Geolife dataset.

    Args:
        data_dir (str): The root directory of the Geolife dataset.
        bbox (tuple, optional): A bounding box (min_lon, min_lat, max_lon, max_lat) 
                                to filter trajectories. Defaults to None.
        num_users (int, optional): The number of users to load data for. 
                                   Defaults to None (all users).

    Returns:
        geopandas.GeoDataFrame: A GeoDataFrame where each row is a trajectory (LineString).
    """
    all_trajectories = []
    user_folders = sorted(os.listdir(data_dir))
    
    if num_users:
        user_folders = user_folders[:num_users]

    traj_id_counter = 0
    for user_id in user_folders:
        trajectory_folder = os.path.join(data_dir, user_id, 'Trajectory')
        if not os.path.isdir(trajectory_folder):
            continue

        for plt_file in os.listdir(trajectory_folder):
            if not plt_file.endswith('.plt'):
                continue
            
            file_path = os.path.join(trajectory_folder, plt_file)
            try:
                # The first 6 lines are headers in Geolife dataset
                df = pd.read_csv(file_path, header=6, names=['lat', 'lon', 'zero', 'alt', 'days', 'date', 'time'])
                
                # Filter out points with invalid coordinates
                df = df[(df['lat'] > -90) & (df['lat'] < 90) & (df['lon'] > -180) & (df['lon'] < 180)]

                if bbox:
                    min_lon, min_lat, max_lon, max_lat = bbox
                    df = df[
                        (df['lon'] >= min_lon) & (df['lon'] <= max_lon) &
                        (df['lat'] >= min_lat) & (df['lat'] <= max_lat)
                    ]

                if len(df) < 10:  # Trajectory must have at least 10 points to be useful
                    continue

                # Create a LineString from the points
                points = [Point(xy) for xy in zip(df.lon, df.lat)]
                line = LineString(points)
                
                all_trajectories.append({'traj_id': traj_id_counter, 'user_id': user_id, 'geometry': line})
                traj_id_counter += 1
            except Exception as e:
                print(f"Could not process file {file_path}: {e}")

    if not all_trajectories:
        return gpd.GeoDataFrame([], columns=['traj_id', 'user_id', 'geometry'], crs="EPSG:4326")

    gdf = gpd.GeoDataFrame(all_trajectories, crs="EPSG:4326")
    return gdf
