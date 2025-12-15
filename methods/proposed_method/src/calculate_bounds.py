import os
import sys
import pickle
import numpy as np
import argparse

# We need to import the LineString class to check the type of the loaded objects.
# Please ensure you have shapely installed: pip install shapely
try:
    from shapely.geometry import LineString
except ImportError:
    print("Error: Shapely library not found. Please install it using 'pip install shapely'")
    sys.exit(1)

# Add the project's geometry_translation directory to the Python path
# This allows us to import the pickle_data_loader we created earlier
sys.path.append('./geometry_translation')
try:
    # This assumes you have a separate pickle_data_loader.py as we discussed
    from pickle_data_loader import load_pickle_data
except ImportError:
    print("Warning: Could not find 'pickle_data_loader.py'. Using a fallback loader.")
    # Define a fallback function to handle Shapely LineStrings
    def load_pickle_data(directory_path):
        trajectories = []
        for root, _, files in os.walk(directory_path):
            for file in files:
                if file.endswith('.pkl') or file.endswith('.pickle'):
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, 'rb') as f:
                            data = pickle.load(f)
                            if isinstance(data, list):
                                for item in data:
                                    # Check if the item is a Shapely LineString
                                    if isinstance(item, LineString):
                                        # Extract coordinates and convert to numpy array
                                        trajectories.append(np.array(item.coords))
                                    # Handle cases where it might already be a list/array of points
                                    elif isinstance(item, (list, np.ndarray)):
                                        trajectories.append(np.array(item))
                    except Exception as e:
                        print(f"Error reading {file_path}: {e}")
        return trajectories

def calculate_bounding_box(traj_dir):
    """
    Calculates the bounding box (min/max lon/lat) for all trajectories
    found in the specified directory. This version correctly handles Shapely LineStrings.

    Args:
        traj_dir (str): The path to the directory containing pickle files.
    """
    print(f"Scanning directory: {traj_dir}")
    
    # Load and convert all trajectories from the pickle files
    all_trajectories = load_pickle_data(traj_dir)
    
    if not all_trajectories:
        print("No trajectories could be loaded. Please check the directory path and file contents.")
        return

    # Filter out any empty trajectories that might have been loaded
    valid_trajectories = [t for t in all_trajectories if t.ndim == 2 and t.shape[0] > 0]

    if not valid_trajectories:
        print(f"Loaded {len(all_trajectories)} total entries, but found no valid trajectories with coordinate data.")
        return

    print(f"Found {len(valid_trajectories)} valid trajectories. Calculating bounds...")

    # Initialize bounds with the first point of the *first valid* trajectory
    first_traj = valid_trajectories[0]
    min_lon = max_lon = first_traj[0, 0]
    min_lat = max_lat = first_traj[0, 1]

    # Iterate through all points in all valid trajectories to find the overall bounds
    for traj in valid_trajectories:
        min_lon = min(min_lon, np.min(traj[:, 0]))
        max_lon = max(max_lon, np.max(traj[:, 0]))
        min_lat = min(min_lat, np.min(traj[:, 1]))
        max_lat = max(max_lat, np.max(traj[:, 1]))

    print("\n--- Bounding Box Calculated ---")
    print(f"Minimum Longitude: {min_lon}")
    print(f"Maximum Longitude: {max_lon}")
    print(f"Minimum Latitude:  {min_lat}")
    print(f"Maximum Latitude:  {max_lat}")
    print("\nUpdate your 'data/conf_pickle_sample.json' file with these values.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calculate the geographic bounding box for a trajectory dataset stored in pickle files.")
    parser.add_argument('traj_dir', type=str, help="The path to the directory containing your trajectory pickle files (e.g., './polys/traj_data/').")
    
    args = parser.parse_args()
    
    calculate_bounding_box(args.traj_dir)

