import os
import pickle

def read_pickle_trajectories(directory_path):
    """
    Reads all pickle files from a directory and its subdirectories,
    and returns a dictionary of trajectories.
    """
    trajectories = {}
    traj_id_counter = 0
    for root, _, files in os.walk(directory_path):
        for file in files:
            if file.endswith('.pkl') or file.endswith('.pickle'):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)
                        if isinstance(data, list):
                            for traj in data:
                                # Assuming each item in the list is a trajectory
                                trajectories[traj_id_counter] = traj
                                traj_id_counter += 1
                        else:
                            print(f"Warning: Pickle file {file_path} does not contain a list.")
                except Exception as e:
                    print(f"Error reading pickle file {file_path}: {e}")
    return trajectories
