
import pickle
import os
import sys
import shutil

def export_ahmed(dataset):
    base_dir = f"datasets/traj_data/{dataset}"
    pkl_path = f"{base_dir}/trajectory.pkl"
    output_dir = f"methods/baselines/ahmed/input/{dataset}"
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        trajs = pickle.load(f)
        
    # Calculate bounds and projection origin
    all_coords = [c for t in trajs for c in t.coords]
    min_x = min(c[0] for c in all_coords)
    min_y = min(c[1] for c in all_coords)
    mean_y = sum(c[1] for c in all_coords) / len(all_coords)
    
    print(f"Exporting {len(trajs)} trajectories to {output_dir} (Raw Lon/Lat)...")
    for i, traj in enumerate(trajs):
        coords = traj.coords
        
        with open(f"{output_dir}/{i}.txt", 'w') as f_out:
            for t, (x, y) in enumerate(coords):
                # Format: x y timestamp
                # Dummy timestamp: t (seconds)
                f_out.write(f"{x} {y} {t}.0\n")
                
    print("Done.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    export_ahmed(args.dataset)
