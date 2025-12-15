
import h5py
import numpy as np
import os
import sys

def inspect_h5_file(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"--- Inspecting {file_path} ---")
    try:
        with h5py.File(file_path, 'r') as f:
            print("Keys:", list(f.keys()))
            
            for key in ['centerline', 'region', 'spatial_view', 'transition_view']:
                if key not in f:
                    print(f"Missing key: {key}")
                    continue
                
                data = f[key][:]
                print(f"\n{key}: shape={data.shape}, dtype={data.dtype}")
                print(f"  Min: {np.min(data)}, Max: {np.max(data)}, Mean: {np.mean(data)}")
                
                if key in ['centerline', 'region']:
                    # Check for non-zeros
                    non_zeros = np.count_nonzero(data)
                    total = data.size
                    print(f"  Non-zeros: {non_zeros} / {total} ({non_zeros/total*100:.4f}%)")
                    
                    if non_zeros == 0:
                        print(f"  WARNING: {key} is completely empty (all zeros)!")
                    else:
                        # Check unique values
                        unique = np.unique(data)
                        print(f"  Unique values (first 10): {unique[:10]}")

    except Exception as e:
        print(f"Error reading {file_path}: {e}")

if __name__ == "__main__":
    inspect_h5_file("data/pickle_processed/train.h5")
    inspect_h5_file("data/pickle_processed/val.h5")
