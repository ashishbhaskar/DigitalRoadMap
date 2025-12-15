import h5py
import sys

path = sys.argv[1]
try:
    with h5py.File(path, 'r') as f:
        print(f"Keys in {path}: {list(f.keys())}")
        for k in f.keys():
            print(f"  {k}: {f[k].shape}")
except Exception as e:
    print(e)
