import pickle
import sys
import os
import argparse
import numpy as np
from datetime import datetime, timedelta
from typing import List, Union

def load_pickle_data(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    # Normalize to list of trajectories
    trajs = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = list(data.values())
    else:
        items = [data]
    
    for it in items:
        # Expecting items to be arrays or convertible to arrays (N, 2)
        # We use a simplified logic compared to pickle_data_loader since we know our data
        try:
            arr = np.array(it)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                trajs.append(arr)
        except:
            pass
    return trajs

def write_deepmg_txt(trajs: List[np.ndarray], out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    time_format = '%Y/%m/%d %H:%M:%S'
    base_time = datetime(2020, 1, 1, 0, 0, 0)
    
    with open(out_path, 'w') as f:
        for idx, traj in enumerate(trajs):
            if len(traj) < 2:
                continue
            
            # Synthesize time: 1 second per point
            start_time = base_time + timedelta(seconds=idx * 60) # Offset each traj start?
            # Actually doesn't matter much if they overlap or not for simple training, 
            # but let's make them separate to avoid confusion.
            # DeepMG speed calc uses time diff.
            
            # Header: #,<tid>,<oid>,<start>,<end>,<len> km
            # derived length
            length_km = 0.0 # Approximation or calc?
            # We can skip accurate length if parser allows (parser doesn't use it except for writing?)
            # parse_traj_file reads it but doesn't store it in Trajectory object explicitly except maybe debug?
            # It stores oid, tid.
            
            # format: #,tid,oid,...
            # parse_traj_file:
            # attrs = line.split(',')
            # oid = attrs[2], tid = attrs[1]
            
            t_start = start_time
            t_end = start_time + timedelta(seconds=len(traj)-1)
            
            f.write(f"#, {idx}, {idx}, {t_start.strftime(time_format)}, {t_end.strftime(time_format)}, 0.0 km\n")
            
            current_time = start_time
            for pt in traj:
                # pt is [lon, lat] usually in GeoJSON/Shapely, but pickle_data_loader returned [lon, lat].
                # Standard is usually [lon, lat] in Python GIS.
                # deepmg txt format: time, lat, lng
                lon, lat = pt[0], pt[1]
                f.write(f"{current_time.strftime(time_format)},{lat},{lon}\n")
                current_time += timedelta(seconds=1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    
    trajs = load_pickle_data(args.pkl)
    print(f"Loaded {len(trajs)} trajectories from {args.pkl}")
    write_deepmg_txt(trajs, args.out)
    print(f"Wrote to {args.out}")

if __name__ == '__main__':
    main()
