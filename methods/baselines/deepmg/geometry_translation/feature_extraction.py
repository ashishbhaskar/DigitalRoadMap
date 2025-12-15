import os
import sys
# Robust path setup so local packages are importable when needed
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(FILE_DIR, '..'))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
TPTK_DIR = os.path.join(ROOT_DIR, 'tptk')
if TPTK_DIR not in sys.path:
    sys.path.append(TPTK_DIR)
try:
    import cv2
except ImportError:
    cv2 = None  # Only required for non-pickle datasets
    # Note: The pickle dataset path avoids OpenCV usage.
from tqdm import tqdm
import numpy as np
import json
import shutil
import h5py
import random
from tptk.common.trajectory import Trajectory, STPoint
from datetime import datetime, timedelta
from tptk.common.mbr import MBR
from tptk.common.grid import Grid
from tptk.common.mbr import MBR
from tptk.common.grid import Grid

# Assuming this loader is in the same directory or accessible in the path
# You will need to create this file: geometry_translation/pickle_data_loader.py
try:
    from .pickle_data_loader import load_pickle_data
except Exception:
    # Fallbacks for running as a script (__main__) where relative imports fail
    try:
        from geometry_translation.pickle_data_loader import load_pickle_data
    except Exception:
        try:
            # When executed directly, the script directory is on sys.path
            from pickle_data_loader import load_pickle_data
        except Exception:
            print("Warning: pickle_data_loader.py could not be imported. Using a placeholder that returns empty trajectories.")
            def load_pickle_data(directory_path):
                print("Error: Could not import pickle_data_loader. Please ensure 'geometry_translation/pickle_data_loader.py' is importable.")
                return []


def generate_point_image(traj_dir, grid_idx, feature_path):
    # Lazy import to avoid requiring GDAL/tptk unless needed
    from tptk.common.trajectory import parse_traj_file
    pt_cnt = np.zeros((grid_idx.row_num, grid_idx.col_num))
    for filename in tqdm(os.listdir(traj_dir)):
        if not filename.endswith('.txt'):
            continue
        trajs = parse_traj_file(os.path.join(traj_dir, filename))
        for traj in trajs:
            for cur_pt in traj.pt_list:
                try:
                    row_idx, col_idx = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                    pt_cnt[row_idx, col_idx] += 1
                except IndexError:
                    continue
    pt_cnt = pt_cnt / 2 * 255
    pt_cnt[pt_cnt > 255] = 255
    cv2.imwrite(os.path.join(feature_path, 'point.png'), pt_cnt)


def generate_line_image(traj_dir, grid_idx, feature_path):
    # Lazy imports
    from tptk.common.trajectory import parse_traj_file
    from tptk.common.spatial_func import distance
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    traj_line_img = np.zeros((grid_idx.row_num, grid_idx.col_num), dtype=np.uint8)
    for filename in tqdm(os.listdir(traj_dir)):
        if not filename.endswith('.txt'):
            continue
        traj_list = parse_traj_file(os.path.join(traj_dir, filename))
        for traj in traj_list:
            one_traj_line_img = np.zeros((grid_idx.row_num, grid_idx.col_num), dtype=np.uint8)
            for j in range(len(traj.pt_list) - 1):
                cur_pt, next_pt = traj.pt_list[j], traj.pt_list[j + 1]
                if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                    try:
                        y1, x1 = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                        y2, x2 = grid_idx.get_matrix_idx(next_pt.lat, next_pt.lng)
                        cv2.line(one_traj_line_img, (x1, y1), (x2, y2), 16, 1, lineType=cv2.LINE_AA)
                    except IndexError:
                        continue
            traj_line_img = cv2.add(traj_line_img, one_traj_line_img)
    cv2.imwrite(os.path.join(feature_path, 'line.png'), traj_line_img)


def generate_speed_data(traj_dir, grid_idx, feature_path):
    # Lazy imports
    from tptk.common.trajectory import parse_traj_file
    from tptk.common.spatial_func import distance
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    speed_data = np.zeros((grid_idx.row_num, grid_idx.col_num, 1), dtype=np.float)
    cnt_data = np.zeros((grid_idx.row_num, grid_idx.col_num, 1), dtype=np.float)
    for filename in tqdm(os.listdir(traj_dir)):
        if not filename.endswith('.txt'):
            continue
        traj_list = parse_traj_file(os.path.join(traj_dir, filename))
        for traj in traj_list:
            for i in range(len(traj.pt_list) - 1):
                cur_pt, next_pt = traj.pt_list[i], traj.pt_list[i + 1]
                delta_time = (next_pt.time - cur_pt.time).total_seconds()
                if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                    try:
                        row_idx, col_idx = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                        speed = distance(next_pt, cur_pt) / delta_time
                        # 120 km/h
                        if speed > 34:
                            continue
                        speed_data[row_idx, col_idx, 0] += speed
                        cnt_data[row_idx, col_idx, 0] += 1
                    except IndexError:
                        continue
    speed_data = np.divide(speed_data, cnt_data, out=np.zeros_like(speed_data), where=cnt_data != 0)
    np.save(os.path.join(feature_path, 'speed.npy'), speed_data)


def generate_dir_dist_data(traj_dir, grid_idx, feature_path):
    # Lazy imports
    from tptk.common.trajectory import parse_traj_file
    from tptk.common.spatial_func import bearing, distance
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    dir_data = np.zeros((grid_idx.row_num, grid_idx.col_num, 8), dtype=np.uint8)
    for filename in tqdm(os.listdir(traj_dir)):
        if not filename.endswith('.txt'):
            continue
        traj_list = parse_traj_file(os.path.join(traj_dir, filename))
        for traj in traj_list:
            for i in range(len(traj.pt_list) - 1):
                cur_pt, next_pt = traj.pt_list[i], traj.pt_list[i+1]
                if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                    try:
                        row_idx, col_idx = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                        direction = int(((bearing(cur_pt, next_pt) + 22.5) % 360) // 45)
                        dir_data[row_idx, col_idx, direction] += 1
                    except IndexError:
                        continue
    np.save(os.path.join(feature_path, 'direction.npy'), dir_data)


def generate_spatial_view(traj_dir, grid_idx, feature_path):
    generate_point_image(traj_dir, grid_idx, feature_path)
    generate_line_image(traj_dir, grid_idx, feature_path)
    generate_speed_data(traj_dir, grid_idx, feature_path)
    generate_dir_dist_data(traj_dir, grid_idx, feature_path)


def generate_transition_view(traj_dir, grid_idx, nbhd_size, nbhd_dist, feature_path):
    # Lazy imports
    from tptk.common.trajectory import parse_traj_file
    from tptk.common.spatial_func import distance, LAT_PER_METER
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    meters_per_grid = grid_idx.lat_interval / LAT_PER_METER
    radius = int(nbhd_dist / meters_per_grid)
    transit_data = np.zeros((grid_idx.row_num, grid_idx.col_num, nbhd_size, nbhd_size, 2),
                            dtype=np.uint8)
    for filename in tqdm(os.listdir(traj_dir)):
        if not filename.endswith('.txt'):
            continue
        traj_list = parse_traj_file(os.path.join(traj_dir, filename))
        for traj in traj_list:
            for idx in range(len(traj.pt_list) - 1):
                cur_pt = traj.pt_list[idx]
                next_pt = traj.pt_list[idx + 1]
                if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                    try:
                        global_cur_i, global_cur_j = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                        local_idx = get_local_idx(global_cur_i, global_cur_j, radius, grid_idx, nbhd_dist)
                        local_next_i, local_next_j = local_idx.get_matrix_idx(next_pt.lat, next_pt.lng)
                        transit_data[global_cur_i, global_cur_j, local_next_i, local_next_j, 0] = 1

                        global_next_i, global_next_j = grid_idx.get_matrix_idx(next_pt.lat, next_pt.lng)
                        local_idx = get_local_idx(global_next_i, global_next_j, radius, grid_idx, nbhd_dist)
                        local_cur_i, local_cur_j = local_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                        transit_data[global_next_i, global_next_j, local_cur_i, local_cur_j, 1] = 1
                    except IndexError:
                        continue
    np.save(os.path.join(feature_path, 'transition.npy'), transit_data)


def get_local_idx(i, j, radius, grid_idx, target_region_size):
    min_i = i - radius
    max_i = i + radius
    min_j = j - radius
    max_j = j + radius
    local_lower_left_mbr = grid_idx.get_mbr_by_matrix_idx(max_i, min_j)
    local_upper_right_mbr = grid_idx.get_mbr_by_matrix_idx(min_i, max_j)
    local_mbr = MBR(local_lower_left_mbr.min_lat, local_lower_left_mbr.min_lng,
                    local_upper_right_mbr.max_lat, local_upper_right_mbr.max_lng)
    local_idx = Grid(local_mbr, target_region_size, target_region_size)
    return local_idx


def generate_features(traj_dir, grid_idx, nbhd_size, nbhd_dist, feature_path):
    os.makedirs(feature_path, exist_ok=True)
    generate_spatial_view(traj_dir, grid_idx, feature_path)
    generate_transition_view(traj_dir, grid_idx, nbhd_size, nbhd_dist, feature_path)


def generate_road_centerline_label(rn_path, grid_idx, label_path):
    # Lazy import
    from tptk.common.road_network import load_rn_shp
    rn = load_rn_shp(rn_path)
    centerline_img = np.zeros((grid_idx.row_num, grid_idx.col_num), dtype=np.uint8)
    for edge_key in tqdm(rn.edges):
        coords = rn.edges[edge_key]['coords']
        for i in range(len(coords)-1):
            start_node, end_node = coords[i], coords[i+1]
            try:
                y1, x1 = grid_idx.get_matrix_idx(start_node.lat, start_node.lng)
                y2, x2 = grid_idx.get_matrix_idx(end_node.lat, end_node.lng)
                cv2.line(centerline_img, (x1, y1), (x2, y2), 255, 1, lineType=cv2.LINE_8)
            except IndexError:
                continue
    cv2.imwrite(os.path.join(label_path, 'centerline.png'), centerline_img)


def generate_road_region_label(centerline_path, radius, label_path):
    centerline_img = cv2.imread(centerline_path, cv2.IMREAD_GRAYSCALE)
    centerline_pixels = np.where(centerline_img == 255)
    H, W = centerline_img.shape
    region_img = np.zeros(centerline_img.shape, dtype=np.uint8)
    for i, j in tqdm(list(zip(centerline_pixels[0], centerline_pixels[1]))):
        for y in range(max(i-radius, 0), min(i+radius+1, H)):
            for x in range(max(j-radius, 0), min(j+radius+1, W)):
                region_img[y, x] = 255
    cv2.imwrite(os.path.join(label_path, 'region.png'), region_img)


def generate_labels(rn_path, grid_idx, label_path):
    os.makedirs(label_path, exist_ok=True)
    generate_road_centerline_label(rn_path, grid_idx, label_path)
    generate_road_region_label(os.path.join(label_path, 'centerline.png'), 2, label_path)


def generate_samples(feature_path, label_path, grid_idx, tile_pixel_size, dataset_path):
    os.makedirs(dataset_path, exist_ok=True)
    point = cv2.imread(os.path.join(feature_path, 'point.png'))
    line = cv2.imread(os.path.join(feature_path, 'line.png'))
    speed = np.load(os.path.join(feature_path, 'speed.npy'))
    direction = np.load(os.path.join(feature_path, 'direction.npy'))
    transition = np.load(os.path.join(feature_path, 'transition.npy'))
    centerline = cv2.imread(os.path.join(label_path, 'centerline.png'))
    region = cv2.imread(os.path.join(label_path, 'region.png'))
    for i in tqdm(range(grid_idx.row_num // tile_pixel_size)):
        for j in range(grid_idx.col_num // tile_pixel_size):
            slices = (slice(i * tile_pixel_size, (i + 1) * tile_pixel_size),
                      slice(j * tile_pixel_size, (j + 1) * tile_pixel_size))
            image_sample = np.concatenate((point[slices], line[slices], centerline[slices], region[slices]), axis=1)
            cv2.imwrite(os.path.join(dataset_path, '{}_{}.png'.format(i, j)), image_sample)
            np.save(os.path.join(dataset_path, '{}_{}_speed.npy'.format(i, j)), speed[slices])
            np.save(os.path.join(dataset_path, '{}_{}_direction.npy'.format(i, j)), direction[slices])
            np.save(os.path.join(dataset_path, '{}_{}_transition.npy'.format(i, j)), transition[slices])


def split_train_val_test(dataset_path, test_row_min, test_row_max, test_col_min, test_col_max, learning_path):
    test_tiles = set()
    for row in range(test_row_min, test_row_max):
        for col in range(test_col_min, test_col_max):
            test_tiles.add('{}_{}'.format(row, col))
    samples = set([name[:-4] for name in os.listdir(dataset_path) if name.endswith('.png')])
    train_val_samples = samples - test_tiles
    val_split = 0.1
    train_val_samples = list(train_val_samples)
    nb_samples = len(train_val_samples)
    seed = 2017
    idxes = np.random.RandomState(seed=seed).permutation(nb_samples)
    train_split = 1 - val_split
    train_size = int(nb_samples * train_split)
    train_idxes = idxes[:train_size]
    val_idxes = idxes[train_size:]
    # create train set
    train_path = os.path.join(learning_path, 'train')
    os.makedirs(train_path, exist_ok=True)
    for train_idx in train_idxes:
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[train_idx]] + '.png'), train_path)
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[train_idx]] + '_direction.npy'), train_path)
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[train_idx]] + '_speed.npy'), train_path)
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[train_idx]] + '_transition.npy'), train_path)
    # create val set
    val_path = os.path.join(learning_path, 'val')
    os.makedirs(val_path, exist_ok=True)
    for val_idx in val_idxes:
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[val_idx]] + '.png'), val_path)
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[val_idx]] + '_direction.npy'), val_path)
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[val_idx]] + '_speed.npy'), val_path)
        shutil.move(os.path.join(dataset_path, train_val_samples[idxes[val_idx]] + '_transition.npy'), val_path)
    # create test set
    test_path = os.path.join(learning_path, 'test')
    os.makedirs(test_path, exist_ok=True)
    for test_tile in test_tiles:
        shutil.move(os.path.join(dataset_path, test_tile + '.png'), test_path)
        shutil.move(os.path.join(dataset_path, test_tile + '_direction.npy'), test_path)
        shutil.move(os.path.join(dataset_path, test_tile + '_speed.npy'), test_path)
        shutil.move(os.path.join(dataset_path, test_tile + '_transition.npy'), test_path)

# --- New Feature Extraction for Pickle Dataset ---
# --- New Feature Extraction for Pickle Dataset (Proper Implementation) ---

def generate_point_image_from_trajs(trajs, grid_idx, feature_path):
    pt_cnt = np.zeros((grid_idx.row_num, grid_idx.col_num))
    print(f"Grid MBR: lat({grid_idx.mbr.min_lat} to {grid_idx.mbr.max_lat}), lon({grid_idx.mbr.min_lng} to {grid_idx.mbr.max_lng})")
    debug_printed = False
    for traj in tqdm(trajs, desc="Generating Point Image"):
        for cur_pt in traj.pt_list:
            if not debug_printed:
                print(f"Sample Traj Point: lat={cur_pt.lat}, lon={cur_pt.lng}")
                debug_printed = True
            try:
                row_idx, col_idx = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                pt_cnt[row_idx, col_idx] += 1
            except IndexError:
                continue
    pt_cnt = pt_cnt / 2 * 255
    pt_cnt[pt_cnt > 255] = 255
    cv2.imwrite(os.path.join(feature_path, 'point.png'), pt_cnt)


def generate_line_image_from_trajs(trajs, grid_idx, feature_path):
    from tptk.common.spatial_func import distance
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    traj_line_img = np.zeros((grid_idx.row_num, grid_idx.col_num), dtype=np.uint8)
    for traj in tqdm(trajs, desc="Generating Line Image"):
        one_traj_line_img = np.zeros((grid_idx.row_num, grid_idx.col_num), dtype=np.uint8)
        for j in range(len(traj.pt_list) - 1):
            cur_pt, next_pt = traj.pt_list[j], traj.pt_list[j + 1]
            if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                try:
                    y1, x1 = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                    y2, x2 = grid_idx.get_matrix_idx(next_pt.lat, next_pt.lng)
                    cv2.line(one_traj_line_img, (x1, y1), (x2, y2), 16, 1, lineType=cv2.LINE_AA)
                except IndexError:
                    continue
        traj_line_img = cv2.add(traj_line_img, one_traj_line_img)
    cv2.imwrite(os.path.join(feature_path, 'line.png'), traj_line_img)


def generate_speed_data_from_trajs(trajs, grid_idx, feature_path):
    from tptk.common.spatial_func import distance
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    speed_data = np.zeros((grid_idx.row_num, grid_idx.col_num, 1), dtype=float)
    cnt_data = np.zeros((grid_idx.row_num, grid_idx.col_num, 1), dtype=float)
    for traj in tqdm(trajs, desc="Generating Speed Data"):
        for i in range(len(traj.pt_list) - 1):
            cur_pt, next_pt = traj.pt_list[i], traj.pt_list[i + 1]
            delta_time = (next_pt.time - cur_pt.time).total_seconds()
            if delta_time == 0: delta_time = 1.0 
            if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                try:
                    row_idx, col_idx = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                    speed = distance(next_pt, cur_pt) / delta_time
                    if speed > 34: continue
                    speed_data[row_idx, col_idx, 0] += speed
                    cnt_data[row_idx, col_idx, 0] += 1
                except IndexError:
                    continue
    speed_data = np.divide(speed_data, cnt_data, out=np.zeros_like(speed_data), where=cnt_data != 0)
    np.save(os.path.join(feature_path, 'speed.npy'), speed_data)


def generate_dir_dist_data_from_trajs(trajs, grid_idx, feature_path):
    from tptk.common.spatial_func import bearing, distance
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    dir_data = np.zeros((grid_idx.row_num, grid_idx.col_num, 8), dtype=np.float32)
    for traj in tqdm(trajs, desc="Generating Direction Data"):
        for i in range(len(traj.pt_list) - 1):
            cur_pt, next_pt = traj.pt_list[i], traj.pt_list[i+1]
            if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                try:
                    row_idx, col_idx = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                    direction = int(((bearing(cur_pt, next_pt) + 22.5) % 360) // 45)
                    dir_data[row_idx, col_idx, direction] += 1
                except IndexError:
                    continue
    np.save(os.path.join(feature_path, 'direction.npy'), dir_data)


def generate_transition_view_from_trajs(trajs, grid_idx, nbhd_size, nbhd_dist, feature_path):
    from tptk.common.spatial_func import distance, LAT_PER_METER
    MIN_DISTANCE_IN_METER = 5
    MAX_DISTANCE_IN_METER = 300
    meters_per_grid = grid_idx.lat_interval / LAT_PER_METER
    radius = int(nbhd_dist / meters_per_grid)
    transit_data = np.zeros((grid_idx.row_num, grid_idx.col_num, nbhd_size, nbhd_size, 2), dtype=np.uint8)
    for traj in tqdm(trajs, desc="Generating Transition View"):
        for idx in range(len(traj.pt_list) - 1):
            cur_pt = traj.pt_list[idx]
            next_pt = traj.pt_list[idx + 1]
            if MIN_DISTANCE_IN_METER < distance(cur_pt, next_pt) < MAX_DISTANCE_IN_METER:
                try:
                    global_cur_i, global_cur_j = grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                    # DEBUG
                    # if idx == 0 and grid_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng) == (0,0):  # Simplified check
                    #     pass
                    
                    local_idx = get_local_idx(global_cur_i, global_cur_j, radius, grid_idx, nbhd_size)
                    local_next_i, local_next_j = local_idx.get_matrix_idx(next_pt.lat, next_pt.lng)
                    transit_data[global_cur_i, global_cur_j, local_next_i, local_next_j, 0] = 1

                    global_next_i, global_next_j = grid_idx.get_matrix_idx(next_pt.lat, next_pt.lng)
                    local_idx = get_local_idx(global_next_i, global_next_j, radius, grid_idx, nbhd_size)
                    local_cur_i, local_cur_j = local_idx.get_matrix_idx(cur_pt.lat, cur_pt.lng)
                    transit_data[global_next_i, global_next_j, local_cur_i, local_cur_j, 1] = 1
                except IndexError:
                    continue
    
    # DEBUG
    print(f"Transition Data Non-Zeros: {np.count_nonzero(transit_data)}")
    np.save(os.path.join(feature_path, 'transition.npy'), transit_data)


def convert_pickle_to_trajs(traj_data):
    trajs = []
    base_time = datetime(2023, 1, 1, 0, 0, 0)
    for idx, path in enumerate(traj_data):
        pt_list = []
        for i, pt in enumerate(path):
            t = base_time + timedelta(seconds=i)
            # pickle_data_loader output is (lon, lat)
            lat, lng = pt[1], pt[0]
            pt_list.append(STPoint(lat, lng, t))
        if len(pt_list) > 1:
            trajs.append(Trajectory(str(idx), str(idx), pt_list))
    return trajs


def extract_pickle_feature(conf):
    """
    Extracts, processes, and saves features for the pickle trajectory dataset.
    """
    print("Extracting features for the pickle dataset...")
    
    dataset_conf = conf.get('dataset', {})
    feature_conf = conf.get('feature_extraction', {})
    
    pickle_traj_dir = dataset_conf.get('pickle_traj_dir')
    if not pickle_traj_dir:
        raise ValueError("'pickle_traj_dir' not specified in the configuration file.")
        
    traj_data = load_pickle_data(pickle_traj_dir)
    print(f"Loaded {len(traj_data)} trajectories.")
    
    min_lon, max_lon = dataset_conf.get('min_lon'), dataset_conf.get('max_lon')
    min_lat, max_lat = dataset_conf.get('min_lat'), dataset_conf.get('max_lat')
    
    out_dir = dataset_conf.get('out_dir', './data/pickle_processed')
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    processed_trajs = []
    processed_trajs = []
    for traj in traj_data:
        # traj[:, 0] = (traj[:, 0] - min_lon) / (max_lon - min_lon)
        # traj[:, 1] = (traj[:, 1] - min_lat) / (max_lat - min_lat)
        
        if len(traj) >= dataset_conf.get('min_traj_len', 10):
            processed_trajs.append(traj)

    # Use a subset for speed if needed, but processing all
    random.shuffle(processed_trajs)
    
    # 1. Convert to Trajectories
    trajs = convert_pickle_to_trajs(processed_trajs)
    print(f"Converted to {len(trajs)} Trajectory objects.")
    
    # Paths
    feature_path = os.path.join(out_dir, 'feature')
    label_path = os.path.join(out_dir, 'label')
    dataset_path = os.path.join(out_dir, 'dataset')
    
    os.makedirs(feature_path, exist_ok=True)
    os.makedirs(label_path, exist_ok=True)
    
    # 2. Setup Grid
    from tptk.common.mbr import MBR
    from tptk.common.grid import Grid
    mbr = MBR(dataset_conf['min_lat'], dataset_conf['min_lon'],
              dataset_conf['max_lat'], dataset_conf['max_lon'])
    grid_idx = Grid(mbr, dataset_conf['nb_rows'], dataset_conf['nb_cols'])
    
    # 3. Generate Features (Maps)
    generate_point_image_from_trajs(trajs, grid_idx, feature_path)
    generate_line_image_from_trajs(trajs, grid_idx, feature_path)
    generate_speed_data_from_trajs(trajs, grid_idx, feature_path)
    generate_dir_dist_data_from_trajs(trajs, grid_idx, feature_path)
    generate_transition_view_from_trajs(trajs, grid_idx, feature_conf['nbhd_size'], feature_conf['nbhd_dist'], feature_path)
    
    # 4. Generate Labels
    # Use intermediate_dir from config, resolving relative to ROOT_DIR/data if needed
    inter_dir = dataset_conf.get('intermediate_dir', 'pickle_intermediate')
    # If path starts with ../data/, resolve it relative to ROOT_DIR
    if inter_dir.startswith('../data/'):
        # Strip ../data/ and join with ROOT_DIR/data
        inter_dir_name = inter_dir.replace('../data/', '').strip('/')
        base_inter_dir = os.path.join(ROOT_DIR, 'data', inter_dir_name)
    elif inter_dir.startswith('./data/'):
         # Relative to CWD (geometry_translation), effectively same logic if we want to be safe
         # Better to force absolute based on ROOT_DIR
         inter_dir_name = inter_dir.replace('./data/', '').strip('/')
         base_inter_dir = os.path.join(ROOT_DIR, 'data', inter_dir_name)
    else:
        # Assume it's just a name or absolute path
        if os.path.isabs(inter_dir):
            base_inter_dir = inter_dir
        else:
            base_inter_dir = os.path.join(ROOT_DIR, 'data', inter_dir)

    rn_path = os.path.join(base_inter_dir, 'final_rn/')
    if not os.path.exists(rn_path):
        rn_path = os.path.join(base_inter_dir, 'mm_on_linked_rn/')
    
    generate_labels(rn_path, grid_idx, label_path)
    
    # 5. Generate Samples (Tiles)
    generate_samples(feature_path, label_path, grid_idx, feature_conf['tile_pixel_size'], dataset_path)
    
    # 6. Aggregate to H5
    print("Aggregating tiles into H5 files...")
    
    # Define test zone from coords
    test_rows = range(feature_conf['test_tile_row_min'], feature_conf['test_tile_row_max'])
    test_cols = range(feature_conf['test_tile_col_min'], feature_conf['test_tile_col_max'])
    
    splits = {'train': [], 'val': [], 'test': []}
    
    # Collect all potential tiles
    all_files = [f for f in os.listdir(dataset_path) if f.endswith('.png')]
    non_test_files = []
    
    for fname in all_files:
        # fname is like '0_0.png'
        base = fname[:-4]
        try:
            r_str, c_str = base.split('_')
            r, c = int(r_str), int(c_str)
            if r in test_rows and c in test_cols:
                splits['test'].append(fname)
            else:
                non_test_files.append(fname)
        except ValueError:
            non_test_files.append(fname)
            
    # Random split non-test into train/val
    random.shuffle(non_test_files)
    nb_train_val = len(non_test_files)
    val_size = max(1, int(nb_train_val * 0.1)) if nb_train_val > 0 else 0
    splits['val'] = non_test_files[:val_size]
    splits['train'] = non_test_files[val_size:]

    import torchvision.transforms as transforms
    import torch
    
    def pt_to_tensor(img):
        return transforms.ToTensor()(img)

    for split_name, files in splits.items():
        if not files: 
            print(f"Warning: No files for split {split_name}")
            continue
            
        h5_path = os.path.join(out_dir, f'{split_name}.h5')
        
        spatial_views = []
        transition_views = []
        centerlines = []
        regions = []
        image_names = []
        
        for fname in tqdm(files, desc=f"Packing {split_name}"):
            base = fname[:-4]
            img_path = os.path.join(dataset_path, fname)
            speed_path = os.path.join(dataset_path, base + '_speed.npy')
            dir_path = os.path.join(dataset_path, base + '_direction.npy')
            trans_path = os.path.join(dataset_path, base + '_transition.npy')
            
            image_sample = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            h, w = image_sample.shape
            unit_w = w // 4
            point_img = image_sample[:, 0:unit_w]
            line_img = image_sample[:, unit_w:unit_w*2]
            centerline_img = image_sample[:, unit_w*2:unit_w*3]
            region_img = image_sample[:, unit_w*3:]
            
            speed = np.load(speed_path)
            direction = np.load(dir_path)
            transition = np.load(trans_path).astype(np.float32)
            
            spatial_features = []
            spatial_features.append(pt_to_tensor(point_img))
            spatial_features.append(pt_to_tensor(line_img))
            
            speed_t = torch.from_numpy(((speed / 34 - 0.5) * 2.0).astype(np.float32)).permute(2,0,1)
            spatial_features.append(speed_t)
            
            direction = direction.astype(np.float32)
            summed = np.sum(direction, axis=2, keepdims=True)
            direction = np.divide(direction, summed, out=np.zeros_like(direction), where=summed != 0)
            dir_t = torch.from_numpy(direction).permute(2,0,1)
            spatial_features.append(dir_t)
            
            spatial_view = torch.cat(spatial_features, 0).numpy()
            
            spatial_views.append(spatial_view)
            transition_views.append(transition)
            centerlines.append(centerline_img)
            regions.append(region_img)
            # Store full filename for reconstruction
            image_names.append(fname.encode('utf-8'))

        with h5py.File(h5_path, 'w') as f:
            f.create_dataset('spatial_view', data=np.array(spatial_views))
            f.create_dataset('transition_view', data=np.array(transition_views))
            f.create_dataset('centerline', data=np.array(centerlines))
            f.create_dataset('region', data=np.array(regions))
            f.create_dataset('image_names', data=np.array(image_names))
            
    print("Pickle feature extraction complete.")


if __name__ == '__main__':
    with open(sys.argv[1], 'r') as f:
        conf = json.load(f)

    # Conditionally run the correct feature extraction pipeline
    if conf.get('dataset', {}).get('dataset_name') == 'pickle':
        extract_pickle_feature(conf)
    else:
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required for non-pickle datasets. Please install opencv-python.")
        # Original pipeline (imports here to avoid requiring GDAL for pickle path)
        from tptk.common.mbr import MBR
        from tptk.common.grid import Grid
        traj_dir = '../data/{}/traj/'.format(conf['dataset']['dataset_name'])
        rn_path = '../data/{}/rn/'.format(conf['dataset']['dataset_name'])
        feature_path = '../data/{}/feature/'.format(conf['dataset']['dataset_name'])
        label_path = '../data/{}/label/'.format(conf['dataset']['dataset_name'])
        dataset_path = '../data/{}/dataset/'.format(conf['dataset']['dataset_name'])
        learning_path = '../data/{}/learning/'.format(conf['dataset']['dataset_name'])
        mbr = MBR(conf['dataset']['min_lat'], conf['dataset']['min_lng'],
                  conf['dataset']['max_lat'], conf['dataset']['max_lng'])
        grid_idx = Grid(mbr, conf['dataset']['nb_rows'], conf['dataset']['nb_cols'])
        generate_features(traj_dir, grid_idx, conf['feature_extraction']['nbhd_size'],
                          conf['feature_extraction']['nbhd_dist'], feature_path)
        generate_labels(rn_path, grid_idx, label_path)
        generate_samples(feature_path, label_path, grid_idx, conf['feature_extraction']['tile_pixel_size'], dataset_path)
        split_train_val_test(dataset_path, conf['feature_extraction']['test_tile_row_min'],
                             conf['feature_extraction']['test_tile_row_max'],
                             conf['feature_extraction']['test_tile_col_min'],
                             conf['feature_extraction']['test_tile_col_max'], learning_path)
