import os
import sys
from tqdm import tqdm
# Ensure imports resolve relative to the project root and local tptk package
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(FILE_DIR, '..'))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
TPTK_DIR = os.path.join(ROOT_DIR, 'tptk')
if TPTK_DIR not in sys.path:
    sys.path.append(TPTK_DIR)
import argparse
try:
    import cv2
except ImportError:
    cv2 = None
from tptk.common.mbr import MBR
from tptk.common.grid import Grid
# Lazily import CustomMapMatching and load_rn_shp only when needed (phases 2-4)
# from topology_construction.custom_map_matching import CustomMapMatching
# from tptk.common.road_network import load_rn_shp
# Import the new pickle loader
from topology_construction.pickle_loader import read_pickle_trajectories
import json
import os
from multiprocessing import Pool
from functools import partial


def get_test_mbr(conf):
    dataset_conf = conf['dataset']
    feature_extraction_conf = conf['feature_extraction']
    # Support both 'lng' and 'lon' keys
    min_lat = dataset_conf['min_lat']
    max_lat = dataset_conf['max_lat']
    min_lng = dataset_conf.get('min_lng', dataset_conf.get('min_lon'))
    max_lng = dataset_conf.get('max_lng', dataset_conf.get('max_lon'))
    if min_lng is None or max_lng is None:
        raise KeyError("Configuration must include min_lng/max_lng or min_lon/max_lon in dataset section")
    whole_region_mbr = MBR(min_lat, min_lng, max_lat, max_lng)
    whole_region_grid = Grid(whole_region_mbr, dataset_conf['nb_rows'], dataset_conf['nb_cols'])
    test_row_min, test_col_min, test_row_max, test_col_max = feature_extraction_conf['test_tile_row_min'], \
                                                             feature_extraction_conf['test_tile_col_min'], \
                                                             feature_extraction_conf['test_tile_row_max'], \
                                                             feature_extraction_conf['test_tile_col_max']
    tile_pixel_size = feature_extraction_conf['tile_pixel_size']
    test_row_min_idx = test_row_min * tile_pixel_size
    test_row_max_idx = test_row_max * tile_pixel_size
    test_col_min_idx = test_col_min * tile_pixel_size
    test_col_max_idx = test_col_max * tile_pixel_size

    test_region_lower_left_mbr = whole_region_grid.get_mbr_by_matrix_idx(test_row_max_idx, test_col_min_idx)
    test_region_min_lat, test_region_min_lng = test_region_lower_left_mbr.max_lat, test_region_lower_left_mbr.min_lng
    test_region_upper_right_mbr = whole_region_grid.get_mbr_by_matrix_idx(test_row_min_idx, test_col_max_idx)
    test_region_max_lat, test_region_max_lng = test_region_upper_right_mbr.max_lat, test_region_upper_right_mbr.min_lng
    test_region_mbr = MBR(test_region_min_lat, test_region_min_lng, test_region_max_lat, test_region_max_lng)
    return test_region_mbr


def _read_pgm(path):
    """Read a binary P5 PGM file into a numpy uint8 2D array."""
    with open(path, 'rb') as f:
        # Magic number
        magic = f.readline().strip()
        if magic != b'P5':
            raise ValueError('Unsupported PGM format (expected P5)')
        # Skip comments
        def _read_non_comment():
            line = f.readline()
            while line.startswith(b'#'):
                line = f.readline()
            return line
        dims = _read_non_comment().strip()
        while b' ' not in dims and b'\t' not in dims:
            # handle edge case where comments interleave
            dims += b' ' + _read_non_comment().strip()
        parts = dims.split()
        width, height = int(parts[0]), int(parts[1])
        maxval = int(_read_non_comment().strip())
        if maxval > 255:
            raise ValueError('Only 8-bit PGM supported')
        import numpy as _np
        data = f.read(width * height)
        arr = _np.frombuffer(data, dtype=_np.uint8)
        return arr.reshape((height, width))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=int, default=1, help='1,2,3,4')
    parser.add_argument('--conf_path', help='the configuration file path')
    parser.add_argument('--results_path', help='the path to the results directory')

    opt = parser.parse_args()
    print(opt)
    with open(opt.conf_path, 'r') as f:
        conf = json.load(f)
    results_path = opt.results_path
    
    extracted_rn_path = results_path + 'extracted_rn/'
    linked_rn_path = results_path + 'linked_rn/'
    mm_on_linked_rn_path = results_path + 'mm_on_linked_rn/'
    final_rn_path = results_path + 'final_rn/'
    # Ensure all output dirs exist for their phases
    os.makedirs(extracted_rn_path, exist_ok=True)
    os.makedirs(linked_rn_path, exist_ok=True)
    os.makedirs(mm_on_linked_rn_path, exist_ok=True)
    os.makedirs(final_rn_path, exist_ok=True)
    topo_params = conf['topology_construction']
    
    # Phase 1: Graph Extraction (DeepMG Paper Section 4.1)
    # Vectorizes skeleton image to road network graph using morphological operations
    if opt.phase == 1:
        # Lazy import to avoid GDAL unless needed
        from topology_construction.graph_extraction import GraphExtractor
        mbr = get_test_mbr(conf)
        skeleton = None
        png_path = results_path + 'pred_thinned.png'
        pgm_path = results_path + 'pred_thinned.pgm'
        if cv2 is not None and os.path.exists(png_path):
            skeleton = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
        if skeleton is None and os.path.exists(pgm_path):
            skeleton = _read_pgm(pgm_path)
        if skeleton is None:
            raise FileNotFoundError(f"Could not find skeleton image. Expected one of: {png_path} or {pgm_path}. Generate it via generate_skeleton_from_pickle.py.")
        map_extractor = GraphExtractor(epsilon=10, min_road_dist=5)
        map_extractor.extract(skeleton, mbr, extracted_rn_path)
    # Phase 2: Link Generation (DeepMG Paper Section 4.2)
    # Connects disconnected road segments with virtual links within radius threshold
    elif opt.phase == 2:
        # Lazy import to avoid GDAL unless needed
        from tptk.common.road_network import load_rn_shp
        from topology_construction.link_generation import LinkGenerator
        link_generator = LinkGenerator(radius=topo_params['link_radius'])
        # the extracted rn is undirected, while the linked rn is directed (bi-directional)
        extracted_rn = load_rn_shp(extracted_rn_path, is_directed=False)
        link_generator.generate(extracted_rn, linked_rn_path)
    # Phase 3: Map Matching (DeepMG Paper Section 4.3)
    # Matches input trajectories to the extracted+linked graph for validation
    elif opt.phase == 3:
        # Lazy import to avoid GDAL unless needed
        from topology_construction.custom_map_matching import CustomMapMatching
        custom_map_matching = CustomMapMatching(linked_rn_path, topo_params['alpha'])

        # Check dataset type and load trajectories accordingly
        if conf['dataset']['dataset_name'] == 'pickle':
            print("Processing pickle dataset...")
            pickle_traj_dir = conf['dataset']['pickle_traj_dir']
            trajs = read_pickle_trajectories(pickle_traj_dir)
            print(f"Loaded {len(trajs)} trajectories from pickle files.")

            # Bounds to help infer coord order
            bounds = {
                'min_lon': conf['dataset'].get('min_lon', conf['dataset'].get('min_lng')),
                'max_lon': conf['dataset'].get('max_lon', conf['dataset'].get('max_lng')),
                'min_lat': conf['dataset'].get('min_lat'),
                'max_lat': conf['dataset'].get('max_lat'),
            }

            # Process each trajectory item
            for traj_id, item in tqdm(trajs.items(), total = len(trajs)):
                try:
                    matched = custom_map_matching.match_item(item, bounds)
                    if matched is None:
                        print(f"No match produced for trajectory {traj_id}; skipping.")
                        continue
                    paths_eids, gps_latlng = matched
                    flat_path = [eid for seq in paths_eids for eid in seq]
                    result = {'path': flat_path, 'paths': paths_eids, 'gps': gps_latlng}
                    result_path = os.path.join(mm_on_linked_rn_path, f'{traj_id}.json')
                    with open(result_path, 'w') as f:
                        json.dump(result, f)
                except Exception as e:
                    print(f"Error processing trajectory {traj_id}: {e}")

        else:  # Original logic for tdrive dataset
            print("Processing tdrive dataset...")
            traj_path = '../data/{}/traj/'.format(conf['dataset']['dataset_name'])
            filenames = os.listdir(traj_path)
            with Pool() as pool:
                pool.map(partial(custom_map_matching.execute,
                                 traj_path=traj_path, mm_result_path=mm_on_linked_rn_path), filenames)
                                 
    # Phase 4: Map Refinement (DeepMG Paper Section 4.4)
    # Prunes low-support edges and enforces topology constraints (max 2 virtual links per vertex)
    elif opt.phase == 4:
        # Lazy import to avoid GDAL unless needed
        from tptk.common.road_network import load_rn_shp
        from topology_construction.map_refinement import MapRefiner
        linked_rn = load_rn_shp(linked_rn_path, is_directed=True)
        map_refiner = MapRefiner(topo_params['min_supp'])
        map_refiner.refine(linked_rn, mm_on_linked_rn_path, final_rn_path)
    else:
        raise Exception('invalid phase')
