from pathlib import Path

# Base paths
# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINES_DIR = PROJECT_ROOT / "methods" / "baselines"
POLYS_DATA_DIR = PROJECT_ROOT / "datasets" / "traj_data"
EVAL_DIR = PROJECT_ROOT / "evaluation"
WORK_DIR = EVAL_DIR / "work" / "ahmed"
OUTPUT_DIR = EVAL_DIR / "output" / "ahmed"
OUTPUT_DIR_LANEID = EVAL_DIR / "output" / "laneid"

# Ahmed algorithm path
AHMED_DIR = BASELINES_DIR / "ahmed"

# gpx_to_road_map base and Edelkamp2003 path (Unused but kept for reference if needed)
GPX2ROADMAP_DIR = BASELINES_DIR / "gpx_to_road_map"
EDELKAMP_DIR = GPX2ROADMAP_DIR / "edelkamp2003"
WORK_DIR_EDELKAMP = EVAL_DIR / "work" / "edelkamp2003"
OUTPUT_DIR_EDELKAMP = EVAL_DIR / "output" / "edelkamp2003"

# Davies2006 path
DAVIES_DIR = GPX2ROADMAP_DIR / "davies2006"
WORK_DIR_DAVIES = EVAL_DIR / "work" / "davies2006"
OUTPUT_DIR_DAVIES = EVAL_DIR / "output" / "davies2006"

# Datasets to evaluate
DATASETS = [
    "intersection",
    "curved",
    "merge",
]

# Map from dataset name to pickle file path
DATASET_PKLS = {name: (POLYS_DATA_DIR / name / "trajectory.pkl") for name in DATASETS}

# Ahmed params
AHMED_EPS_METERS = 150.0  # default from upstream script; tune per dataset if needed
AHMED_HAS_ALTITUDE = False
AHMED_ALT_EPS = 4.0

# Python environment (for documentation / launching guidance)
VENV_PYTHON = PROJECT_ROOT / "venv" / "bin" / "python"

# Edelkamp2003 default params
EDELKAMP_PARAMS = {
    "cluster_seed_interval": 50.0,           # -i (meters)
    "cluster_bearing_diff_deg": 45.0,       # -b (degrees)
    "intra_cluster_distance": 20.0,         # -d (meters)
    "edge_bounding_box_size": 80.0,         # -s (meters)
    "cluster_distance_moved_threshold": 0.01,# -t (meters per seed)
    "trip_max": 10**9,                      # -n (limit trips)
}

# Davies2006 default params
DAVIES_PARAMS = {
    "cell_size": 2,                  # -c (meters per pixel)
    "mask_threshold": 100,           # -t (threshold)
    "gaussian_blur": 17,             # -b (kernel size)
    "voronoi_sampling_interval": 10, # -s (pixels)
    "shave_until": 0.9999,           # -d (fraction)
    "trip_max": 10**9,               # -n (limit trips)
}

# Ensure directories exist when imported
for p in [WORK_DIR, OUTPUT_DIR, OUTPUT_DIR_LANEID, WORK_DIR_EDELKAMP, OUTPUT_DIR_EDELKAMP, WORK_DIR_DAVIES, OUTPUT_DIR_DAVIES]:
    p.mkdir(parents=True, exist_ok=True)
