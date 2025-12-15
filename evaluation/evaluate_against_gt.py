import csv
import json
import math
import os
import re
import sqlite3
import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Allow running as a script directly: python EvalBaseline/evaluate_against_gt.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.config import DATASETS, PROJECT_ROOT as _PR  # noqa: E402

try:
    import shapefile  # pyshp
except Exception as e:  # pragma: no cover
    shapefile = None

from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import unary_union, linemerge
import random
import heapq
try:  # Enable GEOS speedups when available
    from shapely import speedups  # type: ignore
    if getattr(speedups, "available", False):
        speedups.enable()  # type: ignore
except Exception:
    pass


POLYS_SHAPE_DIR = PROJECT_ROOT / "datasets" / "shapefile"
LANE_GT_FINAL_DIR = POLYS_SHAPE_DIR / "lane_gt" / "final"
LANEID_OUT_DIR = PROJECT_ROOT / "evaluation" / "output" / "laneid"
AHMED_OUT_DIR = PROJECT_ROOT / "evaluation" / "output" / "ahmed"
COMBINED_OUT_DIR = PROJECT_ROOT / "evaluation" / "output" / "combined"
EDELKAMP_OUT_DIR = PROJECT_ROOT / "evaluation" / "output" / "edelkamp2003"
DAVIES_OUT_DIR = PROJECT_ROOT / "evaluation" / "output" / "davies2006"

DEEPMG_DIR = PROJECT_ROOT / "methods" / "baselines" / "deepmg" / "geometry_translation"
DEEPMG_RESULTS_DIR = DEEPMG_DIR / "results"
DEEPMG_DATA_DIR = PROJECT_ROOT / "methods" / "baselines" / "deepmg" / "data"

# Map dataset name to shapefile directory name differences
DATASET_TO_SHP_DIR = {
    "merge": "merged",
    "intersection": "intersection",
    "curved": "curved",
}

# Map dataset to final GeoJSON filename (if present)
DATASET_TO_FINAL_GEOJSON = {
    "merge": "merged_final.geojson",
    "intersection": "intersection_clipped_final.geojson",
    "curved": "curved_clipped_final.geojson",
}

EARTH_R = 6378137.0  # meters

# Buffer tuning to reduce geometry complexity and memory
BUFFER_KW = dict(resolution=4, cap_style=2, join_style=2, mitre_limit=2.0)
SIMPLIFY_TOL = 2.0  # meters; safe given 10 m evaluation tolerance


def inverse_mercator_to_lonlat(x: float, y: float) -> Tuple[float, float]:
    lon = (x / EARTH_R) * 180.0 / math.pi
    lat = (2.0 * math.atan(math.exp(y / EARTH_R)) - math.pi / 2.0) * 180.0 / math.pi
    return lon, lat


def lonlat_to_local_xy_builder(points_lonlat: List[Tuple[float, float]]):
    # Use mean latitude as reference for simple equirectangular projection
    if not points_lonlat:
        lat0 = 0.0
        lon0 = 0.0
    else:
        lats = [lat for (_, lat) in points_lonlat]
        lons = [lon for (lon, _) in points_lonlat]
        lat0 = sum(lats) / len(lats)
        lon0 = sum(lons) / len(lons)
    lat0_rad = math.radians(lat0)
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(lat0_rad)

    def f(lon: float, lat: float) -> Tuple[float, float]:
        x = (lon - lon0) * m_per_deg_lon
        y = (lat - lat0) * m_per_deg_lat
        return x, y

    return f


def load_gt_lines(dataset: str) -> Tuple[List[LineString], callable]:
    """Load ground-truth lane centerlines.

    Preference order:
    1) Final curated GeoJSON under polys/shapefile/lane_gt/final/
    2) Fallback to shapefiles under polys/shapefile/<dataset>/
    """
    # 1) Try final curated GeoJSON
    final_name = DATASET_TO_FINAL_GEOJSON.get(dataset)
    if final_name is not None:
        final_path = LANE_GT_FINAL_DIR / final_name
        if final_path.exists():
            try:
                with open(final_path, "r") as f:
                    fc = json.load(f)
                lonlat_pts: List[Tuple[float, float]] = []
                lines_lonlat: List[LineString] = []
                for feat in fc.get("features", []):
                    geom = feat.get("geometry", {})
                    gtype = geom.get("type")
                    coords = geom.get("coordinates")
                    if not coords:
                        continue
                    try:
                        if gtype == "LineString":
                            if len(coords) >= 2:
                                pts = [(float(lon), float(lat)) for lon, lat in coords]
                                lonlat_pts.extend(pts)
                                lines_lonlat.append(LineString(pts))
                        elif gtype == "MultiLineString":
                            for ls in coords:
                                if isinstance(ls, list) and len(ls) >= 2:
                                    pts = [(float(lon), float(lat)) for lon, lat in ls]
                                    lonlat_pts.extend(pts)
                                    lines_lonlat.append(LineString(pts))
                    except Exception:
                        continue
                if lines_lonlat:
                    to_xy = lonlat_to_local_xy_builder(lonlat_pts)
                    lines_xy = [LineString([to_xy(lon, lat) for lon, lat in ls.coords]) for ls in lines_lonlat]
                    return lines_xy, to_xy
            except Exception:
                # Fall through to shapefile loader if GeoJSON is unreadable
                pass

    # 2) Fallback: shapefiles
    if shapefile is None:
        raise ImportError("Missing dependency: pyshp. Please install with 'venv/bin/pip install pyshp'.")
    shp_dir = POLYS_SHAPE_DIR / DATASET_TO_SHP_DIR.get(dataset, dataset)
    shp_files = sorted(shp_dir.glob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(f"No .shp found under {shp_dir}")
    lonlat_pts: List[Tuple[float, float]] = []
    lines: List[LineString] = []
    # Try all shapefiles in the folder; skip any corrupted ones
    for shp in shp_files:
        try:
            r = shapefile.Reader(str(shp))
        except Exception:
            # Fallback: open without DBF (attributes) to tolerate corrupt DBF
            try:
                r = shapefile.Reader(shp=str(shp), shx=str(shp.with_suffix('.shx')))
            except Exception:
                continue
        try:
            for shape in r.shapes():
                if not getattr(shape, "points", None):
                    continue
                parts = list(shape.parts) + [len(shape.points)]
                for i in range(len(parts) - 1):
                    seg = shape.points[parts[i]:parts[i+1]]  # (lon, lat)
                    if len(seg) < 2:
                        continue
                    lonlat_pts.extend([(float(lon), float(lat)) for lon, lat in seg])
                    lines.append(LineString([(float(lon), float(lat)) for lon, lat in seg]))
        except Exception:
            # If this shapefile is problematic mid-read, skip it
            continue
    if not lines:
        raise RuntimeError(f"No valid polylines could be read from shapefiles in {shp_dir}")
    to_xy = lonlat_to_local_xy_builder(lonlat_pts)
    # Convert to local XY meters now
    lines_xy = [LineString([to_xy(lon, lat) for lon, lat in ls.coords]) for ls in lines]
    return lines_xy, to_xy


def load_laneid_lines(dataset: str, to_xy) -> List[LineString]:
    geojson_path = LANEID_OUT_DIR / dataset / "centerlines.geojson"
    if not geojson_path.exists():
        return []
    with open(geojson_path, "r") as f:
        fc = json.load(f)
    lines: List[LineString] = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry", {})
        if geom.get("type") != "LineString":
            continue
        coords = geom.get("coordinates") or []  # [ [lon, lat], ... ]
        if len(coords) < 2:
            continue
        xy = [to_xy(float(lon), float(lat)) for lon, lat in coords]
        lines.append(LineString(xy))
    return lines


def load_laneid_lines_from_path(path: Path, to_xy) -> List[LineString]:
    """Load LaneID lines from an explicit GeoJSON file path.

    Coordinates are expected as [lon, lat] pairs.
    """
    if not path.exists():
        return []
    try:
        with open(path, "r") as f:
            fc = json.load(f)
    except Exception:
        return []
    lines: List[LineString] = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry", {})
        if geom.get("type") != "LineString":
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        try:
            xy = [to_xy(float(lon), float(lat)) for lon, lat in coords]
            lines.append(LineString(xy))
        except Exception:
            continue
    return lines


def load_arman_lines(dataset: str, to_xy) -> List[LineString]:
    """Load Arman vectors exported as GeoJSON and convert to local XY.

    Looks for Baselines/arman/output/vectors/<dataset>/{centerlines,lane_boundaries}.geojson
    Prefers centerlines if available.
    """
    vectors_dir = PROJECT_ROOT / "methods" / "baselines" / "arman" / "output" / "vectors" / dataset
    candidates = [vectors_dir / "centerlines.geojson", vectors_dir / "lane_boundaries.geojson"]
    src = None
    for p in candidates:
        if p.exists():
            src = p
            break
    if src is None:
        return []
    try:
        with open(src, "r") as f:
            fc = json.load(f)
    except Exception:
        return []
    lines: List[LineString] = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            continue
        if gtype == "LineString":
            if len(coords) >= 2:
                try:
                    xy = [to_xy(float(lon), float(lat)) for lon, lat in coords]
                    if len(xy) >= 2:
                        lines.append(LineString(xy))
                except Exception:
                    continue
        elif gtype == "MultiLineString":
            for ls in coords:
                if isinstance(ls, list) and len(ls) >= 2:
                    try:
                        xy = [to_xy(float(lon), float(lat)) for lon, lat in ls]
                        if len(xy) >= 2:
                            lines.append(LineString(xy))
                    except Exception:
                        continue
    return lines


# ----------------------- DeepMG vectorization -----------------------
def _read_json(p: Path) -> Optional[dict]:
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _deepmg_conf_path(dataset: str) -> Path:
    name = {
        "merge": "conf_merge.json",
        "intersection": "conf_intersection.json",
        "curved": "conf_curved.json",
    }.get(dataset, f"conf_{dataset}.json")
    return DEEPMG_DATA_DIR / name


def _deepmg_best_run_for_merge() -> Optional[str]:
    summary_path = DEEPMG_RESULTS_DIR / "merge_tuning_summary.json"
    data = _read_json(summary_path)
    if data and isinstance(data.get("best"), str):
        return data["best"]
    return None


def _deepmg_run_candidates(dataset: str) -> List[str]:
    if dataset == "merge":
        cands: List[str] = []
        best = _deepmg_best_run_for_merge()
        if best:
            cands.append(best)
        cands += ["t2rnet_merge_mps_long", "t2rnet_merge_sanity"]
        return cands
    if dataset == "intersection":
        return ["t2rnet_intersection_sanity"]
    if dataset == "curved":
        return ["t2rnet_curved_sanity"]
    return []


def _load_image_array(path: Path):
    """Return (arr_uint8, width, height) or (None, None, None).

    Tries PIL, then OpenCV. Falls back to PGM P5 reader if extension is .pgm or
    if a sibling .pgm exists.
    """
    try:
        import numpy as np  # type: ignore
    except Exception:
        # numpy missing
        return None, None, None

    def load_pgm(p: Path):
        """Load a binary PGM (P5) file without external deps."""
        try:
            with open(p, "rb") as f:
                magic = f.readline().strip()
                if magic != b"P5":
                    return None, None, None
                # Read tokens (width, height, maxval), skipping comments
                def next_token():
                    tok = b""
                    while True:
                        ch = f.read(1)
                        if not ch:
                            break
                        if ch == b"#":
                            # skip comment line
                            while ch and ch not in (b"\n",):
                                ch = f.read(1)
                            continue
                        if ch in b" \t\r\n":
                            if tok:
                                return tok
                            else:
                                continue
                        tok += ch
                    return tok
                try:
                    w = int(next_token())
                    h = int(next_token())
                    maxval = int(next_token())
                except Exception:
                    return None, None, None
                if maxval > 255 or w <= 0 or h <= 0:
                    return None, None, None
                buf = f.read(w * h)
                if len(buf) != w * h:
                    return None, None, None
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w))
                return arr, w, h
        except Exception:
            return None, None, None

    # Direct PGM
    if path.suffix.lower() == ".pgm":
        return load_pgm(path)

    # Try PIL then OpenCV
    try:
        from PIL import Image  # type: ignore
        arr = np.array(Image.open(str(path)).convert("L"))
        h, w = arr.shape[:2]
        return arr, w, h
    except Exception:
        try:
            import cv2  # type: ignore
            arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                raise RuntimeError("cv2 failed to read image")
            h, w = arr.shape[:2]
            return arr, w, h
        except Exception:
            # Fallback to sibling .pgm if available
            pgm_path = path.with_suffix(".pgm")
            if pgm_path.exists():
                return load_pgm(pgm_path)
            return None, None, None


def load_deepmg_lines_from_path(pred_path: str, dataset: str, to_xy, stride: int = 2) -> List[LineString]:
    """Load DeepMG lines from a custom prediction path."""
    from PIL import Image
    import numpy as np
    
    # Load the prediction image
    try:
        img = Image.open(pred_path).convert('L')
        pred_array = np.array(img)
    except Exception as e:
        print(f"Failed to load DeepMG prediction from {pred_path}: {e}")
        return []
    
    # Load config to get bounds
    fx = config.get("feature_extraction", {})
    ds = config.get("dataset", {})
    
    # Construct params expected by _vectorize_skeleton
    try:
        bounds_params = {
            "min_lat": float(ds.get("min_lat")),
            "min_lng": float(ds.get("min_lng")),
            "max_lat": float(ds.get("max_lat")),
            "max_lng": float(ds.get("max_lng")),
            "nb_rows": int(ds.get("nb_rows")),
            "nb_cols": int(ds.get("nb_cols")),
            "tile_pixel_size": int(fx.get("tile_pixel_size", 256)),
            "test_tile_row_min": int(fx.get("test_tile_row_min", 0)),
            "test_tile_row_max": int(fx.get("test_tile_row_max", 0)),
            "test_tile_col_min": int(fx.get("test_tile_col_min", 0)),
            "test_tile_col_max": int(fx.get("test_tile_col_max", 0)),
        }
    except (ValueError, TypeError) as e:
        print(f"Error parsing DeepMG config params: {e}")
        return []
    
    # Vectorize the prediction
    return _vectorize_skeleton(pred_array, bounds_params, to_xy, stride)


def _vectorize_skeleton(arr: np.ndarray, params: Dict, to_xy, stride: int = 1) -> List[LineString]:
    # Binarize skeleton
    bin_arr = (arr > 0).astype(np.uint8)
    h, w = bin_arr.shape
    
    tile_sz = params["tile_pixel_size"]
    rmin, rmax = params["test_tile_row_min"], params["test_tile_row_max"]
    cmin, cmax = params["test_tile_col_min"], params["test_tile_col_max"]

    # Sanity vs expected concat size
    exp_w = (cmax - cmin + 1) * tile_sz
    exp_h = (rmax - rmin + 1) * tile_sz
    # if w != exp_w or h != exp_h:
    #     pass # proceed anyway

    # Precompute geo mapping parameters
    min_lat, max_lat = params["min_lat"], params["max_lat"]
    min_lng, max_lng = params["min_lng"], params["max_lng"]
    nb_rows, nb_cols = params["nb_rows"], params["nb_cols"]
    
    lat_span = max_lat - min_lat
    lon_span = max_lng - min_lng
    total_h_px = nb_rows * tile_sz
    total_w_px = nb_cols * tile_sz
    row_offset = rmin * tile_sz
    col_offset = cmin * tile_sz

    def px_to_lonlat(x_local: int, y_local: int) -> Tuple[float, float]:
        r_global = row_offset + y_local
        c_global = col_offset + x_local
        # Note: Y pixel 0 is top (max_lat), so we subtract from max_lat
        lat = max_lat - ((r_global + 0.5) / float(total_h_px)) * lat_span
        lon = min_lng + ((c_global + 0.5) / float(total_w_px)) * lon_span
        return lon, lat

    lines: List[LineString] = []
    # 4-direction forward-connected segments using vectorized adjacency with decimation
    stride = max(1, int(stride))
    
    # Helper to add lines
    def _add_lines(ys, xs, dy=0, dx=0):
        for y, x in zip(ys, xs):
            lon1, lat1 = px_to_lonlat(x, y)
            lon2, lat2 = px_to_lonlat(x + dx, y + dy)
            p1 = to_xy(lon1, lat1)
            p2 = to_xy(lon2, lat2)
            if p1 != p2:
                lines.append(LineString([p1, p2]))

    # Horizontal (x+1)
    yx = np.where((bin_arr[:, :-1] & bin_arr[:, 1:]) > 0)
    if yx[0].size:
        m = ((yx[0] % stride) == 0) & ((yx[1] % stride) == 0)
        _add_lines(yx[0][m], yx[1][m], dx=1)
        
    # Vertical (y+1)
    yx = np.where((bin_arr[:-1, :] & bin_arr[1:, :]) > 0)
    if yx[0].size:
        m = ((yx[0] % stride) == 0) & ((yx[1] % stride) == 0)
        _add_lines(yx[0][m], yx[1][m], dy=1)

    # Diagonal down-right (x+1, y+1)
    yx = np.where((bin_arr[:-1, :-1] & bin_arr[1:, 1:]) > 0)
    if yx[0].size:
        m = ((yx[0] % stride) == 0) & ((yx[1] % stride) == 0)
        _add_lines(yx[0][m], yx[1][m], dy=1, dx=1)

    # Diagonal up-right (x+1, y-1 implicit from index logic)
    # y corresponds to bin_arr[1:, ...] so actual y is y+1
    # looking at bin_arr[1:, :-1] (y, x) & bin_arr[:-1, 1:] (y-1, x+1)
    yx = np.where((bin_arr[1:, :-1] & bin_arr[:-1, 1:]) > 0)
    if yx[0].size:
        # yx[0] is row index in sliced array (1..end), so real row is yx[0]+1
        # we connect (real_row, x) to (real_row-1, x+1)
        # using the sliced coords: y=yx[0] corresponds to pixel (y+1, x)
        # target is pixel (y, x+1)
        # Wait, the original code used:
        # lon1, lat1 = px_to_lonlat(x, y + 1)
        # lon2, lat2 = px_to_lonlat(x + 1, y)
        m = (((yx[0] + 1) % stride) == 0) & ((yx[1] % stride) == 0)
        ys = yx[0][m]
        xs = yx[1][m]
        for y, x in zip(ys, xs):
            lon1, lat1 = px_to_lonlat(x, y + 1)
            lon2, lat2 = px_to_lonlat(x + 1, y)
            p1 = to_xy(lon1, lat1)
            p2 = to_xy(lon2, lat2)
            if p1 != p2:
                lines.append(LineString([p1, p2]))

    return lines


def load_deepmg_lines(dataset: str, to_xy, stride: int = 2) -> List[LineString]:
    """Vectorize DeepMG skeleton image to micro-segment polylines using config bounds.

    stride: subsampling factor (>=1). 2 reduces segments by ~4x with negligible
    effect at 10 m tolerance.
    """
    conf_path = _deepmg_conf_path(dataset)
    conf = _read_json(conf_path)
    if not conf:
        return []
    ds = conf.get("dataset", {})
    fx = conf.get("feature_extraction", {})
    # Robust key retrieval
    try:
        min_lat = float(ds.get("min_lat"))
        min_lng = float(ds.get("min_lng"))
        max_lat = float(ds.get("max_lat"))
        max_lng = float(ds.get("max_lng"))
        nb_rows = int(ds.get("nb_rows"))
        nb_cols = int(ds.get("nb_cols"))
        tile_sz = int(fx.get("tile_pixel_size"))
        rmin = int(fx.get("test_tile_row_min"))
        rmax = int(fx.get("test_tile_row_max"))
        cmin = int(fx.get("test_tile_col_min"))
        cmax = int(fx.get("test_tile_col_max"))
    except Exception:
        return []

    # Locate pred_thinned.png for the dataset
    img_path: Optional[Path] = None
    for run_name in _deepmg_run_candidates(dataset):
        base = DEEPMG_RESULTS_DIR / run_name / "concat"
        p_png = base / "pred_thinned.png"
        p_pgm = base / "pred_thinned.pgm"
        if p_png.exists():
            img_path = p_png
            break
        if p_pgm.exists():
            img_path = p_pgm
            break
    if not img_path:
        return []

    arr, width, height = _load_image_array(img_path)
    if arr is None or width is None or height is None:
        return []
    bounds_params = {
        "min_lat": min_lat, "min_lng": min_lng,
        "max_lat": max_lat, "max_lng": max_lng,
        "nb_rows": nb_rows, "nb_cols": nb_cols,
        "tile_pixel_size": tile_sz,
        "test_tile_row_min": rmin, "test_tile_row_max": rmax,
        "test_tile_col_min": cmin, "test_tile_col_max": cmax,
    }

    return _vectorize_skeleton(arr, bounds_params, to_xy, stride)


# ----------------------- Edelkamp reconstruction -----------------------
def load_edelkamp_lines(dataset: str, to_xy) -> List[LineString]:
    db_path = EDELKAMP_OUT_DIR / dataset / "edelkamp_graph.db"
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(nodes)")
        nodes_cols = [c[1].lower() for c in cur.fetchall()]
        cur.execute("PRAGMA table_info(edges)")
        edges_cols = [c[1].lower() for c in cur.fetchall()]
        id_col = next((c for c in nodes_cols if c in ("id", "node_id")), None)
        lon_col = next((c for c in nodes_cols if c in ("lon", "lng", "longitude")), None)
        lat_col = next((c for c in nodes_cols if c in ("lat", "latitude")), None)
        if not (id_col and lon_col and lat_col):
            conn.close()
            return []
        cur.execute(f"SELECT {id_col}, {lon_col}, {lat_col} FROM nodes")
        nodes: Dict[int, Tuple[float, float]] = {}
        for nid, lon, lat in cur.fetchall():
            try:
                nodes[int(nid)] = (float(lon), float(lat))
            except Exception:
                continue
        # edge endpoints
        cand = [("src", "dst"), ("u", "v"), ("from", "to"), ("node1", "node2"), ("source", "target")]
        ucol = vcol = None
        for a, b in cand:
            if a in edges_cols and b in edges_cols:
                ucol, vcol = a, b
                break
        if ucol is None:
            conn.close()
            return []
        cur.execute(f"SELECT {ucol}, {vcol} FROM edges")
        lines: List[LineString] = []
        for u, v in cur.fetchall():
            u = int(u); v = int(v)
            if u in nodes and v in nodes:
                lon1, lat1 = nodes[u]
                lon2, lat2 = nodes[v]
                p1 = to_xy(lon1, lat1)
                p2 = to_xy(lon2, lat2)
                if p1 != p2:
                    lines.append(LineString([p1, p2]))
        conn.close()
        return lines
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        return []


# ----------------------- Davies reconstruction -----------------------
def load_davies_lines(dataset: str, to_xy) -> List[LineString]:
    v_path = DAVIES_OUT_DIR / dataset / "vertices.txt"
    e_path = DAVIES_OUT_DIR / dataset / "edges.txt"
    if not (v_path.exists() and e_path.exists()):
        return []
    nodes: Dict[int, Tuple[float, float]] = {}
    try:
        with open(v_path, "r") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                toks = re.split(r"[\s,]+", s)
                if len(toks) < 3:
                    continue
                try:
                    nid = int(float(toks[0]))
                    a = float(toks[1]); b = float(toks[2])
                    # Heuristic: determine (lon, lat)
                    if abs(a) <= 90 and abs(b) > 90:
                        lat, lon = a, b
                    else:
                        lon, lat = a, b
                except Exception:
                    continue
                nodes[nid] = (lon, lat)
    except Exception:
        return []
    lines: List[LineString] = []
    try:
        with open(e_path, "r") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                toks = re.split(r"[\s,]+", s)
                if len(toks) < 2:
                    continue
                try:
                    u = int(float(toks[0])); v = int(float(toks[1]))
                except Exception:
                    continue
                if u in nodes and v in nodes:
                    lon1, lat1 = nodes[u]
                    lon2, lat2 = nodes[v]
                    p1 = to_xy(lon1, lat1)
                    p2 = to_xy(lon2, lat2)
                    if p1 != p2:
                        lines.append(LineString([p1, p2]))
    except Exception:
        return []
    return lines


def load_ahmed_lines(dataset: str, to_xy) -> List[LineString]:
    out_dir = AHMED_OUT_DIR / dataset
    v_path = out_dir / "graph_vertices.txt"
    e_path = out_dir / "graph_edges.txt"
    if not (v_path.exists() and e_path.exists()):
        return []
    verts: Dict[int, Tuple[float, float]] = {}
    # Detect CRS: if |x| or |y| > 1e6, assume Web Mercator meters
    mercator_like = None
    coords_tmp: List[Tuple[float, float]] = []
    with open(v_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vid_str, xs, ys, *_ = line.split(",")
            x = float(xs)
            y = float(ys)
            coords_tmp.append((x, y))
    if coords_tmp:
        mx = max(abs(c[0]) for c in coords_tmp)
        my = max(abs(c[1]) for c in coords_tmp)
        mercator_like = (mx > 1e6 or my > 1e6)
    # Build vertices dict in lon/lat
    if mercator_like:
        for idx, (x, y) in enumerate(coords_tmp):
            lon, lat = inverse_mercator_to_lonlat(x, y)
            verts[idx] = (lon, lat)
    else:
        for idx, (x, y) in enumerate(coords_tmp):
            # Treat as lon/lat degrees
            verts[idx] = (x, y)
    # Now read edges
    lines: List[LineString] = []
    with open(e_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, u_str, v_str = line.split(",")
            u = int(u_str); v = int(v_str)
            if u not in verts or v not in verts:
                continue
            lon1, lat1 = verts[u]
            lon2, lat2 = verts[v]
            p1 = to_xy(lon1, lat1)
            p2 = to_xy(lon2, lat2)
            if p1 != p2:
                lines.append(LineString([p1, p2]))
    return lines


def multilines_and_length(lines: List[LineString]) -> Tuple[MultiLineString, float]:
    if not lines:
        return MultiLineString([]), 0.0
    ml = MultiLineString([ls for ls in lines if ls.length > 0])
    # Merge collinear/connected micro-segments to reduce geometry count
    try:
        merged = linemerge(unary_union(ml))
        if isinstance(merged, LineString):
            ml2 = MultiLineString([merged])
        elif isinstance(merged, MultiLineString):
            ml2 = merged
        else:
            ml2 = ml
    except Exception:
        ml2 = ml
    return ml2, float(ml2.length)


def _quantile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    vs = sorted(values)
    if q <= 0:
        return vs[0]
    if q >= 1:
        return vs[-1]
    idx = int(round(q * (len(vs) - 1)))
    return float(vs[idx])


def _sample_points_along_ml(ml: MultiLineString, step_m: float) -> List[Point]:
    pts: List[Point] = []
    if step_m <= 0:
        step_m = 1.0
    for ls in ml.geoms if isinstance(ml, MultiLineString) else []:
        L = float(ls.length)
        if L <= 0:
            continue
        n = max(1, int(L // step_m))
        for i in range(n + 1):
            d = min(L, i * step_m)
            p = ls.interpolate(d)
            if isinstance(p, Point):
                pts.append(p)
    return pts


def symmetric_distance_stats(gt: MultiLineString, pred: MultiLineString, tol_m: float) -> Tuple[float, float, float, float]:
    """Return (gt->pred median, p95, pred->gt median, p95) in meters.

    Approximates by sampling points along both geometries at ~max(1 m, tol/5) spacing
    and computing point-to-line distances.
    """
    step = max(1.0, float(tol_m) / 5.0)
    gt_pts = _sample_points_along_ml(gt, step)
    pr_pts = _sample_points_along_ml(pred, step)
    d_gp: List[float] = [float(pred.distance(p)) for p in gt_pts] if gt_pts else [float(pred.distance(gt))]
    d_pg: List[float] = [float(gt.distance(p)) for p in pr_pts] if pr_pts else [float(gt.distance(pred))]
    return (
        round(_quantile(d_gp, 0.5), 3),
        round(_quantile(d_gp, 0.95), 3),
        round(_quantile(d_pg, 0.5), 3),
        round(_quantile(d_pg, 0.95), 3),
    )


def _graph_from_multiline(ml: MultiLineString, snap_decimals: int = 3):
    """Build a lightweight undirected graph from a MultiLineString.

    Returns (nodes: List[Tuple[x,y]], adj: Dict[int, List[Tuple[int, float]]]).
    Nodes are deduplicated by rounding to 'snap_decimals'.
    """
    def key(pt):
        return (round(float(pt[0]), snap_decimals), round(float(pt[1]), snap_decimals))

    node_index: Dict[Tuple[float, float], int] = {}
    nodes: List[Tuple[float, float]] = []
    adj: Dict[int, List[Tuple[int, float]]] = {}

    def nid(ptk):
        if ptk in node_index:
            return node_index[ptk]
        idx = len(nodes)
        node_index[ptk] = idx
        nodes.append(ptk)
        adj[idx] = []
        return idx

    geoms = list(ml.geoms) if isinstance(ml, MultiLineString) else []
    for ls in geoms:
        coords = list(ls.coords)
        if len(coords) < 2:
            continue
        for a, b in zip(coords[:-1], coords[1:]):
            na = nid(key(a)); nb = nid(key(b))
            # Euclidean length in local XY (already meters)
            w = math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
            if w <= 0:
                continue
            adj[na].append((nb, w))
            adj[nb].append((na, w))
    return nodes, adj


def _nearest_node(nodes: List[Tuple[float, float]], x: float, y: float) -> int:
    best_i = 0
    best_d2 = float("inf")
    for i, (nx, ny) in enumerate(nodes):
        dx = nx - x; dy = ny - y
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2; best_i = i
    return best_i


def _dijkstra(adj: Dict[int, List[Tuple[int, float]]], src: int) -> Dict[int, float]:
    dist: Dict[int, float] = {src: 0.0}
    pq: List[Tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def apls_lite(gt: MultiLineString, pred: MultiLineString, n_pairs: int = 25, lmin: float = 50.0, lmax: float = 300.0, seed: int = 1337) -> float:
    """Approximate APLS-like connectivity score.

    Sample n_pairs origin-destination node pairs on GT with true shortest-path
    length in [lmin, lmax]. Score for each pair is 1 - min(1, |L_pred - L_gt|/L_gt),
    where L_pred is SP length on the predicted graph between nearest nodes.
    """
    nodes_gt, adj_gt = _graph_from_multiline(gt)
    nodes_pr, adj_pr = _graph_from_multiline(pred)
    if not nodes_gt or not nodes_pr:
        return 0.0
    rng = random.Random(seed)
    scores: List[float] = []
    tries = 0
    max_tries = n_pairs * 20
    while len(scores) < n_pairs and tries < max_tries:
        tries += 1
        s = rng.randrange(0, len(nodes_gt))
        dist_map = _dijkstra(adj_gt, s)
        # candidate targets within range
        cands = [ (v, d) for v, d in dist_map.items() if lmin <= d <= lmax ]
        if not cands:
            continue
        t, L_gt = cands[rng.randrange(0, len(cands))]
        sx, sy = nodes_gt[s]; tx, ty = nodes_gt[t]
        # snap to nearest predicted nodes
        sp = _nearest_node(nodes_pr, sx, sy)
        tp = _nearest_node(nodes_pr, tx, ty)
        if sp == tp:
            L_pr = 0.0
        else:
            dist_pr = _dijkstra(adj_pr, sp)
            L_pr = dist_pr.get(tp, float("inf"))
        if not math.isfinite(L_pr):
            score = 0.0
        else:
            score = 1.0 - min(1.0, abs(L_pr - L_gt) / max(1e-6, L_gt))
        scores.append(score)
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def bootstrap_ci(gt: MultiLineString, pred: MultiLineString, tol_m: float, n_boot: int = 200) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Approximate 95% CIs for (correctness, coverage, F1) via segment-level bootstrap.

    Units are GT LineStrings (after unary_union/linemerge). For each unit s, we
    precompute:
      - len_s
      - cov_len_s = length(s ∩ buffer(pred, tol))
      - corr_len_s = length(pred ∩ buffer(s, tol))

    For each bootstrap resample of size N (number of segments), we compute:
      coverage_b = sum(cov_len_s) / sum(len_s)
      correctness_b = sum(corr_len_s) / pred_total_len
      f1_b from these two.

    Note: correctness denominator uses total predicted length for stability; this
    is an approximation.
    """
    segs: List[LineString] = [ls for ls in gt.geoms] if isinstance(gt, MultiLineString) else []
    if not segs:
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    pred_total_len = float(pred.length)
    if pred_total_len <= 0:
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    pred_buf = pred.simplify(SIMPLIFY_TOL, preserve_topology=True).buffer(tol_m, **BUFFER_KW)
    # Precompute per-segment stats
    len_s = [float(s.length) for s in segs]
    cov_len_s = [float(s.intersection(pred_buf).length) for s in segs]
    corr_len_s = [float(pred.intersection(s.buffer(tol_m, **BUFFER_KW)).length) for s in segs]
    N = len(segs)
    rng = random.Random(1337)
    cov_vals: List[float] = []
    cor_vals: List[float] = []
    f1_vals: List[float] = []
    for _ in range(max(1, int(n_boot))):
        idxs = [rng.randrange(0, N) for _ in range(N)]
        sum_len = sum(len_s[i] for i in idxs)
        if sum_len <= 0:
            continue
        sum_cov = sum(cov_len_s[i] for i in idxs)
        sum_corr = sum(corr_len_s[i] for i in idxs)
        cov_b = sum_cov / sum_len
        cor_b = sum_corr / max(1e-6, pred_total_len)
        # Clamp to [0, 1] to avoid minor numerical overshoots and
        # segment-level double counting in the approximation.
        cov_b = max(0.0, min(1.0, cov_b))
        cor_b = max(0.0, min(1.0, cor_b))
        f1_b = (2 * cov_b * cor_b / (cov_b + cor_b)) if (cov_b + cor_b) > 0 else 0.0
        f1_b = max(0.0, min(1.0, f1_b))
        cov_vals.append(cov_b)
        cor_vals.append(cor_b)
        f1_vals.append(f1_b)
    if not cov_vals:
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    return (
        (round(_quantile(cor_vals, 0.025), 4), round(_quantile(cor_vals, 0.975), 4)),
        (round(_quantile(cov_vals, 0.025), 4), round(_quantile(cov_vals, 0.975), 4)),
        (round(_quantile(f1_vals, 0.025), 4), round(_quantile(f1_vals, 0.975), 4)),
    )


def coverage_correctness_f1(
    gt: MultiLineString,
    pred: MultiLineString,
    tol_m: float,
    gt_buffer_cached: Optional[MultiLineString] = None,
) -> Tuple[float, float, float, float, float]:
    gt_len = float(gt.length)
    pred_len = float(pred.length)
    if gt_len <= 0:
        return 0.0, 0.0, 0.0, pred_len, gt_len
    # Precompute/reuse GT buffer
    gt_buf = gt_buffer_cached if gt_buffer_cached is not None else gt.simplify(SIMPLIFY_TOL, preserve_topology=True).buffer(tol_m, **BUFFER_KW)
    # Correctness: fraction of predicted length within tol of GT
    if pred_len > 0:
        pred_simpl = pred.simplify(SIMPLIFY_TOL, preserve_topology=True)
        corr_len = float(pred_simpl.intersection(gt_buf).length)
        correctness = corr_len / pred_len if pred_len > 0 else 0.0
    else:
        correctness = 0.0
    # Coverage: fraction of GT length within tol of prediction
    pred_buf = pred_simpl.buffer(tol_m, **BUFFER_KW) if pred_len > 0 else MultiLineString([])
    cov_len = float(gt.intersection(pred_buf).length)
    coverage = cov_len / gt_len if gt_len > 0 else 0.0
    f1 = (2 * correctness * coverage / (correctness + coverage)) if (correctness + coverage) > 0 else 0.0
    return correctness, coverage, f1, pred_len, gt_len


def evaluate_dataset(
    dataset: str,
    tol_m: float = 10.0,
    laneid_geojson_path: Optional[str] = None,
    deepmg_pred_path: Optional[str] = None,
    arman_geojson_path: Optional[str] = None,
    methods: Optional[List[str]] = None,
    deepmg_geojson_path: Optional[str] = None,
    compute_apls: bool = True,
    compute_distances: bool = True,
    compute_ci: bool = True,
    deepmg_stride: int = 1,
) -> List[Dict]:
    gt_lines, to_xy = load_gt_lines(dataset)
    gt_ml, _ = multilines_and_length(gt_lines)
    # Pre-simplify GT for buffering to reduce complexity
    gt_for_buffer = gt_ml.simplify(SIMPLIFY_TOL, preserve_topology=True)
    gt_buf = gt_for_buffer.buffer(tol_m, **BUFFER_KW)

    results: List[Dict] = []
    # Default to the four requested baselines unless overridden
    include = set(methods or ["LaneID", "Ahmed2012", "DeepMG", "Arman"])

    # LaneID
    if "LaneID" in include:
        if laneid_geojson_path:
            try:
                laneid_lines = load_laneid_lines_from_path(Path(laneid_geojson_path), to_xy)
            except Exception:
                laneid_lines = []
        else:
            laneid_lines = load_laneid_lines(dataset, to_xy)
        laneid_ml, laneid_len = multilines_and_length(laneid_lines)
        if laneid_len > 0:
            c, v, f1, pred_len, gt_len = coverage_correctness_f1(gt_ml, laneid_ml, tol_m, gt_buf)
            row = {
                "dataset": dataset,
                "method": "LaneID",
                "tolerance_m": tol_m,
                "correctness": round(c, 4),
                "coverage": round(v, 4),
                "f1": round(f1, 4),
                "pred_len_m": round(pred_len, 2),
                "gt_len_m": round(gt_len, 2),
            }
            if compute_distances:
                g2p50, g2p95, p2g50, p2g95 = symmetric_distance_stats(gt_ml, laneid_ml, tol_m)
                row.update({
                    "gt2pred_p50_m": g2p50,
                    "gt2pred_p95_m": g2p95,
                    "pred2gt_p50_m": p2g50,
                    "pred2gt_p95_m": p2g95,
                })
            if compute_apls:
                apls = apls_lite(gt_ml, laneid_ml)
                row.update({"apls_lite": round(apls, 4)})
            if compute_ci:
                (c_lo, c_hi), (v_lo, v_hi), (f1_lo, f1_hi) = bootstrap_ci(gt_ml, laneid_ml, tol_m)
                row.update({
                    "correctness_ci95_low": c_lo,
                    "correctness_ci95_high": c_hi,
                    "coverage_ci95_low": v_lo,
                    "coverage_ci95_high": v_hi,
                    "f1_ci95_low": f1_lo,
                    "f1_ci95_high": f1_hi,
                })
            results.append(row)

    # Ahmed
    if "Ahmed2012" in include:
        ahmed_lines = load_ahmed_lines(dataset, to_xy)
        ahmed_ml, ahmed_len = multilines_and_length(ahmed_lines)
        if ahmed_len > 0:
            c, v, f1, pred_len, gt_len = coverage_correctness_f1(gt_ml, ahmed_ml, tol_m, gt_buf)
            row = {
                "dataset": dataset,
                "method": "Ahmed2012",
                "tolerance_m": tol_m,
                "correctness": round(c, 4),
                "coverage": round(v, 4),
                "f1": round(f1, 4),
                "pred_len_m": round(pred_len, 2),
                "gt_len_m": round(gt_len, 2),
            }
            if compute_distances:
                g2p50, g2p95, p2g50, p2g95 = symmetric_distance_stats(gt_ml, ahmed_ml, tol_m)
                row.update({
                    "gt2pred_p50_m": g2p50,
                    "gt2pred_p95_m": g2p95,
                    "pred2gt_p50_m": p2g50,
                    "pred2gt_p95_m": p2g95,
                })
            if compute_apls:
                apls = apls_lite(gt_ml, ahmed_ml)
                row.update({"apls_lite": round(apls, 4)})
            if compute_ci:
                (c_lo, c_hi), (v_lo, v_hi), (f1_lo, f1_hi) = bootstrap_ci(gt_ml, ahmed_ml, tol_m)
                row.update({
                    "correctness_ci95_low": c_lo,
                    "correctness_ci95_high": c_hi,
                    "coverage_ci95_low": v_lo,
                    "coverage_ci95_high": v_hi,
                    "f1_ci95_low": f1_lo,
                    "f1_ci95_high": f1_hi,
                })
            results.append(row)

    # DeepMG
    if "DeepMG" in include:
        if deepmg_geojson_path:
            # Load DeepMG vectors from an explicit GeoJSON path (coordinates as [lon, lat])
            try:
                deepmg_lines = load_laneid_lines_from_path(Path(deepmg_geojson_path), to_xy)
            except Exception:
                deepmg_lines = []
        elif deepmg_pred_path:
            try:
                deepmg_lines = load_deepmg_lines_from_path(deepmg_pred_path, dataset, to_xy, stride=deepmg_stride)
            except Exception:
                deepmg_lines = []
        else:
            # Use user-specified stride (default 1 preserves connectivity for APLS)
            deepmg_lines = load_deepmg_lines(dataset, to_xy, stride=max(1, int(deepmg_stride)))
        deepmg_ml, deepmg_len = multilines_and_length(deepmg_lines)
        if deepmg_len > 0:
            c, v, f1, pred_len, gt_len = coverage_correctness_f1(gt_ml, deepmg_ml, tol_m, gt_buf)
            row = {
                "dataset": dataset,
                "method": "DeepMG",
                "tolerance_m": tol_m,
                "correctness": round(c, 4),
                "coverage": round(v, 4),
                "f1": round(f1, 4),
                "pred_len_m": round(pred_len, 2),
                "gt_len_m": round(gt_len, 2),
            }
            if compute_distances:
                g2p50, g2p95, p2g50, p2g95 = symmetric_distance_stats(gt_ml, deepmg_ml, tol_m)
                row.update({
                    "gt2pred_p50_m": g2p50,
                    "gt2pred_p95_m": g2p95,
                    "pred2gt_p50_m": p2g50,
                    "pred2gt_p95_m": p2g95,
                })
            if compute_apls:
                apls = apls_lite(gt_ml, deepmg_ml)
                row.update({"apls_lite": round(apls, 4)})
            if compute_ci:
                (c_lo, c_hi), (v_lo, v_hi), (f1_lo, f1_hi) = bootstrap_ci(gt_ml, deepmg_ml, tol_m)
                row.update({
                    "correctness_ci95_low": c_lo,
                    "correctness_ci95_high": c_hi,
                    "coverage_ci95_low": v_lo,
                    "coverage_ci95_high": v_hi,
                    "f1_ci95_low": f1_lo,
                    "f1_ci95_high": f1_hi,
                })
            results.append(row)

    # Arman
    if "Arman" in include:
        if arman_geojson_path:
            try:
                arman_lines = load_laneid_lines_from_path(Path(arman_geojson_path), to_xy)
            except Exception:
                arman_lines = []
        else:
            arman_lines = load_arman_lines(dataset, to_xy)
        arman_ml, arman_len = multilines_and_length(arman_lines)
        if arman_len > 0:
            c, v, f1, pred_len, gt_len = coverage_correctness_f1(gt_ml, arman_ml, tol_m, gt_buf)
            row = {
                "dataset": dataset,
                "method": "Arman",
                "tolerance_m": tol_m,
                "correctness": round(c, 4),
                "coverage": round(v, 4),
                "f1": round(f1, 4),
                "pred_len_m": round(pred_len, 2),
                "gt_len_m": round(gt_len, 2),
            }
            if compute_distances:
                g2p50, g2p95, p2g50, p2g95 = symmetric_distance_stats(gt_ml, arman_ml, tol_m)
                row.update({
                    "gt2pred_p50_m": g2p50,
                    "gt2pred_p95_m": g2p95,
                    "pred2gt_p50_m": p2g50,
                    "pred2gt_p95_m": p2g95,
                })
            if compute_apls:
                apls = apls_lite(gt_ml, arman_ml)
                row.update({"apls_lite": round(apls, 4)})
            if compute_ci:
                (c_lo, c_hi), (v_lo, v_hi), (f1_lo, f1_hi) = bootstrap_ci(gt_ml, arman_ml, tol_m)
                row.update({
                    "correctness_ci95_low": c_lo,
                    "correctness_ci95_high": c_hi,
                    "coverage_ci95_low": v_lo,
                    "coverage_ci95_high": v_hi,
                    "f1_ci95_low": f1_lo,
                    "f1_ci95_high": f1_hi,
                })
            results.append(row)

    # Edelkamp2003
    if "Edelkamp2003" in include:
        ed_lines = load_edelkamp_lines(dataset, to_xy)
        ed_ml, ed_len = multilines_and_length(ed_lines)
        if ed_len > 0:
            c, v, f1, pred_len, gt_len = coverage_correctness_f1(gt_ml, ed_ml, tol_m, gt_buf)
            row = {
                "dataset": dataset,
                "method": "Edelkamp2003",
                "tolerance_m": tol_m,
                "correctness": round(c, 4),
                "coverage": round(v, 4),
                "f1": round(f1, 4),
                "pred_len_m": round(pred_len, 2),
                "gt_len_m": round(gt_len, 2),
            }
            if compute_distances:
                g2p50, g2p95, p2g50, p2g95 = symmetric_distance_stats(gt_ml, ed_ml, tol_m)
                row.update({
                    "gt2pred_p50_m": g2p50,
                    "gt2pred_p95_m": g2p95,
                    "pred2gt_p50_m": p2g50,
                    "pred2gt_p95_m": p2g95,
                })
            if compute_apls:
                apls = apls_lite(gt_ml, ed_ml)
                row.update({"apls_lite": round(apls, 4)})
            if compute_ci:
                (c_lo, c_hi), (v_lo, v_hi), (f1_lo, f1_hi) = bootstrap_ci(gt_ml, ed_ml, tol_m)
                row.update({
                    "correctness_ci95_low": c_lo,
                    "correctness_ci95_high": c_hi,
                    "coverage_ci95_low": v_lo,
                    "coverage_ci95_high": v_hi,
                    "f1_ci95_low": f1_lo,
                    "f1_ci95_high": f1_hi,
                })
            results.append(row)

    # Davies2006
    if "Davies2006" in include:
        dv_lines = load_davies_lines(dataset, to_xy)
        dv_ml, dv_len = multilines_and_length(dv_lines)
        if dv_len > 0:
            c, v, f1, pred_len, gt_len = coverage_correctness_f1(gt_ml, dv_ml, tol_m, gt_buf)
            row = {
                "dataset": dataset,
                "method": "Davies2006",
                "tolerance_m": tol_m,
                "correctness": round(c, 4),
                "coverage": round(v, 4),
                "f1": round(f1, 4),
                "pred_len_m": round(pred_len, 2),
                "gt_len_m": round(gt_len, 2),
            }
            if compute_distances:
                g2p50, g2p95, p2g50, p2g95 = symmetric_distance_stats(gt_ml, dv_ml, tol_m)
                row.update({
                    "gt2pred_p50_m": g2p50,
                    "gt2pred_p95_m": g2p95,
                    "pred2gt_p50_m": p2g50,
                    "pred2gt_p95_m": p2g95,
                })
            if compute_apls:
                apls = apls_lite(gt_ml, dv_ml)
                row.update({"apls_lite": round(apls, 4)})
            if compute_ci:
                (c_lo, c_hi), (v_lo, v_hi), (f1_lo, f1_hi) = bootstrap_ci(gt_ml, dv_ml, tol_m)
                row.update({
                    "correctness_ci95_low": c_lo,
                    "correctness_ci95_high": c_hi,
                    "coverage_ci95_low": v_lo,
                    "coverage_ci95_high": v_hi,
                    "f1_ci95_low": f1_lo,
                    "f1_ci95_high": f1_hi,
                })
            results.append(row)

    return results


def _new_iteration_dir(base: Path) -> Path:
    """Create a unique timestamped subdirectory under base/runs/ and return it."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    runs_dir = base / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cand = runs_dir / ts
    i = 0
    while cand.exists():
        i += 1
        cand = runs_dir / f"{ts}_{i}"
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def write_results(rows: List[Dict]) -> Path:
    COMBINED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = _new_iteration_dir(COMBINED_OUT_DIR)
    out_csv = run_dir / "coverage_correctness_f1.csv"
    fields = [
        "dataset", "method", "tolerance_m",
        "correctness", "coverage", "f1",
        "pred_len_m", "gt_len_m",
        "gt2pred_p50_m", "gt2pred_p95_m", "pred2gt_p50_m", "pred2gt_p95_m",
        "apls_lite",
        "correctness_ci95_low", "correctness_ci95_high",
        "coverage_ci95_low", "coverage_ci95_high",
        "f1_ci95_low", "f1_ci95_high",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return out_csv


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate coverage/correctness/F1 @ tolerance for baselines vs GT")
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    parser.add_argument("--tolerance", type=float, default=10.0, help="tolerance in meters")
    parser.add_argument("--methods", type=str, default=None, help="Comma-separated list of methods to evaluate (e.g., 'LaneID,Ahmed2012,DeepMG,Arman')")
    parser.add_argument("--laneid_geojson", type=str, default=None, help="Optional explicit LaneID GeoJSON path")
    parser.add_argument("--deepmg_geojson", type=str, default=None, help="Optional explicit DeepMG GeoJSON path (LineStrings in [lon,lat])")
    parser.add_argument("--deepmg_pred", type=str, default=None, help="Optional explicit DeepMG prediction image path (pred_thinned.png/pgm)")
    parser.add_argument("--arman_geojson", type=str, default=None, help="Optional explicit Arman GeoJSON path")
    # Optional computations toggles
    parser.add_argument("--no-apls", action="store_true", help="Disable APLS connectivity score computation")
    parser.add_argument("--no-dist", action="store_true", help="Disable symmetric distance statistics computation")
    parser.add_argument("--no-ci", action="store_true", help="Disable bootstrap 95%% confidence intervals computation")
    # DeepMG vectorization stride
    parser.add_argument("--deepmg_stride", type=int, default=1, help="Stride (subsampling) for DeepMG line extraction (>=1; higher is faster, lower is more accurate)")
    args = parser.parse_args()

    targets = DATASETS if args.dataset == "all" else [args.dataset]

    all_rows: List[Dict] = []
    for ds in targets:
        print(f"\n=== Evaluating {ds} @ tol={args.tolerance} m ===")
        try:
            methods_list = [m.strip() for m in args.methods.split(",")] if args.methods else None
            rows = evaluate_dataset(
                ds,
                tol_m=args.tolerance,
                laneid_geojson_path=args.laneid_geojson,
                deepmg_pred_path=args.deepmg_pred,
                arman_geojson_path=args.arman_geojson,
                methods=methods_list,
                deepmg_geojson_path=args.deepmg_geojson,
                compute_apls=not args.no_apls,
                compute_distances=not args.no_dist,
                compute_ci=not args.no_ci,
                deepmg_stride=args.deepmg_stride,
            )
            for r in rows:
                print(f"{r['method']}: correctness={r['correctness']}, coverage={r['coverage']}, f1={r['f1']} (pred_len={r['pred_len_m']} m, gt_len={r['gt_len_m']} m)")
            all_rows.extend(rows)
        except Exception as e:
            print(f"[WARN] {ds} failed: {e}")

    out_csv = write_results(all_rows)
    print(f"\nSummary written: {out_csv}")


if __name__ == "__main__":
    main()
