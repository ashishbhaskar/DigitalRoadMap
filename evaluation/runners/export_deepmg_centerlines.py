import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

try:
    from shapely.geometry import LineString, MultiLineString, mapping
    from shapely.ops import unary_union, linemerge
except Exception:  # pragma: no cover
    LineString = None  # type: ignore
    MultiLineString = None  # type: ignore
    mapping = None  # type: ignore
    unary_union = None  # type: ignore
    linemerge = None  # type: ignore

# Allow running as a script directly: python EvalBaseline/runners/export_deepmg_centerlines.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_against_gt import (
    DEEPMG_DATA_DIR,
    DEEPMG_RESULTS_DIR,
    _deepmg_conf_path,
    _deepmg_run_candidates,
    _load_image_array,
)


def _load_deepmg_conf(dataset: str):
    conf_path = _deepmg_conf_path(dataset)
    if not conf_path.exists():
        raise FileNotFoundError(f"DeepMG config not found: {conf_path}")
    with open(conf_path, "r") as f:
        conf = json.load(f)
    ds = conf.get("dataset", {})
    fx = conf.get("feature_extraction", {})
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
    except Exception as e:
        raise RuntimeError(f"DeepMG config missing keys: {conf_path} ({e})")
    return (min_lat, min_lng, max_lat, max_lng, nb_rows, nb_cols, tile_sz, rmin, rmax, cmin, cmax)


def _find_pred_image(dataset: str, run_name: Optional[str]) -> Tuple[Optional[Path], Optional[str]]:
    """Return (image_path, chosen_run_name)."""
    if run_name:
        base = DEEPMG_RESULTS_DIR / run_name / "concat"
        for name in ("pred_thinned.png", "pred_thinned.pgm", "pred.png"):
            p = base / name
            if p.exists():
                return p, run_name
        return None, run_name
    # Auto-select from candidates
    for rn in _deepmg_run_candidates(dataset):
        base = DEEPMG_RESULTS_DIR / rn / "concat"
        for name in ("pred_thinned.png", "pred_thinned.pgm", "pred.png"):
            p = base / name
            if p.exists():
                return p, rn
    return None, None


def _vectorize_to_lonlat(dataset: str, img_path: Path, stride: int = 2) -> List[LineString]:
    import numpy as np  # type: ignore

    (
        min_lat, min_lng, max_lat, max_lng,
        nb_rows, nb_cols, tile_sz,
        rmin, rmax, cmin, cmax,
    ) = _load_deepmg_conf(dataset)

    arr, width, height = _load_image_array(img_path)
    if arr is None or width is None or height is None:
        raise RuntimeError(f"Failed to load image: {img_path}")

    # Binarize skeleton
    bin_arr = (arr > 0).astype(np.uint8)
    h, w = bin_arr.shape

    # Mapping parameters
    lat_span = max_lat - min_lat
    lon_span = max_lng - min_lng
    total_h_px = nb_rows * tile_sz
    total_w_px = nb_cols * tile_sz
    row_offset = rmin * tile_sz
    col_offset = cmin * tile_sz

    def px_to_lonlat(x_local: int, y_local: int) -> Tuple[float, float]:
        r_global = row_offset + y_local
        c_global = col_offset + x_local
        lat = max_lat - ((r_global + 0.5) / float(total_h_px)) * lat_span
        lon = min_lng + ((c_global + 0.5) / float(total_w_px)) * lon_span
        return lon, lat

    lines: List[LineString] = []
    stride = max(1, int(stride))

    # Horizontal
    yx = np.where((bin_arr[:, :-1] & bin_arr[:, 1:]) > 0)
    if yx[0].size:
        m = ((yx[0] % stride) == 0) & ((yx[1] % stride) == 0)
        ys = yx[0][m]; xs = yx[1][m]
    else:
        ys = xs = []
    for y, x in zip(ys, xs):
        lon1, lat1 = px_to_lonlat(x, y)
        lon2, lat2 = px_to_lonlat(x + 1, y)
        if (lon1, lat1) != (lon2, lat2):
            lines.append(LineString([(lon1, lat1), (lon2, lat2)]))

    # Vertical
    yx = np.where((bin_arr[:-1, :] & bin_arr[1:, :]) > 0)
    if yx[0].size:
        m = ((yx[0] % stride) == 0) & ((yx[1] % stride) == 0)
        ys = yx[0][m]; xs = yx[1][m]
    else:
        ys = xs = []
    for y, x in zip(ys, xs):
        lon1, lat1 = px_to_lonlat(x, y)
        lon2, lat2 = px_to_lonlat(x, y + 1)
        if (lon1, lat1) != (lon2, lat2):
            lines.append(LineString([(lon1, lat1), (lon2, lat2)]))

    # Diagonal down-right
    yx = np.where((bin_arr[:-1, :-1] & bin_arr[1:, 1:]) > 0)
    if yx[0].size:
        m = ((yx[0] % stride) == 0) & ((yx[1] % stride) == 0)
        ys = yx[0][m]; xs = yx[1][m]
    else:
        ys = xs = []
    for y, x in zip(ys, xs):
        lon1, lat1 = px_to_lonlat(x, y)
        lon2, lat2 = px_to_lonlat(x + 1, y + 1)
        if (lon1, lat1) != (lon2, lat2):
            lines.append(LineString([(lon1, lat1), (lon2, lat2)]))

    # Diagonal up-right
    yx = np.where((bin_arr[1:, :-1] & bin_arr[:-1, 1:]) > 0)
    if yx[0].size:
        m = (((yx[0] + 1) % stride) == 0) & ((yx[1] % stride) == 0)
        ys = yx[0][m]; xs = yx[1][m]
    else:
        ys = xs = []
    for y, x in zip(ys, xs):
        lon1, lat1 = px_to_lonlat(x, y + 1)
        lon2, lat2 = px_to_lonlat(x + 1, y)
        if (lon1, lat1) != (lon2, lat2):
            lines.append(LineString([(lon1, lat1), (lon2, lat2)]))

    return lines


def _merge_lines(lines: List[LineString]) -> List[LineString]:
    if not lines:
        return []
    try:
        ml = MultiLineString([ls for ls in lines if ls.length > 0])
        merged = linemerge(unary_union(ml))
        if isinstance(merged, LineString):
            return [merged]
        elif isinstance(merged, MultiLineString):
            return list(merged.geoms)
        else:
            return list(ml.geoms)
    except Exception:
        return lines


def _save_geojson(lines: List[LineString], out_path: Path, properties: Optional[dict] = None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features = []
    for ls in lines:
        if ls.length <= 0:
            continue
        feat = {
            "type": "Feature",
            "geometry": mapping(ls),
            "properties": properties or {},
        }
        features.append(feat)
    fc = {"type": "FeatureCollection", "features": features}
    with open(out_path, "w") as f:
        json.dump(fc, f)


def main():
    parser = argparse.ArgumentParser(description="Export DeepMG vectorized centerlines to lon/lat GeoJSON.")
    parser.add_argument("--dataset", default="intersection", choices=["intersection", "curved", "merge"], help="Dataset name")
    parser.add_argument("--run", default=None, help="Specific DeepMG run name (under Baselines/DeepMG/geometry_translation/results)")
    parser.add_argument("--out", default=None, help="Output GeoJSON path; default: EvalBaseline/output/deepmg/<dataset>/centerlines.geojson")
    parser.add_argument("--stride", type=int, default=2, help="Subsampling stride for segment decimation (>=1)")
    parser.add_argument("--merge", action="store_true", help="Merge micro-segments into longer polylines")
    args = parser.parse_args()

    dataset = args.dataset
    out_path = Path(args.out) if args.out else (PROJECT_ROOT / "EvalBaseline" / "output" / "deepmg" / dataset / "centerlines.geojson")

    img_path, chosen_run = _find_pred_image(dataset, args.run)
    if img_path is None:
        raise FileNotFoundError(
            f"DeepMG prediction not found. Tried run='{args.run}' and candidates={_deepmg_run_candidates(dataset)}"
        )

    print(f"Using dataset={dataset}, run={chosen_run}, image={img_path}")
    lines = _vectorize_to_lonlat(dataset, img_path, stride=max(1, int(args.stride)))
    print(f"Vectorized segments: {len(lines)}")

    if args.merge:
        merged = _merge_lines(lines)
        print(f"Merged polylines: {len(merged)} (from {len(lines)})")
        lines_to_save = merged
    else:
        lines_to_save = lines

    props = {"source": "DeepMG", "dataset": dataset, "run": chosen_run, "stride": int(args.stride)}
    _save_geojson(lines_to_save, out_path, properties=props)
    print(f"Saved GeoJSON: {out_path}")


if __name__ == "__main__":
    main()
