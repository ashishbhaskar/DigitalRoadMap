#!/usr/bin/env python3
"""
Build lane-centerline ground truth from OpenStreetMap for the polys datasets.

For each dataset (intersection, curved, merge):
- Read AOI bbox from polys/shapefile/<dataset>/*.shp (WGS84)
- Query Overpass API for highway ways within the bbox
- Infer lane counts and lane widths from OSM tags with robust fallbacks
- Generate per-lane centerlines via parallel offsets (in local meters)
- Write GeoJSON to polys/shapefile/lane_gt/<dataset>.geojson

Notes:
- This uses a local equirectangular projection per-way to measure offsets in meters.
- Offsets are symmetric around the carriageway centerline. This is suitable for
  evaluation and manual adjustment in QGIS if needed.
- Dependencies: shapely, pyshp (for reading the bbox from existing shapefiles)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLYS_SHAPE_DIR = PROJECT_ROOT / "polys" / "shapefile"
LANE_GT_DIR = POLYS_SHAPE_DIR / "lane_gt"
CACHE_DIR = PROJECT_ROOT / "EvalBaseline" / "work" / "osm_cache"

# Datasets
DATASETS = ["intersection", "curved", "merge"]
DATASET_TO_SHP_DIR = {"merge": "merged", "intersection": "intersection", "curved": "curved"}

# Highway filters (motor-vehicle roads)
# Include ramp/link classes so merge-in/out ramps are captured
ALLOWED_HIGHWAYS = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "service",
    # ramp/link variants
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}
EXCLUDE_HIGHWAYS = {"footway", "cycleway", "path", "track", "pedestrian", "construction"}

# Default lane widths (meters) by highway class (Australia urban typical)
DEFAULT_LANE_WIDTH = {
    "motorway": 3.6,
    "trunk": 3.5,
    "primary": 3.4,
    "secondary": 3.3,
    "tertiary": 3.2,
    "unclassified": 3.0,
    "residential": 3.0,
    "service": 2.9,
    # link classes inherit their parent widths
    "motorway_link": 3.6,
    "trunk_link": 3.5,
    "primary_link": 3.4,
    "secondary_link": 3.3,
    "tertiary_link": 3.2,
}

# Overpass API endpoint
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


# ---------- Utilities ----------

def read_bbox_for_dataset(dataset: str) -> Tuple[float, float, float, float]:
    """Return (min_lon, min_lat, max_lon, max_lat) from shapefile bbox."""
    try:
        import shapefile  # pyshp
    except Exception as e:
        raise ImportError("Missing dependency: pyshp. Install with 'venv/bin/pip install pyshp'.") from e
    shp_dir = POLYS_SHAPE_DIR / DATASET_TO_SHP_DIR.get(dataset, dataset)
    shp_files = sorted(shp_dir.glob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(f"No .shp found under {shp_dir}")
    # Use the first shapefile's bbox
    r = shapefile.Reader(str(shp_files[0]))
    minx, miny, maxx, maxy = r.bbox  # lon/lat in degrees
    # Expand a touch (~25m) to ensure complete coverage
    lat0 = (miny + maxy) / 2.0
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * __import__('math').cos(__import__('math').radians(lat0))
    dx = 25.0 / max(m_per_deg_lon, 1e-9)
    dy = 25.0 / m_per_deg_lat
    return minx - dx, miny - dy, maxx + dx, maxy + dy


def fetch_overpass(bbox: Tuple[float, float, float, float], cache_path: Path) -> dict:
    """Query Overpass API for highway ways within bbox and return JSON. Cache if provided."""
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except Exception:
            pass
    south, west, north, east = bbox[1], bbox[0], bbox[3], bbox[2]
    query = f"""
    [out:json][timeout:60];
    (
      way[highway]({south},{west},{north},{east});
    );
    (._;>;);
    out body;
    """
    # Use urllib to avoid extra deps
    import urllib.request
    import urllib.parse
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    req = urllib.request.Request(OVERPASS_URL, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    with urllib.request.urlopen(req, timeout=120) as resp:
        txt = resp.read().decode("utf-8")
        obj = json.loads(txt)
    # Cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(obj))
    # Be kind to Overpass
    time.sleep(1.0)
    return obj


@dataclass
class Way:
    way_id: int
    highway: str
    coords_lonlat: List[Tuple[float, float]]
    tags: Dict[str, str]


def parse_osm_ways(osm: dict) -> List[Way]:
    elements = osm.get("elements", [])
    nodes: Dict[int, Tuple[float, float]] = {}
    ways_raw: List[dict] = []
    for el in elements:
        if el.get("type") == "node":
            nodes[el["id"]] = (float(el.get("lon")), float(el.get("lat")))
        elif el.get("type") == "way":
            ways_raw.append(el)
    ways: List[Way] = []
    for w in ways_raw:
        tags = {k: str(v) for k, v in (w.get("tags") or {}).items()}
        hw = tags.get("highway")
        if not hw:
            continue
        if hw in EXCLUDE_HIGHWAYS:
            continue
        if hw not in ALLOWED_HIGHWAYS:
            # Skip other minor/non-motorway ways
            continue
        node_ids = w.get("nodes") or []
        coords: List[Tuple[float, float]] = []
        missing = False
        for nid in node_ids:
            if nid not in nodes:
                missing = True
                break
            coords.append(nodes[nid])  # (lon, lat)
        if missing or len(coords) < 2:
            continue
        ways.append(Way(way_id=int(w["id"]), highway=hw, coords_lonlat=coords, tags=tags))
    return ways


# Local equirectangular projection for small AOIs
@dataclass
class LocalProjector:
    lon0: float
    lat0: float
    m_per_deg_lon: float
    m_per_deg_lat: float

    @staticmethod
    def from_points(lonlat: List[Tuple[float, float]]) -> "LocalProjector":
        if lonlat:
            lons = [p[0] for p in lonlat]
            lats = [p[1] for p in lonlat]
            lon0 = sum(lons) / len(lons)
            lat0 = sum(lats) / len(lats)
        else:
            lon0 = 0.0
            lat0 = 0.0
        import math
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
        return LocalProjector(lon0, lat0, m_per_deg_lon, m_per_deg_lat)

    def to_xy(self, lon: float, lat: float) -> Tuple[float, float]:
        x = (lon - self.lon0) * self.m_per_deg_lon
        y = (lat - self.lat0) * self.m_per_deg_lat
        return x, y

    def to_lonlat(self, x: float, y: float) -> Tuple[float, float]:
        lon = x / self.m_per_deg_lon + self.lon0
        lat = y / self.m_per_deg_lat + self.lat0
        return lon, lat


def _parse_numeric(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        # keep only leading numeric part
        import re
        m = re.search(r"[-+]?[0-9]*\.?[0-9]+", str(value))
        if not m:
            return None
        return float(m.group(0))
    except Exception:
        return None


def infer_lane_counts(tags: Dict[str, str]) -> Tuple[int, int, int, bool]:
    """Return (lanes_forward, lanes_backward, lanes_total, oneway)."""
    oneway = tags.get("oneway") in {"yes", "1", "true"}
    lf = tags.get("lanes:forward")
    lb = tags.get("lanes:backward")
    lt = tags.get("lanes")
    lanes_f = int(_parse_numeric(lf) or 0)
    lanes_b = int(_parse_numeric(lb) or 0)
    lanes_t = int(_parse_numeric(lt) or 0)
    if lanes_f == 0 and lanes_b == 0 and lanes_t > 0:
        if oneway:
            lanes_f = lanes_t
        else:
            # split evenly; if odd, put extra in forward
            lanes_f = (lanes_t + 1) // 2
            lanes_b = lanes_t - lanes_f
    if lanes_f == 0 and lanes_b == 0 and lanes_t == 0:
        # default heuristic if missing completely
        # assume 2 lanes bidirectional for most non-motorway; 4 for motorway
        if tags.get("highway") == "motorway":
            lanes_t = 4
        else:
            lanes_t = 2
        if oneway:
            lanes_f = lanes_t
        else:
            lanes_f = lanes_t // 2
            lanes_b = lanes_t - lanes_f
    if oneway:
        lanes_b = 0
    # Recompute total
    lanes_t = lanes_f + lanes_b
    return lanes_f, lanes_b, lanes_t, oneway


def infer_lane_width_m(tags: Dict[str, str], highway: str, lanes_total: int) -> float:
    # Priority: lanes:width:* or lanes:width or width/lanes
    # lanes:width may be a single value; width may be total carriageway width
    for key in ("lanes:width", "width:lanes"):
        w = _parse_numeric(tags.get(key))
        if w and 2.0 <= w <= 6.0:
            return float(w)
    # total width divided by lanes
    total_w = _parse_numeric(tags.get("width"))
    if total_w and lanes_total > 0:
        lane_w = total_w / lanes_total
        if 2.0 <= lane_w <= 6.0:
            return float(lane_w)
    # highway-based default
    return DEFAULT_LANE_WIDTH.get(highway, 3.2)


def line_parallel_offsets(line_xy, distances: List[float]) -> List:
    """Return list of offset lines for each distance in meters. 0 means original line.
    Handles shapely 1.x/2.x differences.
    """
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import linemerge
    out = []
    for d in distances:
        if abs(d) < 1e-9:
            out.append(line_xy)
            continue
        side = "left" if d > 0 else "right"
        mag = abs(d)
        # Try LineString.parallel_offset first
        try:
            offs = line_xy.parallel_offset(mag, side, join_style=2, mitre_limit=2.0)
        except Exception:
            # Shapely 2: use offset_curve if available
            try:
                from shapely import offset_curve  # type: ignore
                offs = offset_curve(line_xy, mag if side == "left" else -mag, join_style=2)
            except Exception:
                continue
        if isinstance(offs, LineString):
            out.append(offs)
        elif isinstance(offs, MultiLineString):
            try:
                merged = linemerge(offs)
                if isinstance(merged, LineString):
                    out.append(merged)
                elif isinstance(merged, MultiLineString) and len(merged.geoms) > 0:
                    out.append(max(merged.geoms, key=lambda g: g.length))
            except Exception:
                # pick the longest part
                if len(offs.geoms) > 0:
                    out.append(max(offs.geoms, key=lambda g: g.length))
        else:
            # Unsupported
            continue
    return out


def per_lane_offsets(lanes_total: int, lane_width: float) -> List[float]:
    """Return symmetric offsets (meters) from the carriageway centerline for each lane center.
    Odd N: [0, ±w, ±2w, ...]
    Even N: [±w/2, ±3w/2, ...]
    """
    if lanes_total <= 0:
        return []
    offs: List[float] = []
    if lanes_total % 2 == 1:
        # include center
        offs.append(0.0)
        k = (lanes_total - 1) // 2
        for i in range(1, k + 1):
            offs.extend([i * lane_width, -i * lane_width])
    else:
        k = lanes_total // 2
        for i in range(k):
            d = (i + 0.5) * lane_width
            offs.extend([d, -d])
    return offs


def densify_line(line, max_seg_m: float = 8.0):
    """Return a densified LineString with segments no longer than max_seg_m."""
    from shapely.geometry import LineString
    try:
        import numpy as np
    except Exception:
        return line
    if line.length <= max_seg_m:
        return line
    # Sample by cumulative distance
    num = max(2, int(line.length / max_seg_m) + 1)
    distances = np.linspace(0.0, line.length, num)
    pts = [line.interpolate(d) for d in distances]
    return LineString([(p.x, p.y) for p in pts])


def ways_to_lane_geojson(ways: List[Way]) -> dict:
    from shapely.geometry import LineString
    feats = []
    for w in ways:
        # Local projection
        proj = LocalProjector.from_points(w.coords_lonlat)
        xy_coords = [proj.to_xy(lon, lat) for lon, lat in w.coords_lonlat]
        line_xy = LineString(xy_coords)
        if len(xy_coords) < 2 or line_xy.length < 1e-3:
            continue
        # Densify a bit for better offset quality
        line_xy = densify_line(line_xy, max_seg_m=6.0)
        # Lanes and width
        lanes_f, lanes_b, lanes_t, oneway = infer_lane_counts(w.tags)
        lane_w = infer_lane_width_m(w.tags, w.highway, lanes_t if lanes_t > 0 else 2)
        offsets = per_lane_offsets(lanes_t, lane_w)
        if not offsets:
            continue
        offset_lines = line_parallel_offsets(line_xy, offsets)
        for idx, ol in enumerate(offset_lines):
            # Convert back to lon/lat
            coords_lonlat = [proj.to_lonlat(x, y) for x, y in ol.coords]
            feats.append({
                "type": "Feature",
                "properties": {
                    "way_id": w.way_id,
                    "highway": w.highway,
                    "lanes_total": lanes_t,
                    "lanes_forward": lanes_f,
                    "lanes_backward": lanes_b,
                    "oneway": oneway,
                    "lane_index": idx,
                    "lane_width_m": round(lane_w, 2),
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(lon), float(lat)] for lon, lat in coords_lonlat],
                },
            })
    return {
        "type": "FeatureCollection",
        "features": feats,
    }


def build_for_dataset(dataset: str, overwrite: bool = False) -> Path:
    bbox = read_bbox_for_dataset(dataset)
    cache_path = CACHE_DIR / f"overpass_{dataset}.json"
    osm = fetch_overpass(bbox, cache_path)
    ways = parse_osm_ways(osm)
    fc = ways_to_lane_geojson(ways)
    out_dir = LANE_GT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}.geojson"
    if out_path.exists() and not overwrite:
        # Write to suffixed file to avoid clobbering
        i = 1
        suffixed = out_dir / f"{dataset}_{i}.geojson"
        while suffixed.exists():
            i += 1
            suffixed = out_dir / f"{dataset}_{i}.geojson"
        out_path = suffixed
    out_path.write_text(json.dumps(fc))
    print(f"Wrote {len(fc.get('features', []))} lane centerlines to: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Build lane-centerline GT from OSM for polys datasets")
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    targets = DATASETS if args.dataset == "all" else [args.dataset]
    for ds in targets:
        try:
            print(f"\n=== Building OSM lane GT for {ds} ===")
            build_for_dataset(ds, overwrite=args.overwrite)
        except Exception as e:
            print(f"[WARN] {ds} failed: {e}")


if __name__ == "__main__":
    main()
