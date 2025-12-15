#!/usr/bin/env python3
"""
Convert DeepMG Phase 4 final_rn.json (nodes/edges) to GeoJSON LineStrings.

- Input JSON format (example):
  {
    "nodes": [[lon, lat], ...],
    "edges": [
      {"u": [lon, lat], "v": [lon, lat], "eid": int, "type": "pred"|..., "coords": [[lon, lat], ...]},
      ...
    ]
  }

- Output GeoJSON: FeatureCollection of LineString features (coordinates in [lon, lat]).

Usage:
  python EvalBaseline/runners/export_final_rn_to_geojson.py \
    --input Baselines/DeepMG/output/pickle_run/final_rn/final_rn.json \
    --output EvalBaseline/output/deepmg/intersection/final_rn_centerlines.geojson
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _read_json(p: Path) -> Dict[str, Any]:
    with open(p, "r") as f:
        return json.load(f)


def _clean_coords(coords: List) -> List[List[float]]:
    """Ensure coords are [lon, lat] floats and drop consecutive duplicates.
    Returns at least 2 points or empty list.
    """
    out: List[List[float]] = []
    for pt in coords or []:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        try:
            lon = float(pt[0])
            lat = float(pt[1])
        except Exception:
            continue
        if not out or (lon != out[-1][0] or lat != out[-1][1]):
            out.append([lon, lat])
    return out if len(out) >= 2 else []


def convert_final_rn_to_geojson(final_rn_path: Path) -> Dict[str, Any]:
    data = _read_json(final_rn_path)
    edges = data.get("edges", []) if isinstance(data, dict) else []

    features: List[Dict[str, Any]] = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        coords = _clean_coords(e.get("coords", []))
        if not coords:
            # Fallback to endpoints u/v
            u = _clean_coords([e.get("u", [])])
            v = _clean_coords([e.get("v", [])])
            if u and v:
                coords = [u[0], v[0]]
            else:
                continue
        props = {}
        if "eid" in e:
            props["eid"] = e.get("eid")
        if "type" in e:
            props["type"] = e.get("type")
        features.append({
            "type": "Feature",
            "properties": props,
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
        })

    fc = {
        "type": "FeatureCollection",
        "name": "deepmg_final_rn_centerlines",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }
    return fc


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert DeepMG final_rn.json to GeoJSON LineStrings")
    ap.add_argument("--input", required=True, help="Path to final_rn.json")
    ap.add_argument("--output", required=True, help="Path to write GeoJSON")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fc = convert_final_rn_to_geojson(in_path)
    with open(out_path, "w") as f:
        json.dump(fc, f)
    print(f"Wrote {len(fc.get('features', []))} LineStrings to {out_path}")


if __name__ == "__main__":
    main()
