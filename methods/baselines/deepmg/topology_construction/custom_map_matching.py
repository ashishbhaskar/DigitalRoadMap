import os
import pickle
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tptk.map_matching.hmm.hmm_map_matcher import TIHMMMapMatcher
from tptk.common.trajectory import parse_traj_file, STPoint, Trajectory
from tptk.common.path import store_path_file
from tptk.common.road_network import load_rn_shp
from .pickle_loader import read_pickle_trajectories
from .topo_utils import norm_traj

class CustomMapMatching:
    def __init__(self, rn_path, alpha):
        self.rn_path = rn_path
        self.alpha = alpha
        self._rn = None  # lazy-loaded directed RN with weights

    def _load_rn(self):
        if self._rn is not None:
            return self._rn
        rn = load_rn_shp(self.rn_path, is_directed=True)
        # set routing weights
        for u, v, data in rn.edges(data=True):
            if data.get('type') == 'virtual':
                data['weight'] = data['length'] * self.alpha
            else:
                data['weight'] = data['length']
        self._rn = rn
        return rn

    def execute(self, filename, traj_path, mm_result_path):
        rn = self._load_rn()
        map_matcher = TIHMMMapMatcher(rn, routing_weight='weight')
        traj_list = parse_traj_file(os.path.join(traj_path, filename))
        all_paths = []
        for traj in traj_list:
            paths = map_matcher.match_to_path(traj)
            all_paths.extend(paths)
        store_path_file(all_paths, os.path.join(mm_result_path, filename))

    # ---- Helpers for pickle dataset matching ----
    @staticmethod
    def _to_xy_arrays(item: Any) -> List[np.ndarray]:
        """Convert a pickle item into a list of Nx2 arrays (lon, lat) if possible."""
        arrays: List[np.ndarray] = []
        # Shapely duck-typing
        try:
            geom_type = getattr(item, 'geom_type', None)
            if geom_type == 'LineString':
                coords = np.array(list(item.coords), dtype=float)
                if coords.ndim == 2 and coords.shape[1] >= 2:
                    arrays.append(coords[:, :2])
                return arrays
            if geom_type == 'MultiLineString':
                for g in getattr(item, 'geoms', []):
                    coords = np.array(list(g.coords), dtype=float)
                    if coords.ndim == 2 and coords.shape[1] >= 2:
                        arrays.append(coords[:, :2])
                return arrays
        except Exception:
            pass
        # numpy array
        if isinstance(item, np.ndarray):
            arr = item
            if arr.ndim == 2 and arr.shape[1] >= 2:
                arrays.append(arr[:, :2].astype(float))
                return arrays
            if arr.ndim == 1 and arr.size % 2 == 0 and arr.size > 0:
                arrays.append(arr.astype(float).reshape(-1, 2)[:, :2])
                return arrays
            return []
        # list/tuple
        if isinstance(item, (list, tuple)):
            try:
                arr = np.array(item, dtype=float)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    arrays.append(arr[:, :2])
                    return arrays
                if arr.ndim == 1 and arr.size % 2 == 0 and arr.size > 0:
                    arrays.append(arr.reshape(-1, 2)[:, :2])
                    return arrays
            except Exception:
                # try flattened fallback
                try:
                    flat = np.array(item)
                    if flat.ndim == 1 and flat.size % 2 == 0 and flat.size > 0:
                        flat = flat.astype(float).reshape(-1, 2)
                        arrays.append(flat[:, :2])
                        return arrays
                except Exception:
                    return []
        return []

    @staticmethod
    def _xy_to_latlng(xy: np.ndarray, bounds: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Ensure array is Nx2 in (lat, lng) order. If bounds provided (min_lon,max_lon,min_lat,max_lat),
        use them to guess whether xy is (lon,lat) or (lat,lon). Default assume (lon,lat).
        """
        if xy.shape[1] != 2:
            xy = xy[:, :2]
        # default assume (lon,lat)
        lon_first = True
        if bounds is not None:
            min_lon, max_lon = bounds.get('min_lon'), bounds.get('max_lon')
            min_lat, max_lat = bounds.get('min_lat'), bounds.get('max_lat')
            if None not in (min_lon, max_lon, min_lat, max_lat):
                x0_in_lon = np.mean((xy[:, 0] >= min_lon) & (xy[:, 0] <= max_lon))
                x1_in_lat = np.mean((xy[:, 1] >= min_lat) & (xy[:, 1] <= max_lat))
                score_lonlat = x0_in_lon + x1_in_lat
                x0_in_lat = np.mean((xy[:, 0] >= min_lat) & (xy[:, 0] <= max_lat))
                x1_in_lon = np.mean((xy[:, 1] >= min_lon) & (xy[:, 1] <= max_lon))
                score_latlon = x0_in_lat + x1_in_lon
                lon_first = score_lonlat >= score_latlon
        if lon_first:
            lng = xy[:, 0]
            lat = xy[:, 1]
        else:
            lng = xy[:, 1]
            lat = xy[:, 0]
        return np.stack([lat, lng], axis=1)

    @staticmethod
    def _make_traj(latlng: np.ndarray, traj_id: str = "0") -> Trajectory:
        base = datetime(2020, 1, 1, 0, 0, 0)
        pt_list = [STPoint(lat=float(lat), lng=float(lng), time=base + timedelta(seconds=i))
                   for i, (lat, lng) in enumerate(latlng)]
        return Trajectory(str(traj_id), str(traj_id), pt_list)

    def match_item(self, item: Any, bounds: Optional[Dict[str, float]] = None) -> Optional[Tuple[List[List[int]], List[List[float]]]]:
        """
        Convert an arbitrary pickle trajectory item to a Trajectory, run HMM matching, and
        return (paths_eids, gps_latlng). Returns None if item cannot be processed or produces no path.
        """
        arrays = self._to_xy_arrays(item)
        if not arrays:
            return None
        xy = arrays[0]
        latlng = self._xy_to_latlng(xy, bounds)
        traj = self._make_traj(latlng)
        rn = self._load_rn()
        matcher = TIHMMMapMatcher(rn, routing_weight='weight')
        try:
            paths = matcher.match_to_path(traj)
        except Exception:
            return None
        if not paths:
            return None
        paths_eids: List[List[int]] = []
        for p in paths:
            try:
                eids = [pe.eid for pe in p.path_entities]
            except Exception:
                eids = []
            if eids:
                paths_eids.append(eids)
        if not paths_eids:
            return None
        gps_latlng = latlng.tolist()
        return paths_eids, gps_latlng

def mm_pickle(config):
    """
    Map matching for trajectories from a directory of pickle files.
    """
    print('Map matching with pickle data')
    traj_dir = config['pickle_traj_dir']
    trajs = read_pickle_trajectories(traj_dir)

    work_dir = config['work_dir']
    if not os.path.exists(work_dir):
        os.makedirs(work_dir)

    matched_trajs_path = os.path.join(work_dir, 'matched_trajs.pkl')

    # Keep legacy pickle output for debugging, but attempt real HMM when possible
    results: Dict[str, Dict[str, Any]] = {}
    cmm = CustomMapMatching(config['linked_rn_path'], config.get('alpha', 0.2)) if 'linked_rn_path' in config else None
    bounds = {
        'min_lon': config.get('min_lon', config.get('min_lng')),
        'max_lon': config.get('max_lon', config.get('max_lng')),
        'min_lat': config.get('min_lat'),
        'max_lat': config.get('max_lat'),
    }
    for traj_id, item in trajs.items():
        matched = None
        if cmm is not None:
            matched = cmm.match_item(item, bounds)
        if matched is None:
            # Fallback to normalized dummy path
            try:
                arr = np.array(item)
                normalized_points = norm_traj(arr)
                path_dummy = list(range(len(normalized_points)))
                results[str(traj_id)] = {'path': path_dummy, 'gps': normalized_points.tolist()}
            except Exception:
                continue
        else:
            paths_eids, gps_latlng = matched
            # flatten 'paths' into single 'path' for compatibility, but keep both
            flat = [eid for seq in paths_eids for eid in seq]
            results[str(traj_id)] = {'path': flat, 'paths': paths_eids, 'gps': gps_latlng}

    with open(matched_trajs_path, 'wb') as f:
        pickle.dump(results, f)

    print(f"Saved {len(results)} processed trajectories to {matched_trajs_path}")
