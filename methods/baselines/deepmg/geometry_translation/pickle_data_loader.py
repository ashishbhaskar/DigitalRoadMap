import os
import pickle
import numpy as np


def _convert_item_to_xy_arrays(item):
    """
    Convert a single item into a list of Nx2 float arrays (lon, lat).
    Supports:
    - numpy arrays with shape (N, >=2)
    - list/tuple of pairs
    - flattened coordinate lists of even length (reshaped to (-1, 2))
    - shapely LineString/MultiLineString via duck-typing (coords/geoms)
    Returns empty list if conversion is not possible.
    """
    arrays = []
    # Shapely duck-typing: LineString/MultiLineString
    try:
        geom_type = getattr(item, 'geom_type', None)
        if geom_type == 'LineString':
            coords = np.array(list(item.coords), dtype=float)
            if coords.ndim == 2 and coords.shape[1] >= 2:
                arrays.append(coords[:, :2])
            return arrays
        if geom_type == 'MultiLineString':
            geoms = getattr(item, 'geoms', [])
            for g in geoms:
                coords = np.array(list(g.coords), dtype=float)
                if coords.ndim == 2 and coords.shape[1] >= 2:
                    arrays.append(coords[:, :2])
            return arrays
    except Exception:
        # Fallback to other conversions below
        pass

    # Numpy array
    if isinstance(item, np.ndarray):
        arr = item
        if arr.ndim == 2 and arr.shape[1] >= 2:
            try:
                arrays.append(arr[:, :2].astype(float))
            except Exception:
                return []
            return arrays
        if arr.ndim == 1 and arr.size % 2 == 0 and arr.size > 0:
            try:
                arr2 = arr.astype(float).reshape(-1, 2)
                arrays.append(arr2[:, :2])
            except Exception:
                return []
            return arrays
        return []

    # List/tuple
    if isinstance(item, (list, tuple)):
        try:
            arr = np.array(item, dtype=float)
        except Exception:
            # Try flattened fallback
            try:
                flat = np.array(item)
                if flat.ndim == 1 and flat.size % 2 == 0 and flat.size > 0:
                    flat = flat.astype(float).reshape(-1, 2)
                    arrays.append(flat[:, :2])
                    return arrays
            except Exception:
                return []
            return []
        if arr.ndim == 2 and arr.shape[1] >= 2:
            arrays.append(arr[:, :2])
            return arrays
        if arr.ndim == 1 and arr.size % 2 == 0 and arr.size > 0:
            arr2 = arr.reshape(-1, 2)
            arrays.append(arr2[:, :2])
            return arrays
        return []

    # Not convertible
    return []


def load_pickle_data(directory_path):
    """
    Loads trajectory data from a directory of pickle files and returns
    a flat list of trajectories as Nx2 float arrays (lon, lat).
    """
    trajectories = []
    for root, _, files in os.walk(directory_path):
        for file in files:
            if file.endswith('.pkl') or file.endswith('.pickle'):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)
                    # Normalize to iterable of items
                    if isinstance(data, list):
                        items = data
                    elif isinstance(data, dict):
                        items = list(data.values())
                    else:
                        items = [data]
                    for it in items:
                        arrays = _convert_item_to_xy_arrays(it)
                        for arr in arrays:
                            # Keep only arrays with at least 2 points
                            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[0] >= 2:
                                trajectories.append(arr.astype(float))
                except Exception as e:
                    print(f"Error reading pickle file {file_path}: {e}")
    return trajectories
