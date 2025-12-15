import os
import sys
import json
import numpy as np

# Robust path setup so local packages are importable when needed
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(FILE_DIR, '..'))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import the pickle trajectory loader
try:
    from geometry_translation.pickle_data_loader import load_pickle_data
except Exception:
    # Handle script execution directly
    sys.path.append(os.path.join(ROOT_DIR, 'geometry_translation'))
    from pickle_data_loader import load_pickle_data


def lonlat_to_ij(lon, lat, min_lon, max_lon, min_lat, max_lat, nrows, ncols):
    # Map lon to column j [0, ncols-1]
    if max_lon == min_lon or max_lat == min_lat:
        return None
    j = int((lon - min_lon) / (max_lon - min_lon) * (ncols - 1))
    # Map lat to row i with top= max_lat, bottom= min_lat
    i = int((max_lat - lat) / (max_lat - min_lat) * (nrows - 1))
    if i < 0 or i >= nrows or j < 0 or j >= ncols:
        return None
    return i, j


def bresenham_line(i0, j0, i1, j1):
    di = abs(i1 - i0)
    dj = abs(j1 - j0)
    si = 1 if i0 < i1 else -1
    sj = 1 if j0 < j1 else -1
    err = di - dj
    i, j = i0, j0
    pts = []
    while True:
        pts.append((i, j))
        if i == i1 and j == j1:
            break
        e2 = 2 * err
        if e2 > -dj:
            err -= dj
            i += si
        if e2 < di:
            err += di
            j += sj
    return pts


def morphological_skeleton(img):
    """Return skeleton using OpenCV morphology if available, else try skimage, else return input."""
    # Try OpenCV-based skeletonization
    try:
        import cv2
        img8 = (img > 0).astype(np.uint8) * 255
        skel = np.zeros(img8.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        done = False
        while True:
            eroded = cv2.erode(img8, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img8, temp)
            skel = cv2.bitwise_or(skel, temp)
            img8 = eroded.copy()
            if cv2.countNonZero(img8) == 0:
                break
        return (skel > 0).astype(np.uint8) * 255
    except Exception:
        pass
    # Try scikit-image
    try:
        from skimage.morphology import skeletonize
        skel = skeletonize(img > 0)
        return (skel.astype(np.uint8)) * 255
    except Exception:
        return (img > 0).astype(np.uint8) * 255


def generate_skeleton(conf_path, results_path):
    with open(conf_path, 'r') as f:
        conf = json.load(f)
    ds = conf['dataset']
    pickle_dir = ds['pickle_traj_dir']
    min_lon, max_lon = ds['min_lon'], ds['max_lon']
    min_lat, max_lat = ds['min_lat'], ds['max_lat']
    nrows, ncols = ds['nb_rows'], ds['nb_cols']

    os.makedirs(results_path, exist_ok=True)

    print('Loading trajectories from', pickle_dir)
    trajs = load_pickle_data(pickle_dir)
    print(f'Loaded {len(trajs)} trajectories')

    accum = np.zeros((nrows, ncols), dtype=np.uint32)

    for t in trajs:
        if not isinstance(t, np.ndarray) or t.ndim != 2 or t.shape[1] < 2 or t.shape[0] < 2:
            continue
        # Expect (lon, lat)
        for k in range(t.shape[0] - 1):
            lon0, lat0 = float(t[k, 0]), float(t[k, 1])
            lon1, lat1 = float(t[k + 1, 0]), float(t[k + 1, 1])
            p0 = lonlat_to_ij(lon0, lat0, min_lon, max_lon, min_lat, max_lat, nrows, ncols)
            p1 = lonlat_to_ij(lon1, lat1, min_lon, max_lon, min_lat, max_lat, nrows, ncols)
            if p0 is None or p1 is None:
                continue
            for i, j in bresenham_line(p0[0], p0[1], p1[0], p1[1]):
                accum[i, j] += 1

    # Normalize to 8-bit
    img = (accum > 0).astype(np.uint8) * 255
    thinned = morphological_skeleton(img)

    # Always write PGM without extra deps
    def save_pgm(path, array_uint8):
        h, w = array_uint8.shape
        with open(path, 'wb') as f:
            header = f"P5\n{w} {h}\n255\n".encode('ascii')
            f.write(header)
            f.write(array_uint8.tobytes(order='C'))

    pgm_path = os.path.join(results_path, 'pred_thinned.pgm')
    save_pgm(os.path.join(results_path, 'pred.pgm'), img)
    save_pgm(pgm_path, thinned)

    # Best-effort PNG if libs exist
    try:
        import cv2
        cv2.imwrite(os.path.join(results_path, 'pred.png'), img)
        cv2.imwrite(os.path.join(results_path, 'pred_thinned.png'), thinned)
    except Exception:
        try:
            import imageio.v2 as imageio
            imageio.imwrite(os.path.join(results_path, 'pred.png'), img)
            imageio.imwrite(os.path.join(results_path, 'pred_thinned.png'), thinned)
        except Exception:
            pass

    print('Wrote', pgm_path)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python generate_skeleton_from_pickle.py <conf_path> <results_path>')
        sys.exit(1)
    generate_skeleton(sys.argv[1], sys.argv[2])
