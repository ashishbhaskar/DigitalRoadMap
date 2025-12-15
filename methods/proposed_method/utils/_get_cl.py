from itertools import combinations

import numpy as np
from similaritymeasures import frechet_dist
from tqdm.contrib.concurrent import process_map
from tqdm import tqdm


def find_intersection(A, B, C):
    x, y = A
    x1, y1 = B
    x2, y2 = C

    if x2 - x1 != 0:
        m_bc = (y2 - y1) / (x2 - x1)
    else:
        m_bc = float('inf')

    if m_bc != 0:
        m_perpendicular = -1 / m_bc
    else:
        m_perpendicular = float('inf')
    if m_bc == float('inf'):
        x_intersect = x1
        y_intersect = y
    elif m_bc == 0:
        x_intersect = x
        y_intersect = y1
    else:
        x_intersect = (m_bc * x1 - m_perpendicular * x + y - y1) / (m_bc - m_perpendicular)
        y_intersect = m_bc * (x_intersect - x1) + y1

    return (x_intersect, y_intersect)


def segment_distance(coords):
    return np.sum(np.sqrt(np.sum(np.diff(np.array(coords), axis=0) ** 2, axis=1)))


def find_projection(l2, p1):
    idx = find_closest_point(l2, p1[0], p1[1])
    if idx == len(l2) - 1:
        b, c = l2[idx], l2[idx - 1]
        int1 = find_intersection(p1, b, c)
        return int1
    else:
        b1, c1 = l2[idx], l2[idx + 1]
        b2, c2 = l2[idx], l2[idx - 1]
        int1 = find_intersection(p1, b1, c1)
        int2 = find_intersection(p1, b2, c2)
        dist1 = np.linalg.norm(p1 - int1)
        dist2 = np.linalg.norm(p1 - int2)
        if dist1 >= dist2:
            return int2
        else:
            return int1


def find_mid_line(l1, l2):
    if segment_distance(l1) <= segment_distance(l2):
        mid = []
        for p in l1:
            int_point = find_projection(l2, p)
            mid.append((p + int_point) / 2)
    else:
        mid = []
        for p in l2:
            int_point = find_projection(l1, p)
            mid.append((p + int_point) / 2)
    return mid


def find_closest_point(T, x, y):
    T = np.array(T)
    distances = (T[:, 0] - x) ** 2 + (T[:, 1] - y) ** 2
    closest_index = np.argmin(distances)
    return closest_index

def calculate_cl(l1x_, l2x_):
    l1_start, l1_end, l2_start, l2_end = l1x_[0], l1x_[-1], l2x_[0], l2x_[-1]

    # Find closest points between trajectories
    l2r_start = find_closest_point(l2x_, l1_start[0], l1_start[1])
    r2l_start = find_closest_point(l1x_, l2_start[0], l2_start[1])
    l2r_end = find_closest_point(l2x_, l1_end[0], l1_end[1])
    r2l_end = find_closest_point(l1x_, l2_end[0], l2_end[1])

    # Extract the overlapping (middle) segments
    mid_segmentl1 = l1x_[r2l_start:r2l_end]
    mid_segmentl2 = l2x_[l2r_start:l2r_end]
    # Check for too short segments
    if len(mid_segmentl1) < 2 or len(mid_segmentl2) < 2:
        return -1

    mid = find_mid_line(mid_segmentl1, mid_segmentl2)
    if len(mid) == 0:
        return -1
    # Compute the average mid-segment
    # mid = (mid_segmentl1 + mid_segmentl2) / 2

    # Construct head and tail segments correctly
    # Head segment: take parts before the overlapping region from each trajectory
    head = l1x_[:r2l_start] if segment_distance(l1x_[:r2l_start]) > segment_distance(l2x_[:l2r_start]) else l2x_[
                                                                                                            :l2r_start]
    tail = l1x_[r2l_end:] if segment_distance(l1x_[r2l_end:]) > segment_distance(l2x_[l2r_end:]) else l2x_[l2r_end:]

    new_l = np.vstack([head, mid, tail])

    return new_l


def get_centerline_estimate(input_items, test_set):
    in_cl = sorted(test_set, key=lambda x: segment_distance(x), reverse=True)[0]
    for inp in tqdm(input_items, desc='Computing CenterLines'):
        a, b = inp
        l1x, l2x = test_set[a], test_set[b]
        mid_l = calculate_cl(l1x, l2x)
        if isinstance(mid_l, int):
            continue
        new_cl = calculate_cl(in_cl, mid_l)
        if isinstance(new_cl, int):
            continue
        else:
            in_cl = new_cl
    # in_cl = savgol_filter(in_cl, polyorder=1, window_length=10, mode='nearest', axis=0)
    return in_cl

def get_fr_dist(inp):
    (i, j), c1, c2 = inp
    return {(i, j): frechet_dist(c1, c2)}
def get_centerline(trajectory):
    inp_ = list(combinations(range(len(trajectory)), 2))
    inps = [(x, trajectory[x[0]], trajectory[x[1]]) for x in inp_]
    r = process_map(get_fr_dist, inps, chunksize=1, desc='Computing FR Distance')
    r = {k: v for x in r for k, v in x.items()}
    inps_list_ = sorted(r, key=lambda x: r[x], reverse=True)
    visited = []
    new_l = []
    for j in inps_list_:
        a, b = j
        if a in visited or b in visited:
            continue
        else:
            visited.append(a)
            visited.append(b)
        new_l.append(j)
    cl = get_centerline_estimate(new_l, trajectory)
    return cl
