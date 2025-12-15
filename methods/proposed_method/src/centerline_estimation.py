from tqdm import tqdm
from methods.proposed_method.utils._metrics import *
from methods.proposed_method.utils._projection import interpolate_traj, savgol_filter


def get_centerline_estimate(input_items, test_set):
    in_cl = -1
    idx = 0
    while isinstance(in_cl, int):
        idx_t1, idx_t2 = input_items[idx]
        t1, t2 = test_set[idx_t1], test_set[idx_t2]
        # in_cl = np.column_stack([(t1[:, 0] + t2[:, 0])/2, (t1[:, 1] + t2[:, 1])/2])
        in_cl = calculate_cl(t1, t2)
        idx += 1
    for inp in tqdm(input_items[1:100]):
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
    in_cl = savgol_filter(in_cl, polyorder=1, window_length=10, mode='nearest', axis=0)
    return in_cl


def segment_distance(coords):
    return np.sum(np.sqrt(np.sum(np.diff(np.array(coords), axis=0) ** 2, axis=1)))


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
    if len(mid_segmentl1) < 5 or len(mid_segmentl2) < 5:
        return -1

    # Interpolate if necessary to match segment lengths
    if len(mid_segmentl1) > len(mid_segmentl2):
        mid_segmentl2 = interpolate_traj(mid_segmentl2, size=len(mid_segmentl1))
    elif len(mid_segmentl2) > len(mid_segmentl1):
        mid_segmentl1 = interpolate_traj(mid_segmentl1, size=len(mid_segmentl2))

    # Compute the average mid-segment
    mid = (mid_segmentl1 + mid_segmentl2) / 2

    # Construct head and tail segments correctly
    # Head segment: take parts before the overlapping region from each trajectory
    head = l1x_[:r2l_start] if segment_distance(l1x_[:r2l_start]) > segment_distance(l2x_[:l2r_start]) else l2x_[
                                                                                                            :l2r_start]
    tail = l1x_[r2l_end:] if segment_distance(l1x_[r2l_end:]) > segment_distance(l2x_[l2r_end:]) else l2x_[l2r_end:]

    # Combine head, mid, and tail to form the new trajectory
    new_l = np.vstack([head, mid, tail])

    return new_l
