import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter


def convert_frenet_to_cartesian(frenet_coords, cl):
    cartesian_coords = []
    for s, d in frenet_coords:
        # Find the segment where the point lies
        total_length = 0
        for i in range(1, len(cl)):
            segment_length = np.linalg.norm(cl[i] - cl[i - 1])
            if total_length + segment_length >= s:
                break
            total_length += segment_length

        # Calculate the exact point on the centerline
        segment_ratio = (s - total_length) / segment_length
        point_on_centerline = cl[i - 1] + segment_ratio * (cl[i] - cl[i - 1])

        # Calculate the normal vector to the centerline segment
        segment_vector = cl[i] - cl[i - 1]
        normal_vector = np.array([-segment_vector[1], segment_vector[0]])
        normal_vector /= np.linalg.norm(normal_vector)

        # Calculate the Cartesian coordinates
        cartesian_point = point_on_centerline + d * normal_vector
        cartesian_coords.append(cartesian_point)

    return np.array(cartesian_coords)


def interpolate_traj(l_, size=100):
    points = savgol_filter(l_, polyorder=4, window_length=10, mode='nearest', axis=0)
    # Separate the points into x and y arrays
    x = points[:, 0]
    y = points[:, 1]

    # Create a parameter t for interpolation
    t = np.linspace(0, 1, len(x))

    # Interpolate the parameter t to have finer granularity
    t_fine = np.linspace(0, 1, size)

    # Interpolate x and y values based on the parameter t
    x_interp = interp1d(t, x, kind='cubic')(t_fine)
    y_interp = interp1d(t, y, kind='cubic')(t_fine)
    return np.vstack((x_interp, y_interp)).T


def calc_mid(l1, l2):
    return (l1 + l2) / 2
