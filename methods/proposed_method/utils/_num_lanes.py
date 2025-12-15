import pickle
import numpy as np
from pandarallel import pandarallel
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

pandarallel.initialize(progress_bar=True, verbose=0      )
from scipy.signal import savgol_filter


from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.gaussian_process import GaussianProcessRegressor


def fit_ridge(X_, y_):
    # kernel = ConstantKernel(constant_value=1., constant_value_bounds=(1e-10, 1e10))*RBF(length_scale=1e-7, length_scale_bounds=(1e-12, 1e-2)) + WhiteKernel(noise_level=1e-9, noise_level_bounds=(1e-12, 1e-4))
    # kernel = ConstantKernel(constant_value=1e-2, constant_value_bounds=(1e-5, 1e5)) * RBF(length_scale=1e-3,length_scale_bounds=(1e-12, 1e2)) + WhiteKernel(noise_level=1e-7, noise_level_bounds=(1e-12, 1e-5))
    kernel = ConstantKernel(constant_value=1e-1, constant_value_bounds=(1e-2, 1e2))*RBF(length_scale=1., length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-1, noise_level_bounds=(1e-4, 1e-2))
    # kernel = ConstantKernel(constant_value=1e-2, constant_value_bounds=(1e-10, 1e10))*RBF(length_scale=1e-6, length_scale_bounds=(1e-10, 1e3)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-10, 1e-1))
    gpr = GaussianProcessRegressor(kernel=kernel, random_state=0, n_restarts_optimizer=10)
    X_pred_ = np.linspace(X_.min(), X_.max(), 100)
    gpr.fit(X_.reshape(-1, 1), y_)
    mean_prediction_, std_prediction_ = gpr.predict(X_pred_.reshape(-1, 1), return_std=True)

    return X_pred_, mean_prediction_, std_prediction_


def find_closest_point(T, x, y):
    T = np.array(T)
    distances = (T[:, 0] - x) ** 2 + (T[:, 1] - y) ** 2
    closest_index = np.argmin(distances)
    return closest_index


def point_to_segment_signed_distance(x1, y1, x2, y2, px, py):
    # Convert points to numpy arrays
    A = np.array([x1, y1])
    B = np.array([x2, y2])
    P = np.array([px, py])

    # Vector AB
    AB = B - A
    # Vector AP
    AP = P - A
    # Projection of AP onto AB
    projection_length = np.dot(AP, AB) / np.linalg.norm(AB)
    projection_vector = (projection_length / np.linalg.norm(AB)) * AB

    # Projection point on the line segment
    projection_point = A + projection_vector

    # Distance from P to the projection point
    distance = np.linalg.norm(P - projection_point)

    # Calculate signed distance
    cross_product = np.cross(AB, AP)
    if cross_product >= 0:
        sign = 1
    else:
        sign = -1

    return distance, sign


def lateral_sdistance(T, c):
    x, y = c
    closest_index = find_closest_point(T, x, y)
    segments_to_check = []
    if closest_index > 0:
        segments_to_check.append((T[closest_index - 1], T[closest_index]))
    if closest_index < len(T) - 1:
        segments_to_check.append((T[closest_index], T[closest_index + 1]))

    min_distance = float('inf')
    signed_distance = 0  # Initialize the signed distance

    for segment in segments_to_check:
        (x1, y1), (x2, y2) = segment
        distance, sign = point_to_segment_signed_distance(x1, y1, x2, y2, x, y)

        if distance < min_distance:
            min_distance = distance
            signed_distance = sign * distance

    return closest_index, signed_distance


def frenet_coord(coord, cl):
    r, d = lateral_sdistance(cl, coord)
    s = np.sum(np.sqrt((cl[1:r + 1, 0] - cl[:r, 0]) ** 2 + (cl[1:r + 1, 1] - cl[:r, 1]) ** 2))
    return (s, d)

    # Function to fit a GMM model and identify the optimal number of distributions


def find_optimal_k(signals, k_min=1, k_max=10):
    data = np.vstack(signals)

    bic_values = []
    gmm_models = []
    aic_values = []
    # Try different values of k
    for k in range(k_min, k_max + 1):
        # Fit a Gaussian Mixture Model with k components

        gmm = GaussianMixture(n_components=k, covariance_type='spherical', random_state=42, reg_covar=1.5e-7, n_init=2)
        gmm.fit(data)

        # Compute BIC for the current model
        bic = gmm.bic(data)
        aic = gmm.aic(data)

        bic_values.append(bic)
        gmm_models.append(gmm)
        aic_values.append(aic)
    # Find the optimal k (the one that gives the lowest BIC)
    best_k = np.argmin(bic_values) + k_min
    best_gmm = gmm_models[best_k - k_min]

    return best_k, best_gmm, bic_values


def get_num_lanes(trajectories, init_centerline):

    f_trajectories = []
    for traj in tqdm(trajectories, total=len(trajectories), desc='Projecting Trajectories'):
        temp_traj = [(y, x) for x, y in traj]
        if len(temp_traj) < 5:
            continue
        else:
            pass
            temp_traj = savgol_filter(temp_traj, window_length=10, polyorder=4, mode='nearest', axis=0)
        f_trajectories.append([frenet_coord(x, init_centerline) for x in temp_traj])
    chosen = sorted(f_trajectories, key=lambda x: len(x), reverse=True)

    best_k, best_gmm, bic_values = find_optimal_k(chosen, k_min=1, k_max=10)
    return best_k


if __name__ == '__main__':
    with open('../polys/traj_data/curved/trajectory.pkl', 'rb') as f:
        trajectories = pickle.load(f)
    print(get_num_lanes(trajectories))
