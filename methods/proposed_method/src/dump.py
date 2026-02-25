import pickle

import matplotlib.pyplot as plt
import skfda
import skfda.preprocessing.smoothing as ks
from dtaidistance import (
    dtw)
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from skfda.misc.hat_matrix import NadarayaWatsonHatMatrix
from tqdm import tqdm

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

import numpy as np
from scipy.signal import savgol_filter

from methods.proposed_method.utils._gpr import *
from methods.proposed_method.utils._metrics import *
from methods.proposed_method.utils._projection import *
from methods.proposed_method.utils._get_cl import get_centerline

if __name__ == '__main__':
    # with open('../../polys/traj_data/merge/trajectory.pkl', 'rb') as f:
    with open('/Users/raashidaltaf/Documents/PycharmProjects/QUTPaper/polys/traj_data/merge/trajectory.pkl', 'rb') as f:
        trajectories = pickle.load(f)
    trajectories = [x for x in trajectories if len(x.coords) > 5]
    bearing_list = []
    for t in tqdm(trajectories):
        start = t.coords[0]
        end = t.coords[-1]
        bearing_list.append(calculate_bearing(start, end))
    count, bins = np.histogram(bearing_list, bins=50)
    val = bins[np.argmax(count)]
    filtered_straight = np.array(trajectories)[
        (val - 10 < np.array(bearing_list)) & (np.array(bearing_list) < val + 10)]
    coord_list = []
    for traj in tqdm(filtered_straight, total=len(filtered_straight), desc='Getting coordinates'):
        if len(traj.coords) < 5:
            continue
        t_ = [(y, x) for x, y in traj.coords]
        t_ = savgol_filter(t_, window_length=5, polyorder=3, axis=0, mode='nearest')
        coord_list.extend(t_)
    coord_list = np.array(coord_list)
    indices = np.random.choice(len(coord_list), 1000, replace=False)
    X = coord_list[indices, 0].reshape(-1, 1)
    y = coord_list[indices, 1].reshape(-1, 1)
    inp, mean, std = fit_ridge(X, y)
    wl = -1
    init_centerline = savgol_filter(np.array(list(zip(inp, mean))), window_length=10, polyorder=1, axis=0,
                                    mode='nearest')
    f_trajectories = []
    for traj in tqdm(trajectories, total=len(trajectories), desc='Projecting Trajectories'):
        temp_traj = [(y, x) for x, y in traj.coords]
        if len(temp_traj) < 5:
            continue
        else:
            pass
            temp_traj = savgol_filter(temp_traj, window_length=10, polyorder=2, mode='nearest', axis=0)
        f_trajectories.append([frenet_coord(x, init_centerline) for x in temp_traj])
    chosen = sorted(f_trajectories, key=lambda x: len(x), reverse=True)

    data = [np.array([x[1] for x in p]) for p in chosen]
    dist_matrix = dtw.distance_matrix_fast(data)
    # Perform hierarchical clustering
    Z = linkage(dist_matrix, 'ward')
    dendrogram(Z)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample index')
    plt.ylabel('Distance')
    plt.show()

    # Determine clusters
    max_d = 0.8  # Adjust this value based on the dendrogram
    clusters = fcluster(Z, max_d, criterion='distance')

    clrs = {1: 'red', 2: 'green', 3: 'blue'}
    # Plot the clustered data
    plt.figure()
    for i in range(1, len(np.unique(clusters)) + 1):
        cluster_data = [np.array(chosen[j]) for j in range(len(chosen)) if clusters[j] == i]
        for curve in cluster_data:
            plt.plot(curve[:, 0], curve[:, 1], color=clrs[i])
    plt.xlabel('s(m)')
    plt.ylabel('d(m)')
    plt.title('Clustered Data')
    # plt.legend()
    plt.show()

    print(f"The number of sections is {len(np.unique(clusters))}.")
    clustered_curves = []
    for i in range(1, len(np.unique(clusters)) + 1):
        clustered_curves.append([np.array(chosen[j]) for j in range(len(chosen)) if clusters[j] == i])

    c_curves = clustered_curves[1]
    data = [np.array([x[1] for x in p]) for p in c_curves]
    dist_matrix = dtw.distance_matrix_fast(data)
    # Perform hierarchical clustering
    Z = linkage(dist_matrix, 'ward')
    dendrogram(Z)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample index')
    plt.ylabel('Distance')
    plt.show()

    # Determine clusters
    max_d = 0.2  # Adjust this value based on the dendrogram
    clusters = fcluster(Z, max_d, criterion='distance')
    print(np.unique(clusters))
    clrs = {1: 'red', 2: 'green', 3: 'blue', 4: 'black'}
    # Plot the clustered data
    plt.figure()
    for i in range(1, len(np.unique(clusters)) + 1):
        cluster_data = [np.array(c_curves[j]) for j in range(len(c_curves)) if clusters[j] == i]
        for curve in cluster_data:
            plt.plot(curve[:, 0], curve[:, 1], color=clrs[i], alpha=0.5)
    plt.xlabel('s(m)')
    plt.ylabel('d(m)')
    plt.title('Clustered Data')
    # plt.legend()
    plt.show()

    print(f"The number of sections is {len(np.unique(clusters))}.")
    clustered_curves_v2 = []
    for i in range(1, len(np.unique(clusters)) + 1):
        clustered_curves_v2.append([np.array(c_curves[j]) for j in range(len(c_curves)) if clusters[j] == i])
    plt.figure()
    for c in clustered_curves_v2[1]:
        plt.plot(c[:, 0], c[:, 1])
    plt.show()
    plt.figure()
    for c in clustered_curves_v2[0]:
        plt.plot(c[:, 0], c[:, 1])
    plt.show()
    temp_final_clusters = [clustered_curves[0], *clustered_curves_v2]
    final_clusters = []
    for cs in temp_final_clusters:
        new_temp = [convert_frenet_to_cartesian(x, init_centerline) for x in cs]
        final_clusters.append(new_temp)
    cl_list = []
    for ts in final_clusters:
        cl = get_centerline(ts)
        cl_list.append(cl)

    plt.figure()
    for c in cl_list:
        plt.plot(c[:, 0], c[:, 1])
    plt.xlabel('Latitude')
    plt.ylabel('Longitude')
    plt.show()
    tj = final_clusters[0]
    f_trajectories = []
    for traj in tqdm(tj, total=len(tj), desc='Projecting Trajectories'):
        temp_traj = [(x, y) for x, y in traj]
        if len(temp_traj) < 5:
            continue
        else:
            pass
            # temp_traj = savgol_filter(temp_traj, window_length=10, polyorder=2, mode='nearest', axis = 0)
        f_trajectories.append([frenet_coord(x, cl_list[0]) for x in temp_traj])
    chosen = sorted(f_trajectories, key=lambda x: segment_distance(x), reverse=True)
    ddd = sorted(np.unique([x[0] * 1e6 for p in chosen for x in p]))
    projected_trajectories = []
    for c in chosen:
        new_c = []
        tt = np.array(c)
        for x_new in ddd:
            y_intersect = np.interp(x_new, tt[:, 0] * 1e6, tt[:, 1] * 1e5)
            new_c.append([x_new, y_intersect])
        projected_trajectories.append(np.array(new_c))
    grid_points = ddd
    data_matrix = np.array([x[:, 1] for x in projected_trajectories[:100]])
    fd = skfda.FDataGrid(
        data_matrix=data_matrix,
        grid_points=grid_points,
    )
    X = fd
    plt.figure()
    X.plot()
    plt.xlabel('s(m)')
    plt.ylabel('d(m)')
    plt.show()
    smoother = ks.KernelSmoother(kernel_estimator=NadarayaWatsonHatMatrix(bandwidth=500))
    X_smooth = smoother.fit_transform(X)
    plt.figure()
    X_smooth.plot()
    plt.xlabel('s(m)')
    plt.ylabel('d(m)')
    plt.title('Smoothed Data')
    plt.show()
    clusterer = skfda.ml.clustering.AgglomerativeClustering(distance_threshold=1e-5, linkage='average', n_clusters=None)
    y_pred = clusterer.fit_predict(X_smooth)
    print(clusterer.n_clusters_)
    X_smooth.plot(group=y_pred)
    plt.show()
