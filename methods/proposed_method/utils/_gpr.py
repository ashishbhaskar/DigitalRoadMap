from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.gaussian_process import GaussianProcessRegressor
import numpy as np

def fit_ridge(X_, y_):
    # kernel = ConstantKernel(constant_value=1., constant_value_bounds=(1e-10, 1e10))*RBF(length_scale=1e-7, length_scale_bounds=(1e-12, 1e-2)) + WhiteKernel(noise_level=1e-9, noise_level_bounds=(1e-12, 1e-4))
    kernel = ConstantKernel(constant_value=1e-2, constant_value_bounds=(1e-10, 1e10))*RBF(length_scale=1e-6, length_scale_bounds=(1e-12, 1e2)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-12, 1e-1))
    # kernel = ConstantKernel(constant_value=1e-2, constant_value_bounds=(1e-10, 1e10))*RBF(length_scale=1e-6, length_scale_bounds=(1e-10, 1e3)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-10, 1e-1))
    gpr = GaussianProcessRegressor(kernel=kernel, random_state=0, n_restarts_optimizer=10)
    X_pred_ = np.linspace(X_.min(), X_.max(), 100)
    gpr.fit(X_.reshape(-1, 1), y_)
    mean_prediction_, std_prediction_ = gpr.predict(X_pred_.reshape(-1, 1), return_std=True)

    return X_pred_, mean_prediction_, std_prediction_
