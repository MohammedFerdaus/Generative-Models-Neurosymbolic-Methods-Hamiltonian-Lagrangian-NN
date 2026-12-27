import numpy as np
from scipy.signal import savgol_filter
from systems import lorenz, simulate

def finite_difference(X, dt):
    dX = np.zeros_like(X)
    dX[1:-1] = (X[2:] - X[:-2]) / (2 * dt)
    dX[0] = (X[1] - X[0]) / dt
    dX[-1] =  (X[-1] - X[-2]) / dt
    
    return dX

def savgol_derivative(X, dt, window=51, order=3):
    if window % 2 == 0:
        window += 1

    return savgol_filter(X, window_length=window, polyorder=order, deriv=1, delta=dt, axis=0)

def savgol_smooth(X, window=51, order=3):
    return savgol_filter(X, window_length=window, polyorder=order, axis=0)

def add_noise(X, level, seed=0):
    rng = np.random.default_rng(seed)
    noise = level * np.std(X, axis=0) * rng.standard_normal(X.shape)
    
    return X + noise

def relative_error(est, true):
    denom = np.linalg.norm(true)
    if denom == 0:
        return np.linalg.norm(est - true)
    
    return np.linalg.norm(est - true) / denom

if __name__ == "__main__":
    dt = 0.002
    t = np.arange(0, 20, dt)
    X = simulate(lorenz, [-8, 8, 27], t)
    dX_true = np.array([lorenz(ti, xi) for ti, xi in zip(t, X)])

    for level in [0.0, 0.001, 0.01]:
        X_noisy = add_noise(X, level, seed=0)
        fd_err = relative_error(finite_difference(X_noisy, dt), dX_true)
        sg_err = relative_error(savgol_derivative(X_noisy, dt), dX_true)
        print(f"level={level}: fd_err={fd_err:.4f}, sg_err={sg_err:.4f}")