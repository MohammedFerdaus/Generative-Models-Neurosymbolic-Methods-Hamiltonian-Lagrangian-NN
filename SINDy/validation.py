import numpy as np
from library import build_library
from systems import lorenz, simulate

def make_model(Xi):
    def f(t, s):
        Theta, _ = build_library(np.asarray(s)[None, :], degree=2)
        
        return (Theta @ Xi).ravel()
    return f

def lyapunov_times(Xi, x0, t, lam=0.906, tol=0.4):
    X_true = simulate(lorenz, x0, t)
    X_pred = simulate(make_model(Xi), x0, t)
    
    n = min(len(X_true), len(X_pred))
    scale = np.linalg.norm(X_true, axis=1).mean()
    
    err = np.linalg.norm(X_true[:n] - X_pred[:n], axis=1) / scale
    bad = err > tol
    
    if bad.any():
        t_fail = t[np.argmax(bad)]
    else:
        t_fail = t[n - 1]
    
    return t_fail * lam