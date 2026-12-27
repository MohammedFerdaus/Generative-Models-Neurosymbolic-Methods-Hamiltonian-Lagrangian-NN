import numpy as np

def lstsq(A, b):
    return np.linalg.lstsq(A, b, rcond=None)[0]

def stlsq(Theta, dX, threshold=0.1, n_iter=10):
    Xi = lstsq(Theta, dX)
    for _ in range(n_iter):
        for k in range(dX.shape[1]):
            
            big = np.abs(Xi[:, k]) >= threshold
            Xi[~big, k] = 0.0
            if np.any(big):
                Xi[big, k] = lstsq(Theta[:, big], dX[:, k])
    
    return Xi

def soft_threshold(a, lam):
    return np.sign(a) * np.maximum(np.abs(a) - lam, 0.0)

def lasso(Theta, dX, alpha=0.001, n_iter=1000):
    norms = np.linalg.norm(Theta, axis=0)
    safe_norms = np.where(norms == 0, 1.0, norms)
    
    A = Theta / safe_norms
    Xi = np.zeros((Theta.shape[1], dX.shape[1]))
    
    for k in range(dX.shape[1]):
        y = dX[:, k]
        
        lam = alpha * np.max(np.abs(A.T @ y))
        w = np.zeros(Theta.shape[1])
        
        for _ in range(n_iter):
            for j in range(Theta.shape[1]):
        
                r = y - (A @ w - A[:, j] * w[j])
                w[j] = soft_threshold(A[:, j] @ r, lam)
        Xi[:, k] = w / safe_norms

    return Xi