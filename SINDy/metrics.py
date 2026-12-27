import numpy as np

def lorenz_true_xi(labels, sigma=10.0, rho=28.0, beta=8/3):
    Xi = np.zeros((len(labels), 3))
    equations = [{"x": -sigma, "y": sigma},
                 {"x": rho, "y": -1.0, "x*z": -1.0},
                 {"z": -beta, "x*y": 1.0}]
    for k, eq in enumerate(equations):
        for term, value in eq.items():
            Xi[labels.index(term), k] = value
    return Xi

def support_scores(Xi, Xi_true, tol=1e-12):
    found = np.abs(Xi) > tol
    true = np.abs(Xi_true) > tol
    hits = np.sum(found & true)
    precision = hits / max(found.sum(), 1)   # of the terms found, how many are real
    recall = hits / max(true.sum(), 1)       # of the real terms, how many were found
    return precision, recall

def coefficient_error(Xi, Xi_true):
    return np.linalg.norm(Xi - Xi_true) / np.linalg.norm(Xi_true)