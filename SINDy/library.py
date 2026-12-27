from itertools import combinations_with_replacement
import numpy as np

def poly_library(X, degree=2, names=("x", "y", "z")):
    X = np.asarray(X, dtype=float)
    cols, labels = [np.ones(len(X))], ["1"]
    
    for d in range(1, degree + 1):
        for idx in combinations_with_replacement(range(X.shape[1]), d):
            cols.append(np.prod(X[:, idx], axis=1))
            labels.append("*".join(names[i] for i in idx))
    
    return np.column_stack(cols), labels


def trig_library(X, names=("x", "y", "z")):
    X = np.asarray(X, dtype=float)
    cols, labels = [], []
    
    for i, name in enumerate(names):    
        cols.append(np.sin(X[:, i]))
        labels.append(f"sin({name})")

        cols.append(np.cos(X[:, i]))
        labels.append(f"cos({name})")
    
    if not cols:
        return np.empty((len(X), 0)), []
    
    return np.column_stack(cols), labels


def build_library(X, degree=2, use_trig=False, names=("x", "y", "z")):
    Theta, labels = poly_library(X, degree, names)
    if use_trig:    
    
        T, t_labels = trig_library(X, names)
        if T.size:
            Theta = np.hstack([Theta, T])
            labels = labels + t_labels
    
    return Theta, labels

