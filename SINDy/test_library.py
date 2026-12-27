import numpy as np
from library import build_library
from systems import lorenz, simulate

def test_shape():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 3))
    Theta, labels = build_library(X, 2, False, names=("x", "y", "z"))

    assert X.shape == (5, 3)
    assert Theta.shape == (5, 10)
    assert len(labels) == Theta.shape[1]

def test_values():
    X = np.array([[2.0, 3.0, 5.0]])
    Theta, labels = build_library(X, 2, False, names=("x", "y", "z"))
    xy_col = labels.index("x*y")
    assert np.isclose(Theta[0, xy_col], 6.0)

    Theta, labels = build_library(X, 2, True, names=("x", "y", "z"))
    assert "sin(x)" in labels
    sin_x_col = labels.index("sin(x)")
    assert np.isclose(Theta[0, sin_x_col], np.sin(2.0))

def test_lorenz_recovery():
    t = np.arange(0, 20, 0.002)
    X = simulate(lorenz, [-8, 8, 27], t)

    dX = np.array([lorenz(ti, xi) for ti, xi in zip(t, X)])
    Theta, labels = build_library(X, 2, False, names=("x", "y", "z"))

    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]

    assert np.isclose(Xi[labels.index("y"), 0], 10.0)
    assert np.isclose(Xi[labels.index("x*y"), 2], 1.0)

if __name__ == "__main__":
    test_shape()
    test_values()
    test_lorenz_recovery()

    print("Passed!")