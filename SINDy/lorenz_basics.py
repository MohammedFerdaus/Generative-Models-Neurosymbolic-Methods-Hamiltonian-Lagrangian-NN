"""Demo: recover the Lorenz equations from noisy data.

    python lorenz_basics.py          default noise level (0.02)
    python lorenz_basics.py 0.1      any other noise level
"""
import sys

import numpy as np

from derivatives import add_noise, savgol_derivative, savgol_smooth
from library import build_library
from optimizers import stlsq
from systems import lorenz, simulate


def print_equations(Xi, labels, names=("x", "y", "z")):
    for k, state in enumerate(names):
        terms = []
        for coeff, label in zip(Xi[:, k], labels):
            if coeff != 0:
                term = "" if label == "1" else f" {label}"
                terms.append(f"{coeff:+.3f}{term}")
        print(f"d{state}/dt = {'  '.join(terms) or '0'}")


def main():
    level = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
    dt = 0.002
    t = np.arange(0, 20, dt)

    X = add_noise(simulate(lorenz, [-8, 8, 27], t), level)
    dX = savgol_derivative(X, dt)
    Theta, labels = build_library(savgol_smooth(X), degree=2)
    Xi = stlsq(Theta, dX, threshold=0.1)

    print(f"Noise level: {level}")
    print_equations(Xi, labels)


if __name__ == "__main__":
    main()

