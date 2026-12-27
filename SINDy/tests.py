"""Run every SINDy check and print the results.

    python tests.py            full run (STLSQ and LASSO, all noise levels)
    python tests.py --quick    STLSQ only, two noise levels

Needs NumPy and SciPy. Keep this file next to the other modules.
"""
import sys

import numpy as np

from derivatives import add_noise, finite_difference, savgol_derivative, savgol_smooth
from library import build_library
from metrics import coefficient_error, lorenz_true_xi, support_scores
from optimizers import lasso, stlsq
from systems import lorenz, simulate
from test_library import test_lorenz_recovery, test_shape, test_values
from validation import lyapunov_times

DT = 0.002
T = np.arange(0, 20, DT)
X0_TRAIN = [-8, 8, 27]
X0_TEST = [5, 5, 25]      # held-out starting point

# name: (derivative function, smooth the library input too?)
METHODS = {
    "fd": (finite_difference, False),
    "savgol": (savgol_derivative, False),
    "savgol_both": (savgol_derivative, True),
}


def header(title):
    print(f"\n{title}\n{'=' * len(title)}")


def fit(X_noisy, method, optimizer):
    derivative, smooth = METHODS[method]
    dX = derivative(X_noisy, DT)
    X_lib = savgol_smooth(X_noisy) if smooth else X_noisy
    Theta, labels = build_library(X_lib, degree=2)
    return optimizer(Theta, dX), labels


def unit_checks(X):
    header("1. Unit checks")

    def clean_recovery():
        Xi, labels = fit(X, "fd", stlsq)
        assert support_scores(Xi, lorenz_true_xi(labels)) == (1.0, 1.0)

    checks = [("library shapes", test_shape),
              ("library values", test_values),
              ("least squares on exact derivatives", test_lorenz_recovery),
              ("STLSQ finds the 7 true terms (clean data)", clean_recovery)]
    failed = 0
    for name, check in checks:
        try:
            check()
            print(f"  PASS  {name}")
        except Exception as error:
            failed += 1
            print(f"  FAIL  {name}  ({type(error).__name__}: {error})")
    return failed


def derivative_table(X, levels):
    header("2. Derivative error (relative, lower is better)")
    dX_true = np.array([lorenz(0, s) for s in X])
    print(f"  {'noise':<8}{'fd':>10}{'savgol':>10}")
    for level in levels:
        X_noisy = add_noise(X, level)
        errors = [np.linalg.norm(f(X_noisy, DT) - dX_true) / np.linalg.norm(dX_true)
                  for f in (finite_difference, savgol_derivative)]
        print(f"  {level:<8}{errors[0]:>10.4f}{errors[1]:>10.4f}")


def recovery_table(X, levels, name, optimizer, number):
    header(f"{number}. Equation recovery with {name}")
    print(f"  {'noise':<8}{'method':<13}{'terms':>6}{'precision':>11}"
          f"{'recall':>8}{'coef err':>10}{'Lyap. times':>13}")
    for level in levels:
        X_noisy = add_noise(X, level)
        for method in METHODS:
            Xi, labels = fit(X_noisy, method, optimizer)
            Xi_true = lorenz_true_xi(labels)
            precision, recall = support_scores(Xi, Xi_true)
            error = coefficient_error(Xi, Xi_true)
            horizon = lyapunov_times(Xi, X0_TEST, T)
            print(f"  {level:<8}{method:<13}{np.count_nonzero(np.abs(Xi) > 1e-12):>6}"
                  f"{precision:>11.3f}{recall:>8.3f}{error:>10.4f}{horizon:>13.2f}",
                  flush=True)


def main():
    quick = "--quick" in sys.argv
    levels = [0.0, 0.05] if quick else [0.0, 0.001, 0.01, 0.02, 0.05, 0.1, 0.2]
    X = simulate(lorenz, X0_TRAIN, T)

    failed = unit_checks(X)
    derivative_table(X, levels)
    recovery_table(X, levels, "STLSQ", stlsq, 3)
    if not quick:
        recovery_table(X, levels, "LASSO", lasso, 4)

    header("Done")
    print("  All checks passed." if not failed else f"  {failed} check(s) FAILED.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()