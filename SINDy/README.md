# Project 01 — SINDy from Scratch
 
Part of a seven-project series on SINDy, Lagrangian/Hamiltonian informed networks and generative models for scientific machine learning.
 
1. **SINDy from scratch** ← you are here
2. Hamiltonian Neural Networks
3. Lagrangian Neural Networks
4. VAE on PDE fields
5. E(3)-equivariant diffusion on molecules and point clouds
6. Flow matching with a neural-operator backbone
7. Autoregressive mesh/latent surrogate
 
---
 
## The Problem
 
Given only noisy measurements of a system's state, can we recover the equations that govern it? The test system is Lorenz:
 
```math
\begin{aligned}
\dot{x} &= \sigma (y - x) \\
\dot{y} &= x(\rho - z) - y \\
\dot{z} &= xy - \beta z
\end{aligned}
\qquad \sigma = 10,\ \rho = 28,\ \beta = 8/3
```
 
Sparse Identification of Nonlinear Dynamics (SINDy) writes the derivatives as a sparse combination of candidate terms:
 
```math
\dot{X} \approx \Theta(X)\,\Xi
```
 
Each column of Θ(X) is one candidate term, and each column of Ξ holds the coefficients of one equation. Most entries of Ξ should be zero. Unlike a black-box model, the result is a readable equation.
 
---
 
## Repository Structure
 
```
sindy/
├── __init__.py        # package marker
├── systems.py         # Lorenz, Rössler, Van der Pol and the simulator
├── library.py         # polynomial and trigonometric candidate terms
├── derivatives.py     # finite differences, Savitzky-Golay, noise
├── optimizers.py      # least squares, STLSQ, LASSO
├── metrics.py         # precision, recall, coefficient error
├── validation.py      # forward simulation and Lyapunov times
├── lorenz_basics.py   # short demo that prints the discovered equations
├── test_library.py    # library and recovery tests
└── tests.py           # runs all checks and prints the result tables
```
 
---
 
## Method 1: Data and Candidate Library
 
### Data
 
Lorenz is simulated from (-8, 8, 27) for 20 time units with dt = 0.002, giving 10,000 samples. Noise is Gaussian, scaled by each variable's standard deviation.
 
### Library
 
All polynomials up to degree 2, including the constant: 10 terms for three variables. Trigonometric terms are implemented but not used in the experiments below.
 
---
 
## Method 2: Derivatives
 
### Finite differences
 
Central differences in the interior, one-sided at the two ends:
 
```math
\dot{x}_i \approx \frac{x_{i+1} - x_{i-1}}{2\,\Delta t}
```
 
### Savitzky-Golay
 
A cubic polynomial is fitted over a sliding 51-point window and differentiated.
 
### Smoothing the library (`savgol_both`)
 
The same filter also smooths X before Θ(X) is built, so that noise does not enter through terms such as xz and xy.
 
---
 
## Method 3: Validation
 
The discovered equations are simulated from an unseen starting point, (5, 5, 25). The forecast fails at the first time when
 
```math
\frac{\lVert x_{\text{true}}(t) - x_{\text{pred}}(t) \rVert}{\text{mean}\,\lVert x_{\text{true}} \rVert} > 0.4
```
 
That time is reported in Lyapunov times (λ ≈ 0.906).
 
---
 
## The Optimizer
 
### STLSQ
 
Sequentially thresholded least squares: fit, set coefficients below 0.1 to zero, refit on the surviving terms, and repeat 10 times.
 
### LASSO
 
Coordinate descent with soft thresholding on unit-norm columns:
 
```math
\min_{w}\ \tfrac{1}{2}\lVert y - Aw \rVert_2^2 + \lambda \lVert w \rVert_1,
\qquad \lambda = \alpha \max_j \lvert A_j^\top y \rvert,\quad \alpha = 0.001
```
 
---
 
## Results
 
All results use one noise seed.
 
### Derivative error (relative)
 
| Noise | Finite difference | Savitzky-Golay |
|---|---|---|
| 0 | 0.0003 | 0.0035 |
| 0.001 | 0.0488 | 0.0038 |
| 0.01 | 0.4880 | 0.0169 |
 
### STLSQ
 
| Noise | Method | Precision | Recall | Coefficient error | Lyapunov times |
|---|---|---|---|---|---|
| 0.02 | fd | 1.000 | 1.000 | 0.0062 | 4.56 |
| 0.02 | savgol | 1.000 | 1.000 | 0.0077 | 4.54 |
| 0.02 | savgol_both | 1.000 | 1.000 | 0.0002 | 6.08 |
| 0.05 | fd | 0.875 | 1.000 | 0.0354 | 2.69 |
| 0.05 | savgol | 0.857 | 0.857 | 0.0905 | 1.96 |
| 0.05 | savgol_both | 1.000 | 1.000 | 0.0025 | 4.61 |
| 0.1 | fd | 0.857 | 0.857 | 0.1171 | 1.96 |
| 0.1 | savgol | 0.778 | 1.000 | 0.1036 | 1.97 |
| 0.1 | savgol_both | 0.875 | 1.000 | 0.0103 | 3.87 |
| 0.2 | fd | 0.280 | 1.000 | 0.7952 | 1.26 |
| 0.2 | savgol | 0.500 | 1.000 | 0.6928 | 1.48 |
| 0.2 | savgol_both | 0.778 | 1.000 | 0.0329 | 2.64 |
 
### LASSO
 
| Noise | Method | Precision | Recall | Coefficient error | Lyapunov times |
|---|---|---|---|---|---|
| 0.02 | fd | 0.353 | 0.857 | 0.1664 | 3.87 |
| 0.02 | savgol | 0.353 | 0.857 | 0.1772 | 3.87 |
| 0.02 | savgol_both | 0.368 | 1.000 | 0.1977 | 3.90 |
| 0.05 | fd | 0.318 | 1.000 | 0.1613 | 3.23 |
| 0.05 | savgol | 0.333 | 1.000 | 0.1485 | 3.27 |
| 0.05 | savgol_both | 0.350 | 1.000 | 0.2074 | 3.93 |
| 0.1 | fd | 0.259 | 1.000 | 0.3731 | 2.00 |
| 0.1 | savgol | 0.318 | 1.000 | 0.3559 | 2.62 |
| 0.1 | savgol_both | 0.333 | 0.857 | 0.2072 | 3.90 |
| 0.2 | fd | 0.241 | 1.000 | 0.9354 | 0.81 |
| 0.2 | savgol | 0.280 | 1.000 | 0.6800 | 1.46 |
| 0.2 | savgol_both | 0.286 | 0.857 | 0.1709 | 3.85 |
 
### Findings
 
- Smoothing both the derivatives and the library helped STLSQ at every noise level tested from 0.02 to 0.2.
- A large pointwise derivative error does not necessarily give a wrong equation: least squares averages out much of the noise.
- STLSQ recovered far sparser and more accurate equations than LASSO at this α.
- With `savgol_both`, LASSO forecast longer than STLSQ at noise 0.1 and 0.2, despite larger coefficient errors.
 
### Limitations
 
One seed, one test trajectory, one filter window, one STLSQ threshold and one LASSO α. Only Lorenz was studied. Weak-form and ensemble SINDy, total-variation derivatives, SR3, PDE discovery, real data and a PySINDy benchmark are not included.
 
---
 
## Libraries
 
| Purpose | Library |
|---|---|
| Arrays and linear algebra | NumPy |
| ODE integration | SciPy (`solve_ivp`) |
| Smoothing and derivatives | SciPy (`savgol_filter`) |
 
---
 
## How to Run
 
```bash
pip install numpy scipy
cd sindy
 
python lorenz_basics.py        # demo at noise 0.02
python lorenz_basics.py 0.1    # demo at another noise level
python test_library.py         # library tests
python tests.py --quick        # STLSQ only, two noise levels
python tests.py                # everything, about two minutes
```
