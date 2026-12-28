# Project 02 — Hamiltonian Neural Networks to Hamiltonian Graph Networks
 
Part of a seven-project series on SINDy, Lagrangian/Hamiltonian informed networks and generative models for scientific machine learning.
 
1. SINDy from scratch
2. **Hamiltonian Neural Networks** ← you are here
3. Lagrangian Neural Networks
4. VAE on PDE fields
5. E(3)-equivariant diffusion on molecules and point clouds
6. Flow matching with a neural-operator backbone
7. Autoregressive mesh/latent surrogate
 
---
 
## The Problem
 
Can a network learn dynamics that respect conservation laws? Instead of predicting derivatives directly, an HNN learns a scalar H(q, p) and gets the dynamics from Hamilton's equations:
 
```math
\dot{q} = \frac{\partial H}{\partial p}, \qquad \dot{p} = -\frac{\partial H}{\partial q}
```
 
Stage A uses the Hénon-Heiles system:
 
```math
H = \tfrac12 (p_x^2 + p_y^2) + \tfrac12 (x^2 + y^2) + x^2 y - \tfrac13 y^3
```
 
Stages B and C use Lennard-Jones clusters in 3D, in reduced units:
 
```math
H = \sum_i \tfrac12 \lVert p_i \rVert^2 + \sum_{i \lt j} 4 \left( r_{ij}^{-12} - r_{ij}^{-6} \right)
```
 
Graph models are trained on 3 to 5 atoms and tested on up to 20.
 
---
 
## Repository Structure
 
```
hamiltonian_gnn/
├── src/
│   ├── __init__.py   # turns on float64
│   ├── physics.py    # true Hamiltonians and integrators
│   ├── data.py       # initial conditions and trajectories
│   ├── model.py      # MLP, HNN, GNN, HGNN (plain and invariant)
│   ├── train.py      # derivative and trajectory losses
│   └── evaluate.py   # metrics and plots
├── tests.py          # runs each stage and the benchmark
└── figs/             # saved figures
```
 
---
 
## Method 1: Data and Benchmarks
 
Reference trajectories come from Diffrax `Dopri8` with tolerances of 1e-12. Leapfrog and RK4 on the true Hamiltonian, at the same time step as the learned models, are the classical benchmarks.
 
| Setting | Hénon-Heiles | Lennard-Jones |
|---|---|---|
| Training trajectories | 200 | 200 for each of N = 3, 4, 5 |
| Test trajectories | 20 | 20 for each of N = 4, 8, 13, 20 |
| Time step | 0.1 | 0.01 |
| Training / test steps | 100 / 500 | 100 / 500 |
 
---
 
## Method 2: Single System (Stage A)
 
- **MLP:** predicts (dq/dt, dp/dt) from (q, p).
- **HNN:** predicts H and differentiates it.
 
---
 
## Method 3: Graph Models (Stages B and C)
 
- **GNN:** message passing that predicts accelerations, with no Hamiltonian structure.
- **HGNN:** kinetic energy plus a learned sum of pair potentials of (d, r, 1/r), where d is the relative position. Translation invariant.
- **Invariant HGNN:** the pair potential sees only (r, 1/r), so it is also rotation and reflection invariant.
 
---
 
## The Optimizer
 
Adam (learning rate 1e-3, batch size 256) on the derivative-matching loss: 5,000 steps for Stage A and 10,000 for the graph models.
 
---
 
## Results
 
All results use one seed.
 
### Hénon-Heiles
 
| Method | Mean rollout error | Max energy drift | Time (ms) |
|---|---|---|---|
| True H, leapfrog | 6.32e-3 | 1.56e-4 | 9.47 |
| True H, RK4 | 2.24e-5 | 1.55e-6 | 13.49 |
| MLP | 1.30e-1 | 1.20e-2 | 619.45 |
| HNN | 8.27e-2 | 1.26e-3 | 985.41 |
 
![Stage A rollout error](figs/a_derivative_error.png)
![Stage A energy drift](figs/a_derivative_drift.png)
 
### Lennard-Jones
 
Final training loss: GNN 3.9e-2, HGNN 8.7e-4, Invariant HGNN 3.0e-2. P and L are linear and angular momentum.
 
**N = 4**
 
| Method | Error | Energy drift / atom | P drift | L drift | Time (ms) |
|---|---|---|---|---|---|
| True H, leapfrog | 0.139 | 1.49e-3 | 1.94e-15 | 1.89e-15 | 34.9 |
| True H, RK4 | 3.78e-3 | 3.94e-5 | 1.17e-15 | 1.03e-6 | 61.8 |
| GNN | 1.28 | 0.671 | 3.37 | 2.13 | 503 |
| HGNN | 0.436 | 4.98e-3 | 1.13e-15 | 0.120 | 590 |
| Invariant HGNN | 0.646 | 1.26e-2 | 1.28e-15 | 9.45e-7 | 580 |
| Invariant HGNN, leapfrog | 0.639 | 1.35e-2 | 2.38e-15 | 1.79e-15 | 527 |
 
**N = 8**
 
| Method | Error | Energy drift / atom | P drift | L drift | Time (ms) |
|---|---|---|---|---|---|
| True H, leapfrog | 0.483 | 1.16e-3 | 4.35e-15 | 4.45e-15 | 49.4 |
| True H, RK4 | 4.89e-2 | 1.34e-4 | 2.91e-15 | 6.13e-6 | 88.2 |
| GNN | 2.13 | 2.49 | 9.98 | 16.9 | 1055 |
| HGNN | 0.970 | 3.41e-2 | 2.07e-15 | 0.662 | 2073 |
| Invariant HGNN | 1.15 | 1.90e-2 | 2.25e-15 | 5.31e-6 | 2064 |
| Invariant HGNN, leapfrog | 1.16 | 1.88e-2 | 5.23e-15 | 5.45e-15 | 1015 |
 
**N = 13**
 
| Method | Error | Energy drift / atom | P drift | L drift | Time (ms) |
|---|---|---|---|---|---|
| True H, leapfrog | 0.697 | 5.62e-3 | 7.31e-15 | 8.85e-15 | 55.1 |
| True H, RK4 | 0.132 | 3.76e-4 | 3.88e-15 | 1.34e-5 | 71.4 |
| GNN | 4.17 | 19.2 | 31.5 | 132 | 2520 |
| HGNN | 1.33 | 0.105 | 3.85e-15 | 2.88 | 5803 |
| Invariant HGNN | 1.50 | 7.27e-2 | 3.46e-15 | 1.13e-5 | 5750 |
| Invariant HGNN, leapfrog | 1.50 | 7.40e-2 | 8.33e-15 | 7.61e-15 | 2934 |
 
**N = 20**
 
| Method | Error | Energy drift / atom | P drift | L drift | Time (ms) |
|---|---|---|---|---|---|
| True H, leapfrog | 0.856 | 2.63e-3 | 1.01e-14 | 1.26e-14 | 60.2 |
| True H, RK4 | 0.273 | 4.12e-4 | 4.80e-15 | 2.22e-5 | 69.6 |
| GNN | 11.2 | 128 | 194 | 980 | 5065 |
| HGNN | 1.68 | 0.511 | 5.87e-15 | 8.90 | 13088 |
| Invariant HGNN | 1.56 | 5.97e-2 | 6.04e-15 | 1.90e-5 | 12726 |
| Invariant HGNN, leapfrog | 1.55 | 5.79e-2 | 1.04e-14 | 1.49e-14 | 6197 |
 
![N = 20 rollout error](figs/lj_derivative_N20_error.png)
![N = 20 energy drift](figs/lj_derivative_N20_drift.png)
![N = 20 linear momentum drift](figs/lj_derivative_N20_momentum.png)
![N = 20 angular momentum drift](figs/lj_derivative_N20_angular.png)
 
### Size generalization
 
![Rollout error vs number of atoms](figs/lj_derivative_size.png)
 
### Findings
 
- The HNN had about 10x lower maximum energy drift than the MLP on Hénon-Heiles.
- The Hamiltonian graph models generalized to larger clusters far better than the plain GNN.
- Both HGNNs conserved linear momentum to round-off; the GNN did not.
- Only the invariant HGNN conserved angular momentum: to the integrator's accuracy with RK4, and to round-off with leapfrog.
- The invariant HGNN's energy drift stayed bounded at N = 20, while the HGNN's kept growing. It was lower than the HGNN's at N = 8, 13 and 20.
- The HGNN had lower rollout error at N = 4, 8 and 13; the two were close at N = 20.
- Rollout error grew roughly exponentially even for RK4 on the true Hamiltonian, consistent with chaotic dynamics.
- The classical solvers with the true Hamiltonian were more accurate and much faster than the learned models.
 
### Limitations
 
One seed and derivative-matching loss only. Rollout error at N = 20 is still large for every learned model. The invariant HGNN's higher training loss is unexplained. Trajectory loss, sample efficiency and noise robustness were not studied.
 
---
 
## Libraries
 
| Purpose | Library |
|---|---|
| Arrays and autodiff | JAX |
| Neural networks | Equinox |
| Optimization | Optax |
| Reference integration | Diffrax |
| Lattice setup | NumPy |
| Plotting | Matplotlib |
 
---
 
## How to Run
 
```bash
pip install jax equinox optax diffrax numpy matplotlib
cd hamiltonian_gnn
 
python tests.py a     # Stage A
python tests.py bc    # Stages B and C
```
