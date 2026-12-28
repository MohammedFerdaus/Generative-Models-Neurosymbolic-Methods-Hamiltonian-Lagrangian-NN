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
H = \sum_i \tfrac12 \lVert p_i \rVert^2 + \sum_{i \lt j} 4 \left( r_{ij}^{-12} - r_{ij}^{-6} \right)
```

Stages B and C use Lennard-Jones clusters in 3D, in reduced units:

```math
H = \sum_i \tfrac12 \lVert p_i \rVert^2 + \sum_{i<j} 4 \left( r_{ij}^{-12} - r_{ij}^{-6} \right)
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

### Lennard-Jones, N = 20

| Model | Final training loss | Rollout error | Energy drift per atom |
|---|---|---|---|
| GNN | 3.9e-2 | 11.2 | 128 |
| HGNN | 8.7e-4 | 1.68 | 0.51 |
| Invariant HGNN | 3.0e-2 | 1.56 | 0.060 |

![N = 20 rollout error](figs/lj_derivative_N20_error.png)
![N = 20 energy drift](figs/lj_derivative_N20_drift.png)
![N = 20 linear momentum drift](figs/lj_derivative_N20_momentum.png)
![N = 20 angular momentum drift](figs/lj_derivative_N20_angular.png)

### Size generalization

![Rollout error vs number of atoms](figs/lj_derivative_size.png)

Mean rollout error, approximate values read from the plot:

| Method | N = 4 | N = 8 | N = 13 | N = 20 |
|---|---|---|---|---|
| True H, leapfrog | 0.14 | 0.48 | 0.70 | 0.86 |
| True H, RK4 | 0.004 | 0.05 | 0.13 | 0.27 |
| GNN | 1.3 | 2.2 | 4.2 | 11.2 |
| HGNN | 0.44 | 0.97 | 1.3 | 1.7 |
| Invariant HGNN | 0.64 | 1.2 | 1.5 | 1.6 |

### Findings

- The HNN had about 10x lower maximum energy drift than the MLP.
- At N = 20, both Hamiltonian graph models had far lower error and energy drift than the plain GNN.
- The invariant HGNN had the lowest energy drift at N = 20, but the HGNN had lower rollout error at N = 4, 8 and 13.
- Error grew with N even for RK4 and leapfrog on the true Hamiltonian, so part of the growth is not due to the learned models.
- The classical solvers with the true Hamiltonian were more accurate and much faster than the learned models on Hénon-Heiles.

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
 
```bash
pip install jax equinox optax diffrax numpy matplotlib
cd hamiltonian_gnn
 
python tests.py a     # Stage A
python tests.py bc    # Stages B and C
```
