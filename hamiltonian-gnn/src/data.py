import itertools

import jax
import jax.numpy as jnp
import jax.random as jrand
import numpy as np

from .physics import dynamics, henon_heiles, lennard_jones, reference_rollout

def sample_initial_conditions(key, n, e_max=1 / 6):
    kq, kp = jrand.split(key)
    n_candidates = 20 * n

    q = jrand.uniform(kq, (n_candidates, 2), minval=-0.5, maxval=0.5)
    p = jrand.uniform(kp, (n_candidates, 2), minval=-0.5, maxval=0.5)

    energy = jax.vmap(henon_heiles)(q, p)
    (idx,) = jnp.nonzero(energy < e_max, size=n, fill_value=-1)

    return q[idx], p[idx]

def make_dataset(key, n_traj, dt=0.1, n_steps=100, noise_std=0.0):
    k_ic, k_q, k_p = jrand.split(key, 3)
    q0, p0 = sample_initial_conditions(k_ic, n_traj)

    def f(q, p):
        return dynamics(henon_heiles, q, p)

    q, p = jax.vmap(lambda a, b: reference_rollout(f, a, b, dt, n_steps))(q0, p0)
    dq, dp = jax.vmap(jax.vmap(f))(q, p)

    if noise_std > 0.0:
        q = q + noise_std * jrand.normal(k_q, shape=q.shape)
        p = p + noise_std * jrand.normal(k_p, shape=p.shape)

    return {"q": q, "p": p, "dq": dq, "dp": dp, "dt": dt}

def lattice_sites(n_sites, spacing=1.12):
    pts = np.array(list(itertools.product(range(-3, 4), repeat=3)))
    pts = pts[pts.sum(axis=1) % 2 == 0]
    order = np.argsort(np.linalg.norm(pts, axis=1), kind="stable")
    return pts[order[:n_sites]] * spacing / np.sqrt(2.0)

def sample_lj(key, n_traj, n_atoms, jitter=0.05, p_scale=0.3):
    sites = jnp.array(lattice_sites(2 * n_atoms))

    def one(k):
        k1, k2, k3 = jrand.split(k, 3)
        pick = jrand.choice(k1, sites.shape[0], shape=(n_atoms,), replace=False)
        q = sites[pick] + jitter * jrand.normal(k2, (n_atoms, 3))
        p = p_scale * jrand.normal(k3, (n_atoms, 3))
        p = p - jnp.mean(p, axis=0)  # zero total momentum
        q = q - jnp.mean(q, axis=0)  # centred at the origin
        return q, p

    return jax.vmap(one)(jrand.split(key, n_traj))

def make_lj_dataset(key, n_traj, n_atoms, dt=0.01, n_steps=100):
    q0, p0 = sample_lj(key, n_traj, n_atoms)

    def f(q, p):
        return dynamics(lennard_jones, q, p)

    q, p = jax.vmap(lambda a, b: reference_rollout(f, a, b, dt, n_steps))(q0, p0)
    dq, dp = jax.vmap(jax.vmap(f))(q, p)

    return {"q": q, "p": p, "dq": dq, "dp": dp, "dt": dt}