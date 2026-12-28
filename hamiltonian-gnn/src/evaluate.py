import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .physics import henon_heiles, lennard_jones

def rollout_error(q_pred, p_pred, q_true, p_true):
    diff = jnp.concatenate([q_pred - q_true, p_pred - p_true], axis=-1)
    return jnp.linalg.norm(diff, axis=-1)


def energy_drift(q, p):
    dim = q.shape[-1]
    E = jax.vmap(henon_heiles)(q.reshape(-1, dim), p.reshape(-1, dim))
    E = E.reshape(q.shape[:-1])
    return jnp.abs(E - E[..., :1])


def evaluate(rollouts, q_true, p_true):
    results = {}
    for name, (q, p) in rollouts.items():
        results[name] = {
            "error": jnp.mean(rollout_error(q, p, q_true, p_true), axis=0),
            "drift": jnp.mean(energy_drift(q, p), axis=0),
        }
    return results

def evaluate_lj(rollouts, q_true, p_true):
    energy = jax.vmap(jax.vmap(lennard_jones))
    results = {}
    for name, (q, p) in rollouts.items():
        n_atoms = q.shape[-2]
        sq = jnp.sum((q - q_true) ** 2 + (p - p_true) ** 2, axis=-1)
        error = jnp.sqrt(jnp.mean(sq, axis=-1))

        E = energy(q, p)
        P = jnp.sum(p, axis=-2)
        L = jnp.sum(jnp.cross(q, p), axis=-2)

        series = {
            "error": error,
            "drift": jnp.abs(E - E[:, :1]) / n_atoms,
            "momentum": jnp.linalg.norm(P - P[:, :1], axis=-1),
            "angular": jnp.linalg.norm(L - L[:, :1], axis=-1),
        }
        results[name] = {k: jnp.mean(v, axis=0) for k, v in series.items()}
    return results

def plot_metric(results, key, dt, path, ylabel):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, metrics in results.items():
        y = metrics[key][1:] 
        t = dt * jnp.arange(1, y.shape[0] + 1)
        ax.plot(t, y, label=name)
    ax.set(xlabel="time", ylabel=ylabel, yscale="log")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_vs_size(by_size, path):
    sizes = sorted(by_size)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in by_size[sizes[0]]:
        errors = [float(jnp.mean(by_size[n][name]["error"])) for n in sizes]
        ax.plot(sizes, errors, marker="o", label=name)
    ax.set(xlabel="number of atoms", ylabel="mean rollout error", yscale="log")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)