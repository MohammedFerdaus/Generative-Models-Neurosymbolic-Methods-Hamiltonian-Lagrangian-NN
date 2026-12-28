import os
import sys
import time
 
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrand
 
from src.data import make_dataset, make_lj_dataset
from src.evaluate import evaluate, evaluate_lj, plot_metric, plot_vs_size
from src.model import GNN, HGNN, HNN, BaselineMLP
from src.physics import (
    dynamics,
    henon_heiles,
    leapfrog_step,
    lennard_jones,
    rk4_step,
    rollout,
)
from src.train import train
 
 
def timed_rollout(step_fn, f, q0, p0, dt, n_steps):
    @eqx.filter_jit
    def run(q0, p0):
        return jax.vmap(lambda a, b: rollout(step_fn, f, a, b, dt, n_steps))(q0, p0)
 
    jax.block_until_ready(run(q0, p0))  # compile first, so it isn't timed
    start = time.perf_counter()
    out = jax.block_until_ready(run(q0, p0))
    return out, time.perf_counter() - start
 
 
def stage_a(mode="derivative", steps=5000):
    os.makedirs("figs", exist_ok=True)
    k_train, k_test, k_mlp, k_hnn, k_batch = jrand.split(jrand.PRNGKey(0), 5)
 
    print("Generating data...")
    train_data = make_dataset(k_train, n_traj=200, n_steps=100)
    test_data = make_dataset(k_test, n_traj=20, n_steps=500)  # 5x the training horizon
    dt = train_data["dt"]
 
    models = {"MLP": BaselineMLP(k_mlp), "HNN": HNN(k_hnn)}
    for name, model in models.items():
        print(f"Training {name} ({mode} loss)...")
        models[name], losses = train(model, train_data, k_batch, mode=mode, steps=steps)
        print(f"  loss: {float(losses[0]):.3e} -> {float(losses[-1]):.3e}")
 
    q_true, p_true = test_data["q"], test_data["p"]
    q0, p0 = q_true[:, 0], p_true[:, 0]
    n_steps = q_true.shape[1] - 1
 
    def true_f(q, p):
        return dynamics(henon_heiles, q, p)
 
    # classical solvers on the true H, then the learned models, all at the same dt
    runs = {
        "true H, leapfrog": (leapfrog_step, true_f),
        "true H, RK4": (rk4_step, true_f),
    }
    for name, model in models.items():
        runs[name] = (rk4_step, model.vector_field)
 
    rollouts, times = {}, {}
    for name, (step_fn, f) in runs.items():
        rollouts[name], times[name] = timed_rollout(step_fn, f, q0, p0, dt, n_steps)
 
    results = evaluate(rollouts, q_true, p_true)
 
    print(f"\n{'method':<20}{'mean error':>14}{'max drift':>14}{'time (ms)':>12}")
    for name, m in results.items():
        print(
            f"{name:<20}{float(jnp.mean(m['error'])):>14.3e}"
            f"{float(jnp.max(m['drift'])):>14.3e}{1000 * times[name]:>12.2f}"
        )
 
    plot_metric(results, "error", dt, f"figs/a_{mode}_error.png", "rollout error")
    plot_metric(results, "drift", dt, f"figs/a_{mode}_drift.png", "energy drift")
    print("\nPlots saved to figs/")
 
 
def stage_bc(mode="derivative", steps=10000):
    os.makedirs("figs", exist_ok=True)
    k_data, k_test, k_gnn, k_hgnn, k_inv, k_batch = jrand.split(jrand.PRNGKey(1), 6)
 
    print("Generating training data (N = 3, 4, 5)...")
    train_data = [
        make_lj_dataset(k, n_traj=200, n_atoms=n)
        for k, n in zip(jrand.split(k_data, 3), (3, 4, 5))
    ]
 
    models = {
        "GNN": GNN(k_gnn),
        "HGNN": HGNN(k_hgnn),
        "Invariant HGNN": HGNN(k_inv, invariant=True),
    }
    for name, model in models.items():
        print(f"Training {name} ({mode} loss)...")
        models[name], losses = train(model, train_data, k_batch, mode=mode, steps=steps)
        print(f"  loss: {float(losses[0]):.3e} -> {float(losses[-1]):.3e}")
 
    def true_f(q, p):
        return dynamics(lennard_jones, q, p)
 
    runs = {
        "true H, leapfrog": (leapfrog_step, true_f),
        "true H, RK4": (rk4_step, true_f),
    }
    for name, model in models.items():
        runs[name] = (rk4_step, model.vector_field)
    # H = T(p) + V(q) is separable, so leapfrog is symplectic for the learned model too
    runs["Invariant HGNN, leapfrog"] = (leapfrog_step, models["Invariant HGNN"].vector_field)
 
    by_size = {}
    sizes = (4, 8, 13, 20)
    for k, n in zip(jrand.split(k_test, len(sizes)), sizes):
        test = make_lj_dataset(k, n_traj=20, n_atoms=n, n_steps=500)
        q_true, p_true, dt = test["q"], test["p"], test["dt"]
 
        rollouts, times = {}, {}
        for name, (step_fn, f) in runs.items():
            rollouts[name], times[name] = timed_rollout(
                step_fn, f, q_true[:, 0], p_true[:, 0], dt, q_true.shape[1] - 1)
 
        results = evaluate_lj(rollouts, q_true, p_true)
        by_size[n] = results
 
        print(f"\nN = {n}")
        print(f"{'method':<26}{'error':>11}{'E drift/atom':>14}{'P drift':>11}{'L drift':>11}{'ms':>10}")
        for name, m in results.items():
            print(
                f"{name:<26}{float(jnp.mean(m['error'])):>11.2e}"
                f"{float(jnp.max(m['drift'])):>14.2e}"
                f"{float(jnp.max(m['momentum'])):>11.2e}"
                f"{float(jnp.max(m['angular'])):>11.2e}{1000 * times[name]:>10.1f}"
            )
 
        labels = {"error": "rollout error", "drift": "energy drift per atom",
                  "momentum": "linear momentum drift", "angular": "angular momentum drift"}
        for key, label in labels.items():
            plot_metric(results, key, dt, f"figs/lj_{mode}_N{n}_{key}.png", label)
 
    plot_vs_size(by_size, f"figs/lj_{mode}_size.png")
    print("\nPlots saved to figs/")
 
 
if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "a"
    mode = sys.argv[2] if len(sys.argv) > 2 else "derivative"
 
    if stage == "a":
        stage_a(mode)
    elif stage == "bc":
        stage_bc(mode)
    else:
        raise ValueError(f"Stage {stage!r} isn't written yet")
 