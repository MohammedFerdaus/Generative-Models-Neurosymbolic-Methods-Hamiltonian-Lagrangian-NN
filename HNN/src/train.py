import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrand
import optax

from .physics import rk4_step, rollout

def derivative_loss(model, batch):
    q, p, dq, dp = batch  
    dq_pred, dp_pred = jax.vmap(model.vector_field)(q, p)

    return jnp.mean((dq_pred - dq) ** 2) + jnp.mean((dp_pred - dp) ** 2)

def trajectory_loss(model, batch, dt):
    q_win, p_win = batch  
    n_steps = q_win.shape[1] - 1

    def one(q0, p0):
        return rollout(rk4_step, model.vector_field, q0, p0, dt, n_steps)

    q_pred, p_pred = jax.vmap(one)(q_win[:, 0], p_win[:, 0])

    return jnp.mean((q_pred - q_win) ** 2) + jnp.mean((p_pred - p_win) ** 2)

def sample_batch(key, data, batch_size, mode, window):
    n_traj, n_times = data["q"].shape[:2]
    k1, k2 = jrand.split(key)
    rows = jrand.randint(k1, (batch_size,), 0, n_traj)

    if mode == "derivative":
        t = jrand.randint(k2, (batch_size,), 0, n_times)
        return tuple(data[name][rows, t] for name in ("q", "p", "dq", "dp"))

    starts = jrand.randint(k2, (batch_size,), 0, n_times - window)
    idx = starts[:, None] + jnp.arange(window + 1)[None, :]

    return data["q"][rows[:, None], idx], data["p"][rows[:, None], idx]

def train(model, data, key,
          mode="derivative", steps=5000,
          batch_size=256, lr=1e-3, window=10):
    if mode not in ("derivative", "trajectory"):
        raise ValueError(f"Unknown mode: {mode!r}")

    datasets = data if isinstance(data, list) else [data]
    dt = datasets[0]["dt"]

    optim = optax.adam(lr)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def step(model, opt_state, batch):
        if mode == "derivative":
            loss, grads = eqx.filter_value_and_grad(derivative_loss)(model, batch)
        else:
            loss, grads = eqx.filter_value_and_grad(trajectory_loss)(model, batch, dt)

        updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)

        return model, opt_state, loss

    losses = []
    for i in range(steps):
        key, sub = jrand.split(key)
        batch = sample_batch(sub, datasets[i % len(datasets)], batch_size, mode, window)
        model, opt_state, loss = step(model, opt_state, batch)
        losses.append(loss)

    return model, losses