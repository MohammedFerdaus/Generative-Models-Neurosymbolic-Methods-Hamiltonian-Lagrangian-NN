import jax
import jax.numpy as jnp
import diffrax

def henon_heiles(q, p):
    x, y = q
    kinetic = 0.5 * jnp.sum(p**2)
    harmonic = 0.5 * jnp.sum(q**2)
    coupling = x**2 * y - y**3 / 3

    return kinetic + harmonic + coupling

def lennard_jones(q, p):
    N = q.shape[0]
    i, j = jnp.triu_indices(N, k=1)

    diff = q[i] - q[j]
    r2 = jnp.sum(diff**2, axis=-1)
    inv_r6 = 1.0 / (r2**3)

    potential = jnp.sum(4.0 * (inv_r6**2 - inv_r6))
    kinetic = 0.5 * jnp.sum(p**2)

    return kinetic + potential

def dynamics(H, q, p):
    dHdq, dHdp = jax.grad(H, argnums=(0, 1))(q, p)

    return dHdp, -dHdq

def leapfrog_step(f, q, p, dt):
    p_half = p + 0.5 * dt * f(q, p)[1]
    q_new = q + dt * f(q, p_half)[0]
    p_new = p_half + 0.5 * dt * f(q_new, p_half)[1]

    return q_new, p_new

def rk4_step(f, q, p, dt):
    k1q, k1p = f(q, p)
    k2q, k2p = f(q + 0.5 * dt * k1q, p + 0.5 * dt * k1p)
    k3q, k3p = f(q + 0.5 * dt * k2q, p + 0.5 * dt * k2p)
    k4q, k4p = f(q + dt * k3q, p + dt * k3p)

    q_new = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
    p_new = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)

    return q_new, p_new

def rollout(step_fn, f, q0, p0, dt, n_steps):
    def body(carry, _):
        q, p = carry
        q, p = step_fn(f, q, p, dt)

        return (q, p), (q, p)

    _, (qs, ps) = jax.lax.scan(body, (q0, p0), None, length=n_steps)
    qs = jnp.concatenate([q0[None], qs], axis=0)
    ps = jnp.concatenate([p0[None], ps], axis=0)

    return qs, ps

def reference_rollout(f, q0, p0, dt, n_steps):
    def field(t, y, args):
        q, p = y

        return f(q, p)

    ts = dt * jnp.arange(n_steps + 1)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(field),
        diffrax.Dopri8(), t0=0.0,
        t1=ts[-1], dt0=dt,
        y0=(q0, p0), saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=1e-12, atol=1e-12),
        max_steps=1_000_000)
    qs, ps = sol.ys

    return qs, ps