import jax
import numpy as np
import jax.numpy as jnp
import equinox as eqx
from .physics import dynamics

class BaselineMLP(eqx.Module):
    net: eqx.nn.MLP

    def __init__(self, key, dim=2, width=128, depth=3):
        self.net = eqx.nn.MLP(
            in_size=2 * dim,
            out_size=2 * dim,
            width_size=width,
            depth=depth,
            activation=jax.nn.tanh,
            key=key)

    def vector_field(self, q, p):
        x = jnp.concatenate([q, p], axis=-1)
        out = self.net(x)
        dim = q.shape[-1]
        dq, dp = out[..., :dim], out[..., dim:]
        
        return dq, dp

class HNN(eqx.Module):
    net: eqx.nn.MLP

    def __init__(self, key, dim=2, width=128, depth=3):
        self.net = eqx.nn.MLP(
            in_size=2 * dim,
            out_size=1,
            width_size=width,
            depth=depth,
            activation=jax.nn.tanh,
            key=key)

    def energy(self, q, p):
        x = jnp.concatenate([q, p], axis=-1)
        
        return jnp.squeeze(self.net(x), axis=-1)

    def vector_field(self, q, p):
        return dynamics(self.energy, q, p)

def pair_features(q, invariant):
    n = q.shape[0]
    idx = jnp.arange(n)
    i, j = jnp.meshgrid(idx, idx, indexing="ij")
    mask = i != j
    i, j = np.nonzero(~np.eye(n, dtype=bool))                  
    d = q[i] - q[j]
    r = jnp.linalg.norm(d, axis=-1, keepdims=True)  
    eps = 1e-8
    radial = jnp.concatenate([r, 1.0 / (r + eps)], axis=-1)  
    feats = radial if invariant else jnp.concatenate([d, radial], axis=-1) 
    
    return feats, i

class GNN(eqx.Module):
    edge_net: eqx.nn.MLP
    node_net: eqx.nn.MLP

    def __init__(self, key, hidden=64, width=128, depth=2):
        k1, k2 = jax.random.split(key)
        self.edge_net = eqx.nn.MLP(
            in_size=5,
            out_size=hidden,
            width_size=width,
            depth=depth,
            activation=jax.nn.tanh,
            key=k1)
        
        self.node_net = eqx.nn.MLP(
            in_size=hidden,
            out_size=3,
            width_size=width,
            depth=depth,
            activation=jax.nn.tanh,
            key=k2)

    def vector_field(self, q, p):
        feats, i = pair_features(q, invariant=False)
        messages = jax.vmap(self.edge_net)(feats)
        agg = jnp.zeros((q.shape[0], messages.shape[-1]), dtype=messages.dtype)
        agg = agg.at[i].add(messages)
        accel = jax.vmap(self.node_net)(agg)
        
        return p, accel 

class HGNN(eqx.Module):
    pair_net: eqx.nn.MLP
    invariant: bool = eqx.field(static=True)

    def __init__(self, key, invariant=False, width=128, depth=3):
        self.invariant = invariant
        in_size = 2 if invariant else 5
        self.pair_net = eqx.nn.MLP(
            in_size=in_size,
            out_size=1,
            width_size=width,
            depth=depth,
            activation=jax.nn.tanh,
            key=key)

    def energy(self, q, p):
        feats, _ = pair_features(q, invariant=self.invariant)
        phi = jnp.squeeze(jax.vmap(self.pair_net)(feats), axis=-1) 
        potential = 0.5 * jnp.sum(phi)  
        kinetic = 0.5 * jnp.sum(p ** 2)
        
        return potential + kinetic

    def vector_field(self, q, p):
        return dynamics(self.energy, q, p)