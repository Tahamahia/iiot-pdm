"""WDCNN in JAX (CPU-friendly twin of models/wdcnn.py).

Same architecture as the PyTorch implementation (Zhang et al. 2017, Table 2).
Having two independent implementations lets results be cross-checked: the
PyTorch one is meant for the GPU workstation, this one runs anywhere.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

# (out_ch, in_ch, kernel, stride, (pad_left, pad_right))
def _conv_spec(first_kernel: int):
    p = max((first_kernel - 16) // 2, 0)
    return [(16, 1, first_kernel, 16, (p, p)), (32, 16, 3, 1, (1, 1)), (64, 32, 3, 1, (1, 1)),
            (64, 64, 3, 1, (1, 1)), (64, 64, 3, 1, (0, 0))]


def init(key, n_classes: int = 10, first_kernel: int = 64):
    """He-normal weights N(0, 2/fan_in), output layer N(0, 1/fan_in), zero biases, BN gamma=1,
    beta=0: the same initialiser as models/wdcnn.WDCNN.reset_parameters (see its docstring)."""
    params, state = {"conv": [], "fc": []}, {"bn": []}
    keys = jax.random.split(key, 8)
    for i, (co, ci, k, _, _) in enumerate(_conv_spec(first_kernel)):
        std = np.sqrt(2.0 / (ci * k))
        params["conv"].append({"w": jax.random.normal(keys[i], (co, ci, k)) * std, "b": jnp.zeros(co),
                               "g": jnp.ones(co), "beta": jnp.zeros(co)})
        state["bn"].append({"mean": jnp.zeros(co), "var": jnp.ones(co)})
    params["fc"].append({"w": jax.random.normal(keys[5], (192, 100)) * np.sqrt(2 / 192), "b": jnp.zeros(100),
                         "g": jnp.ones(100), "beta": jnp.zeros(100)})
    state["bn"].append({"mean": jnp.zeros(100), "var": jnp.ones(100)})
    params["fc"].append({"w": jax.random.normal(keys[6], (100, n_classes)) * np.sqrt(1 / 100),
                         "b": jnp.zeros(n_classes)})
    return params, state


def _bn(x, p, s, axes, train, eps=1e-5):
    if train:
        mean, var = x.mean(axes), x.var(axes)
    else:
        mean, var = s["mean"], s["var"]
    shape = (1, -1, 1) if x.ndim == 3 else (1, -1)
    xn = (x - mean.reshape(shape)) / jnp.sqrt(var.reshape(shape) + eps)
    return xn * p["g"].reshape(shape) + p["beta"].reshape(shape), (mean, var)


def apply(params, state, x, train: bool, first_kernel: int = 64):
    """Returns logits and the batch statistics of every BN layer."""
    h = x[:, None, :]
    stats = []
    for p, s, (_, _, _, stride, pad) in zip(params["conv"], state["bn"][:5], _conv_spec(first_kernel)):
        h = jax.lax.conv_general_dilated(h, p["w"], (stride,), [pad], dimension_numbers=("NCH", "OIH", "NCH"))
        h = h + p["b"][None, :, None]
        h, st = _bn(h, p, s, (0, 2), train)
        stats.append(st)
        h = jax.nn.relu(h)
        n, c, w = h.shape
        h = h[:, :, : w - w % 2].reshape(n, c, w // 2, 2).max(-1)
    h = h.reshape(h.shape[0], -1)
    p = params["fc"][0]
    h = h @ p["w"] + p["b"]
    h, st = _bn(h, p, state["bn"][5], (0,), train)
    stats.append(st)
    h = jax.nn.relu(h)
    p = params["fc"][1]
    return h @ p["w"] + p["b"], stats


def _loss(params, state, x, y, fk):
    logits, stats = apply(params, state, x, True, fk)
    logp = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.take_along_axis(logp, y[:, None], 1)), stats


@partial(jax.jit, static_argnames=("fk",))
def _step(params, state, opt, x, y, lr, fk):
    (loss, stats), g = jax.value_and_grad(_loss, has_aux=True)(params, state, x, y, fk)
    m, v, t = opt
    t = t + 1
    m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    mh = jax.tree_util.tree_map(lambda a: a / (1 - 0.9**t), m)
    vh = jax.tree_util.tree_map(lambda a: a / (1 - 0.999**t), v)
    params = jax.tree_util.tree_map(lambda p, a, b: p - lr * a / (jnp.sqrt(b) + 1e-8), params, mh, vh)
    n = x.shape[0]
    new_bn = []
    for s, (mean, var) in zip(state["bn"], stats):   # running stats, momentum 0.1, unbiased var
        new_bn.append({"mean": 0.9 * s["mean"] + 0.1 * mean,
                       "var": 0.9 * s["var"] + 0.1 * var * n / (n - 1)})
    return params, {"bn": new_bn}, (m, v, t), loss


@partial(jax.jit, static_argnames=("fk",))
def _logits_eval(params, state, x, fk):
    return apply(params, state, x, False, fk)[0]


@partial(jax.jit, static_argnames=("fk",))
def _batch_stats(params, state, x, fk):
    return apply(params, state, x, True, fk)[1]


class WDCNNClassifier:
    """Scikit-learn-style wrapper: fit / predict / adapt_bn."""

    def __init__(self, n_classes=10, first_kernel=64, epochs=30, batch=64, lr=1e-3, seed=0):
        self.nc, self.fk, self.epochs, self.batch, self.lr, self.seed = n_classes, first_kernel, epochs, batch, lr, seed

    def fit(self, x, y):
        key = jax.random.PRNGKey(self.seed)
        self.params, self.state = init(key, self.nc, self.fk)
        zeros = jax.tree_util.tree_map(jnp.zeros_like, self.params)
        opt = (zeros, zeros, 0)
        rng = np.random.default_rng(self.seed)
        x = np.asarray(x, np.float32); y = np.asarray(y, np.int32)
        nb = len(x) // self.batch            # drop the last partial batch (static shapes for jit)
        for ep in range(self.epochs):
            lr = 0.5 * self.lr * (1 + np.cos(np.pi * ep / self.epochs))   # cosine schedule
            perm = rng.permutation(len(x))
            for i in range(nb):
                idx = perm[i * self.batch:(i + 1) * self.batch]
                self.params, self.state, opt, _ = _step(self.params, self.state, opt,
                                                        x[idx], y[idx], lr, self.fk)
        self._trained_state = self.state
        return self

    def predict(self, x, batch=500):
        x = np.asarray(x, np.float32)
        out = [np.asarray(_logits_eval(self.params, self.state, x[i:i + batch], self.fk)).argmax(1)
               for i in range(0, len(x), batch)]
        return np.concatenate(out)

    def adapt_bn(self, x_target, batch=500):
        """AdaBN: replace BN statistics with the average batch statistics of unlabelled target data."""
        # shuffle so every batch mixes all classes: per-batch variances then estimate the
        # population variance (class-sorted batches would miss the between-class spread)
        x_target = np.asarray(x_target, np.float32)[np.random.default_rng(0).permutation(len(x_target))]
        acc = None
        nbat = 0
        for i in range(0, len(x_target) - batch + 1, batch):
            st = _batch_stats(self.params, self.state, x_target[i:i + batch], self.fk)
            st = [(np.asarray(m), np.asarray(v) * batch / (batch - 1)) for m, v in st]
            acc = st if acc is None else [(a[0] + b[0], a[1] + b[1]) for a, b in zip(acc, st)]
            nbat += 1
        self.state = {"bn": [{"mean": jnp.asarray(m / nbat), "var": jnp.asarray(v / nbat)} for m, v in acc]}
        return self

    def reset_bn(self):
        self.state = self._trained_state
        return self
