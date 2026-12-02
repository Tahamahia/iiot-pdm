"""Shared Harmonic Detector (SHD): a small physics-structured classifier on DAES input.

Input: DAES, shape (3, n_cells): channels = BPFI-, BPFO-, 2BSF-aligned envelope spectra.

Architecture (about 1 k parameters):
    per channel, with the SAME weights for all three channels:
        conv1d(1 -> c1, k=5) + ReLU
        conv1d(c1 -> c2, k=5, dilation 3) + ReLU      receptive field +/- 0.25 units:
                                                      the peak and its sidebands/background
        harmonic pooling: for h = 1..H, max over the cells within +/-(1+h) cells of u = h
                                                      (tolerance grows with h because rolling
                                                       elements slip by 1-2 %)
        linear (c2*H -> 1)                            evidence score s_d of "a comb of peaks
                                                      at the harmonics of f_d"
    logits = [ b0,  a_IR s_IR + b_IR,  a_OR s_OR + b_OR,  a_B s_B + b_B ]

Because the detector is shared, the network has to learn *what a defect comb looks like*,
not what one particular test rig looks like: an inner-race fault is the comb in the BPFI
channel, an outer-race fault the same kind of comb in the BPFO channel. b0 acts as the
learned "healthy" threshold. With shared=False each channel gets its own detector
(ablation).
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..dsp.daes import harmonic_index


def _pool_index(n_harm: int, ppu: int, u_min: float):
    w = 1 + n_harm
    off = np.arange(-w, w + 1)
    idx = np.stack([harmonic_index(h, n_harm, ppu, u_min) + off for h in range(1, n_harm + 1)])
    mask = np.stack([np.abs(off) <= 1 + h for h in range(1, n_harm + 1)])
    return idx, mask


def _conv(x, w, b, dil=1):
    k = w.shape[-1]
    pad = (k - 1) * dil // 2
    y = jax.lax.conv_general_dilated(x, w, (1,), [(pad, pad)], rhs_dilation=(dil,),
                                     dimension_numbers=("NCH", "OIH", "NCH"))
    return y + b[None, :, None]


def _detector(p, x, idx, mask):
    """x: (B, n_cells) one DAES channel -> (B,) evidence score."""
    h = jax.nn.relu(_conv(x[:, None, :], p["w1"], p["b1"]))
    h = jax.nn.relu(_conv(h, p["w2"], p["b2"], dil=3))            # (B, c2, n_cells)
    g = h[:, :, idx]                                               # (B, c2, H, 2W+1)
    g = jnp.where(mask[None, None], g, -1e9).max(-1)               # (B, c2, H)
    return g.reshape(g.shape[0], -1) @ p["wh"] + p["bh"]


def _init_detector(key, c1, c2, n_harm):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"w1": jax.random.normal(k1, (c1, 1, 5)) * np.sqrt(2 / 5), "b1": jnp.zeros(c1),
            "w2": jax.random.normal(k2, (c2, c1, 5)) * np.sqrt(2 / (5 * c1)), "b2": jnp.zeros(c2),
            "wh": jax.random.normal(k3, (c2 * n_harm,)) * np.sqrt(1 / (c2 * n_harm)), "bh": jnp.zeros(())}


def init(key, shared=True, c1=8, c2=16, n_harm=4):
    if shared:
        det = _init_detector(key, c1, c2, n_harm)
    else:
        det = jax.vmap(lambda k: _init_detector(k, c1, c2, n_harm))(jax.random.split(key, 3))
    return {"det": det, "a": jnp.ones(3), "b": jnp.zeros(3), "b0": jnp.zeros(())}


def scores(params, X, idx, mask, shared=True):
    """Evidence score per defect channel, shape (B, 3)."""
    if shared:
        return jax.vmap(lambda xc: _detector(params["det"], xc, idx, mask), in_axes=1, out_axes=1)(X)
    return jax.vmap(lambda p, xc: _detector(p, xc, idx, mask), in_axes=(0, 1), out_axes=1)(params["det"], X)


def logits(params, X, idx, mask, shared=True):
    s = scores(params, X, idx, mask, shared)
    z = s * params["a"] + params["b"]
    return jnp.concatenate([jnp.broadcast_to(params["b0"], (X.shape[0], 1)), z], axis=1)


class HarmonicNetClassifier:
    """fit / predict / predict_proba on DAES arrays (n, 3, n_cells); labels 0..3 = Normal, IR, OR, B."""

    def __init__(self, shared=True, c1=8, c2=16, n_harm=4, ppu=32, u_min=0.25,
                 epochs=60, batch=128, lr=3e-3, wd=1e-4, balanced=True, seed=0):
        self.shared, self.c1, self.c2, self.n_harm = shared, c1, c2, n_harm
        self.epochs, self.batch, self.lr, self.wd, self.balanced, self.seed = epochs, batch, lr, wd, balanced, seed
        idx, mask = _pool_index(n_harm, ppu, u_min)
        self.idx, self.mask = jnp.asarray(idx), jnp.asarray(mask)

    def _make_step(self):
        shared, idx, mask, wd = self.shared, self.idx, self.mask, self.wd

        def loss(p, x, y, cw):
            lp = jax.nn.log_softmax(logits(p, x, idx, mask, shared))
            nll = -jnp.take_along_axis(lp, y[:, None], 1)[:, 0]
            l2 = sum(jnp.sum(v ** 2) for k, v in jax.tree_util.tree_leaves_with_path(p)
                     if "w" in jax.tree_util.keystr(k))
            return jnp.sum(cw[y] * nll) / jnp.sum(cw[y]) + wd * l2

        @jax.jit
        def step(p, m, v, t, x, y, cw, lr):
            l, g = jax.value_and_grad(loss)(p, x, y, cw)
            t = t + 1
            m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
            v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
            p = jax.tree_util.tree_map(
                lambda p_, m_, v_: p_ - lr * (m_ / (1 - 0.9 ** t)) / (jnp.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8),
                p, m, v)
            return p, m, v, t, l

        return step

    def fit(self, D, y):
        D = np.asarray(D, np.float32); y = np.asarray(y, np.int32)
        counts = np.bincount(y, minlength=4).astype(np.float32)
        cw = (counts.sum() / (4 * np.maximum(counts, 1))) if self.balanced else np.ones(4, np.float32)
        cw = jnp.asarray(cw, jnp.float32)
        p = init(jax.random.PRNGKey(self.seed), self.shared, self.c1, self.c2, self.n_harm)
        m = jax.tree_util.tree_map(jnp.zeros_like, p); v = jax.tree_util.tree_map(jnp.zeros_like, p)
        t = jnp.zeros((), jnp.float32)
        step = self._make_step()
        rng = np.random.default_rng(self.seed)
        nb = max(1, len(D) // self.batch)
        for ep in range(self.epochs):
            lr = 0.5 * self.lr * (1 + np.cos(np.pi * ep / self.epochs))
            perm = rng.permutation(len(D))
            for i in range(nb):
                j = perm[i * self.batch:(i + 1) * self.batch]
                p, m, v, t, _ = step(p, m, v, t, D[j], y[j], cw, lr)
        self.params = p
        return self

    def predict_proba(self, D, batch=1024):
        D = np.asarray(D, np.float32)
        f = jax.jit(lambda p, x: jax.nn.softmax(logits(p, x, self.idx, self.mask, self.shared)))
        return np.concatenate([np.asarray(f(self.params, D[i:i + batch])) for i in range(0, len(D), batch)])

    def predict(self, D):
        return self.predict_proba(D).argmax(1)

    def evidence(self, D):
        """Per-defect evidence scores (n, 3): the explanation of each decision."""
        D = np.asarray(D, np.float32)
        return np.asarray(scores(self.params, D, self.idx, self.mask, self.shared))
