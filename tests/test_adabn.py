"""Exact AdaBN: population statistics of every BN input, layer by layer, in both backends."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")

from pdm.models import wdcnn as W          # noqa: E402
from pdm.models import wdcnn_jax as J      # noqa: E402


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, 2048)) * rng.uniform(0.5, 2.0, (n, 1))).astype(np.float32)


def _jax_model(seed=0, nc=4):
    params, state = J.init(jax.random.PRNGKey(seed), nc)
    # non-trivial BN affine parameters and running statistics, as after training
    rng = np.random.default_rng(seed + 1)
    for p in params["conv"] + params["fc"][:1]:
        p["g"] = p["g"] * rng.uniform(0.5, 1.5, p["g"].shape).astype(np.float32)
        p["beta"] = p["beta"] + rng.normal(0, 0.1, p["beta"].shape).astype(np.float32)
    state = {"bn": [{"mean": b["mean"] + 0.3, "var": b["var"] * 2.0} for b in state["bn"]]}
    return params, state


def _torch_from_jax(params, state, nc=4):
    """PyTorch WDCNN holding exactly the JAX weights and BN state."""
    m = W.WDCNN(nc).eval()
    convs = [mod for mod in m.modules() if isinstance(mod, torch.nn.Conv1d)]
    lins = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear)]
    bns = [mod for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm1d)]
    t = lambda a: torch.as_tensor(np.array(a))
    with torch.no_grad():
        for c, p in zip(convs, params["conv"]):
            c.weight.copy_(t(p["w"])); c.bias.copy_(t(p["b"]))
        for l, p in zip(lins, params["fc"]):
            l.weight.copy_(t(p["w"]).T); l.bias.copy_(t(p["b"]))
        for bn, p, s in zip(bns, params["conv"] + params["fc"][:1], state["bn"]):
            bn.weight.copy_(t(p["g"])); bn.bias.copy_(t(p["beta"]))
            bn.running_mean.copy_(t(s["mean"])); bn.running_var.copy_(t(s["var"]))
    return m


def _reference_jax(params, state, x):
    """Full-batch reference: for each BN layer in order, its input over ALL target windows at once
    (eval mode, earlier layers already set to their reference statistics), mean and population var."""
    bn = [dict(b) for b in state["bn"]]
    for k in range(len(bn)):
        ins = []
        J.apply(params, {"bn": bn}, x, False, 64, bn_inputs=ins)
        h = np.asarray(ins[k], np.float64)
        axes = (0, 2) if h.ndim == 3 else (0,)
        bn[k] = {"mean": h.mean(axes), "var": h.var(axes)}
    return bn


def test_jax_exact_adabn_equals_full_batch_statistics_and_ignores_batch_size():
    params, state = _jax_model()
    x = _data()
    ref = _reference_jax(params, state, x)
    for batch in (500, 64, 37):
        got = J.exact_adabn_state(params, state, x, 64, batch)["bn"]
        for r, g in zip(ref, got):
            np.testing.assert_allclose(np.asarray(g["mean"]), r["mean"], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(g["var"]), r["var"], atol=1e-5, rtol=1e-5)


def test_torch_exact_adabn_equals_full_batch_statistics_and_ignores_batch_size():
    params, state = _jax_model()
    x = torch.as_tensor(_data())
    ref = _torch_from_jax(params, state)
    bns = [m for m in ref.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    with torch.no_grad():                        # full-batch reference, layer by layer
        for bn in bns:
            seen = {}
            h = bn.register_forward_pre_hook(lambda mod, inp: seen.__setitem__("x", inp[0].double()))
            ref(x)
            h.remove()
            a = seen["x"]
            dims = (0, 2) if a.dim() == 3 else (0,)
            bn.running_mean.copy_(a.mean(dims)); bn.running_var.copy_(a.var(dims, unbiased=False))
    for batch in (500, 64, 37):
        m = _torch_from_jax(params, state)
        W.adapt_bn(m, x, batch=batch)
        for b_ref, b in zip(bns, [mm for mm in m.modules() if isinstance(mm, torch.nn.BatchNorm1d)]):
            torch.testing.assert_close(b.running_mean, b_ref.running_mean, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(b.running_var, b_ref.running_var, atol=1e-5, rtol=1e-5)


def test_torch_and_jax_exact_adabn_agree_for_same_weights_and_data():
    params, state = _jax_model(seed=3)
    x = _data(seed=4)
    got_j = J.exact_adabn_state(params, state, x, 64, 128)["bn"]
    m = _torch_from_jax(params, state)
    W.adapt_bn(m, torch.as_tensor(x), batch=128)
    bns = [mm for mm in m.modules() if isinstance(mm, torch.nn.BatchNorm1d)]
    for k, (bj, bt) in enumerate(zip(got_j, bns)):
        np.testing.assert_allclose(bt.running_mean.numpy(), np.asarray(bj["mean"]), atol=1e-5, rtol=1e-4,
                                   err_msg=f"mean, BN layer {k}")
        np.testing.assert_allclose(bt.running_var.numpy(), np.asarray(bj["var"]), atol=1e-5, rtol=1e-4,
                                   err_msg=f"var, BN layer {k}")
    # and the adapted networks predict the same classes
    m.eval()
    with torch.no_grad():
        pt = m(torch.as_tensor(x)).argmax(1).numpy()
    pj = np.asarray(J.apply(params, {"bn": got_j}, x, False, 64)[0]).argmax(1)
    assert (pt == pj).mean() > 0.99
