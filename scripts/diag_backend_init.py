"""Diagnostic: is the JAX vs PyTorch disagreement (results/repro_torch/COMPARISON.md) due to weight init?

The two WDCNN implementations share the architecture but not the initialiser:
  PyTorch (nn.Conv1d / nn.Linear defaults): w ~ U(-1/sqrt(fan_in), +1/sqrt(fan_in)), i.e. std
      1/sqrt(3 fan_in), and biases ~ the same uniform;
  JAX (models/wdcnn_jax.init): w ~ N(0, 2/fan_in) (He normal, std sqrt(2/fan_in), ~2.4x wider),
      output layer N(0, 1/fan_in), biases 0.
fan_in = in_channels x kernel width (conv) or input features (fc). BN layers start at gamma=1,
beta=0 in both.

This script swaps ONLY the initialiser, at run time, and then calls the unmodified experiment
scripts (repro_wdcnn.py E1/E3, e5_unseen_bearing.py). The model code in src/ is not changed:
  --backend torch --init jax     PyTorch WDCNN initialised like the JAX one
  --backend jax   --init torch   JAX WDCNN initialised like the PyTorch one
If initialisation explains the gap, each swapped run should move to the other backend's numbers.

Usage:  python scripts/diag_backend_init.py --backend jax --init torch --out <dir>
        python scripts/diag_backend_init.py --backend torch --init torch --out <dir>

Since commit 471123f both backends use the He-normal initialiser natively (models/wdcnn.py), so
"--init jax" is the normal run and is refused. "--init torch" restores PyTorch's default
U(+-1/sqrt(fan_in)) for either backend. The runs in results/repro_torch/diagnostics/ were made
before that commit, when "--backend torch --init jax" was the swap and the PyTorch native run
used PyTorch's default init.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def patch_torch_with_torch_default_init() -> None:
    """PyTorch WDCNN with nn.Conv1d / nn.Linear default init (the pre-471123f behaviour)."""
    from torch import nn
    import pdm.models.wdcnn as W

    class WDCNNTorchDefault(W.WDCNN):
        def reset_parameters(self):
            for m in self.modules():
                if isinstance(m, (nn.Conv1d, nn.Linear)):
                    m.reset_parameters()

    W.WDCNN = WDCNNTorchDefault   # WDCNNClassifier.fit looks WDCNN up in this module at call time


def patch_torch_with_jax_init() -> None:
    """Pre-471123f diagnostic (He init patched into PyTorch); now equals the native init. Kept
    for the record of how results/repro_torch/diagnostics/torch_jaxinit was produced."""
    import torch
    from torch import nn
    import pdm.models.wdcnn as W

    base = W.WDCNN

    class WDCNNJaxInit(base):
        def __init__(self, n_classes=10, first_kernel=64):
            super().__init__(n_classes, first_kernel)
            lin = [m for m in self.modules() if isinstance(m, nn.Linear)]
            with torch.no_grad():
                for m in self.modules():
                    if isinstance(m, (nn.Conv1d, nn.Linear)):
                        fan_in = m.weight[0].numel()
                        gain = 1.0 if m is lin[-1] else 2.0      # output layer: N(0, 1/fan_in)
                        m.weight.normal_(0.0, float(np.sqrt(gain / fan_in)))
                        m.bias.zero_()

    W.WDCNN = WDCNNJaxInit   # WDCNNClassifier.fit looks WDCNN up in this module at call time


def patch_jax_with_torch_init() -> None:
    import jax
    import jax.numpy as jnp
    import pdm.models.wdcnn_jax as J

    base_init = J.init

    def init_torch_style(key, n_classes=10, first_kernel=64):
        params, state = base_init(key, n_classes, first_kernel)   # same shapes / BN state
        keys = iter(jax.random.split(jax.random.fold_in(key, 7), 32))

        def uni(shape, fan_in):
            b = 1.0 / np.sqrt(fan_in)
            return jax.random.uniform(next(keys), shape, minval=-b, maxval=b)

        for p in params["conv"]:
            co, ci, k = p["w"].shape
            p["w"], p["b"] = uni((co, ci, k), ci * k), uni((co,), ci * k)
        for p in params["fc"]:
            fi, fo = p["w"].shape
            p["w"], p["b"] = uni((fi, fo), fi), uni((fo,), fi)
        return params, state

    J.init = init_torch_style   # WDCNNClassifier.fit looks init up in this module at call time


def patch_torch_drop_last() -> None:
    """PyTorch training skips the last partial batch of each epoch, like the JAX backend."""
    import functools
    import pdm.models.train as T
    T.fit = functools.partial(T.fit, drop_last=True)   # looked up by WDCNNClassifier.fit at call time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "jax"], required=True)
    ap.add_argument("--init", choices=["torch", "jax", "native"], default="native",
                    help="native = the backend's own (He normal in both since 471123f)")
    ap.add_argument("--drop-last", action="store_true",
                    help="torch only: skip the last partial training batch, as JAX does")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--exp", nargs="+", default=["E3", "E5"], choices=["E3", "E5"])
    a = ap.parse_args()
    if a.init == "jax":
        sys.exit("--init jax is the native initialiser of both backends since 471123f: use --init native")
    if a.init == "native" and not a.drop_last:
        sys.exit("nothing to swap: run the experiment scripts directly")
    if a.drop_last and a.backend != "torch":
        sys.exit("--drop-last applies to the torch backend (JAX always drops the partial batch)")
    if a.init == "torch":
        (patch_torch_with_torch_default_init if a.backend == "torch" else patch_jax_with_torch_init)()
    if a.drop_last:
        patch_torch_drop_last()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(
        f"Diagnostic run: backend {a.backend} with {a.init} weight initialisation"
        f"{', last partial batch dropped' if a.drop_last else ''} "
        f"(scripts/diag_backend_init.py), seeds {' '.join(a.seeds)}. Model code unchanged.\n",
        encoding="utf-8")
    if "E3" in a.exp:   # E1 training + E3 noise test, exactly as repro_wdcnn.py does it
        sys.argv = ["repro_wdcnn.py", "--exp", "E1", "E3", "--backend", a.backend,
                    "--seeds", *a.seeds, "--out", str(out / "results.jsonl")]
        _load_script("repro_wdcnn").main()
    if "E5" in a.exp:
        sys.argv = ["e5_unseen_bearing.py", "--backend", a.backend, "--seeds", *a.seeds,
                    "--out", str(out / "e5.jsonl")]
        _load_script("e5_unseen_bearing").main()


if __name__ == "__main__":
    main()
