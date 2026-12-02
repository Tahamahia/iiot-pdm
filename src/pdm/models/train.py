"""Minimal, reproducible training loop (CPU or GPU)."""
from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def enable_determinism() -> None:
    """Make GPU training bit-reproducible for a given seed.

    Seeds alone do not fix GPU results: cuDNN may pick a different convolution algorithm per run
    (benchmark mode) and some kernels accumulate with atomic adds in a non-deterministic order.
    This forces deterministic cuDNN algorithms and makes PyTorch raise an error for any operation
    that has no deterministic implementation. cuBLAS needs a fixed workspace for the same reason;
    the variable must be set before CUDA is first used, so this runs at the start of every fit.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int = 30, batch: int = 64,
        lr: float = 1e-3, seed: int = 0, verbose: bool = False, drop_last: bool = False) -> nn.Module:
    """Adam + cosine schedule, mini-batches reshuffled every epoch.

    drop_last=True skips the final partial batch of every epoch, as the JAX twin does (it needs
    static shapes). Default False: the partial batch is trained on (it is only skipped below 2
    samples, where BatchNorm cannot compute a variance).
    """
    enable_determinism()
    set_seed(seed)
    dev = device()
    model.to(dev)
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2 or (drop_last and len(idx) < batch):
                continue
            xb, yb = xt[idx].to(dev), yt[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if verbose:
            print(f"epoch {ep + 1:3d}  loss {tot / len(xt):.4f}")
    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch: int = 512) -> np.ndarray:
    dev = device()
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch], dtype=torch.float32, device=dev)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)
