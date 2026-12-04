"""WDCNN: Deep CNN with Wide first-layer kernels (Zhang et al., Sensors 2017, 17(2):425).

Architecture exactly as Table 2 of the paper:

    input 2048x1
    conv1  64x1 /16, 16 ch, same padding -> 128x16    maxpool 2 -> 64x16
    conv2   3x1 / 1, 32 ch, same padding ->  64x32    maxpool 2 -> 32x32
    conv3   3x1 / 1, 64 ch, same padding ->  32x64    maxpool 2 -> 16x64
    conv4   3x1 / 1, 64 ch, same padding ->  16x64    maxpool 2 ->  8x64
    conv5   3x1 / 1, 64 ch, no padding   ->   6x64    maxpool 2 ->  3x64
    fc 100 -> softmax(n_classes)

Batch normalisation follows every convolutional and fully-connected layer,
before the ReLU. The wide first kernel acts as a learned band-pass filter bank
on the raw signal, which is what gives the network its noise robustness.

Initialisation (identical in models/wdcnn_jax.init, so both backends train the same network):
He normal weights, w ~ N(0, 2 / fan_in), with fan_in = in_channels x kernel width for a
convolution or the number of inputs for a dense layer; the output layer uses N(0, 1 / fan_in);
all biases start at 0, BN at gamma = 1, beta = 0. The paper does not report its initialiser.
He normal keeps the variance of the activations roughly constant through ReLU layers (each ReLU
zeroes half the signal, hence the factor 2); the output layer feeds a softmax, not a ReLU, so it
uses factor 1. This replaces PyTorch's default U(+-1/sqrt(fan_in)) with random biases, which made
the two backends disagree on E3/E5 (results/repro_torch/diagnostics/FINDINGS.md). The choice was
made to match the committed JAX reference and the ReLU architecture, not from test results.
"""
from __future__ import annotations

import torch
from torch import nn


def _block(c_in, c_out, k, stride=1, pad=0):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2, 2),
    )


class WDCNN(nn.Module):
    def __init__(self, n_classes: int = 10, first_kernel: int = 64):
        super().__init__()
        # "same" padding for stride 16 on 2048 points -> 128 outputs
        pad1 = (first_kernel - 16) // 2 if first_kernel >= 16 else 0
        self.features = nn.Sequential(
            _block(1, 16, first_kernel, stride=16, pad=pad1),
            _block(16, 32, 3, pad=1),
            _block(32, 64, 3, pad=1),
            _block(64, 64, 3, pad=1),
            _block(64, 64, 3, pad=0),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(inplace=True),
            nn.Linear(100, n_classes),
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """He-normal init, zero biases; output layer N(0, 1/fan_in). See the module docstring."""
        layers = [m for m in self.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
        for m in layers:
            fan_in = m.weight[0].numel()            # in_ch x kernel (conv) or in_features (fc)
            gain = 1.0 if m is layers[-1] else 2.0
            m.weight.normal_(0.0, (gain / fan_in) ** 0.5)
            m.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x))


class _StopForward(Exception):
    pass


@torch.no_grad()
def adapt_bn(model: nn.Module, x_target: torch.Tensor, batch: int = 500) -> None:
    """Exact AdaBN (Li et al. 2016), as used in the base paper for domain adaptation.

    Replaces every BatchNorm layer's mean and variance with the exact statistics of its input
    over the whole unlabelled target set, keeping all learned weights fixed: the normalisation
    moves from the training domain to the target domain. Zhang et al. (2017) note that this needs
    statistical knowledge of the whole test data.

    Layer by layer, in network order: for BN layer k, the whole target set is run through the
    network in eval mode, with layers 1..k-1 already adapted, and the input of layer k is
    accumulated in streaming batches as a per-channel sum and sum of squares (over samples, and
    over positions for convolutional layers; float64). Then mean = sum / n and
    var = sumsq / n - mean^2 (the population variance of that input). Batches are taken in order
    without shuffling; `batch` only limits memory, the result does not depend on it.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    model.eval()
    for bn in bns:
        acc = {}

        def grab(mod, inp, acc=acc):
            h = inp[0].double()
            dims = (0, 2) if h.dim() == 3 else (0,)
            acc["s"] = acc.get("s", 0) + h.sum(dims)
            acc["q"] = acc.get("q", 0) + (h * h).sum(dims)
            acc["n"] = acc.get("n", 0) + h.numel() // h.shape[1]
            raise _StopForward      # the rest of the network is not needed for this layer

        hook = bn.register_forward_pre_hook(grab)
        try:
            for i in range(0, len(x_target), batch):
                try:
                    model(x_target[i:i + batch])
                except _StopForward:
                    pass
        finally:
            hook.remove()
        mean = acc["s"] / acc["n"]
        bn.running_mean.copy_(mean.to(bn.running_mean.dtype))
        bn.running_var.copy_((acc["q"] / acc["n"] - mean * mean).to(bn.running_var.dtype))


class WDCNNClassifier:
    """Scikit-learn-style wrapper with the same API as models/wdcnn_jax.WDCNNClassifier."""

    def __init__(self, n_classes=10, first_kernel=64, epochs=30, batch=64, lr=1e-3, seed=0):
        self.nc, self.fk, self.epochs, self.batch, self.lr, self.seed = n_classes, first_kernel, epochs, batch, lr, seed

    def fit(self, x, y):
        from .train import fit, set_seed
        set_seed(self.seed)  # the initial weights must depend on this run's seed only
        self.model = fit(WDCNN(self.nc, self.fk), x, y, epochs=self.epochs, batch=self.batch,
                         lr=self.lr, seed=self.seed)
        self._state = {k: v.clone() for k, v in self.model.state_dict().items()}
        return self

    def predict(self, x):
        from .train import predict
        return predict(self.model, x)

    def adapt_bn(self, x_target):
        dev = next(self.model.parameters()).device
        adapt_bn(self.model, torch.as_tensor(x_target, dtype=torch.float32, device=dev))
        return self

    def reset_bn(self):
        self.model.load_state_dict(self._state)
        return self
