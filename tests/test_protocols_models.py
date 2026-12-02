"""Leakage guards for the data protocols and shape checks for the WDCNN implementations."""
from pathlib import Path

import numpy as np
import pytest

from pdm.datasets.protocols import L_WIN, _windows, add_awgn

DATA = Path(__file__).resolve().parents[1] / "data" / "cwru"


def test_train_and_test_windows_never_share_samples():
    x = np.arange(121_991, dtype=np.float64)          # sample index = value
    tr, te = _windows(x, n_train=660, n_test=25)
    assert tr.shape == (660, L_WIN) and te.shape == (25, L_WIN)
    assert tr.max() < te.min()                         # training region ends before test region
    assert np.all(np.diff(te[:, 0]) == L_WIN)          # test windows do not overlap each other


def test_awgn_hits_requested_snr():
    rng = np.random.default_rng(0)
    x = np.sin(np.linspace(0, 400 * np.pi, 2048 * 50)).reshape(50, 2048)
    y = add_awgn(x, 0.0, rng)
    snr = 10 * np.log10(np.mean(x**2) / np.mean((y - x) ** 2))
    assert snr == pytest.approx(0.0, abs=0.2)


@pytest.mark.skipif(not (DATA / "Normal").exists(), reason="CWRU data not downloaded")
def test_fault_size_split_keeps_healthy_segments_apart():
    from pdm.datasets.protocols import fault_size_dataset
    tr = fault_size_dataset(str(DATA), "007", part="train")
    te = fault_size_dataset(str(DATA), "014", part="test")
    a, b = tr.x[tr.y == 0], te.x[te.y == 0]
    # no healthy training window appears in the healthy test windows
    keys = {w[:16].tobytes() for w in a}
    assert not any(w[:16].tobytes() in keys for w in b)


def test_wdcnn_jax_output_shape():
    jax = pytest.importorskip("jax")
    from pdm.models.wdcnn_jax import apply, init
    params, state = init(jax.random.PRNGKey(0), n_classes=10)
    logits, stats = apply(params, state, np.zeros((3, 2048), np.float32), train=False)
    assert logits.shape == (3, 10) and len(stats) == 6


def test_wdcnn_torch_output_shape():
    torch = pytest.importorskip("torch")
    from pdm.models.wdcnn import WDCNN
    m = WDCNN(10).eval()
    assert m(torch.zeros(3, 2048)).shape == (3, 10)


@pytest.mark.parametrize("k", [16, 64, 112])
def test_first_kernel_sizes_keep_128_outputs_in_both_backends(k):
    """Paper Table 4 kernel widths: first layer must still output 128 samples (the fc layer
    expects 64 x 3 inputs, so any other length fails the forward pass)."""
    torch = pytest.importorskip("torch")
    from pdm.models.wdcnn import WDCNN
    m = WDCNN(10, first_kernel=k).eval()
    assert m.features[0](torch.zeros(3, 1, 2048)).shape[-1] == 128 // 2   # after maxpool 2
    assert m(torch.zeros(3, 2048)).shape == (3, 10)
    jax = pytest.importorskip("jax")
    from pdm.models.wdcnn_jax import apply, init
    params, state = init(jax.random.PRNGKey(0), n_classes=10, first_kernel=k)
    logits, _ = apply(params, state, np.zeros((3, 2048), np.float32), train=False, first_kernel=k)
    assert logits.shape == (3, 10)
