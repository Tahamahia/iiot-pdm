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


def test_both_backends_share_the_initialiser():
    """Same initial-weight distribution in both backends: He normal std sqrt(2/fan_in),
    output layer std sqrt(1/fan_in), zero biases (models/wdcnn.py docstring)."""
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    from pdm.models.wdcnn import WDCNN
    from pdm.models.wdcnn_jax import init

    torch.manual_seed(0)
    tw = [m for m in WDCNN(10).modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))]
    params, _ = init(jax.random.PRNGKey(0), 10)
    jw = [p["w"] for p in params["conv"] + params["fc"]]
    jb = [p["b"] for p in params["conv"] + params["fc"]]
    assert len(tw) == len(jw) == 7
    for i, (m, w, b) in enumerate(zip(tw, jw, jb)):
        fan_in = m.weight[0].numel()
        target = np.sqrt((1.0 if i == 6 else 2.0) / fan_in)
        assert not m.bias.detach().abs().any() and not np.abs(np.asarray(b)).any()
        for std in (m.weight.detach().std().item(), float(np.asarray(w).std())):
            assert abs(std / target - 1) < 0.25, (i, std, target)


def test_torch_training_is_reproducible_for_a_seed():
    """Two fits with the same seed give bit-identical weights (seeded init + deterministic mode)."""
    torch = pytest.importorskip("torch")
    from pdm.models.wdcnn import WDCNNClassifier

    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2048)).astype(np.float32)
    y = rng.integers(0, 4, 200)
    torch.manual_seed(123)          # global RNG state before the fit must not matter
    a = WDCNNClassifier(4, epochs=2, seed=5).fit(x, y).model.state_dict()
    torch.rand(10)
    b = WDCNNClassifier(4, epochs=2, seed=5).fit(x, y).model.state_dict()
    for k in a:
        assert torch.equal(a[k], b[k]), k
