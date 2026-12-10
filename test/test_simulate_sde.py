"""Tests for analysis/simulate_sde.py (Euler–Maruyama paths and path statistics)."""
import sys

import numpy as np
import torch

from conftest import ROOT

sys.path.insert(0, f"{ROOT}/analysis")
sys.path.insert(0, f"{ROOT}/scripts")
from simulate_sde import offdiag_r, path_stats, simulate     # noqa: E402

K = 22


def test_simulate_shape_start_and_noise(small_model):
    torch.manual_seed(0)
    m = small_model().eval()
    d = m.z_proj.out_features
    x0, ages = torch.randn(5, K, d), torch.rand(5)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    X = simulate(m, 3, x0, ages, n_windows=6, substeps=2, gen=g1)
    assert X.shape == (5, 6, K, d) and torch.equal(X[:, 0], x0)
    assert torch.isfinite(X).all()
    assert torch.equal(X, simulate(m, 3, x0, ages, 6, 2, gen=g2))       # reproducible
    with torch.no_grad():
        m.dynamics.raw_sigma.fill_(-30.0)                                  # σ → floor
        m.dynamics.sigma_min = 0.0
    Xa = simulate(m, 3, x0, ages, 6, 2, gen=torch.Generator().manual_seed(1))
    Xb = simulate(m, 3, x0, ages, 6, 2, gen=torch.Generator().manual_seed(2))
    assert torch.allclose(Xa, Xb, atol=1e-6)                              # deterministic without noise


def test_path_stats_white_noise():
    torch.manual_seed(0)
    X = torch.randn(20, 1000, 4, 3)
    st = path_stats(X, max_lag=5)
    assert torch.allclose(st["variance"], torch.ones(4), atol=0.05)
    assert abs(st["acf"][0] - 1) < 1e-5 and st["acf"][1:].abs().max() < 0.03
    assert st["coupling"].shape == (4, 4)
    assert torch.allclose(st["coupling"].diagonal(), torch.ones(4), atol=0.01)
    assert st["coupling"][0, 1] < 0.1


def test_offdiag_r():
    a = np.array([[1.0, 0.2, 0.4], [0.3, 1.0, 0.6], [0.1, 0.5, 1.0]])
    assert abs(offdiag_r(a, 2 * a + 1) - 1) < 1e-12


def test_simulate_adds_observation_noise(small_model):
    torch.manual_seed(0)
    m = small_model(ou_backbone=True, obs_noise=True, eta_init=0.5).eval()
    with torch.no_grad():
        m.dynamics.raw_sigma.fill_(-30.0)
        m.dynamics.sigma_min = 0.0
    d = m.z_proj.out_features
    x0, ages = torch.randn(4, K, d), torch.rand(4)
    X = simulate(m, 2, x0, ages, 6, gen=torch.Generator().manual_seed(0))
    assert torch.equal(X[:, 0], x0)
    with torch.no_grad():
        m.dynamics.raw_eta.fill_(-30.0)                                   # η → 0
    X0 = simulate(m, 2, x0, ages, 6, gen=torch.Generator().manual_seed(0))
    assert (X - X0)[:, 1:].std() > 0.3                                     # η = 0.5 adds noise per window
