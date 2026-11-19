"""Tests for analysis/vector_field.py (drift Jacobians, coupling, 
fixed points)."""
import sys

import torch

from conftest import ROOT

sys.path.insert(0, f"{ROOT}/analysis")
sys.path.insert(0, f"{ROOT}/scripts")
from vector_field import (                                     # noqa: E402
    block_norms, dedupe, drift_fn, drift_fn_batch, find_fixed_points,
    jacobians, nn_distance, spectrum,
)

K = 22


def _model(small_model, coupling=True):
    torch.manual_seed(0)
    m = small_model().eval()
    if coupling:
        with torch.no_grad():
            m.dynamics.A.normal_(0, 0.5)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_jacobian_matches_autograd(small_model):
    m = _model(small_model)
    d = m.z_proj.out_features
    X, a = torch.randn(3, K, d), torch.rand(3)
    J = jacobians(m, 2, X, a, chunk=2)
    assert J.shape == (3, K, d, K, d)
    ref = torch.autograd.functional.jacobian(lambda x: drift_fn(m, 2)(x, a[1]), X[1])
    assert torch.allclose(J[1], ref, atol=1e-5)
    assert torch.allclose(drift_fn_batch(m, 2, X, a)[1], drift_fn(m, 2)(X[1], a[1]), atol=1e-6)


def test_no_coupling_gives_zero_offdiagonal_blocks(small_model):
    d = small_model().z_proj.out_features
    X, a = torch.randn(4, K, d), torch.rand(4)
    G0 = block_norms(jacobians(_model(small_model, coupling=False), 0, X, a))
    G1 = block_norms(jacobians(_model(small_model, coupling=True), 0, X, a))
    off = ~torch.eye(K, dtype=torch.bool)
    assert G0.shape == (K, K)
    assert torch.all(G0[off] == 0) and torch.all(G0.diagonal() > 0)
    assert torch.all(G1[off] > 0)


def test_spectrum_shape_and_values():
    J = torch.zeros(2, 2, 1, 2, 1)
    J[:, 0, 0, 0, 0], J[:, 1, 0, 1, 0] = -1.0, -3.0
    lam = spectrum(J)
    assert lam.shape == (2, 2)
    assert torch.allclose(lam.real.sort(dim=1).values[0], torch.tensor([-3.0, -1.0], dtype=torch.float64))


def test_fixed_point_search_lowers_speed(small_model):
    m = _model(small_model)
    d = m.z_proj.out_features
    X0 = torch.randn(5, K, d)
    q0 = 0.5 * drift_fn_batch(m, 1, X0, torch.full((5,), 0.4)).pow(2).sum((1, 2))
    P, q = find_fixed_points(m, 1, X0, 0.4, steps=200, lr=1e-2)
    assert P.shape == X0.shape and q.shape == (5,)
    assert torch.all(q < q0)


def test_nn_distance_and_dedupe():
    R = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    P = torch.tensor([[1.0, 0.0], [9.0, 0.0], [1.1, 0.0]])
    assert torch.allclose(nn_distance(P, R, chunk=2), torch.tensor([1.0, 1.0, 1.1]))
    assert dedupe(P, tol=0.5) == [0, 1]
