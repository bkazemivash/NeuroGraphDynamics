"""Tests for analysis/vector_field.py (drift Jacobians, coupling, fixed points)."""
import sys

import torch

from conftest import ROOT

sys.path.insert(0, f"{ROOT}/analysis")
sys.path.insert(0, f"{ROOT}/scripts")
from vector_field import (                                     # noqa: E402
    block_norms, bootstrap_deviation, dedupe, deviation_stats, mahalanobis, drift_fn, drift_fn_batch, find_fixed_points,
    jacobians, nn_distance, pairwise_spread, segment_barrier, spectrum,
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


def test_deviation_stats_and_bootstrap():
    torch.manual_seed(0)
    n, K_, d = 50, 3, 2
    base = torch.randn(n, K_, d)
    F = torch.stack([base, base, base])
    Bn = torch.rand(1, n, K_, K_).expand(3, -1, -1, -1).clone()
    D, R = deviation_stats(F, Bn, torch.ones(n))
    assert torch.allclose(D, torch.zeros(3, K_), atol=1e-6) and torch.allclose(R, torch.zeros(3, K_, K_), atol=1e-6)
    F2 = F.clone()
    F2[0] = 1.3 * base                                   # condition 0 faster everywhere
    Bn2 = Bn.clone()
    Bn2[1, :, 0, 1] *= 2.0                               # condition 1 couples 0←1 more
    D, R = deviation_stats(F2, Bn2, torch.ones(n))
    assert torch.all(D[0] > D[1]) and torch.allclose(D[1], D[2])
    assert R[1, 0, 1] > 0.3 and R[0, 0, 1] < 0 and abs(R[1, 1, 0]) < 1e-6
    sid = torch.arange(n) // 5                           # 10 subjects
    out = bootstrap_deviation(F2, Bn2, sid, n_boot=50, gen=torch.Generator().manual_seed(0))
    assert out["D_ci"].shape == (2, 3, K_) and out["R_ci"].shape == (2, 3, K_, K_)
    assert out["R_ci"][0, 1, 0, 1] > 0                   # CI excludes 0


def test_mahalanobis_accepts_centre_of_high_dim_cloud():
    torch.manual_seed(0)
    D = 176
    R = torch.randn(5000, D).double() * torch.linspace(0.5, 2.0, D).double()
    radius = torch.quantile(mahalanobis(R, R), 0.99)
    centre = R.mean(0, keepdim=True)
    assert mahalanobis(centre, R)[0] < 0.1 * radius                       # centre is inside
    far = centre + 10 * R.std(0)
    assert mahalanobis(far, R)[0] > radius                                 # far point is outside


class _Stub:
    """Model stand-in whose drift is f(x) (K=1, d=2), for the barrier test."""
    def __init__(self, f):
        self.unit_emb = None
        self.dynamics = lambda X, e, a: f(X)[None]


def test_spread_and_barrier_separate_line_from_double_well():
    P = torch.tensor([[-1.0, 0.0], [1.0, 0.0]]).view(2, 1, 2)
    S = pairwise_spread(P.view(2, 2), scale=2.0)
    assert torch.allclose(S, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    # line attractor along dim 0: zero drift on the whole segment
    line = _Stub(lambda X: torch.stack([torch.zeros_like(X[..., 0]), -X[..., 1]], -1))
    assert torch.all(segment_barrier(line, 0, P, 0.5) == 0)
    # double well x − x³ along dim 0: speed peaks between the two attractors
    well = _Stub(lambda X: torch.stack([X[..., 0] - X[..., 0] ** 3, -X[..., 1]], -1))
    B = segment_barrier(well, 0, P, 0.5, n_pts=301)
    q_peak = 0.5 * (3 ** -0.5 - 3 ** -1.5) ** 2                       # at x = ±1/√3
    assert B.shape == (2, 2) and B[0, 0] == 0 and torch.isclose(B[0, 1], B[1, 0])
    assert abs(float(B[0, 1]) - q_peak) < 1e-3
    assert torch.all(segment_barrier(well, 0, P[:1], 0.5) == 0)        # single point
