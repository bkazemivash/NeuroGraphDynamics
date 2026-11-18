import math

import torch

from conftest import R, K, sym_fc
from backbone.blocks import zca_whiten
from backbone.diffeq_engines import transition_loglik
from backbone.losses import P2DynLoss

COHORT_CLASSES = [list(range(8)), list(range(8, 12))]


def test_whitening_moments_and_invariances():
    torch.manual_seed(0)
    u = torch.randn(4, 6, 200, 3) @ torch.tensor([[2.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 0.5]])
    x = zca_whiten(u, eps=1e-6)
    assert x.mean(-2).abs().max() < 1e-5
    cov = x.transpose(-1, -2) @ x / (u.shape[-2] - 1)
    assert (cov - torch.eye(3)).abs().max() < 0.02
    # shift and positive scaling per sequence leave the whitened sequence unchanged
    assert torch.allclose(zca_whiten(3.0 * u + 7.0, eps=1e-6), x, atol=1e-3)
    # whitening commutes with permuting time: only order survives
    perm = torch.randperm(u.shape[-2])
    assert torch.allclose(zca_whiten(u[..., perm, :], eps=1e-6), x[..., perm, :], atol=1e-4)


def test_transition_loglik_matches_gaussian():
    torch.manual_seed(0)
    N, T, Ku, d, C = 2, 5, 3, 2, 4
    x = torch.randn(N, T, Ku, d)
    f = torch.randn(C, N, T, Ku, d)
    sigma = torch.rand(C, Ku) + 0.5
    ll = transition_loglik(x, f, sigma, lags=(1,), dt=0.5)
    c, n, k = 1, 0, 2
    vals = []
    for t in range(T - 1):
        r = x[n, t + 1, k] - x[n, t, k] - f[c, n, t, k] * 0.5
        var = sigma[c, k] ** 2 * 0.5
        vals.append(-0.5 * (r.pow(2).sum() / var + d * math.log(2 * math.pi * var)))
    assert torch.allclose(ll[c, n, k], torch.stack(vals).mean(), atol=1e-5)


def test_forward_masking_attribution_and_order(small_model):
    torch.manual_seed(0)
    model = small_model().eval()
    B, T = 4, 12
    fc, ages, coh = sym_fc(B, T, R, R), torch.rand(B), torch.tensor([0, 0, 1, 1])
    with torch.no_grad():
        out = model(fc, ages, coh)
        perm = torch.randperm(T)
        shuf = model(fc[:, perm], ages, coh)
    assert out.logits.shape == (B, 12) and out.unit_loglik.shape == (B, 12, K)
    assert torch.isinf(out.logits[:2, 8:]).all() and torch.isinf(out.logits[2:, :8]).all()
    assert torch.isfinite(out.logits[:2, :8]).all() and torch.isfinite(out.logits[2:, 8:]).all()
    assert torch.allclose(out.unit_loglik.mean(-1), out.scores, atol=1e-6)
    assert not torch.allclose(out.scores, shuf.scores, atol=1e-4)      # order matters


def test_loss_backward(small_model):
    torch.manual_seed(0)
    model = small_model().train()
    crit = P2DynLoss(COHORT_CLASSES, lambda_gen=0.1, lambda_rec=1.0)
    B, T = 4, 10
    out = model(sym_fc(B, T, R, R), torch.rand(B), torch.tensor([0, 0, 1, 1]))
    terms = crit(out, torch.tensor([1, 5, 8, 11]), torch.tensor([0, 0, 1, 1]))
    assert all(torch.isfinite(v) for v in terms.values())
    terms["loss"].backward()
    assert model.dynamics.raw_sigma.grad is not None
    assert model.z_proj.weight.grad.abs().sum() > 0
    assert model.dynamics.cond_emb.grad.abs().sum() > 0


def test_condition_specific_coupling_shapes(small_model):
    model = small_model(condition_coupling=True).eval()
    with torch.no_grad():
        out = model(sym_fc(2, 8, R, R), torch.rand(2), torch.tensor([0, 1]))
    assert model.dynamics.coupling.shape == (12, K, K)
    assert torch.isfinite(out.scores).all()


def test_no_gradient_across_cohorts():
    crit = P2DynLoss(COHORT_CLASSES)
    logits = torch.randn(4, 12, requires_grad=True)
    labels, cohorts = torch.tensor([0, 7, 8, 11]), torch.tensor([0, 0, 1, 1])
    crit._classification(logits, labels, cohorts).backward()
    assert (logits.grad[:2, 8:] == 0).all() and (logits.grad[2:, :8] == 0).all()
