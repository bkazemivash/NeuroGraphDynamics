import math

import torch

from conftest import R, K, sym_fc
from backbone.blocks import zca_whiten
from backbone.diffeq_engines import ConditionalNetworkDrift, transition_loglik, transition_loglik_lags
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
    one = small_model(lags=(2,)).eval()
    with torch.no_grad():
        o1 = one(fc, ages, coh)
    path_ll = o1.unit_loglik.sum(-1) * (T - 2) / one.log_tau.exp()
    assert torch.allclose(o1.logits[:2, :8], path_ll[:2, :8], rtol=1e-5)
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


def test_drift_at_matches_forward():
    torch.manual_seed(0)
    dyn = ConditionalNetworkDrift(n_units=4, latent_dim=3, emb_dim=2, n_conditions=5,
                                  cond_dim=3, hidden_dim=8, msg_dim=4)
    with torch.no_grad():
        dyn.A.normal_()
    x, e, age = torch.randn(2, 6, 4, 3), torch.randn(4, 2), torch.rand(2)
    f = dyn(x, e, age)                                                     # (C,N,T,K,d)
    y = x.unsqueeze(0).expand(5, -1, -1, -1, -1)
    assert torch.allclose(dyn.drift_at(y, e, age), f, atol=1e-6)
    assert torch.allclose(dyn.drift_at(x[None], e, age, conds=[3])[0], f[3], atol=1e-6)


def test_long_lag_integrates_drift():
    torch.manual_seed(0)
    N, T, Ku, d, C = 2, 20, 3, 2, 2
    x = torch.randn(N, T, Ku, d)
    sigma = torch.rand(C, Ku) + 0.5
    W = torch.randn(C, d, d) * 0.3
    drift_fn = lambda y: torch.einsum("cnskd,cde->cnske", y, W)            # linear drift per condition
    f = drift_fn(x.unsqueeze(0).expand(C, -1, -1, -1, -1))
    dt, lag = 0.5, 7                                                       # 3 substeps (3, 3, 1 → ⌈7/3⌉ = 3)
    per_lag, counts = transition_loglik_lags(x, f, sigma, (2, lag), dt,
                                            drift_fn=drift_fn, max_substep=3)
    assert per_lag.shape == (2, C, N, Ku) and counts == [T - 2, len(range(0, T - lag, lag))]
    # short lag equals the single-step function
    assert torch.allclose(per_lag[0], transition_loglik(x, f, sigma, (2,), dt), atol=1e-6)
    # long lag: manual Euler integration of the drift mean
    c, n, k, hs = 1, 0, 2, lag * dt / 3
    vals = []
    for t in range(0, T - lag, lag):
        y = x[n, t]
        for _ in range(3):
            y = y + (y @ W[c]) * hs
        r = x[n, t + lag, k] - y[k]
        var = sigma[c, k] ** 2 * lag * dt
        vals.append(-0.5 * (r.pow(2).sum() / var + d * math.log(2 * math.pi * var)))
    assert torch.allclose(per_lag[1, c, n, k], torch.stack(vals).mean(), atol=1e-5)


def test_multi_lag_forward_and_backward(small_model):
    torch.manual_seed(0)
    model = small_model(lags=(1, 4), max_substep=2).train()
    crit = P2DynLoss(COHORT_CLASSES, lambda_gen=0.1, lambda_rec=1.0)
    out = model(sym_fc(2, 12, R, R), torch.rand(2), torch.tensor([0, 1]))
    terms = crit(out, torch.tensor([3, 9]), torch.tensor([0, 1]))
    assert torch.isfinite(terms["loss"])
    terms["loss"].backward()
    assert all(p.grad is not None for p in model.dynamics.drift.parameters())
