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


def test_sigma_shared(small_model):
    model = small_model(sigma_shared=True).train()
    assert model.dynamics.raw_sigma.shape == (1, K)
    sig = model.dynamics.sigma
    assert sig.shape == (12, K) and torch.equal(sig[0], sig[11])
    crit = P2DynLoss(COHORT_CLASSES)
    out = model(sym_fc(2, 8, R, R), torch.rand(2), torch.tensor([0, 1]))
    crit(out, torch.tensor([2, 9]), torch.tensor([0, 1]))["loss"].backward()
    assert model.dynamics.raw_sigma.grad is not None


def test_drift_dropout_train_only(small_model):
    torch.manual_seed(0)
    fc, ages, coh = sym_fc(2, 8, R, R), torch.rand(2), torch.tensor([0, 1])
    plain = small_model(gnn_dropout=0.0).train()
    with torch.no_grad():
        assert torch.equal(plain(fc, ages, coh).scores, plain(fc, ages, coh).scores)
    model = small_model(gnn_dropout=0.0, drift_dropout=0.5)
    model.train()
    with torch.no_grad():
        a, b = model(fc, ages, coh).scores, model(fc, ages, coh).scores
    assert not torch.allclose(a, b)
    model.eval()
    with torch.no_grad():
        a, b = model(fc, ages, coh).scores, model(fc, ages, coh).scores
    assert torch.equal(a, b)


def test_whiten_modes(small_model):
    import pytest
    torch.manual_seed(0)
    u = torch.randn(2, 30, K, 3)
    c = small_model(whiten_mode="center").whiten(u)
    assert torch.allclose(c.mean(1), torch.zeros(2, K, 3), atol=1e-6)
    assert torch.allclose(small_model(whiten_mode="center").whiten(u + 5.0), c, atol=1e-5)  # mean removed
    assert torch.allclose(small_model(whiten_mode="center").whiten(2 * u), 2 * c, atol=1e-5)  # scale kept
    assert torch.equal(small_model(whiten_mode="none").whiten(u), u)
    with pytest.raises(ValueError):
        small_model(whiten_mode="pca")


def test_augment_constant_over_windows(small_model):
    torch.manual_seed(0)
    fc = 0.5 * sym_fc(2, 6, R, R)                                       # |fc| < 1: no clamping

    drop = small_model(edge_drop=0.3).train()
    a = drop.augment(fc)
    dropped = (a == 0) & (fc != 0)
    assert torch.allclose(a, a.transpose(-1, -2))
    assert torch.equal(dropped[:, 0], dropped[:, -1])                   # same mask in every window
    assert 0.15 < dropped[:, 0].float().mean() < 0.45
    assert not dropped.diagonal(dim1=-2, dim2=-1).any()

    noise = small_model(input_noise=0.05).train()
    d = noise.augment(fc) - fc
    assert torch.allclose(d, d.transpose(-1, -2))
    assert torch.allclose(d, d[:, :1].expand_as(d), atol=1e-6)          # same offset in every window
    assert d.diagonal(dim1=-2, dim2=-1).abs().max() == 0
    assert 0.03 < d[:, 0].std() < 0.07

    noise.eval()
    assert torch.equal(noise.augment(fc), fc)                           # off at evaluation
    noise.train()
    with torch.no_grad():
        out = noise(fc, torch.rand(2), torch.tensor([0, 1]))
    assert torch.equal(out.B_obs, noise.units.block_average(fc))        # clean target


def test_ou_backbone_bounded_and_stationary_loss(small_model):
    torch.manual_seed(0)
    m = small_model(ou_backbone=True, theta_init=0.1).eval()
    dyn, d = m.dynamics, m.z_proj.out_features
    assert dyn.theta.shape == (12, K) and torch.allclose(dyn.theta, torch.full((12, K), 0.1), atol=1e-6)
    far = 1e3 * torch.randn(1, 2, K, d)
    with torch.no_grad():
        f = dyn(far, m.unit_emb, torch.rand(1))                           # (C,1,2,K,d)
    assert ((f * far.unsqueeze(0)).sum(-1) < 0).all()                     # points back toward 0
    y = far.unsqueeze(0).expand(12, -1, -1, -1, -1)
    with torch.no_grad():
        assert torch.allclose(dyn.drift_at(y, m.unit_emb, torch.rand(1) * 0 + 0.5),
                              dyn(far, m.unit_emb, torch.tensor([0.5])), rtol=1e-4, atol=1e-3)

    crit = P2DynLoss(COHORT_CLASSES, lambda_stat=0.1)
    m.train()
    out = m(sym_fc(2, 10, R, R), torch.rand(2), torch.tensor([0, 1]))
    assert out.theta is not None
    terms = crit(out, torch.tensor([1, 9]), torch.tensor([0, 1]))
    assert "L_stat" in terms and torch.isfinite(terms["L_stat"])
    terms["loss"].backward()
    assert m.dynamics.raw_theta.grad is not None and m.dynamics.raw_theta.grad.abs().sum() > 0

    plain = small_model()
    assert plain.dynamics.theta is None
    out = plain(sym_fc(2, 10, R, R), torch.rand(2), torch.tensor([0, 1]))
    assert "L_stat" not in crit(out, torch.tensor([1, 9]), torch.tensor([0, 1]))


def test_observation_noise_in_likelihood():
    torch.manual_seed(0)
    N, T, Ku, d, C = 2, 8, 3, 2, 2
    x, f = torch.randn(N, T, Ku, d), torch.randn(C, N, T, Ku, d)
    sigma, eta = torch.rand(C, Ku) + 0.5, torch.rand(Ku) + 0.1
    per_lag, _ = transition_loglik_lags(x, f, sigma, (2,), 0.5, obs_var=eta ** 2)
    c, n, k, h = 1, 0, 2, 2 * 0.5
    vals = []
    for t in range(T - 2):
        r = x[n, t + 2, k] - x[n, t, k] - f[c, n, t, k] * h
        var = sigma[c, k] ** 2 * h + 2 * eta[k] ** 2
        vals.append(-0.5 * (r.pow(2).sum() / var + d * math.log(2 * math.pi * var)))
    assert torch.allclose(per_lag[0, c, n, k], torch.stack(vals).mean(), atol=1e-5)


def test_observation_noise_model_and_loss(small_model):
    torch.manual_seed(0)
    m = small_model(ou_backbone=True, obs_noise=True, eta_init=0.05).train()
    assert m.dynamics.eta.shape == (K,) and torch.allclose(m.dynamics.eta, torch.full((K,), 0.05), atol=1e-6)
    out = m(sym_fc(2, 10, R, R), torch.rand(2), torch.tensor([0, 1]))
    assert out.eta is not None
    terms = P2DynLoss(COHORT_CLASSES, lambda_stat=0.1)(out, torch.tensor([1, 9]), torch.tensor([0, 1]))
    assert torch.isfinite(terms["L_stat"])
    terms["loss"].backward()
    assert m.dynamics.raw_eta.grad is not None and m.dynamics.raw_eta.grad.abs().sum() > 0
    assert small_model().dynamics.eta is None


def test_unit_path_ll_sums_to_logits(small_model):
    """Per-unit path log-likelihoods add up to the unmasked logits · τ."""
    torch.manual_seed(0)
    m = small_model().eval()
    B, T = 4, 12
    fc, ages, coh = sym_fc(B, T, R, R), torch.rand(B), torch.tensor([0, 0, 1, 1])
    with torch.no_grad():
        o = m(fc, ages, coh)
    path = o.unit_path_ll.sum(-1) / m.log_tau.exp()
    ok = torch.isfinite(o.logits)
    assert o.unit_path_ll.shape == o.unit_loglik.shape
    assert torch.allclose(path[ok], o.logits[ok], atol=1e-4)
