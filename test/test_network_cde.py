"""Project 3: data access, model module (all stages), staged trainer and diagnostics."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import R, K, ROOT, sym_fc

def test_subject_split_matches_train_rule():
    from lib.data_io import subject_split
    sids = [str(100000 + i) for i in range(50)] * 3
    tr, va = subject_split(sids, 0.2, 42)
    assert len(va) == 10 and not (tr & va) and len(tr | va) == 50
    subjects = np.array(sorted(set(sids)))
    rng = np.random.default_rng(42)
    rng.shuffle(subjects)
    assert va == set(subjects[:10])


def test_segments_max_runs_per_class(tmp_path):
    from lib.data_io import LatentCache, LatentSegments
    d = tmp_path / "c"; d.mkdir()
    labels = np.array([0, 1] * 5)
    np.save(d / "train_x.npy", np.random.default_rng(0).standard_normal((10 * 40, K, 3)).astype(np.float32))
    np.savez(d / "train_meta.npz", offsets=np.arange(0, 401, 40), labels=labels,
             subject_ids=np.array([str(i) for i in range(10)]), ages=np.zeros(10, np.float32),
             file_paths=np.array(["x"] * 10), class_names=np.array(["REST", "TASK"]),
             window_dt=np.float64(0.72), encoder_ckpt=np.array("x"))
    c = LatentCache(str(d), "train")
    seg = LatentSegments(c, "cpu", crop=30, max_runs_per_class=2)
    assert seg.n_runs == 4 and set(seg.len.tolist()) == {30}
    assert sorted(seg.labels.tolist()) == [0, 0, 1, 1]
    assert torch.equal(LatentSegments(c, "cpu", crop=30, max_runs_per_class=2).X, seg.X)  # same draw


def test_window_sample(tmp_path):
    from lib.data_io import DynamicFunctionalConnectivityDataset
    arr = np.arange(40, dtype=np.float32)[:, None, None] * np.ones((1, R, R), np.float32)
    np.save(tmp_path / "run.npy", arr)
    pd.DataFrame([dict(File_Path="run.npy", Subject_ID="100000", Age=25, Gender="M",
                       Race="x", Ethnicity="x", State=c) for c in range(8)]
                 ).to_parquet(tmp_path / "ya.parquet")
    ds = DynamicFunctionalConnectivityDataset(str(tmp_path / "ya.parquet"), root_dir=str(tmp_path),
                                              window_sample=8)
    fc, lab = ds[3][:2]
    idx = fc[:, 0, 0].numpy()
    assert fc.shape == (8, R, R) and lab == 3
    assert np.all(np.diff(idx) > 0) and idx.max() < 40
    ds.window_sample, ds.window_mode = 5, "even"
    assert ds[0][0][:, 0, 0].tolist() == [0, 10, 20, 29, 39]
    with pytest.raises(ValueError):
        DynamicFunctionalConnectivityDataset(str(tmp_path / "ya.parquet"), window_sample=8,
                                             max_timepoints=20)


def test_autoencoder_shapes_and_loss():
    from backbone.model_network_cde import ConnectivityAutoencoder
    m = ConnectivityAutoencoder(gnn_hidden_dim=8, gnn_layers=2, gnn_heads=2, gnn_out_dim=8,
                                latent_dim=3, gnn_chunk_size=64, edge_drop=0.1, input_noise=0.05)
    fc = sym_fc(2, 4, R, R)
    out = m(fc)
    assert out["u"].shape == (2, 4, K, 3) and out["B_hat"].shape == (2, 4, K, K)
    from backbone.losses import P3AutoencoderLoss
    terms = P3AutoencoderLoss()(out)
    terms["loss"].backward()
    assert torch.isfinite(terms["loss"]) and m.z_proj.weight.grad is not None
    m.eval()
    assert torch.allclose(m.encode(fc), m.encode(fc))          # no augmentation in eval


def test_state_dict_keys_load_into_rival():
    """Stage 0 encoder weights load into the Project 2 model (condition-specific rival)."""
    from backbone.model_network_cde import ConnectivityAutoencoder
    from backbone.model_network_sde import NetworkDynamicsClassifier
    kw = dict(gnn_hidden_dim=8, gnn_layers=2, gnn_heads=2, gnn_out_dim=8, latent_dim=3)
    enc = ConnectivityAutoencoder(**kw).state_dict()
    rival = NetworkDynamicsClassifier(**kw, unit_emb_dim=4, cond_dim=4,
                                      drift_hidden_dim=16, msg_dim=4, lags=(1,))
    missing, unexpected = rival.load_state_dict(enc, strict=False)
    assert not unexpected
    assert all(not k.startswith(("gnn.", "z_proj.", "decoder.")) for k in missing)


def _ya_parquet(tmp_path, name, subj0, n_subj, T=40):
    rows = []
    for s in range(n_subj):
        for c in range(8):
            path = tmp_path / f"{name}_{s}_{c}.npy"
            np.save(path, sym_fc(T + c, R, R).numpy().astype(np.float32))
            rows.append(dict(File_Path=str(path), Subject_ID=str(subj0 + s), Age=25 + s,
                             Gender="M", Race="x", Ethnicity="x", State=c))
    p = tmp_path / f"{name}.parquet"
    pd.DataFrame(rows).to_parquet(p)
    return str(p)


def small_drift(**kw):
    from backbone.diffeq_engines import IntrinsicNetworkDrift
    cfg = dict(latent_dim=3, emb_dim=4, hidden_dim=16, msg_dim=4)
    cfg.update(kw)
    return IntrinsicNetworkDrift(**cfg)


def test_drift_shapes_modulation_and_pullback():
    f = small_drift().eval()
    x = torch.randn(2, 5, K, 3)
    assert f(x).shape == x.shape
    assert torch.allclose(f(x), f(x, dA=torch.zeros(2, 5, K, K)))
    assert torch.allclose(f(x, add=torch.ones_like(x)), f(x) + 1)
    with torch.no_grad():
        f.A.normal_()
    assert not torch.allclose(f(x), f(x, dA=torch.randn(2, 5, K, K)))
    far = f.mu + 100.0                                         # far from the resting center
    assert (f(far.unsqueeze(0)) < 0).all()                     # bounded term saturates, pull back


def test_likelihood_matches_paper2_without_control():
    from backbone.diffeq_engines import transition_loglik_lags
    from backbone.diffeq_engines import transition_loglik_control as transition_loglik
    W = torch.randn(3, 3) * 0.1
    lin = lambda y: y @ W
    x = torch.randn(2, 60, K, 3)
    sigma = torch.rand(K) + 0.2
    ours, c1 = transition_loglik(x, lambda y, t: lin(y), sigma, (1, 3, 10), 0.72, 3)
    ref, c2 = transition_loglik_lags(x, lin(x).unsqueeze(0), sigma.unsqueeze(0), (1, 3, 10), 0.72,
                                     drift_fn=lin, max_substep=3)
    assert c1 == c2 and torch.allclose(ours, ref[:, 0], atol=1e-5)


def test_control_is_held_at_the_start_of_each_lag():
    from backbone.diffeq_engines import transition_loglik_control as transition_loglik
    seen = []
    def fn(y, t0):
        seen.append(t0.clone())
        return torch.zeros_like(y)
    transition_loglik(torch.randn(1, 40, K, 3), fn, torch.ones(K), (2, 10), 0.72, 3)
    assert torch.equal(seen[0], torch.arange(38))              # lag 2: every window
    assert all(torch.equal(s, torch.arange(0, 30, 10)) for s in seen[1:])   # lag 10: fixed t0
    assert len(seen) == 1 + 4                                  # ⌈10/3⌉ = 4 substeps


def tiny_model(**kw):
    from backbone.model_network_cde import NetworkCDEModel
    cfg = dict(m=3, encoder_hidden=8, path_dim=4, width=16, cls_hidden=8, lags=(1, 3, 10))
    cfg.update(kw)
    return NetworkCDEModel(small_drift(), n_classes=8, **cfg)


@pytest.mark.parametrize("encoder", ["cde", "gru", "pointwise"])
@pytest.mark.parametrize("modulation", ["coupling", "additive", "both", "film", "gain", "gain_add"])
def test_main_model_variants(encoder, modulation):
    m = tiny_model(encoder=encoder, modulation=modulation)
    x, y = torch.randn(3, 30, K, 3), torch.randint(0, 8, (3,))
    out = m(x)
    assert out.u.shape == (3, 30, 3) and out.ll.shape == out.kl.shape == (3, 3, K)
    assert torch.allclose(out.kl, torch.zeros_like(out.kl))       # zero modulation at init
    from backbone.losses import P3ControlLoss
    t = P3ControlLoss()(out, y)
    t["loss"].backward()
    assert all(p.grad is None for p in m.intrinsic.parameters())   # intrinsic frozen
    assert m.encoder.out.weight.grad is not None
    m.train()
    assert not m.intrinsic.training


def test_film_identity_at_zero_and_effect():
    f = small_drift().eval()
    x = torch.randn(2, 5, K, 3)
    H, n = f.hidden_dim, f.n_hidden
    zero = [(torch.zeros(2, 5, 1, H), torch.zeros(2, 5, 1, H)) for _ in range(n)]
    assert n == 2 and torch.allclose(f(x), f(x, film=zero))
    one = [(torch.randn(2, 5, 1, H), torch.randn(2, 5, 1, H)) for _ in range(n)]
    assert not torch.allclose(f(x), f(x, film=one))


def test_gain_scales_relaxation_and_bound():
    f = small_drift().eval()
    x = torch.randn(2, 5, K, 3)
    one_t, one_s = torch.ones(2, 5, K), torch.ones(2, 5)
    assert torch.allclose(f(x), f(x, theta_scale=one_t, s_scale=one_s))
    # doubling θ adds exactly −θ_k (x_k − μ_k); the bounded term is unchanged
    d1, d2 = f(x), f(x, theta_scale=2 * torch.ones(2, 5, K))
    assert torch.allclose(d2 - d1, -f.theta.view(K, 1) * (x - f.mu), atol=1e-5)
    # scaling s changes only the bounded term, which stays within ±s·g_s
    d3 = f(x, s_scale=3 * torch.ones(2, 5))
    assert not torch.allclose(d1, d3)


def test_path_cost_and_dynamic_input():
    """Path cost equals the start-state cost for single-step lags; a zero flow equals a held
    control; the flow then changes the long-lag prediction only."""
    x = torch.randn(2, 40, K, 3)
    torch.manual_seed(0)
    a = tiny_model(lags=(1, 3), kl_mode="start")
    with torch.no_grad():
        a.modulation.b.normal_(); a.intrinsic.A.normal_()
    b = tiny_model(lags=(1, 3), kl_mode="path"); b.load_state_dict(a.state_dict())
    oa, ob = a(x), b(x)
    assert torch.allclose(oa.ll, ob.ll, atol=1e-6) and torch.allclose(oa.kl, ob.kl, atol=1e-6)

    c = tiny_model(lags=(1, 10), kl_mode="path", dynamic_input=True)
    d = tiny_model(lags=(1, 10), kl_mode="path")
    sd = {k: v for k, v in c.state_dict().items() if not k.startswith("flow.")}
    d.load_state_dict(sd)
    with torch.no_grad():
        c.modulation.b.normal_(); d.modulation.b.copy_(c.modulation.b)
    assert torch.allclose(c(x).ll, d(x).ll, atol=1e-6)        # zero flow = held control
    with torch.no_grad():
        c.flow.net[-1].weight.normal_()
    oc, od = c(x), d(x)
    assert torch.allclose(oc.ll[0], od.ll[0], atol=1e-6)      # lag 1: one step, u(t) only
    assert not torch.allclose(oc.ll[1], od.ll[1])             # lag 10: the input evolves
    with pytest.raises(ValueError):
        tiny_model(dynamic_input=True)                       # needs kl_mode 'path'


@pytest.mark.parametrize("kind", ["gru", "transformer", "linear"])
def test_forecast_baselines_are_causal(kind):
    from backbone.model_network_cde import ForecastBaseline
    m = ForecastBaseline(K, 3, lags=(1, 3, 10), kind=kind, hidden_dim=16, n_layers=1, n_heads=2).eval()
    x = torch.randn(2, 30, K, 3)
    x2 = x.clone(); x2[:, 20:] += 3.0
    assert torch.allclose(m.features(x)[:, :20], m.features(x2)[:, :20], atol=1e-5)
    assert m(x)["ll"].shape == (3, 2, K)
    # zero heads: the prediction is "no change" at every lag
    from backbone.diffeq_engines import lag_starts
    ll = m(x)["ll"][1]
    t0 = lag_starts(30, 3, 3)
    var = torch.exp(2 * m.log_sd[1]).view(1, 1, K)
    r = (x[:, t0 + 3] - x[:, t0]).pow(2).sum(-1)
    assert torch.allclose(ll, (-0.5 * (r / var + 3 * torch.log(2 * torch.pi * var))).mean(1), atol=1e-5)


def test_drive_and_recoupling_split_is_exact():
    """f_both - f_int = additive input + coupling change, so the costs add up with a cross term."""
    m = tiny_model(modulation="both").eval()
    with torch.no_grad():
        m.modulation.b.normal_(); m.modulation.Lam.normal_(); m.intrinsic.A.normal_()
    x = torch.randn(2, 20, K, 3)
    mod = m.modulation(m.encoder(x))
    f = m.intrinsic
    assert torch.allclose(f(x, **mod) - f(x), mod["add"] + (f(x, dA=mod["dA"]) - f(x)), atol=1e-5)


def test_residuals_recovered_from_likelihood():
    """msr_from_ll inverts the Gaussian likelihood: equals the directly computed residuals."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ev", os.path.join(ROOT, "scripts", "evaluate_staged.py"))
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    from backbone.model_network_cde import ForecastBaseline
    from backbone.diffeq_engines import lag_starts
    m = ForecastBaseline(K, 3, lags=(1, 3, 10), kind="linear").eval()
    with torch.no_grad():
        m.log_sd.normal_(-1.0, 0.3)
    x = torch.randn(2, 30, K, 3)
    msr = ev.msr_from_ll(m(x)["ll"], torch.exp(2 * m.log_sd).unsqueeze(1), 3)      # (B, n_lags, K)
    for i, lag in enumerate((1, 3, 10)):
        t0 = lag_starts(30, lag, 3)
        direct = (x[:, t0 + lag] - x[:, t0]).pow(2).sum(-1).mean(1)               # zero heads
        assert torch.allclose(msr[:, i], direct, atol=1e-4)
    # calibrated −ll is minimal at the variance that matches the residuals
    r = msr.detach().numpy()
    v = r.mean(0) / 3
    best = ev.calibrated(r, v, 3).mean()
    assert all(ev.calibrated(r, v * f, 3).mean() >= best for f in (0.5, 0.9, 1.1, 2.0))


def test_labels_reach_only_the_oracle_encoder():
    m = tiny_model().eval()
    x = torch.randn(2, 30, K, 3)
    assert torch.equal(m(x).u, m(x, torch.tensor([1, 5])).u)      # inferred control ignores labels
    o = tiny_model(encoder="label").eval()
    u = o(x, torch.tensor([1, 5])).u
    assert torch.equal(u[:, 0], u[:, -1]) and not torch.equal(u[0], u[1])
    with pytest.raises(ValueError):
        o(x)


def test_drop_windows_fills_forward():
    from lib.data_io import drop_windows
    x = torch.arange(2 * 50, dtype=torch.float).view(2, 50, 1, 1).expand(2, 50, K, 3).contiguous()
    xf, obs = drop_windows(x, 0.4, seed=1)
    assert obs[:, 0].all() and 0.2 < 1 - obs[:, 1:].float().mean() < 0.6
    for i in range(2):
        last = 0
        for t in range(50):
            last = t if obs[i, t] else last
            assert torch.equal(xf[i, t], x[i, last])             # last observed window, causal
    xs, o2 = drop_windows(x, 0.4, seed=1)
    assert torch.equal(xs, xf) and torch.equal(o2, obs)          # reproducible
    x0, o0 = drop_windows(x, 0.0)
    assert torch.equal(x0, x) and o0.all()
    xb = torch.randn(200, 100, K, 3)
    fb, ob = drop_windows(xb, 0.3, seed=0, burst=10)
    assert 0.2 < 1 - ob.float().mean() < 0.4                       # about frac missing
    miss = (~ob).int()                                             # gaps are runs of ≥ 10 (or cut at the end)
    starts = (miss[:, 1:] - miss[:, :-1] == 1).nonzero()
    for i, t in starts[:50].tolist():
        if t > 0:                                                  # a gap at 0 is cut by the kept first window
            assert miss[i, t + 1: min(t + 11, 100)].all()


@pytest.mark.parametrize("encoder", ["cde", "gru"])
def test_encoder_path_only_changes_the_control(encoder):
    from backbone.model_network_cde import path_measures
    from lib.data_io import drop_windows
    m = tiny_model(encoder=encoder, modulation="additive").eval()
    with torch.no_grad():
        for p in m.modulation.parameters():
            p.add_(0.1 * torch.randn_like(p))
        x = torch.randn(2, 30, K, 3)
        a, b = m(x), m(x, x_enc=x)
        assert torch.equal(a.ll, b.ll) and torch.equal(a.u, b.u)
        xe, _ = drop_windows(x, 0.5, seed=0)
        c = m(x, x_enc=xe)
        assert torch.equal(c.u, m.encoder(xe)) and not torch.allclose(c.ll, a.ll)
        assert torch.equal(path_measures(m, x, x_enc=xe)["cost"],
                           path_measures(m, x, x_enc=xe)["cost"])


def test_rival_true_condition_likelihood_matches():
    """Per-sample true-condition drift and σ reproduce the rival's own likelihood."""
    from backbone.diffeq_engines import transition_loglik_control
    from backbone.model_network_cde import ConditionSpecificRival
    r = ConditionSpecificRival(K, 3, 8, emb_dim=4, cond_dim=4, hidden_dim=16, msg_dim=4,
                               lags=(1, 3, 10), dropout=0.0).eval()
    x, y = torch.randn(3, 30, K, 3), torch.tensor([2, 0, 7])
    with torch.no_grad():
        r.dynamics.raw_sigma.normal_()
        ref = r(x)["ll"]
        ref = ref.gather(1, y.view(1, 1, -1, 1).expand(3, 1, 3, K))[:, 0]
        ours, _ = transition_loglik_control(x, lambda z, t: r.true_drift(z, y), r.dynamics.sigma[y],
                                            (1, 3, 10), r.dt, r.max_substep)
        per, st = transition_loglik_control(x, lambda z, t: r.true_drift(z, y), r.dynamics.sigma[y],
                                            (1, 3, 10), r.dt, r.max_substep, reduce=False)
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.allclose(torch.stack([p.mean(1) for p in per]), ours, atol=1e-6)
    assert [len(t) for t in st] == [29, 27, 2]


def test_control_is_causal():
    """u(t) does not change when windows after t change."""
    for kind in ("cde", "gru", "pointwise"):
        m = tiny_model(encoder=kind).eval()
        x = torch.randn(1, 30, K, 3)
        x2 = x.clone(); x2[:, 20:] += 5.0
        assert torch.allclose(m.encoder(x)[:, :20], m.encoder(x2)[:, :20], atol=1e-6)


def test_cost_equals_kl_rate_and_measures():
    from backbone.model_network_cde import path_measures
    m = tiny_model(lags=(1,))
    with torch.no_grad():
        m.modulation.b.normal_()
        m.intrinsic.A.normal_()
    x = torch.randn(2, 30, K, 3)
    out = m(x)
    f_mod, f_int = m.drifts(x, out.u)
    rate = (0.5 * (f_mod - f_int).pow(2).sum(-1) / m.intrinsic.sigma.pow(2))
    assert torch.allclose(out.kl[0], rate[:, :-1].mean(1) * m.dt, atol=1e-5)
    meas = path_measures(m, x)
    assert set(meas) == {"complexity", "complexity_intrinsic", "cost", "static_cost", "static_shift"}
    assert all(v.shape == (2,) and torch.isfinite(v).all() for v in meas.values())
    assert torch.allclose(meas["cost"], out.cost_rate, atol=1e-5)


def test_rival_shapes_and_loss():
    from backbone.model_network_cde import ConditionSpecificRival
    r = ConditionSpecificRival(K, 3, 8, emb_dim=4, cond_dim=4, hidden_dim=16, msg_dim=4,
                               lags=(1, 3, 10))
    x, y = torch.randn(3, 30, K, 3), torch.randint(0, 8, (3,))
    out = r(x)
    assert out["ll"].shape == (3, 8, 3, K) and out["logits"].shape == (3, 8)
    from backbone.losses import P3RivalLoss
    t = P3RivalLoss()(out, x, y)
    g = P3RivalLoss(lambda_cls=0.0)(out, x, y)                    # purely generative
    assert torch.allclose(g["loss"], t["L_nll"] + 0.1 * t["L_stat"])
    t["loss"].backward()
    assert torch.isfinite(t["loss"]) and r.mu.grad is not None
    # stationary initialization: the variance term is ~0 at the start
    from backbone.losses import stationary_loss
    xs = 0.2 * torch.randn(16, 30, K, 3)
    r.init_stationary(xs.mean((0, 1)).expand(8, K, 3), xs.var(1).mean(-1).mean(0).expand(8, K))
    lab = torch.zeros(16, dtype=torch.long)
    assert stationary_loss(xs, r.dynamics.sigma[lab], r.dynamics.theta[lab]) < 0.05      # vs ~4 at the default σ


def test_staged_pipeline_end_to_end(tmp_path):
    """Stage 0 → cache → Stage 1 (2 seeds, base swap) → diagnostics → Stage 2 (+ variant) → rival."""
    train_pq = _ya_parquet(tmp_path, "tr", 100000, 5)
    test_pq = _ya_parquet(tmp_path, "te", 200000, 2)
    cfg = tmp_path / "p3.yaml"
    cfg.write_text(
        "COMMON: {root_dir: null}\n"
        "STAGE0:\n  tag: S0\n"
        "  DATA: {val_frac: 0.2, n_windows: 4, n_windows_val: 4, balance_conditions: True}\n"
        "  MODEL: {n_rois: 116, gnn_hidden_dim: 8, gnn_layers: 2, gnn_heads: 2, gnn_out_dim: 8,"
        " gnn_chunk_size: 64, latent_dim: 3}\n"
        "  TRAIN: {epochs: 1, seed: 0, batch_size: 4, workers: 0, base_lr: 1.0e-3,"
        " weight_decay: 0.0, patience: 5}\n"
        "STAGE1:\n  tag: S1\n"
        "  DATA: {rest_class: REST, seg_len: 30}\n"
        "  MODEL: {emb_dim: 4, hidden_dim: 16, msg_dim: 4, theta_init: 0.08, sigma_init: 0.3,"
        " sigma_min: 0.001, dropout: 0.0}\n"
        "  DYN: {lags: [1, 3, 10], max_substep: 3}\n"
        "  TRAIN: {epochs: 2, steps_per_epoch: 2, batch_size: 4, base_lr: 1.0e-3,"
        " weight_decay: 0.0, lambda_stat: 0.1, patience: 5, val_chunk: 4, seed: 0}\n"
        "STAGE2:\n  tag: S2\n  intrinsic_seed: 0\n"
        "  DATA: {seg_len: 20, balance_conditions: True, val_segments: 2}\n"
        "  MODEL: {m: 3, modulation: coupling, encoder: cde, encoder_hidden: 8, path_dim: 4,"
        " width: 16, cls_hidden: 8}\n"
        "  TRAIN: {epochs: 2, steps_per_epoch: 2, batch_size: 4, base_lr: 1.0e-3,"
        " weight_decay: 0.0, beta: 1.0, beta_warmup: 1, lambda_cls: 0.1, patience: 5, seed: 0}\n"
        "BASELINE:\n  tag: BS\n"
        "  DATA: {seg_len: 20, balance_conditions: True, val_segments: 2}\n"
        "  MODEL: {kind: gru, hidden_dim: 8, n_layers: 1, n_heads: 2}\n"
        "  TRAIN: {epochs: 1, steps_per_epoch: 2, batch_size: 4, base_lr: 1.0e-3,"
        " weight_decay: 0.0, patience: 5, seed: 0}\n"
        "TRANSFER:\n  tag: TR\n"
        "  DATA: {seg_len: 20, balance_conditions: True, val_segments: 2}\n"
        "  TRAIN: {epochs: 1, steps_per_epoch: 2, batch_size: 4, base_lr: 1.0e-3,"
        " weight_decay: 0.0, beta: 1.0, beta_warmup: 1, lambda_cls: 0.1, patience: 5, seed: 0}\n"
        "JOINT:\n  tag: S3\n"
        "  DATA: {seg_len: 20, balance_conditions: True, val_segments: 2}\n"
        "  TRAIN: {epochs: 2, steps_per_epoch: 2, batch_size: 4, base_lr: 1.0e-3, intrinsic_lr_scale: 0.3,"
        " weight_decay: 0.0, beta: 1.0, beta_warmup: 1, lambda_cls: 0.1, patience: 5, seed: 0}\n"
        "RIVAL:\n  tag: RV\n"
        "  DATA: {seg_len: 20, balance_conditions: True, val_segments: 2}\n"
        "  MODEL: {emb_dim: 4, cond_dim: 4, hidden_dim: 16, msg_dim: 4, theta_init: 0.08,"
        " dropout: 0.0, tau_init: 10.0}\n"
        "  TRAIN: {epochs: 1, steps_per_epoch: 2, batch_size: 4, base_lr: 1.0e-3,"
        " weight_decay: 0.0, lambda_gen: 1.0, lambda_stat: 0.1, patience: 5, seed: 0}\n")
    ck = tmp_path / "ck"
    env = dict(os.environ, NGD_ENV_FILE=str(tmp_path / "none.env"))

    def run(*a, script="scripts/train_staged.py"):
        r = subprocess.run([sys.executable, script, *a], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2500:]
        return r

    common = ("-c", str(cfg), "-s", str(ck), "--device", "cpu")
    run(*common, "--stage", "0", "-t", train_pq)
    run(*common, "--stage", "cache", "--test", test_pq, "--chunk", "16")

    from lib.data_io import LatentCache
    from backbone.diffeq_engines import IntrinsicNetworkDrift
    from backbone.model_network_cde import (ConditionSpecificRival, ConnectivityAutoencoder,
                                            NetworkCDEModel, path_measures)
    c = LatentCache(str(ck / "S0" / "cache"), "test")
    assert c.n_runs == 16 and c.window_dt == 0.72 and c.class_names[0] == "REST"
    assert list(c.lengths[:8]) == [40 + k for k in range(8)] and c.x.shape[1:] == (K, 3)
    ae, _ = ConnectivityAutoencoder.from_checkpoint(str(ck / "S0" / "best.pt"))
    with torch.no_grad():
        direct = ae.encode(torch.from_numpy(np.load(c.file_paths[3])).unsqueeze(0))[0].numpy()
    assert np.allclose(c.run(3), direct, atol=1e-5)
    tr, va = LatentCache(str(ck / "S0" / "cache"), "train"), LatentCache(str(ck / "S0" / "cache"), "val")
    assert tr.n_runs + va.n_runs == 40 and not (set(tr.subject_ids) & set(va.subject_ids))

    for seed in (0, 1):
        run(*common, "--stage", "1", "--seed", str(seed))
    run(*common, "--stage", "1", "--base-class", "EMOTION", "--crop", "35")
    run(*common, "--stage", "1", "--base-class", "ALL")
    run(*common, "--stage", "1", "--base-class", "ALL", "--exclude-class", "WM")
    run(*common, "--stage", "1", "--base-class", "ALL", "--crop", "35", "--max-runs-per-class", "2")
    _, ck_m = IntrinsicNetworkDrift.from_checkpoint(str(ck / "S1_baseALL_crop35c0_n2_s0" / "best.pt"))
    assert ck_m["config"]["DATA"]["max_runs_per_class"] == 2
    _, ck_no = IntrinsicNetworkDrift.from_checkpoint(str(ck / "S1_baseALL_noWM_s0" / "best.pt"))
    assert ck_no["excluded"] == "WM"
    _, ck_all = IntrinsicNetworkDrift.from_checkpoint(str(ck / "S1_baseALL_s0" / "best.pt"))
    assert ck_all["base_class"] == "ALL" and ck_all["rest_class"] is None
    run(*common, "--stage", "2", "--intrinsic", str(ck / "S1_baseALL_s0" / "best.pt"),
        "--suffix", "on_all")
    f, ck1 = IntrinsicNetworkDrift.from_checkpoint(str(ck / "S1_baseEMOTION_crop35c0_s0" / "best.pt"))
    assert ck1["base_class"] == "EMOTION" and ck1["config"]["DATA"]["crop"] == 35

    out = tmp_path / "diag.json"
    run("--cache", str(ck / "S0" / "cache"), "--ckpts", str(ck / "S1_s0" / "best.pt"),
        str(ck / "S1_s1" / "best.pt"), "--stage0", str(ck / "S0" / "best.pt"), "--n-ref", "300",
        "--n-query", "100", "--n-dis", "30", "--n-fit-runs", "2", "--n-rec-runs", "2",
        "--out", str(out), "--device", "cpu", script="scripts/p3_stage1_diagnostics.py")
    rep = json.loads(out.read_text())
    assert set(rep) >= {"fit", "coverage", "disagreement", "reconstruction"}

    run(*common, "--stage", "2", "--seed", "0")
    run(*common, "--stage", "2", "--set", "STAGE2.MODEL.modulation=additive",
        "STAGE2.MODEL.encoder=gru", "--suffix", "add_gru")
    run(*common, "--stage", "2", "--set", "STAGE2.MODEL.encoder=label", "--suffix", "oracle")
    run(*common, "--stage", "2", "--set", "STAGE2.MODEL.modulation=both", "--suffix", "both")
    r = run("--main", str(ck / "S2_both_s0" / "best.pt"), "--out", str(tmp_path / "dec"),
            "--n-boot", "20", "--device", "cpu", script="scripts/p3_input_decomposition.py")
    r = run("--main", str(ck / "S2_s0" / "best.pt"), "--out", str(tmp_path / "geo"), "--device", "cpu",
            script="scripts/p3_input_geometry.py")
    geo = json.loads((tmp_path / "geo" / "summary.json").read_text())
    assert len(geo["centroid_distance"]) == 8 and len(geo["states"]["REST"]["share_per_unit"]) == K
    assert abs(sum(geo["states"]["WM"]["share_per_unit"]) - 1) < 1e-4 or geo["states"]["WM"]["cost"] == 0
    dec = json.loads((tmp_path / "dec" / "summary.json").read_text())["conditions"]["ALL"]
    assert 0.0 <= dec["drive_share"][0] <= 1.0 and len(dec["drive_per_unit"]) == K
    run(*common, "--stage", "2", "--set", "STAGE2.MODEL.dynamic_input=true", "STAGE2.MODEL.kl_mode=path",
        "STAGE2.MODEL.modulation=film", "--suffix", "dyn")
    model, ck2 = NetworkCDEModel.from_checkpoint(str(ck / "S2_s0" / "best.pt"))
    assert ck2["val"]["acc"] >= 0 and model.modulation.kind == "coupling"
    _, ck2b = NetworkCDEModel.from_checkpoint(str(ck / "S2_add_gru_s0" / "best.pt"))
    assert ck2b["config"]["MODEL"]["modulation"] == "additive"
    x = torch.from_numpy(c.run(0)[:20]).unsqueeze(0)
    assert path_measures(model, x)["complexity"].shape == (1,)

    run(*common, "--stage", "rival", "--seed", "0")
    # held-out-task transfer: Stage 2 without WM, then refit modulation/classifier only
    run(*common, "--stage", "2", "--exclude-class", "WM",
        "--intrinsic", str(ck / "S1_baseALL_noWM_s0" / "best.pt"))
    src, _ = NetworkCDEModel.from_checkpoint(str(ck / "S2_noWM_s0" / "best.pt"))
    run(*common, "--stage", "transfer", "--from", str(ck / "S2_noWM_s0" / "best.pt"))
    tm, tck = NetworkCDEModel.from_checkpoint(str(ck / "TR_S2_noWM_s0" / "best.pt"))
    assert tck["excluded"] == "WM" and tck["transfer_from"].endswith("best.pt")
    assert all(torch.equal(a, b) for a, b in zip(src.encoder.state_dict().values(),
                                                 tm.encoder.state_dict().values()))   # encoder frozen
    # forecasting baseline
    run(*common, "--stage", "baseline", "--seed", "0")
    from backbone.model_network_cde import ForecastBaseline
    _, ckb = ForecastBaseline.from_checkpoint(str(ck / "BS_gru_s0" / "best.pt"))
    assert ckb["stage"] == "baseline"

    run(*common, "--stage", "rival", "--set", "RIVAL.TRAIN.lambda_cls=0.0", "--suffix", "gen")
    _, rvg = ConditionSpecificRival.from_checkpoint(str(ck / "RV_gen_s0" / "best.pt"))
    assert rvg["config"]["TRAIN"]["lambda_cls"] == 0.0
    evt = tmp_path / "ev_train"
    run("--main", str(ck / "S2_s0" / "best.pt"), "--rival", str(ck / "RV_gen_s0" / "best.pt"),
        "--split", "train", "--per-run", "1", "--out", str(evt), "--n-boot", "20",
        "--device", "cpu", script="scripts/evaluate_staged.py")
    assert json.loads((evt / "summary.json").read_text())["split"] == "train"
    rival, rv = ConditionSpecificRival.from_checkpoint(str(ck / "RV_s0" / "best.pt"))
    assert rv["stage"] == "rival" and "L_nll" in rv["val"]
    assert rival(torch.from_numpy(c.run(0)[:20]).unsqueeze(0))["logits"].shape == (1, 8)
    assert not any(p.requires_grad for p in rival.parameters())        # frozen by default

    ev = tmp_path / "ev"
    r = run("--main", str(ck / "S2_s0" / "best.pt"), "--rival", str(ck / "RV_s0" / "best.pt"),
            "--baselines", str(ck / "BS_gru_s0" / "best.pt"), "--calibrate",
            "--split", "test", "--out", str(ev), "--n-boot", "50", "--device", "cpu",
            script="scripts/evaluate_staged.py")
    summ = json.loads((ev / "summary.json").read_text())
    allc = summ["conditions"]["ALL"]
    assert set(summ["conditions"]) == {*c.class_names, "ALL"} and allc["n_runs"] == 16
    assert {"main_minus_rival", "main_minus_rival_strict", "acc_rival", "probe_acc"} <= set(allc)
    assert "BS_gru_s0" in allc["baselines"] and len(allc["baselines"]["BS_gru_s0"]["nll_per_lag"]) == 3
    assert set(allc["calibrated"]) == {"main", "intrinsic", "rival", "BS_gru_s0"}
    # a further horizon at evaluation only: baselines trained with the extra lag head
    run(*common, "--stage", "baseline", "--set", "STAGE1.DYN.lags=[1,3,10,15]", "--suffix", "gru_l15")
    ev2 = tmp_path / "ev_lags"
    run("--main", str(ck / "S2_s0" / "best.pt"), "--rival", str(ck / "RV_s0" / "best.pt"),
        "--baselines", str(ck / "BS_gru_l15_s0" / "best.pt"), "--eval-lags", "1", "3", "10", "15",
        "--calibrate", "--out", str(ev2), "--n-boot", "20", "--device", "cpu",
        script="scripts/evaluate_staged.py")
    s2 = json.loads((ev2 / "summary.json").read_text())
    assert s2["lags"] == [1, 3, 10, 15]
    assert len(s2["conditions"]["ALL"]["calibrated_main_minus"]["rival"]["per_lag"]) == 4
    assert len(allc["calibrated_main_minus"]["BS_gru_s0"]["mse_ratio_per_lag"]) == 3
    lo, hi = allc["main_minus_rival"][1:]
    assert lo <= allc["main_minus_rival"][0] <= hi
    segs = np.load(ev / "segments.npz")
    assert np.allclose(segs["nll_main"] + segs["kl"] - segs["nll_rival"],
                       segs["nll_main"] - segs["nll_rival"] + segs["kl"])
    assert len(segs["labels"]) == summ["n_segments"] == 16 * 2   # 2 non-overlapping segments per run
    gap3 = segs["gap_lag1"].mean(1)                              # profile averages to the lag-1 gap
    assert np.allclose(gap3, segs["nll_main_lag"][:, 0] - segs["nll_rival_lag"][:, 0], atol=1e-5)
    assert "gap_by_start_lag1" in allc
    # irregular sampling: missing windows for the encoder, and a coarser grid
    full = summ["conditions"]["ALL"]
    evd = tmp_path / "ev_drop"
    run("--main", str(ck / "S2_s0" / "best.pt"), "--rival", str(ck / "RV_s0" / "best.pt"),
        "--drop-frac", "0.3", "--out", str(evd), "--n-boot", "20", "--device", "cpu",
        script="scripts/evaluate_staged.py")
    sd = json.loads((evd / "summary.json").read_text())
    assert sd["perturbation"]["drop_frac"] == 0.3 and sd["lags"] == summ["lags"]
    assert sd["conditions"]["ALL"]["nll_rival"] == pytest.approx(full["nll_rival"], abs=1e-6)
    assert sd["conditions"]["ALL"]["nll_int"] == pytest.approx(full["nll_int"], abs=1e-6)
    evs = tmp_path / "ev_stride"
    run("--main", str(ck / "S2_s0" / "best.pt"), "--rival", str(ck / "RV_s0" / "best.pt"),
        "--stride", "2", "--eval-lags", "2", "10", "--out", str(evs), "--n-boot", "20",
        "--device", "cpu", script="scripts/evaluate_staged.py")
    ss = json.loads((evs / "summary.json").read_text())
    assert ss["lags"] == [1, 5] and ss["perturbation"]["horizons_s"] == [1.44, 7.2]
    evm = tmp_path / "ev_stride_sub"
    run("--main", str(ck / "S2_s0" / "best.pt"), "--rival", str(ck / "RV_s0" / "best.pt"),
        "--stride", "2", "--eval-lags", "2", "10", "--max-substep", "1.5", "--out", str(evm),
        "--n-boot", "20", "--device", "cpu", script="scripts/evaluate_staged.py")
    assert json.loads((evm / "summary.json").read_text())["perturbation"]["max_substep"] == 1.5
    r = subprocess.run([sys.executable, "scripts/evaluate_staged.py", "--main",
                        str(ck / "S2_s0" / "best.pt"), "--stride", "2", "--device", "cpu"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "multiples" in r.stderr           # lags 1, 3 not multiples of 2
    for name in ("S2_oracle_s0", "S2_dyn_s0"):
        run("--main", str(ck / name / "best.pt"), "--rival", str(ck / "RV_s0" / "best.pt"),
            "--out", str(tmp_path / f"ev_{name}"), "--n-boot", "20", "--device", "cpu",
            script="scripts/evaluate_staged.py")

    r = run("-t", train_pq, script="scripts/p3_check_data.py")
    assert "REST" in r.stdout

    # ground-truth simulation: shared system + known inputs, and state-specific dynamics
    sim = tmp_path / "sim"
    run("--intrinsic", str(ck / "S1_s0" / "best.pt"), "--like-cache", str(ck / "S0" / "cache"),
        "--out", str(sim), "--scenario", "shared", "--m-true", "2", "--cost", "0.05",
        "--n-sub", "2", "--device", "cpu", script="scripts/p3_simulate.py")
    cs, cr = LatentCache(str(sim), "test"), LatentCache(str(ck / "S0" / "cache"), "test")
    assert cs.n_runs == cr.n_runs and (cs.lengths == cr.lengths).all() and cs.encoder_ckpt == "simulated"
    tru = np.load(sim / "test_truth.npz")
    assert tru["u"].shape == (cs.x.shape[0], 2) and tru["add"].shape == cs.x.shape
    np.testing.assert_allclose(cs.run(0)[0], cr.run(0)[0], atol=1e-6)    # starts at the real state
    info = json.loads((sim / "truth.json").read_text())
    for split, cost in info["input_cost"].items():                   # input strength as set
        assert 0.5 * 0.05 < cost < 2.0 * 0.05, (split, cost)
    run(*common, "--stage", "2", "--intrinsic", str(ck / "S1_s0" / "best.pt"), "--cache", str(sim),
        "--suffix", "sim", "--set", "STAGE2.MODEL.modulation=additive")
    r = run("--main", str(ck / "S2_sim_s0" / "best.pt"), "--device", "cpu",
            script="scripts/p3_simulation_recovery.py")
    rec = json.loads((ck / "S2_sim_s0" / "recovery_test.json").read_text())
    assert set(rec) >= {"drift_intrinsic_r2", "drift_nonlinear_r2", "cost_inferred", "cost_true",
                        "input_r2_centered", "control_r2_heldout"}
    assert 0.5 * 0.05 < rec["cost_true"] < 2.0 * 0.05 and rec["cost_inferred"] >= 0
    assert {"op_intrinsic_r2", "op_nonlinear_r2", "op_input_r2", "op_E_reliability",
            "op_input_var_share_x", "op_maps_r_mean", "gen_maps_r_mean", "op_maps_specificity",
            "op_dev_maps_r_mean"} <= set(rec) \
        and 0 <= rec["op_input_var_share_x"] and -1 <= rec["op_maps_r_mean"] <= 1
    # Stage 3: intrinsic system refitted jointly; the checkpoint carries the new intrinsic weights
    run(*common, "--stage", "joint", "--from", str(ck / "S2_sim_s0" / "best.pt"))
    j_path = ck / "S3_S2_sim_s0" / "best.pt"
    mj, cj = NetworkCDEModel.from_checkpoint(str(j_path))
    m2, _ = NetworkCDEModel.from_checkpoint(str(ck / "S2_sim_s0" / "best.pt"))
    assert cj["joint_from"].endswith("S2_sim_s0/best.pt") and cj["cache_dir"] == str(sim)
    assert any(not torch.equal(a, b) for a, b in zip(mj.intrinsic.parameters(), m2.intrinsic.parameters()))
    sd = torch.load(str(j_path), map_location="cpu", weights_only=False)["state_dict"]
    assert all(torch.equal(sd[f"intrinsic.{k}"], v) for k, v in mj.intrinsic.state_dict().items())
    run("--main", str(j_path), "--device", "cpu", script="scripts/p3_simulation_recovery.py")
    run("--main", str(j_path), "--rival", str(ck / "RV_s0" / "best.pt"), "--cache", str(sim),
        "--out", str(tmp_path / "ev_joint"), "--n-boot", "20", "--device", "cpu",
        script="scripts/evaluate_staged.py")
    assert len(rec["input_r2_centered_by_shift"]) == 16
    zm = tmp_path / "sim_zm"
    run("--intrinsic", str(ck / "S1_s0" / "best.pt"), "--like-cache", str(ck / "S0" / "cache"),
        "--out", str(zm), "--scenario", "shared", "--m-true", "2", "--cost", "0.05", "--zero-mean",
        "--n-sub", "2", "--device", "cpu", script="scripts/p3_simulate.py")
    cz, tz = LatentCache(str(zm), "test"), np.load(zm / "test_truth.npz")["u"]
    assert max(np.abs(tz[cz.offsets[i]:cz.offsets[i + 1]].mean(0)).max() for i in range(cz.n_runs)) < 1e-5
    spec = tmp_path / "sim_spec"
    run("--intrinsic", str(ck / "S1_s0" / "best.pt"), "--like-cache", str(ck / "S0" / "cache"),
        "--out", str(spec), "--scenario", "specific", "--n-sub", "2", "--device", "cpu",
        script="scripts/p3_simulate.py")
    assert json.loads((spec / "truth.json").read_text())["scenario"] == "specific"
    run(*common, "--stage", "rival", "--cache", str(spec), "--suffix", "spec")
    assert (ck / "RV_spec_s0" / "best.pt").exists()
