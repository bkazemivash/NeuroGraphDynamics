#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vector-Field Analysis — Condition-Specific Dynamics (network_dyn)
==========================================================================
Post-hoc analysis of the learned drift f_c of each condition c, evaluated in
the whitened state space x (K units x d). The drift is a rate per second, so
eigenvalues are in 1/s. Every analysis stays near observed states, where the
drift is constrained by data.

Usage:
    python analysis/vector_field.py \\
        --ckpt experiments/checkpoints/P2_DYN/<best>.pth \\
        --data data/ya_test_set_v2.parquet data/aging_test_set_v2.parquet

Author: Behnam Kazemivash
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.func import jacrev, vmap
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate_network_dyn import load_checkpoint    # noqa: E402
from train import collate_fn                        # noqa: E402
from lib.env import load_env                        # noqa: E402


def drift_fn(model, c: int):
    """f_c: (K, d) state, () age → (K, d)."""
    dyn, e = model.dynamics, model.unit_emb

    def f(x: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
        return dyn(x[None, None], e, age.reshape(1))[c, 0, 0]
    return f


def jacobians(model, c: int, X: torch.Tensor, ages: torch.Tensor,
              chunk: int = 64) -> torch.Tensor:
    """Full Jacobians of f_c at states X (n, K, d) → (n, K, d, K, d)."""
    jf = vmap(jacrev(drift_fn(model, c), argnums=0))
    return torch.cat([jf(X[i:i + chunk], ages[i:i + chunk]).detach()
                      for i in range(0, len(X), chunk)])


def drift_fn_batch(model, c: int, X: torch.Tensor, ages: torch.Tensor) -> torch.Tensor:
    """f_c at states X (n, K, d) with ages (n,) → (n, K, d)."""
    with torch.no_grad():
        return model.dynamics(X[:, None], model.unit_emb, ages)[c, :, 0]


def block_norms(J: torch.Tensor) -> torch.Tensor:
    """(n, K, d, K, d) → (K, K) mean Frobenius norm of each block."""
    return J.pow(2).sum(dim=(2, 4)).sqrt().mean(0)


def spectrum(J: torch.Tensor) -> torch.Tensor:
    """(n, K, d, K, d) → (n, Kd) complex eigenvalues."""
    n, K, d = J.shape[:3]
    return torch.linalg.eigvals(J.reshape(n, K * d, K * d).double().cpu())


def find_fixed_points(model, c: int, 
                      X0: torch.Tensor, 
                      age: float,
                      steps: int = 1500, 
                      lr: float = 1e-2) -> tuple[torch.Tensor, torch.Tensor]:
    f = vmap(drift_fn(model, c), in_dims=(0, None))
    a = torch.tensor(float(age), device=X0.device)
    x = X0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        q = 0.5 * f(x, a).pow(2).sum(dim=(1, 2))
        q.sum().backward()
        opt.step()
    with torch.no_grad():
        q = 0.5 * f(x, a).pow(2).sum(dim=(1, 2))
    return x.detach(), q


def nn_distance(P: torch.Tensor, R: torch.Tensor, 
                chunk: int = 512) -> torch.Tensor:
    """Distance from each row of P (n, D) to its nearest row of R (m, D)."""
    return torch.cat([torch.cdist(P[i:i + chunk], R).min(1).values
                      for i in range(0, len(P), chunk)])


def mahalanobis(P: torch.Tensor, R: torch.Tensor, 
                ridge: float = 1e-3) -> torch.Tensor:
    """
    Mahalanobis distance of each row of P (n, D) to the distribution of R (m, D),
    with a ridge of `ridge` x mean variance on the covariance diagonal.
    """
    mu = R.mean(0)
    Rc = R - mu
    cov = Rc.T @ Rc / max(len(R) - 1, 1)
    cov = cov + ridge * cov.diagonal().mean() * torch.eye(cov.shape[0], device=R.device, dtype=R.dtype)
    L = torch.linalg.cholesky(cov)
    z = torch.linalg.solve_triangular(L, (P - mu).T, upper=False)
    return z.pow(2).sum(0).sqrt()


def dedupe(P: torch.Tensor, tol: float) -> list[int]:
    """Greedy: keep a point when it is farther than tol from all kept points."""
    keep: list[int] = []
    for i in range(len(P)):
        if all(torch.norm(P[i] - P[j]) > tol for j in keep):
            keep.append(i)
    return keep


def pairwise_spread(P: torch.Tensor, scale: float) -> torch.Tensor:
    """Euclidean distances in units of scale."""
    return torch.cdist(P, P) / scale


def segment_barrier(model, c: int, P: torch.Tensor, age: float,
                    n_pts: int = 21) -> torch.Tensor:
    """Largest q on the straight segment between each pair of fixed points."""
    n = len(P)
    B = torch.zeros(n, n, dtype=torch.float64)
    if n < 2:
        return B
    i, j = torch.triu_indices(n, n, offset=1)
    t = torch.linspace(0, 1, n_pts, device=P.device, dtype=P.dtype).view(1, -1, 1, 1)
    X = (1 - t) * P[i][:, None] + t * P[j][:, None]                  # (pairs, n_pts, K, d)
    X = X.reshape(-1, *P.shape[1:])
    a = torch.full((len(X),), float(age), device=P.device, dtype=P.dtype)
    q = 0.5 * drift_fn_batch(model, c, X, a).pow(2).sum((1, 2))
    b = q.view(len(i), n_pts).max(1).values.double().cpu()
    B[i, j] = b
    B[j, i] = b
    return B


def shared_fields(model, cls, X: torch.Tensor, 
                  A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Drift and per-state Jacobian block norms of every condition in cls, at the
    same states X (n, K, d).
    """
    F = torch.stack([drift_fn_batch(model, c, X, A) for c in cls])
    Bn = torch.stack([jacobians(model, c, X, A).pow(2).sum(dim=(2, 4)).sqrt() for c in cls])
    return F, Bn


def deviation_stats(F: torch.Tensor, Bn: torch.Tensor, 
                    w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Weighted (w: (n,)) relative deviation of each condition from the cohort mean.
    """
    fbar = F.mean(0)                                                   # (n,K,d)
    dev = (F - fbar).norm(dim=-1)                                      # (Cc,n,K)
    D = (dev * w[None, :, None]).sum(1) / (fbar.norm(dim=-1) * w[:, None]).sum(0)
    G = (Bn * w[None, :, None, None]).sum(1) / w.sum()                 # (Cc,K,K)
    Gbar = G.mean(0)
    return D, (G - Gbar) / Gbar.clamp_min(1e-12)


def bootstrap_deviation(F, Bn, sid: torch.Tensor, 
                        n_boot: int, gen: torch.Generator) -> dict:
    """Point estimates and 95% CIs of D and R, resampling subjects."""
    subj, inv = torch.unique(sid, return_inverse=True)
    inv = inv.to(F.device)
    D0, R0 = deviation_stats(F, Bn, torch.ones(len(sid), device=F.device))
    Ds, Rs = [], []
    for _ in range(n_boot):
        draw = torch.randint(len(subj), (len(subj),), generator=gen)
        cnt = torch.bincount(draw, minlength=len(subj)).float().to(F.device)
        D, R = deviation_stats(F, Bn, cnt[inv])
        Ds.append(D.cpu())
        Rs.append(R.cpu())
    Ds, Rs = torch.stack(Ds), torch.stack(Rs)
    q = torch.tensor([0.025, 0.975])
    return {"D": D0.cpu(), "D_ci": torch.quantile(Ds, q, dim=0),
            "R": R0.cpu(), "R_ci": torch.quantile(Rs.flatten(1), q, dim=0).view(2, *R0.shape)}


@torch.no_grad()
def collect_states(model, loader, device) -> dict:
    """Whitened states x and own-condition drift for every sample."""
    out = {k: [] for k in ("x", "f", "labels", "cohorts", "ages")}
    for batch in loader:
        fc, ages = batch["dfc"].to(device), batch["ages"].to(device)
        y = batch["labels"].to(device)
        o = model(fc, ages, batch["cohorts"].to(device))
        f = model.dynamics(o.x, model.unit_emb, ages)                # (C,B,T,K,d)
        out["x"].append(o.x.float().cpu())
        out["f"].append(f[y, torch.arange(len(y), device=device)].float().cpu())
        for k in ("labels", "cohorts", "ages"):
            out[k].append(batch[k].cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def sample_states(S: dict, idx: np.ndarray, n: int, gen: torch.Generator):
    """n random (sample, window) states from the given samples →
    X (n,K,d), ages (n,), sample index (n,)."""
    T = S["x"].shape[1]
    s = torch.as_tensor(idx)[torch.randint(len(idx), (n,), generator=gen)]
    t = torch.randint(T, (n,), generator=gen)
    return S["x"][s, t], S["ages"][s].float(), s


def plot_coupling(G: np.ndarray, conds: list[str], units: list[str], path: Path):
    import matplotlib.pyplot as plt
    n = len(conds)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    off = G.copy()
    for g in off:
        np.fill_diagonal(g, np.nan)
    vmax = np.nanpercentile(off, 99)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for i, (ax, name) in enumerate(zip(axes.flat, conds)):
        im = ax.imshow(off[i], vmin=0, vmax=vmax, cmap="viridis")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(range(len(units)), units, rotation=90, fontsize=6)
        ax.set_yticks(range(len(units)), units, fontsize=6)
        ax.set_xlabel("source unit l", fontsize=8)
        ax.set_ylabel("drift of unit k", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label="mean ‖∂f_k/∂x_l‖_F")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_deviation(R: np.ndarray, conds: list[str], units: list[str], path: Path):
    import matplotlib.pyplot as plt
    n = len(conds)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    R = 100 * R.copy()
    for r in R:
        np.fill_diagonal(r, np.nan)
    vmax = np.nanpercentile(np.abs(R), 99)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for i, (ax, name) in enumerate(zip(axes.flat, conds)):
        im = ax.imshow(R[i], vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(range(len(units)), units, rotation=90, fontsize=6)
        ax.set_yticks(range(len(units)), units, fontsize=6)
        ax.set_xlabel("source unit l", fontsize=8)
        ax.set_ylabel("drift of unit k", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label="coupling vs cohort mean (%)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_timescales(tau: np.ndarray, conds: list[str], units: list[str], path: Path):
    """Heatmap of relaxation times 1/θ (s), conditions x units."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(0.42 * len(units) + 2.5, 0.45 * len(conds) + 1.8))
    im = ax.imshow(tau, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(units)), units, rotation=90, fontsize=7)
    ax.set_yticks(range(len(conds)), conds, fontsize=8)
    fig.colorbar(im, ax=ax, label="relaxation time 1/θ (s)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_flow(S: dict, cohort_idx: np.ndarray, cls: list[int], 
              conds: list[str], k: int, unit: str, path: Path, 
              bins: int = 15, min_count: int = 20):
    import matplotlib.pyplot as plt
    xk = S["x"][cohort_idx][:, :, k].reshape(-1, S["x"].shape[-1])        # (n·T, d)
    mu = xk.mean(0)
    _, _, V = torch.pca_lowrank(xk - mu, q=2, center=False)
    lo = torch.quantile((xk - mu) @ V, 0.01, dim=0).numpy()
    hi = torch.quantile((xk - mu) @ V, 0.99, dim=0).numpy()
    edges = [np.linspace(lo[j], hi[j], bins + 1) for j in range(2)]
    centers = [0.5 * (e[1:] + e[:-1]) for e in edges]

    cols = min(4, len(cls))
    rows = int(np.ceil(len(cls) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat[len(cls):]:
        ax.axis("off")
    for ax, c, name in zip(axes.flat, cls, conds):
        sel = S["labels"] == c
        p = ((S["x"][sel][:, :, k].reshape(-1, xk.shape[1]) - mu) @ V).numpy()
        v = (S["f"][sel][:, :, k].reshape(-1, xk.shape[1]) @ V).numpy()
        ix = np.clip(np.digitize(p[:, 0], edges[0]) - 1, 0, bins - 1)
        iy = np.clip(np.digitize(p[:, 1], edges[1]) - 1, 0, bins - 1)
        cnt = np.zeros((bins, bins))
        U = np.zeros((bins, bins, 2))
        np.add.at(cnt, (ix, iy), 1)
        np.add.at(U, (ix, iy), v)
        ok = cnt >= min_count
        U[ok] /= cnt[ok][:, None]
        gx, gy = np.meshgrid(centers[0], centers[1], indexing="ij")
        ax.hist2d(p[:, 0], p[:, 1], bins=edges, cmap="Greys", cmin=1)
        ax.quiver(gx[ok], gy[ok], U[ok][:, 0], U[ok][:, 1], color="tab:red",
                  angles="xy", scale_units="xy")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("PC1", fontsize=8)
        ax.set_ylabel("PC2", fontsize=8)
    fig.suptitle(f"{unit}: mean drift on the data (whitened PC plane)", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(args):
    load_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(args.seed)
    model, dataset, conf, ckpt = load_checkpoint(args.ckpt, args.data, device)
    for p in model.parameters():
        p.requires_grad_(False)
    tag = conf["EXPERIMENT"]["tag"]
    out_dir = Path(args.output) / tag / "vector_field"
    out_dir.mkdir(parents=True, exist_ok=True)
    names, units = dataset.class_names_list, model.units.unit_names
    K, d = model.n_units, model.z_proj.out_features
    print(f"Vector field of {tag} (epoch {ckpt['epoch'] + 1}) on {len(dataset):,} samples")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_fn,
                        pin_memory=device.type == "cuda")
    S = collect_states(model, loader, device)
    S["subject"] = torch.as_tensor(pd.factorize(dataset.data["Subject_ID"])[0])  # loader order
    labels, cohorts = S["labels"].numpy(), S["cohorts"].numpy()

    C = len(names)
    G = np.full((C, K, K), np.nan)
    local = {}
    fixed = {}
    deviations = {}
    timescales = {}
    lines = [f"Vector-field analysis | {tag} | epoch {ckpt['epoch'] + 1}",
             f"States: {len(labels):,} samples × {S['x'].shape[1]} windows | "
             f"K={K}, d={d} | eigenvalues in 1/s", ""]

    for ci, (cohort, cls) in enumerate(zip(dataset.cohorts, dataset.cohort_classes)):
        cidx = np.where(cohorts == ci)[0]
        age_med = float(S["ages"][cidx].median())
        lines.append(f"=== {cohort} (median normalized age {age_med:.3f}) ===")
        for c in cls:
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            name = names[c]
            X, A, _ = sample_states(S, idx, args.n_states, gen)
            X, A = X.to(device), A.to(device)

            # 1–2. Coupling and local stability at observed states
            J = jacobians(model, c, X, A)
            G[c] = block_norms(J).cpu().numpy()
            lam = spectrum(J)
            re_max = lam.real.max(1).values.numpy()
            slow = (1.0 / lam.real.abs().clamp_min(1e-8)).max(1).values.numpy()
            local[name] = {"re_max": re_max, "slowest_s": slow}
            drift_q = 0.5 * drift_fn_batch(model, c, X, A).pow(2).sum((1, 2))

            # 3. Fixed points near the data
            ref = S["x"][idx].reshape(-1, K * d)
            ref = ref[torch.randperm(len(ref), generator=gen)[:args.n_ref]].to(device).double()
            m_max = float(torch.quantile(mahalanobis(ref, ref), args.data_q))   # data-cloud radius
            scale = float((ref - ref.mean(0)).norm(dim=1).median())
            X0, _, _ = sample_states(S, idx, args.n_starts, gen)
            P, q = find_fixed_points(model, c, X0.to(device), age_med,
                                     steps=args.fp_steps, lr=args.fp_lr)
            q_tol = args.q_rel * float(drift_q.median())
            Pf = P.reshape(len(P), K * d).double()
            m_dist = mahalanobis(Pf, ref)
            ok = (q < q_tol) & (m_dist <= m_max)
            P_ok = P[ok]
            keep = dedupe(P_ok.reshape(len(P_ok), K * d), tol=0.05 * scale)
            P_ok = P_ok[keep]
            m_ok = m_dist[ok][keep].cpu().numpy()
            r_ok = (Pf[ok][keep] - ref.mean(0)).norm(dim=1).cpu().numpy() / scale
            eig = []
            if len(P_ok):
                a = torch.full((len(P_ok),), age_med, device=device)
                eig = spectrum(jacobians(model, c, P_ok, a)).numpy()
            spread = pairwise_spread(P_ok.reshape(len(P_ok), K * d).double(), scale).cpu().numpy()
            q_data = float(drift_q.median())
            barrier = segment_barrier(model, c, P_ok, age_med).numpy() / q_data
            fixed[name] = {"points": P_ok.cpu().numpy(), "eig": np.asarray(eig),
                           "spread": spread, "barrier": barrier,
                           "q_min": float(q.min()), "q_tol": q_tol,
                           "n_converged": int((q < q_tol).sum()),
                           "n_near_data": int(ok.sum()),
                           "mahalanobis": m_ok, "radius_rel": r_ok, "data_radius": m_max}

            off = G[c][~np.eye(K, dtype=bool)]
            lines.append(
                f"{name:<22} coupling mean {off.mean():.3f} | "
                f"local max Re λ median {np.median(re_max):+.3f} | "
                f"slowest relaxation median {np.median(slow):.2f} s")
            lines.append(
                f"{'':<22} fixed points: {len(P_ok)} kept "
                f"({fixed[name]['n_converged']}/{args.n_starts} converged, "
                f"{fixed[name]['n_near_data']} inside the data cloud "
                f"[Mahalanobis ≤ {m_max:.1f}, the {100 * args.data_q:.0f}th percentile of the data]; "
                f"min q {q.min():.2e}, tol {q_tol:.2e})")
            for j, ev in enumerate(fixed[name]["eig"]):
                re = ev.real
                kind = "stable" if re.max() < 0 else f"unstable ({int((re > 0).sum())} dirs)"
                stable = re[re < 0]
                tau = f", slowest τ {1 / np.abs(stable).min():.2f} s" if len(stable) else ""
                lines.append(f"{'':<24}FP{j}: {kind}, max Re λ {re.max():+.3f}{tau} | "
                             f"Mahalanobis {m_ok[j]:.1f}, distance to data mean "
                             f"{r_ok[j]:.2f} × median data radius")
            if len(P_ok) > 1:
                iu = np.triu_indices(len(P_ok), k=1)
                s, b = spread[iu], barrier[iu]
                lines.append(f"{'':<24}spread: pairwise distance median {np.median(s):.2f}, "
                             f"max {s.max():.2f} × median data radius | barrier (max q on the "
                             f"segment / median q at data): median {np.median(b):.2e}, max {b.max():.2e}")

        # 5. Condition deviations from the cohort mean at shared states
        X, A, smp = sample_states(S, cidx, args.n_shared, gen)
        F, Bn = shared_fields(model, cls, X.to(device), A.to(device))
        dv = bootstrap_deviation(F, Bn, S["subject"][smp], args.n_boot, gen)
        deviations[cohort] = {k: v.numpy() for k, v in dv.items()}
        off = ~torch.eye(K, dtype=torch.bool)
        lines.append(f"--- {cohort}: deviation from the cohort mean at {args.n_shared} shared states "
                     f"(95% CI, {args.n_boot} subject bootstraps)")
        for i, c in enumerate(cls):
            D, lo, hi = dv["D"][i], dv["D_ci"][0, i], dv["D_ci"][1, i]
            top_u = torch.argsort(D, descending=True)[:3]
            units_s = ", ".join(f"{units[k]} {100 * D[k]:.1f}% [{100 * lo[k]:.1f}, {100 * hi[k]:.1f}]"
                                for k in top_u.tolist())
            lines.append(f"{names[c]:<22} drift {100 * D.mean():.2f}% of cohort-mean speed | top units: {units_s}")
            R, Rlo, Rhi = dv["R"][i], dv["R_ci"][0, i], dv["R_ci"][1, i]
            sig = ((Rlo > 0) | (Rhi < 0)) & off
            Rm = R.masked_fill(~off, 0)
            top = torch.argsort(Rm.abs().flatten(), descending=True)[:3]
            pairs = ", ".join(
                f"{units[k]}←{units[l]} {100 * R[k, l]:+.1f}% [{100 * Rlo[k, l]:+.1f}, {100 * Rhi[k, l]:+.1f}]"
                f"{'*' if sig[k, l] else ''}"
                for k, l in (divmod(j, K) for j in top.tolist()))
            lines.append(f"{'':<22} coupling: {int(sig.sum())}/{K * (K - 1)} pairs differ | top: {pairs}")
        lines.append("")

        # 6. Relaxation times from the OU backbone
        theta = model.dynamics.theta
        tau = None
        if theta is not None:
            tau = (1.0 / theta[cls]).detach().cpu().numpy()                 # (Cc, K) seconds
            timescales[cohort] = tau
            log_dev = np.log(tau) - np.log(tau).mean(0, keepdims=True)
            lines.append(f"--- {cohort}: relaxation time 1/θ (s), OU backbone")
            for i, c in enumerate(cls):
                top = np.argsort(-np.abs(log_dev[i]))[:3]
                devs = ", ".join(f"{units[k]} {tau[i, k]:.1f} s ({100 * (np.exp(log_dev[i, k]) - 1):+.0f}%)"
                                 for k in top)
                lines.append(f"{names[c]:<22} median {np.median(tau[i]):.1f} s "
                             f"[{tau[i].min():.1f}, {tau[i].max():.1f}] | most different from cohort mean: {devs}")
            lines.append("")

        conds = [names[c].split("_", 1)[1] for c in cls]
        if not args.no_figures:
            if tau is not None:
                plot_timescales(tau, conds, units, out_dir / f"timescales_{cohort}.png")
            plot_coupling(G[cls], conds, units, out_dir / f"coupling_{cohort}.png")
            plot_deviation(dv["R"].numpy(), conds, units, out_dir / f"coupling_dev_{cohort}.png")
            for k in (range(K) if args.units is None else
                      [units.index(u) for u in args.units]):
                plot_flow(S, cidx, cls, conds, k, units[k],
                          out_dir / f"flow_{cohort}_{units[k]}.png")

    np.savez(out_dir / "vector_field.npz", coupling=G, class_names=np.array(names),
             unit_names=np.array(units),
             local=np.array(local, dtype=object), fixed_points=np.array(fixed, dtype=object),
             deviations=np.array(deviations, dtype=object),
             timescales=np.array(timescales, dtype=object))
    report = "\n".join(lines)
    (out_dir / "vector_field_report.txt").write_text(report)
    print(report)
    print(f"\nSaved to {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--output", default="experiments/results")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-states", type=int, default=1000,
                   help="observed states per condition for Jacobians")
    p.add_argument("--n-ref", type=int, default=20000,
                   help="reference states per condition for the data-proximity check")
    p.add_argument("--n-starts", type=int, default=128, help="fixed-point starts per condition")
    p.add_argument("--fp-steps", type=int, default=1500)
    p.add_argument("--fp-lr", type=float, default=1e-2)
    p.add_argument("--data-q", type=float, default=0.99,
                   help="fixed point kept if its Mahalanobis distance is within this "
                        "quantile of the data's own distances")
    p.add_argument("--q-rel", type=float, default=1e-3,
                   help="fixed point when q < q_rel × median q at observed states")
    p.add_argument("--n-shared", type=int, default=2000,
                   help="shared states per cohort for condition deviations")
    p.add_argument("--n-boot", type=int, default=500, help="subject bootstraps")
    p.add_argument("--units", nargs="+", default=None, help="flow portraits for these units only")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
