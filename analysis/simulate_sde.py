#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation check of the learned condition-specific SDEs (network_dyn)
=================================================================
Training scores only one-step transitions. This script checks whether each 
learned SDE also generates realistic paths. It simulates T windows under the 
sample's condition from the first window of every test sample (Euler-Maruyama), 
then compares simulated and real paths.

Usage:
    python analysis/simulate_sde.py --ckpt experiments/checkpoints/P2_DYN_V6/<best>.pth \\
        --data data/ya_test_set_v2.parquet data/aging_test_set_v2.parquet

Author: Behnam Kazemivash
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts", PROJECT_ROOT / "analysis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate_network_dyn import load_checkpoint    # noqa: E402
from train import collate_fn                        # noqa: E402
from vector_field import collect_states             # noqa: E402
from lib.env import load_env                        # noqa: E402


@torch.no_grad()
def simulate(model, c: int, x0: torch.Tensor, ages: torch.Tensor, n_windows: int,
             substeps: int = 1, gen: torch.Generator | None = None) -> torch.Tensor:
    """
    Euler-Maruyama paths of condition c's SDE.

    Args:
        x0:   (N, K, d) start states
        ages: (N,) normalized ages
    Returns:
        (N, n_windows, K, d), window 0 = x0
    """
    dyn = model.dynamics
    dt = model.window_dt / substeps
    sig = dyn.sigma[c].view(1, -1, 1)                                  # (1,K,1)
    y, out = x0.clone(), [x0]
    for _ in range(n_windows - 1):
        for _ in range(substeps):
            f = dyn.drift_at(y[None, :, None], model.unit_emb, ages, conds=[c])[0, :, 0]
            eps = torch.randn(y.shape, generator=gen, device="cpu").to(y)
            y = y + f * dt + sig * (dt ** 0.5) * eps
        obs = y
        if dyn.eta is not None:
            eps = torch.randn(y.shape, generator=gen, device="cpu").to(y)
            obs = y + dyn.eta.view(1, -1, 1) * eps
        out.append(obs)
    return torch.stack(out, dim=1)


def path_stats(X: torch.Tensor, max_lag: int) -> dict:
    """
    X: (N, T, K, d) paths.
    Returns variance (K,), acf (max_lag+1,), coupling (K, K), averaged over N.
    """
    N, T, K, d = X.shape
    Xc = X - X.mean(1, keepdim=True)
    var = Xc.pow(2).sum(1) / (T - 1)                                   # (N,K,d)
    acf = torch.stack([(Xc[:, :T - l] * Xc[:, l:]).sum(1) / (T - 1) / var.clamp_min(1e-8)
                       for l in range(max_lag + 1)], -1)               # (N,K,d,L)
    Z = Xc / var.clamp_min(1e-8).sqrt().unsqueeze(1)                   # unit variance per dim
    cov = torch.einsum("ntkd,ntle->nkdle", Z, Z) / (T - 1)             # (N,K,d,K,d)
    coup = cov.pow(2).sum(dim=(2, 4)).sqrt() / d ** 0.5                # (N,K,K)
    return {"variance": var.mean((0, 2)), "acf": acf.mean((0, 1, 2)),
            "acf_unit": acf.mean((0, 2)), "coupling": coup.mean(0)}


def offdiag_r(a: np.ndarray, b: np.ndarray) -> float:
    m = ~np.eye(len(a), dtype=bool)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def plot_acf(real: dict, sim: dict, conds: list[str], dt: float, path: Path):
    import matplotlib.pyplot as plt
    cols = min(4, len(conds))
    rows = int(np.ceil(len(conds) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.0 * rows), squeeze=False)
    for ax in axes.flat[len(conds):]:
        ax.axis("off")
    for ax, name in zip(axes.flat, conds):
        lag_s = np.arange(len(real[name])) * dt
        ax.plot(lag_s, real[name], "k-", label="real")
        ax.plot(lag_s, sim[name], "r--", label="simulated")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("lag (s)", fontsize=8)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Autocorrelation of whitened unit states", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_specificity(E: np.ndarray, conds: list[str], path: Path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(0.7 * len(conds) + 2.5, 0.7 * len(conds) + 2))
    im = ax.imshow(E, cmap="viridis_r")
    ax.set_xticks(range(len(conds)), conds, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(conds)), conds, fontsize=8)
    ax.set_xlabel("simulated under")
    ax.set_ylabel("real condition")
    for i in range(len(conds)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=1.5))
    fig.colorbar(im, ax=ax, label="ACF RMSE")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(args):
    load_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(args.seed)
    model, dataset, conf, ckpt = load_checkpoint(args.ckpt, args.data, device)
    tag = conf["EXPERIMENT"]["tag"]
    out_dir = Path(args.output) / tag / "simulation"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = dataset.class_names_list
    print(f"Simulating {tag} (epoch {ckpt['epoch'] + 1}) from {len(dataset):,} samples")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_fn,
                        pin_memory=device.type == "cuda")
    S = collect_states(model, loader, device)
    labels = S["labels"].numpy()
    T = S["x"].shape[1]

    lines = [f"Simulation check | {tag} | epoch {ckpt['epoch'] + 1} | "
             f"{T} windows, Δt = {model.window_dt / args.substeps:.3f} s, "
             f"ACF up to {args.max_lag} windows", ""]
    saved = {}
    for cohort, cls in zip(dataset.cohorts, dataset.cohort_classes):
        conds = [names[c].split("_", 1)[1] for c in cls]
        E = np.full((len(cls), len(cls)), np.nan)
        acf_real, acf_sim = {}, {}
        lines.append(f"=== {cohort} ===")
        lines.append(f"{'condition':<14} {'var sim/real':>12} {'ACF RMSE':>9} "
                     f"{'coupling r':>10} {'coupling sim/real':>18}")
        for i, c in enumerate(cls):
            idx = np.where(labels == c)[0][:args.max_samples]
            if len(idx) == 0:
                continue
            Xr = S["x"][idx]
            real = path_stats(Xr, args.max_lag)
            ages = S["ages"][idx].float().to(device)
            x0 = Xr[:, 0].to(device)
            for j, cs in enumerate(cls):
                sims = [simulate(model, cs, x0[b:b + args.chunk], ages[b:b + args.chunk], T,
                                 args.substeps, gen).cpu()
                        for b in range(0, len(idx), args.chunk)]
                st = path_stats(torch.cat(sims), args.max_lag)
                E[i, j] = float((st["acf"] - real["acf"]).pow(2).mean().sqrt())
                if cs == c:
                    sim = st
            acf_real[conds[i]], acf_sim[conds[i]] = real["acf"].numpy(), sim["acf"].numpy()
            vr = float((sim["variance"] / real["variance"]).mean())
            cr = offdiag_r(real["coupling"].numpy(), sim["coupling"].numpy())
            m = ~torch.eye(len(real["coupling"]), dtype=torch.bool)
            cl = float(sim["coupling"][m].mean() / real["coupling"][m].mean())
            lines.append(f"{conds[i]:<14} {vr:>12.3f} {E[i, i]:>9.3f} {cr:>10.3f} {cl:>18.3f}")
            saved[names[c]] = {"real": {k: v.numpy() for k, v in real.items()},
                               "sim": {k: v.numpy() for k, v in sim.items()}}

        own = np.diag(E)
        other = np.array([np.nanmean(np.delete(E[i], i)) for i in range(len(cls))])
        rank = np.array([int((E[i] < E[i, i]).sum()) + 1 for i in range(len(cls))])
        lines.append(f"Specificity (ACF RMSE own vs mean of other conditions; rank of own, 1 = best):")
        for i, name in enumerate(conds):
            lines.append(f"  {name:<14} own {own[i]:.3f} | other {other[i]:.3f} | rank {rank[i]}/{len(cls)}")
        lines.append("")
        saved[f"specificity_{cohort}"] = E
        if not args.no_figures:
            plot_acf(acf_real, acf_sim, conds, model.window_dt, out_dir / f"acf_{cohort}.png")
            plot_specificity(E, conds, out_dir / f"specificity_{cohort}.png")

    np.savez(out_dir / "simulation.npz", results=np.array(saved, dtype=object),
             class_names=np.array(names))
    report = "\n".join(lines)
    (out_dir / "simulation_report.txt").write_text(report)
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
    p.add_argument("--max-samples", type=int, default=300, help="samples per condition")
    p.add_argument("--chunk", type=int, default=128, help="paths simulated together")
    p.add_argument("--substeps", type=int, default=1, help="Euler substeps per window")
    p.add_argument("--max-lag", type=int, default=60, help="ACF lags in windows")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
