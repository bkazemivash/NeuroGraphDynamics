#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 diagnostics: fit, coverage, seed agreement and decoding
=======================================================================
Checks the shared system learned in Stage 1. For each seed, it reports the 
held-out rest fit per lag and the learned relaxation times and noise.

Usage:
    python scripts/p3_stage1_diagnostics.py --cache $NGD_CKPT_DIR/P3_S0_YA/cache \\
        --ckpts $NGD_CKPT_DIR/P3_S1_YA_baseALL_s{0..4}/best.pt \\
        --stage0 $NGD_CKPT_DIR/P3_S0_YA/best.pt --out $NGD_CKPT_DIR/P3_S1_YA_baseALL_diag.json

Author: Behnam Kazemivash
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backbone.diffeq_engines import IntrinsicNetworkDrift, transition_loglik_control  # noqa: E402
from backbone.model_network_cde import ConnectivityAutoencoder                       # noqa: E402
from lib.data_io import LatentCache                                                  # noqa: E402


def sample_windows(cache: LatentCache, runs, n: int, rng) -> np.ndarray:
    """n random windows (K, d) pooled over the given runs."""
    lens = cache.lengths[runs]
    pick = rng.choice(len(runs), size=n, p=lens / lens.sum())
    pos = cache.offsets[runs][pick] + (rng.random(n) * lens[pick]).astype(int)
    return np.asarray(cache.x[np.sort(pos)])


@torch.no_grad()
def nn_dist(q: torch.Tensor, ref: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    return torch.cat([torch.cdist(q[i:i + chunk], ref).min(1).values
                      for i in range(0, len(q), chunk)])


def main(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = np.random.default_rng(0)
    tr, ev = LatentCache(args.cache, "train"), LatentCache(args.cache, args.split)
    names, dt = ev.class_names, ev.window_dt
    rest = names.index("REST")
    drifts = [IntrinsicNetworkDrift.from_checkpoint(p, device) for p in args.ckpts]
    report = {"split": args.split, "ckpts": args.ckpts}

    # 1. Fit per seed on held-out rest runs
    lags = drifts[0][1]["config"]["DYN"]["lags"]
    max_sub = drifts[0][1]["config"]["DYN"]["max_substep"]
    rest_runs = ev.runs_of([rest])[: args.n_fit_runs]
    X = torch.from_numpy(np.stack([ev.run(i) for i in rest_runs])).to(device)
    print(f"\n1. Fit on {len(rest_runs)} held-out rest runs ({args.split})")
    report["fit"] = []
    for (f, ck), p in zip(drifts, args.ckpts):
        with torch.no_grad():
            ll = torch.stack([transition_loglik_control(X[i:i + 4], lambda y, t: f(y), f.sigma,
                                                lags, dt, max_sub)[0].mean(-1).sum(-1)
                              for i in range(0, len(X), 4)]).sum(0) / len(X)
        tau = (1.0 / f.theta).cpu().numpy()
        row = {"seed": ck["seed"], "ll": ll.cpu().tolist(), "tau_median": float(np.median(tau)),
               "tau_range": [float(tau.min()), float(tau.max())],
               "sigma_mean": float(f.sigma.mean())}
        report["fit"].append(row)
        print(f"  seed {ck['seed']}: ll {' '.join(f'{v:.3f}' for v in row['ll'])} | "
              f"1/θ median {row['tau_median']:.1f} s [{tau.min():.1f}, {tau.max():.1f}] | "
              f"σ {row['sigma_mean']:.3f}")

    # 2. Coverage of each condition by the resting repertoire
    ref = torch.from_numpy(sample_windows(tr, tr.runs_of([rest]), args.n_ref, rng)).to(device)
    ref = ref.flatten(1)
    q = {c: torch.from_numpy(sample_windows(ev, ev.runs_of([c]), args.n_query, rng)).to(device)
         for c in range(len(names))}
    d_rest = nn_dist(q[rest].flatten(1), ref)
    thr = torch.quantile(d_rest, 0.95)
    print(f"\n2. Coverage (NN distance to {args.n_ref:,} train-rest windows; "
          f"threshold = 95th pct of held-out rest = {thr:.3f})")
    report["coverage"] = {}
    for c, name in enumerate(names):
        dq = nn_dist(q[c].flatten(1), ref)
        cov, med = float((dq <= thr).float().mean()), float(dq.median())
        report["coverage"][name] = {"fraction": cov, "median_nn": med}
        print(f"  {name:<12} covered {cov:6.1%} | median NN {med:.3f}")

    # 3. Seed disagreement of the drift at each condition's states
    if len(drifts) > 1:
        print(f"\n3. Drift disagreement across {len(drifts)} seeds (‖SD over seeds‖ / mean ‖drift‖)")
        report["disagreement"] = {}
        for c, name in enumerate(names):
            with torch.no_grad():
                F_ = torch.stack([f(q[c][: args.n_dis]) for f, _ in drifts])   # (S, n, K, d)
            rel = float(F_.std(0).norm(dim=-1).mean() / F_.mean(0).norm(dim=-1).mean())
            report["disagreement"][name] = rel
            print(f"  {name:<12} {rel:.3f}")

    # 4. Reconstruction of window-to-window changes
    if args.stage0:
        ae, _ = ConnectivityAutoencoder.from_checkpoint(args.stage0, device)
        print(f"\n4. Reconstruction R² of B(t) (static) and of ΔB over lags 1, 10, 30 "
              f"({args.n_rec_runs} runs per condition)")
        K = ae.n_units
        iu = torch.triu_indices(K, K, device=device)
        r2 = lambda p, t: float(1 - (p - t).pow(2).sum() / (t - t.mean()).pow(2).sum())
        report["reconstruction"] = {}
        for c, name in enumerate(names):
            P, Tg = {k: [] for k in ("s", 1, 10, 30)}, {k: [] for k in ("s", 1, 10, 30)}
            for i in ev.runs_of([c])[: args.n_rec_runs]:
                with torch.no_grad():
                    fc = torch.from_numpy(np.load(ev.file_paths[i])).float().to(device)
                    Bo = ae.units.block_average(fc)[:, iu[0], iu[1]]
                    Bh = ae.decoder(torch.from_numpy(ev.run(i)).to(device))[:, iu[0], iu[1]]
                P["s"].append(Bh); Tg["s"].append(Bo)
                for l in (1, 10, 30):
                    P[l].append(Bh[l:] - Bh[:-l]); Tg[l].append(Bo[l:] - Bo[:-l])
            row = {str(k): r2(torch.cat(P[k]), torch.cat(Tg[k])) for k in P}
            report["reconstruction"][name] = row
            print(f"  {name:<12} static {row['s']:.3f} | Δ1 {row['1']:.3f} | "
                  f"Δ10 {row['10']:.3f} | Δ30 {row['30']:.3f}")

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Paper 3 Stage 1 diagnostics")
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpts", nargs="+", required=True, help="Stage 1 best.pt, one per seed")
    p.add_argument("--stage0", default=None, help="Stage 0 best.pt for change R²")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n-ref", type=int, default=50000, help="train-rest reference windows")
    p.add_argument("--n-query", type=int, default=5000, help="windows per condition")
    p.add_argument("--n-dis", type=int, default=2000, help="windows per condition (disagreement)")
    p.add_argument("--n-fit-runs", type=int, default=100)
    p.add_argument("--n-rec-runs", type=int, default=30)
    p.add_argument("--out", default=None, help="JSON report")
    p.add_argument("--device", default=None)
    main(p.parse_args())
