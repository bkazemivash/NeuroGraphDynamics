#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper 3 input geometry and network deviation maps
=================================================
For a trained Stage 2 model, this summarizes each segment's inferred input.
It reports the distances between state centroids (Mahalanobis), PCA coordinates
of all segments, each network's share of the input's effect on the drift, and
deviation maps (each state's share minus the mean over states).

Usage:
    python scripts/p3_input_geometry.py --main $NGD_CKPT_DIR/P3_S2_YA_onALL_add_s0/best.pt

Author: Behnam Kazemivash
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backbone.model_network_cde import NetworkCDEModel, path_measures    # noqa: E402
from lib.data_io import LatentCache, LatentSegments                      # noqa: E402
from lib.network_units import NetworkUnits                               # noqa: E402


@torch.no_grad()
def main(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = NetworkCDEModel.from_checkpoint(args.main, device)
    cache = LatentCache(ck["cache_dir"], args.split)
    names = cache.class_names
    L = int(ck["config"]["DATA"]["seg_len"])
    seg = LatentSegments(cache, device)
    X, y, run, _ = seg.eval_segments(L, args.per_run)
    f, sig2 = model.intrinsic, model.intrinsic.sigma.pow(2)
    units = NetworkUnits(116).unit_names[: f.K]

    res = {k: [] for k in ("u_mean", "effect", "complexity", "cost")}
    for s in range(0, len(X), args.chunk):
        x, yy = X[s:s + args.chunk], y[s:s + args.chunk]
        u = model.encoder(x, yy)
        f_mod, f_int = model.drifts(x, u)
        res["u_mean"].append(u.mean(1))
        res["effect"].append((0.5 * (f_mod - f_int).pow(2).sum(-1) / sig2).mean(1))   # (B, K)
        pm = path_measures(model, x, yy)
        res["complexity"].append(pm["complexity"]); res["cost"].append(pm["cost"])
    out = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
    lab = y.cpu().numpy()
    U = out["u_mean"]

    # geometry: pooled within-state covariance, Mahalanobis distances
    C = len(names)
    cent = np.stack([U[lab == c].mean(0) for c in range(C)])
    W = sum(np.cov(U[lab == c].T) * ((lab == c).sum() - 1) for c in range(C)) / (len(U) - C)
    Wi = np.linalg.pinv(W)
    maha = lambda a, b: float(np.sqrt(max((a - b) @ Wi @ (a - b), 0.0)))
    dist = np.array([[maha(cent[i], cent[j]) for j in range(C)] for i in range(C)])
    from_zero = np.array([maha(cent[i], np.zeros_like(cent[i])) for i in range(C)])
    Uc = U - U.mean(0)
    _, sv, Vt = np.linalg.svd(Uc, full_matrices=False)
    pcs, expl = Uc @ Vt[:2].T, (sv ** 2 / (sv ** 2).sum())[:2]

    rest = names.index("REST") if "REST" in names else None
    summary = {"main": os.path.abspath(args.main), "split": args.split, "units": units,
               "class_names": names, "centroid_distance": dist.tolist(),
               "distance_from_no_input": from_zero.tolist(),
               "pca_explained": expl.tolist(), "states": {}}
    print(f"Inferred inputs ({args.split}; m = {model.m}; PCA 1-2 explain "
          f"{expl[0]:.0%}, {expl[1]:.0%})")
    print(f"{'state':<12}{'from u=0':>9}{'nearest state':>22}{'cost':>8}{'cmplx':>8}{'Δ REST':>8}"
          f"   networks with the largest input effect")
    cx_rest = out["complexity"][lab == rest].mean() if rest is not None else np.nan
    for c, name in enumerate(names):
        m = lab == c
        eff = out["effect"][m].mean(0)
        share = eff / eff.sum() if eff.sum() > 0 else np.zeros_like(eff)
        top = np.argsort(share)[::-1][:3]
        near = min((j for j in range(C) if j != c), key=lambda j: dist[c, j])
        g = {"distance_from_no_input": float(from_zero[c]),
             "nearest_state": names[near], "nearest_distance": float(dist[c, near]),
             "cost": float(out["cost"][m].mean()), "complexity": float(out["complexity"][m].mean()),
             "complexity_change_from_rest": float(out["complexity"][m].mean() - cx_rest),
             "effect_per_unit": eff.tolist(), "share_per_unit": share.tolist(),
             "pca_centroid": pcs[m].mean(0).tolist()}
        summary["states"][name] = g
        print(f"{name:<12}{from_zero[c]:>9.2f}{f'{names[near]} ({dist[c, near]:.2f})':>22}"
              f"{g['cost']:>8.3f}{g['complexity']:>8.3f}{g['complexity_change_from_rest']:>+8.3f}   "
              + ", ".join(f"{units[k]} {share[k]:.0%}" for k in top))

    # deviation maps: each state's network shares minus the mean over states
    S = np.array([summary["states"][n]["share_per_unit"] for n in names])
    dev = S - S.mean(0)
    print("\nDeviation maps (share − mean over states)")
    for c, name in enumerate(names):
        summary["states"][name]["deviation_per_unit"] = dev[c].tolist()
        o = np.argsort(dev[c])
        print(f"{name:<12}higher: " + ", ".join(f"{units[k]} {dev[c, k]:+.3f}" for k in o[::-1][:3])
              + "   lower: " + ", ".join(f"{units[k]} {dev[c, k]:+.3f}" for k in o[:2]))
    iu = np.triu_indices(C, 1)
    k = int(np.argmax(dist[iu]))
    print(f"\nLargest centroid distance: {names[iu[0][k]]}–{names[iu[1][k]]} ({dist[iu][k]:.2f})")

    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.main)), f"geometry_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "geometry.npz"), labels=lab, pcs=pcs,
             class_names=np.array(names, dtype="U"), units=np.array(units, dtype="U"), **out)
    Path(out_dir, "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nCentroid distances (pooled within-state SD units) and PCA coordinates saved → {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Paper 3 interpretation of the inferred inputs")
    p.add_argument("--main", required=True, help="Stage 2 best.pt")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--per-run", type=int, default=None, help="segments per run (default: all)")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    main(p.parse_args())
