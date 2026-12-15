#!/usr/bin/env python3
"""
Rest in HCP-YA vs HCP-Aging, per network unit, from the learned SDE parameters
===============================================================================
Asks whether resting-state dynamics differ between the two cohorts network by 
network, using only the per-condition, per-unit parameters of the trained 
condition-specific SDE (relaxation rate and diffusion). Rest is the only 
condition present in both cohorts. No likelihoods are compared across cohorts, 
so the result does not depend on their calibration.


Usage:
    python analysis/rest_cohort_params.py \\
        --ckpts <V6.pth> <S1.pth> <S2.pth> --labels V6 S1 S2 \\
        --data data/ya_test_set_v2.parquet data/aging_test_set_v2.parquet

Author: Behnam Kazemivash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate_network_dyn import load_checkpoint    # noqa: E402
from lib.env import load_env                        # noqa: E402

YA, AG = "YA_REST", "AG_REST"


def params(ckpt: str, data: list[str]) -> dict:
    model, dataset, _, _ = load_checkpoint(ckpt, data, torch.device("cpu"))
    dyn = model.dynamics
    if dyn.theta is None:
        raise ValueError(f"{ckpt}: no OU backbone, θ undefined.")
    return {"names": dataset.class_names_list, 
            "units": list(model.units.unit_names),
            "tau": (1.0 / dyn.theta).detach().numpy(),
            "sigma": dyn.sigma.detach().numpy()}


def rel(v: np.ndarray) -> np.ndarray:
    return v / np.median(v, axis=-1, keepdims=True)


def similarity(P: np.ndarray, names: list[str]) -> dict:
    """Profile similarity of YA_REST to AG_REST and its rank among all conditions."""
    R = rel(P)
    i, j = names.index(YA), names.index(AG)
    r_all = {names[c]: pearsonr(R[i], R[c])[0] for c in range(len(names)) if c != i}
    order = sorted(r_all, key=r_all.get, reverse=True)
    return {"pearson": float(pearsonr(R[i], R[j])[0]),
            "spearman": float(spearmanr(R[i], R[j])[0]),
            "rank_of_AG_REST": order.index(AG) + 1, "n_others": len(order),
            "closest": order[0], "r_closest": float(r_all[order[0]])}


def main(args):
    load_env()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    runs, rows, summary = {}, [], {}
    for lab, ck in zip(args.labels, args.ckpts):
        p = params(ck, args.data)
        names, units = p["names"], p["units"]
        i, j = names.index(YA), names.index(AG)
        runs[lab] = {}
        summary[lab] = {}
        for key in ("tau", "sigma"):
            ya, ag = p[key][i], p[key][j]
            diff = 100 * (ag - ya) / ya
            runs[lab][key] = diff
            summary[lab][key] = {
                "median_YA": float(np.median(ya)), "median_AG": float(np.median(ag)),
                "median_diff_pct": float(np.median(diff)),
                "range_diff_pct": [float(diff.min()), float(diff.max())],
                "within_condition_spread_pct_YA": float(100 * (ya.max() - ya.min()) / np.median(ya)),
                **similarity(p[key], names)}
            for k, u in enumerate(units):
                rows.append({"run": lab, "param": key, "unit": u, "YA_REST": ya[k],
                             "AG_REST": ag[k], "diff_pct": diff[k]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "rest_cohort_params.csv", index=False)

    # Reproducibility of the network-level difference across runs
    labs = list(runs)
    across = {}
    for key in ("tau", "sigma"):
        D = np.stack([runs[l][key] for l in labs])
        pairs = {f"{a}-{b}": float(pearsonr(D[x], D[y])[0])
                 for x, a in enumerate(labs) for y, b in enumerate(labs) if x < y}
        same = np.all(np.sign(D) == np.sign(D[0]), axis=0) & np.all(np.abs(D) > args.min_pct, axis=0)
        across[key] = {"diff_corr_between_runs": pairs,
                       "units_same_sign_all_runs": [
                           {"unit": units[k], "diff_pct": [float(v) for v in D[:, k]]}
                           for k in np.where(same)[0]]}
    res = {"runs": summary, "across_runs": across, "min_pct": args.min_pct}
    (out / "rest_cohort_params.json").write_text(json.dumps(res, indent=2))

    # Report
    lines = ["YA_REST vs AG_REST, learned parameters per network unit", ""]
    for key, lab_ in (("tau", "relaxation time 1/θ (s)"), ("sigma", "diffusion σ")):
        lines.append(f"=== {lab_}")
        lines.append(f"{'run':<6}{'YA med':>9}{'AG med':>9}{'AG−YA med%':>12}{'range %':>18}"
                     f"{'within-YA spread%':>19}{'profile r':>11}{'ρ':>7}{'AG rank':>9}  closest")
        for l in labs:
            s = summary[l][key]
            lines.append(f"{l:<6}{s['median_YA']:>9.3f}{s['median_AG']:>9.3f}"
                         f"{s['median_diff_pct']:>12.1f}"
                         f"{s['range_diff_pct'][0]:>9.1f} – {s['range_diff_pct'][1]:<6.1f}"
                         f"{s['within_condition_spread_pct_YA']:>19.1f}"
                         f"{s['pearson']:>11.2f}{s['spearman']:>7.2f}"
                         f"{s['rank_of_AG_REST']:>5}/{s['n_others']:<3} {s['closest']} ({s['r_closest']:.2f})")
        a = across[key]
        lines.append("  difference vectors, r between runs: "
                     + ", ".join(f"{k} {v:.2f}" for k, v in a["diff_corr_between_runs"].items()))
        u = a["units_same_sign_all_runs"]
        lines.append(f"  units with the same sign in all runs (|diff| > {args.min_pct}%): "
                     + (", ".join(f"{d['unit']} ({'/'.join(f'{v:+.0f}' for v in d['diff_pct'])})"
                                  for d in u) if u else "none"))
        lines.append("")
    rep = "\n".join(lines)
    (out / "rest_cohort_report.txt").write_text(rep)
    print(rep)

    if not args.no_figures:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, key, lab_ in zip(axes, ("tau", "sigma"), ("1/θ (s)", "σ")):
            for l, m in zip(labs, "osD^v"):
                d = df[(df.run == l) & (df.param == key)]
                ax.scatter(d.YA_REST, d.AG_REST, s=14, marker=m, label=l, alpha=0.8)
            lo = min(ax.get_xlim()[0], ax.get_ylim()[0]); hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.6)
            ax.set_xlabel(f"YA rest {lab_}"); ax.set_ylabel(f"Aging rest {lab_}")
            ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(out / "rest_cohort_params.png", dpi=200)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="test parquets: HCP-YA, HCP-Aging")
    ap.add_argument("--output", default="experiments/results/rest_cohort")
    ap.add_argument("--min-pct", type=float, default=2.0,
                    help="minimum |AG − YA| in percent for the same-sign unit list")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    if len(a.ckpts) != len(a.labels):
        ap.error("--ckpts and --labels must have the same length")
    main(a)
