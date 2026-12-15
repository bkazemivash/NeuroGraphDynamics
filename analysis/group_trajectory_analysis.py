#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
group_trajectory_analysis.py — Group-Level Trajectory Geometry by IQ
======================================================================
Tests whether subjects with above-median fluid intelligence show
different trajectory geometry on demanding tasks compared to subjects
with below-median fluid intelligence.

Usage:
    python analysis/group_trajectory_analysis.py \\
        --input      experiments/analysis/E112/ \\
        --behavioral data/hcp_ya_behavioral.csv \\
        --cohort     ya \\
        --output     experiments/analysis/E112/

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "1.1.0"

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from utils import load_trajectories, fdr_bh

logger = logging.getLogger(__name__)

# Cohort schema — mirrors behavioral_prediction.py
COHORT_SCHEMA: dict[str, dict[str, str]] = {
    "ya": {
        "subject_col":  "Subject",
        "fluid_iq_col": "CogFluidComp_Unadj",
    },
    "aging": {
        "subject_col":  "id_event",
        "fluid_iq_col": "FluidIQ_Tr35_60y",
    },
}

# Tasks predicted to show IQ-related trajectory differences
DEMANDING_TASKS = {"WM", "CARIT", "LANGUAGE", "RELATIONAL"}


def path_length(z_traj: np.ndarray) -> np.ndarray:
    """Total Euclidean distance along trajectory."""
    diffs = np.diff(z_traj, axis=1)                        # (N, T-1, D)
    return np.linalg.norm(diffs, axis=-1).sum(axis=1)      # (N,)


def temporal_variance_ratio(
    z_traj: np.ndarray,
    z_gnn:  np.ndarray,
) -> np.ndarray:
    """
    Mirrors ergodicity_test.py. Measures whether the ODE trajectory
    amplifies or suppresses the temporal structure in the GNN embeddings.
    """
    var_traj = z_traj.var(axis=1).mean(axis=-1)            # (N,)
    var_gnn  = z_gnn.var(axis=1).mean(axis=-1)             # (N,)
    safe     = np.where(var_gnn < 1e-10, 1e-10, var_gnn)
    return var_traj / safe                                  # (N,)


def ergodicity_gap(
    z_traj: np.ndarray,
    z_gnn:  np.ndarray,
) -> np.ndarray:
    """Mirrors ergodicity_test.py exactly."""
    z_gnn_mean  = z_gnn.mean(axis=1)                          # (N, D)
    z_traj_mean = z_traj.mean(axis=1)                         # (N, D)
    return np.linalg.norm(z_gnn_mean - z_traj_mean, axis=-1)  # (N,)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for two independent groups."""
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(
        ((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2)
        / (na + nb - 2)
    )
    return float((a.mean() - b.mean()) / (pooled_std + 1e-12))


def permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    n_perm: int = 1000,
    seed:   int = 42,
) -> float:
    """Permutation test for difference in means (two-sided)."""
    rng           = np.random.default_rng(seed)
    observed_diff = abs(a.mean() - b.mean())
    combined      = np.concatenate([a, b])
    na            = len(a)
    count         = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        diff = abs(perm[:na].mean() - perm[na:].mean())
        if diff >= observed_diff:
            count += 1
    return float(count / n_perm)


def compare_groups(
    hi: np.ndarray,
    lo: np.ndarray,
    n_perm: int = 1000,
) -> dict:
    """Full statistical comparison between high-IQ and low-IQ groups."""
    U, p_mw  = stats.mannwhitneyu(hi, lo, alternative="two-sided")
    d        = cohens_d(hi, lo)
    p_perm   = permutation_test(hi, lo, n_perm=n_perm)
    return {
        "hi_mean":  float(hi.mean()),
        "hi_std":   float(hi.std()),
        "lo_mean":  float(lo.mean()),
        "lo_std":   float(lo.std()),
        "delta":    float(hi.mean() - lo.mean()),
        "cohens_d": d,
        "U":        float(U),
        "p_mw":     float(p_mw),
        "p_perm":   float(p_perm),
        "n_hi":     int(len(hi)),
        "n_lo":     int(len(lo)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="group_trajectory_analysis",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input",      type=Path, required=True)
    p.add_argument("--behavioral", type=Path, required=True)
    p.add_argument(
        "--cohort", type=str, default=None,
        choices=list(COHORT_SCHEMA.keys()),
    )
    p.add_argument("--output",     type=Path, default=None)
    p.add_argument(
        "--n-perm", type=int, default=1000, dest="n_perm",
        help="Permutation test iterations. Default: 1000.",
    )
    p.add_argument(
        "--split", type=str, default="median",
        choices=["median", "tertile"],
        help="Group split strategy: median (top/bottom 50%%) "
             "or tertile (top/bottom 33%%). Default: median.",
    )
    args = p.parse_args()
    if args.output is None:
        args.output = args.input
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%d-%b-%Y %H:%M:%S",
    )
    logger.info("NeuroGraphDynamics | group_trajectory_analysis  v%s",
                __version__)

    args = parse_args()

    # Load trajectories
    arrays, meta = load_trajectories(args.input)
    class_names  = meta["class_names"]
    z_traj       = arrays["z_traj"]    # (N, T, D)
    z_gnn        = arrays["z_gnn"]     # (N, T, D)
    labels       = arrays["labels"]    # (N,)
    subjects     = arrays["subjects"]  # (N,)
    logger.info("z_traj  : %s", z_traj.shape)

    # Resolve cohort schema
    beh = pd.read_csv(args.behavioral, low_memory=False)
    cohort = args.cohort
    if cohort is None:
        for name, schema in COHORT_SCHEMA.items():
            if schema["fluid_iq_col"] in beh.columns:
                cohort = name
                break
    if cohort is None:
        raise ValueError("Could not detect cohort from CSV columns.")
    schema      = COHORT_SCHEMA[cohort]
    subject_col = schema["subject_col"]
    iq_col      = schema["fluid_iq_col"]
    logger.info("Cohort  : %s  |  IQ col: %s", cohort, iq_col)

    beh = beh[[subject_col, iq_col]].dropna()
    beh[subject_col] = beh[subject_col].astype(str)
    subject_to_iq = dict(zip(beh[subject_col], beh[iq_col]))

    # Compute geometry measures once for all samples
    logger.info("Computing trajectory geometry measures ...")
    pl  = path_length(z_traj)                    # (N,)
    tvr = temporal_variance_ratio(z_traj, z_gnn) # (N,)
    eg  = ergodicity_gap(z_traj, z_gnn)          # (N,)

    # Per-task group comparison
    results = {}
    for cls_idx, cls_name in enumerate(class_names):
        mask     = labels == cls_idx
        subj_cls = subjects[mask]
        pl_cls   = pl[mask]
        tvr_cls  = tvr[mask]
        eg_cls   = eg[mask]

        # Match subjects to IQ
        iq_vals, keep_idx = [], []
        for i, s in enumerate(subj_cls):
            if str(s) in subject_to_iq:
                iq_vals.append(subject_to_iq[str(s)])
                keep_idx.append(i)

        if len(keep_idx) < 20:
            logger.warning("%s: only %d matched — skipping.", cls_name,
                           len(keep_idx))
            continue

        keep_idx = np.array(keep_idx)
        iq_arr   = np.array(iq_vals)
        pl_m     = pl_cls[keep_idx]
        tvr_m    = tvr_cls[keep_idx]
        eg_m     = eg_cls[keep_idx]

        # Split into high / low IQ
        if args.split == "median":
            threshold = np.median(iq_arr)
            hi_mask   = iq_arr >= threshold
            lo_mask   = iq_arr <  threshold
        else:  # tertile
            lo_cut    = np.percentile(iq_arr, 33)
            hi_cut    = np.percentile(iq_arr, 67)
            hi_mask   = iq_arr >= hi_cut
            lo_mask   = iq_arr <= lo_cut

        n_hi = hi_mask.sum()
        n_lo = lo_mask.sum()
        logger.info("  %s: n_hi=%d  n_lo=%d  IQ_hi=%.1f  IQ_lo=%.1f",
                    cls_name, n_hi, n_lo,
                    iq_arr[hi_mask].mean(), iq_arr[lo_mask].mean())

        results[cls_name] = {
            "n_hi":                 int(n_hi),
            "n_lo":                 int(n_lo),
            "iq_hi_mean":           float(iq_arr[hi_mask].mean()),
            "iq_lo_mean":           float(iq_arr[lo_mask].mean()),
            "path_length":          compare_groups(pl_m[hi_mask],
                                                   pl_m[lo_mask],
                                                   args.n_perm),
            "temporal_variance_ratio": compare_groups(tvr_m[hi_mask],
                                                      tvr_m[lo_mask],
                                                      args.n_perm),
            "ergodicity_gap":       compare_groups(eg_m[hi_mask],
                                                   eg_m[lo_mask],
                                                   args.n_perm),
        }

    # Apply FDR correction across all tests (BH, q=0.05)
    measures_list = ["path_length", "temporal_variance_ratio", "ergodicity_gap"]
    test_keys = [
        (cls_name, measure)
        for cls_name in results
        for measure in measures_list
    ]
    p_perm_all = [results[cls][m]["p_perm"] for cls, m in test_keys]
    _, q_vals  = fdr_bh(np.array(p_perm_all))

    for i, (cls_name, measure) in enumerate(test_keys):
        results[cls_name][measure]["q_perm_fdr"] = float(q_vals[i])
        results[cls_name][measure]["fdr_sig"]    = bool(q_vals[i] < 0.05)

    n_sig = sum(1 for v in q_vals if v < 0.05)

    # Print summary
    print(f"\n--- Group Trajectory Analysis ({cohort}, split={args.split}) ---")
    print(f"  FDR correction: BH q<0.05 across {len(test_keys)} tests  "
          f"| Surviving: {n_sig}")
    print(f"  {'Task':<14} {'Measure':<26} {'Hi_mean':>9} {'Lo_mean':>9} "
          f"{'d':>6} {'p_perm':>8} {'q_fdr':>8}  sig")
    print("  " + "-" * 92)
    for cls_name, r in results.items():
        for measure in measures_list:
            m   = r[measure]
            sig = "*" if m["fdr_sig"] else ""
            print(
                f"  {cls_name:<14} {measure:<26} "
                f"{m['hi_mean']:>9.5f} {m['lo_mean']:>9.5f} "
                f"{m['cohens_d']:>6.3f} {m['p_perm']:>8.4f} "
                f"{m['q_perm_fdr']:>8.3f}  {sig}"
            )

    # Save JSON
    out_json = args.output / "group_trajectory_analysis.json"
    out_json.write_text(json.dumps(
        {
            "cohort":        cohort,
            "iq_col":        iq_col,
            "split":         args.split,
            "n_perm":        args.n_perm,
            "n_tests":       len(test_keys),
            "n_fdr_sig":     n_sig,
            "fdr_method":    "BH q<0.05",
            "results":       results,
        },
        indent=2,
    ))
    logger.info("Saved: %s", out_json)
    logger.info("Done.")


if __name__ == "__main__":
    main()