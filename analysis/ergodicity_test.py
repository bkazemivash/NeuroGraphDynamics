#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ergodicity_test.py — Ergodicity gap and chronnectome complexity (Project 1)
=========================================================================
Quantifies chronnectome complexity from the learned dynamics. Under ergodic
breakdown the time average of a non-stationary sequence becomes a ghost state,
a mix of configurations visited in sequence but never occupied together.

Usage:
    python analysis/ergodicity_test.py \\
        --input    experiments/analysis/E112/ \\
        --ablation experiments/results/BDC_ODE_E112/metrics.json \\
        --output   experiments/analysis/E112/

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "1.0.0"

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from utils import apply_nrn_style, load_trajectories, sig_stars

logger = logging.getLogger(__name__)

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


def ergodicity_gap(
    z_traj: np.ndarray,   # (N, T, D)
    z_gnn:  np.ndarray,   # (N, T, D)
) -> np.ndarray:
    """
    Per-sample ergodicity gap.

    Args:
        z_traj : (N, T, D) — integrated latent trajectory
        z_gnn  : (N, T, D) — GNN spatial encoder output

    Returns:
        E_gap  : (N,) — per-sample ergodicity gap
    """
    z_gnn_mean  = z_gnn.mean(axis=1)    # (N, D)  static FC proxy
    z_traj_mean = z_traj.mean(axis=1)   # (N, D)  trajectory centroid
    return np.linalg.norm(z_gnn_mean - z_traj_mean, axis=-1)  # (N,)


def temporal_variance_ratio(
    z_traj: np.ndarray,   # (N, T, D)
    z_gnn:  np.ndarray,   # (N, T, D)
) -> np.ndarray:
    """
    Per-sample temporal variance ratio.
    Computed as mean variance across D dimensions.
    Measures whether the ODE trajectory amplifies or suppresses the
    temporal structure present in the raw GNN embeddings.

    Args:
        z_traj : (N, T, D)
        z_gnn  : (N, T, D)

    Returns:
        TVR    : (N,)
    """
    # Variance across time dimension, mean across D
    var_traj = z_traj.var(axis=1).mean(axis=-1)  # (N,)
    var_gnn  = z_gnn.var(axis=1).mean(axis=-1)   # (N,)
    safe_gnn = np.where(var_gnn < 1e-10, 1e-10, var_gnn)
    return var_traj / safe_gnn                   # (N,)


def ghost_state_index(
    z_traj:  np.ndarray,   # (N, T, D)
    z_gnn:   np.ndarray,   # (N, T, D)  — kept for API compatibility, unused
) -> np.ndarray:
    """
    Ghost state index per sample.

    Args:
        z_traj : (N, T, D)  — ODE-integrated trajectory
        z_gnn  : (N, T, D)  — unused, kept for API compatibility

    Returns:
        GSI    : (N,)  values in [0, 1]
    """
    z_mean     = z_traj.mean(axis=1, keepdims=True)            # (N, 1, D)
    dist       = np.linalg.norm(z_traj - z_mean, axis=-1)      # (N, T)
    mean_dist  = dist.mean(axis=1, keepdims=True)               # (N, 1)
    return (dist > mean_dist).mean(axis=1)                      # (N,)


def compute_all_ergodicity(
    z_traj: np.ndarray,
    z_gnn:  np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "ergodicity_gap":        ergodicity_gap(z_traj, z_gnn),
        "temporal_variance_ratio": temporal_variance_ratio(z_traj, z_gnn),
        "ghost_state_index":     ghost_state_index(z_traj, z_gnn),
    }


def class_stats(values: np.ndarray) -> dict:
    return {
        "mean":   float(values.mean()),
        "std":    float(values.std()),
        "median": float(np.median(values)),
        "q25":    float(np.percentile(values, 25)),
        "q75":    float(np.percentile(values, 75)),
        "n":      int(len(values)),
    }


def pairwise_mannwhitney(
    measure_per_class: dict[str, np.ndarray],
    class_a: str,
    class_b: str,
) -> dict:
    """Mann-Whitney U between two classes for a given measure."""
    if class_a not in measure_per_class or class_b not in measure_per_class:
        return {}
    x, y   = measure_per_class[class_a], measure_per_class[class_b]
    u, p   = stats.mannwhitneyu(x, y, alternative="two-sided")
    pooled = np.sqrt((x.std() ** 2 + y.std() ** 2) / 2)
    d      = float((x.mean() - y.mean()) / pooled) if pooled > 1e-10 else 0.0
    return {"U": float(u), "p": float(p), "cohens_d": d,
            "n_a": len(x), "n_b": len(y)}


def correlate_with_traj_contribution(
    ergodicity_means: dict[str, float],
    traj_contrib:     dict[str, float],
    measure_name:     str,
) -> dict:
    """
    Spearman correlation between per-class mean ergodicity measure
    and trajectory-only accuracy from ablation.
    """
    classes = [c for c in ergodicity_means if c in traj_contrib]
    if len(classes) < 3:
        return {"skipped": True, "n": len(classes)}

    x = np.array([ergodicity_means[c] for c in classes])
    y = np.array([traj_contrib[c]      for c in classes])

    rho, p_rho = stats.spearmanr(x, y)
    r,   p_r   = stats.pearsonr(x, y)
    return {
        "measure":   measure_name,
        "classes":   classes,
        "x":         x.tolist(),
        "y":         y.tolist(),
        "rho":       float(rho),
        "rho_p":     float(p_rho),
        "r":         float(r),
        "r_p":       float(p_r),
        "n":         len(classes),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ergodicity_test",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True, metavar="DIR",
        help="Directory containing trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--ablation", type=Path, default=None, metavar="FILE",
        help="Path to metrics.json from evaluate.py. "
             "Enables correlation of ergodicity gap with trajectory "
             "contribution. Optional but strongly recommended.",
    )
    parser.add_argument(
        "--output", type=Path, default=None, metavar="DIR",
        help="Output directory. Defaults to --input if not specified.",
    )

    args = parser.parse_args()

    for required in [
        args.input / "trajectories.npz",
        args.input / "metadata.json",
    ]:
        if not required.is_file():
            parser.error(f"File not found: {required}")

    if args.ablation is not None and not args.ablation.is_file():
        parser.error(f"Ablation file not found: {args.ablation}")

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
    logger.info("NeuroGraphDynamics | ergodicity_test  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    # Load data
    arrays, meta = load_trajectories(args.input)
    class_names  = meta["class_names"]
    z_traj       = arrays["z_traj"]    # (N, T, D)
    z_gnn        = arrays["z_gnn"]     # (N, T, D)
    labels       = arrays["labels"]    # (N,)

    logger.info("z_traj     : %s", z_traj.shape)
    logger.info("z_gnn      : %s", z_gnn.shape)

    # Load trajectory contributions from ablation if provided
    traj_contrib = None
    if args.ablation is not None:
        metrics      = json.loads(args.ablation.read_text())
        ablation_pc  = metrics.get("ablation", {}).get("per_class", {})
        traj_contrib = {
            cls: float(v.get("trajectory_only", 0.0))
            for cls, v in ablation_pc.items()
        }
        logger.info("Trajectory contributions loaded from ablation.")

    # Compute ergodicity measures per sample
    logger.info("Computing ergodicity measures ...")
    erg_all = compute_all_ergodicity(z_traj, z_gnn)

    # Per-class statistics
    results          = {}
    measure_per_class = {m: {} for m in erg_all}

    for cls_idx, cls_name in enumerate(class_names):
        mask = labels == cls_idx
        if mask.sum() == 0:
            logger.warning("No samples for %s — skipping.", cls_name)
            continue

        results[cls_name] = {}
        for measure, values in erg_all.items():
            cls_vals = values[mask]
            results[cls_name][measure] = class_stats(cls_vals)
            measure_per_class[measure][cls_name] = cls_vals

        logger.info(
            "  %-14s  E_gap=%.4f  TVR=%.4f  GSI=%.4f",
            cls_name,
            results[cls_name]["ergodicity_gap"]["mean"],
            results[cls_name]["temporal_variance_ratio"]["mean"],
            results[cls_name]["ghost_state_index"]["mean"],
        )


    key_pairs = [("WM", "RELATIONAL"), ("CARIT", "VISMOTOR")]
    pairwise  = {}
    for cls_a, cls_b in key_pairs:
        if cls_a in results and cls_b in results:
            pairwise[f"{cls_a}_vs_{cls_b}"] = {
                measure: pairwise_mannwhitney(
                    measure_per_class[measure], cls_a, cls_b
                )
                for measure in erg_all
            }

    # Correlation with trajectory contribution
    corr_results = {}
    if traj_contrib:
        for measure in erg_all:
            eg_means = {
                c: results[c][measure]["mean"]
                for c in results
            }
            corr_results[measure] = correlate_with_traj_contribution(
                eg_means, traj_contrib, measure
            )

    # Print summary table
    print("\n--- Ergodicity Test Summary ---")
    print(f"  {'Class':<14} {'E_gap':>10} {'TVR':>10} {'GSI':>10}")
    print("  " + "-" * 48)
    for cls_name in sorted(
        results,
        key=lambda c: results[c]["ergodicity_gap"]["mean"],
        reverse=True,
    ):
        r = results[cls_name]
        print(
            f"  {cls_name:<14} "
            f"{r['ergodicity_gap']['mean']:>10.4f} "
            f"{r['temporal_variance_ratio']['mean']:>10.4f} "
            f"{r['ghost_state_index']['mean']:>10.4f}"
        )

    if corr_results:
        print("\n--- Correlation with Trajectory Contribution ---")
        for measure, cr in corr_results.items():
            if cr.get("skipped"):
                continue
            print(
                f"  {measure:<28}  "
                f"ρ={cr['rho']:+.4f}  p={cr['rho_p']:.4f}  "
                f"r={cr['r']:+.4f}  n={cr['n']}"
            )

    if pairwise:
        print("\n--- Pairwise Tests (complex vs simple) ---")
        for pair, measures in pairwise.items():
            print(f"  {pair}:")
            for measure, pw in measures.items():
                if pw:
                    print(
                        f"    {measure:<28}  "
                        f"p={pw['p']:.4f}  d={pw['cohens_d']:+.4f}"
                    )

    # Save JSON
    out_json = args.output / "ergodicity_test.json"
    out_json.write_text(json.dumps({
        "metadata":           meta,
        "results":            results,
        "pairwise_tests":     pairwise,
        "traj_contribution_correlation": corr_results,
    }, indent=2))
    logger.info("Saved      : %s", out_json)


    logger.info("Done.")


if __name__ == "__main__":
    main()
