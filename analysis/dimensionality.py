#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dimensionality.py — Trajectory Dimensionality Analysis
=======================================================
Computes intrinsic dimensionality of latent trajectories per cognitive
task class using two complementary measures:

    Participation Ratio (PR):
        Ranges from 1 (single dimension) to D (all dimensions equally used).
        Captures the effective number of dimensions occupied by the trajectory
        without requiring an arbitrary variance threshold.

    PCA threshold (n_components_80, n_components_95):
        Number of principal components needed to explain 80% and 95%
        of trajectory variance. More interpretable for reporting.

Usage:
    python analysis/dimensionality.py \\
        --input  experiments/analysis/E112/ \\
        --output experiments/analysis/E112/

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
from utils import apply_nrn_style, load_trajectories
from sklearn.decomposition import PCA


logger = logging.getLogger(__name__)


def participation_ratio(eigenvalues: np.ndarray) -> float:
    """
    Compute participation ratio from PCA eigenvalues.

    Interpretation: effective number of dimensions the trajectory occupies.
    PR = 1  -> trajectory confined to a single direction (simple attractor)
    PR = D  -> trajectory spread equally across all D dimensions (rich dynamics)

    Args:
        eigenvalues : 1D array of PCA explained variance values (not ratios).

    Returns:
        Participation ratio as a float.
    """
    ev = eigenvalues[eigenvalues > 0]
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def n_components_threshold(explained_variance_ratio: np.ndarray,
                            threshold: float) -> int:
    """
    Number of PCA components needed to explain `threshold` fraction of variance.

    Args:
        explained_variance_ratio : cumulative or per-component ratios from PCA.
        threshold                : variance fraction (e.g. 0.80, 0.95).

    Returns:
        Minimum number of components as int.
    """
    cumulative = np.cumsum(explained_variance_ratio)
    hits = np.where(cumulative >= threshold)[0]
    return int(hits[0] + 1) if len(hits) > 0 else len(explained_variance_ratio)


def compute_dimensionality(z_traj: np.ndarray) -> dict:
    """
    Compute all dimensionality measures for a single class's trajectories.

    z_traj is reshaped before PCA — treating each timepoint of each sample as 
    an independent observation in latent space. This gives the full geometric 
    extent of the trajectory manifold for that class.

    Args:
        z_traj : (N, T, D) trajectory array for one class.

    Returns:
        dict with participation_ratio, n_components_80, n_components_95,
        explained_variance_ratio (full spectrum), n_samples, T, D.
    """
    N, T, D = z_traj.shape
    X = z_traj.reshape(N * T, D)           # (N*T, D)

    # Center (PCA does this internally but being explicit is cleaner)
    X = X - X.mean(axis=0, keepdims=True)

    pca = PCA(n_components=min(D, N * T - 1))
    pca.fit(X)

    ev  = pca.explained_variance_           # raw eigenvalues
    evr = pca.explained_variance_ratio_     # fraction of total variance

    return {
        "participation_ratio":  participation_ratio(ev),
        "n_components_80":      n_components_threshold(evr, 0.80),
        "n_components_95":      n_components_threshold(evr, 0.95),
        "explained_variance_ratio": evr.tolist(),
        "n_samples":            N,
        "T":                    T,
        "D":                    D,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dimensionality",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True, metavar="DIR",
        help="Directory containing trajectories.npz and metadata.json "
             "(output of extract_trajectories.py).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, metavar="DIR",
        help="Output directory. Defaults to --input if not specified.",
    )

    args = parser.parse_args()

    npz  = args.input / "trajectories.npz"
    meta = args.input / "metadata.json"
    if not npz.is_file():
        parser.error(f"trajectories.npz not found in: {args.input}")
    if not meta.is_file():
        parser.error(f"metadata.json not found in: {args.input}")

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
    logger.info("NeuroGraphDynamics | dimensionality  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    # Load data
    arrays, meta = load_trajectories(args.input)
    class_names  = meta["class_names"]
    z_traj       = arrays["z_traj"]    # (N, T, D)
    labels       = arrays["labels"]    # (N,)

    logger.info("z_traj     : %s", z_traj.shape)
    logger.info("Classes    : %s", class_names)

    # Compute per-class dimensionality
    results = {}
    for cls_idx, cls_name in enumerate(class_names):
        mask        = labels == cls_idx
        n_samples   = mask.sum()
        if n_samples == 0:
            logger.warning("No samples for class %s — skipping.", cls_name)
            continue
        logger.info("  %s: %d samples", cls_name, n_samples)
        results[cls_name] = compute_dimensionality(z_traj[mask])

    # Print summary table
    print("\n--- Trajectory Dimensionality per Class ---")
    print(f"  {'Class':<14} {'PR':>8} {'NC-80':>8} {'NC-95':>8}")
    print("  " + "-" * 42)
    for cls_name in sorted(
        results, key=lambda c: results[c]["participation_ratio"], reverse=True
    ):
        r = results[cls_name]
        print(
            f"  {cls_name:<14} "
            f"{r['participation_ratio']:>8.2f} "
            f"{r['n_components_80']:>8d} "
            f"{r['n_components_95']:>8d}"
        )

    # Save JSON
    out_json = args.output / "dimensionality.json"
    out_json.write_text(json.dumps(
        {"metadata": meta, "results": results}, indent=2
    ))
    logger.info("Saved      : %s", out_json)


    logger.info("Done.")


if __name__ == "__main__":
    main()


