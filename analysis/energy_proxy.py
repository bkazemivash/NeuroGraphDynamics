#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
energy_proxy.py — Trajectory Geometry vs BOLD Amplitude
=========================================================
Tests whether trajectory geometric complexity correlates with BOLD signal
amplitude per task — the direct empirical link between trajectory geometry
and metabolic cost predicted by the energy-efficient complexity allocation
hypothesis.

Usage:
    python analysis/energy_proxy.py \\
        --input   experiments/analysis/E112/ \\
        --ckpt    experiments/checkpoints/BDC_ODE_E112/epoch_050.pth \\
        --dataset data/ya_test_set.parquet \\
        --output  experiments/analysis/E112/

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
from utils import apply_nrn_style, load_trajectories

logger = logging.getLogger(__name__)


def compute_path_length(z_traj: np.ndarray) -> np.ndarray:
    """
    Total Euclidean distance traversed in latent space per sample.

    Args:
        z_traj : (N, T, D)

    Returns:
        path_length : (N,)
    """
    diffs = np.diff(z_traj, axis=1)               # (N, T-1, D)
    return np.linalg.norm(diffs, axis=-1).sum(axis=1)  # (N,)


def compute_mean_speed(z_traj: np.ndarray) -> np.ndarray:
    """
    Mean step-wise velocity: path_length / (T-1).

    Args:
        z_traj : (N, T, D)

    Returns:
        mean_speed : (N,)
    """
    T = z_traj.shape[1]
    return compute_path_length(z_traj) / max(T - 1, 1)


def compute_tortuosity(z_traj: np.ndarray) -> np.ndarray:
    """
    Path tortuosity: total path length / straight-line displacement.

    Tortuosity = 1 for a straight trajectory, > 1 for winding paths.
    Undefined (set to 1) when displacement is near zero.

    Args:
        z_traj : (N, T, D)

    Returns:
        tortuosity : (N,)
    """
    path_len   = compute_path_length(z_traj)
    start, end = z_traj[:, 0, :], z_traj[:, -1, :]
    displace   = np.linalg.norm(end - start, axis=-1)  # (N,)
    safe_disp  = np.where(displace < 1e-8, 1.0, displace)
    return path_len / safe_disp


def compute_mean_curvature(z_traj: np.ndarray) -> np.ndarray:
    """
    Mean angular change between consecutive trajectory steps.

    Curvature is the mean cosine distance between successive step vectors,
    reflecting how much the trajectory bends at each timepoint.

    Args:
        z_traj : (N, T, D)

    Returns:
        mean_curv : (N,)  values in [0, 2], 0 = straight, 2 = reversal
    """
    diffs = np.diff(z_traj, axis=1)        # (N, T-1, D)
    if diffs.shape[1] < 2:
        return np.zeros(z_traj.shape[0])

    v1 = diffs[:, :-1, :]                  # (N, T-2, D)
    v2 = diffs[:, 1:,  :]                  # (N, T-2, D)

    n1 = np.linalg.norm(v1, axis=-1, keepdims=True).clip(min=1e-10)
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True).clip(min=1e-10)

    cos_sim = (v1 / n1 * v2 / n2).sum(axis=-1)  # (N, T-2)
    cos_sim = cos_sim.clip(-1, 1)
    return (1 - cos_sim).mean(axis=1)           # (N,)  cosine distance


def compute_geometry(z_traj: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute all trajectory geometry measures for a set of samples.

    Args:
        z_traj : (N, T, D)

    Returns:
        dict mapping measure name → (N,) array
    """
    return {
        "path_length":  compute_path_length(z_traj),
        "mean_speed":   compute_mean_speed(z_traj),
        "tortuosity":   compute_tortuosity(z_traj),
        "mean_curv":    compute_mean_curvature(z_traj),
    }


def compute_bold_proxy(dfc: np.ndarray) -> float:
    """
    Compute mean absolute off-diagonal FC value as a BOLD amplitude proxy.

    The mean absolute FC across all windows and ROI pairs (excluding the
    diagonal) is a proxy for the average co-fluctuation magnitude of the
    BOLD signal — higher values reflect stronger/more variable co-activation.

    Args:
        dfc : (T, R, R) dFC matrix sequence for one sample.

    Returns:
        Mean absolute off-diagonal FC value as a float.
    """
    T, R, _ = dfc.shape
    mask = ~np.eye(R, dtype=bool)               # off-diagonal mask
    return float(np.abs(dfc[:, mask]).mean())


def correlate(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Pearson r and Spearman ρ between two 1D arrays.

    Returns:
        dict with r, r_p, rho, rho_p, n
    """
    if len(x) < 5:
        return {"r": np.nan, "r_p": np.nan,
                "rho": np.nan, "rho_p": np.nan, "n": len(x)}
    r,   p_r   = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    return {
        "r":     float(r),
        "r_p":   float(p_r),
        "rho":   float(rho),
        "rho_p": float(p_rho),
        "n":     int(len(x)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="energy_proxy",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True, metavar="DIR",
        help="Directory containing trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--ckpt", type=Path, required=True, metavar="FILE",
        help="Path to model checkpoint (.pth). Used to read dataset config "
             "for loading raw dFC matrices.",
    )
    parser.add_argument(
        "--dataset", type=Path, required=True, metavar="FILE",
        help="Path to test parquet file (raw dFC matrices for "
             "BOLD amplitude proxy computation).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, metavar="DIR",
        help="Output directory. Defaults to --input if not specified.",
    )

    args = parser.parse_args()

    for required in [
        args.input / "trajectories.npz",
        args.input / "metadata.json",
        args.ckpt,
        args.dataset,
    ]:
        if not required.is_file():
            parser.error(f"File not found: {required}")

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
    logger.info("NeuroGraphDynamics | energy_proxy  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    # Load trajectory data
    arrays, meta = load_trajectories(args.input)
    class_names  = meta["class_names"]
    z_traj       = arrays["z_traj"]    # (N, T, D)
    labels       = arrays["labels"]    # (N,)

    logger.info("z_traj     : %s", z_traj.shape)

    # Load dataset config from checkpoint
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from omegaconf import OmegaConf
    import torch
    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    conf = OmegaConf.create(ckpt["config"])

    # Load raw dFC matrices from dataset parquet to compute BOLD proxy
    from lib.data_io import DynamicFunctionalConnectivityDataset

    logger.info("Loading dataset for BOLD proxy: %s", args.dataset)
    dataset = DynamicFunctionalConnectivityDataset(
        data_file=str(args.dataset),
        **conf.DATASET,
    )

    # Compute BOLD proxy per sample
    bold_proxy = []
    for i in range(len(dataset)):
        dfc_i, *_ = dataset[i]
        bold_proxy.append(compute_bold_proxy(dfc_i.numpy()))
    bold_proxy = np.array(bold_proxy)
    logger.info("BOLD proxy : %s  mean=%.4f", bold_proxy.shape, bold_proxy.mean())

    # Per-class geometry and BOLD proxy
    geometry_per_class = {}
    bold_per_class     = {}
    results            = {}

    for cls_idx, cls_name in enumerate(class_names):
        mask = labels == cls_idx
        if mask.sum() == 0:
            logger.warning("No samples for %s — skipping.", cls_name)
            continue

        geom = compute_geometry(z_traj[mask])
        bold = bold_proxy[mask]

        geometry_per_class[cls_name] = {k: v for k, v in geom.items()}
        bold_per_class[cls_name]     = bold

        logger.info("  %s: %d samples", cls_name, mask.sum())

        results[cls_name] = {}
        for measure, values in geom.items():
            results[cls_name][measure] = correlate(values, bold)

    # Pooled across all tasks
    geom_all = compute_geometry(z_traj)
    results["__pooled__"] = {}
    for measure, values in geom_all.items():
        results["__pooled__"][measure] = correlate(values, bold_proxy)

    # Print summary table
    print("\n--- Energy Proxy: Path Length vs Mean |FC| ---")
    print(f"  {'Task':<14} {'r':>8} {'p':>10} {'rho':>8} {'p':>10} {'n':>6}")
    print("  " + "-" * 56)
    for cls_name in class_names + ["__pooled__"]:
        if cls_name not in results:
            continue
        c = results[cls_name].get("path_length", {})
        label = cls_name if cls_name != "__pooled__" else "ALL (pooled)"
        print(
            f"  {label:<14} "
            f"{c.get('r',   float('nan')):>8.4f} "
            f"{c.get('r_p', float('nan')):>10.4f} "
            f"{c.get('rho', float('nan')):>8.4f} "
            f"{c.get('rho_p', float('nan')):>10.4f} "
            f"{c.get('n', 0):>6d}"
        )

    # Save JSON
    out_json = args.output / "energy_proxy.json"
    # Convert numpy arrays to lists for serialisation
    results_serialisable = {}
    for cls_name, measures in results.items():
        results_serialisable[cls_name] = {
            m: {k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in corr.items()}
            for m, corr in measures.items()
        }
    out_json.write_text(json.dumps(
        {"metadata": meta, "results": results_serialisable}, indent=2
    ))
    logger.info("Saved      : %s", out_json)

    # Convert numpy arrays in geometry_per_class for plotting
    geom_plot = {
        cls: {k: np.array(v) for k, v in measures.items()}
        for cls, measures in geometry_per_class.items()
    }

    logger.info("Done.")


if __name__ == "__main__":
    main()
