#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sample_level_gradient.py — Sample-Level Trajectory Complexity Gradient
=======================================================================
Tests whether the information migration principle operates at the level
of individual samples, not just task averages.

Usage:
    python analysis/sample_level_gradient.py \\
        --input  experiments/analysis/E112/ \\
        --ckpt   experiments/checkpoints/BDC_ODE_E112/epoch_050.pth \\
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
import torch
import torch.nn.functional as F
from scipy import stats
from utils import apply_nrn_style, load_trajectories
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


def path_length(z_traj: np.ndarray) -> np.ndarray:
    """(N,) total Euclidean distance traversed per sample."""
    diffs = np.diff(z_traj, axis=1)                          # (N, T-1, D)
    return np.linalg.norm(diffs, axis=-1).sum(axis=1)        # (N,)


def per_sample_pr(z_traj: np.ndarray) -> np.ndarray:
    """
    Per-sample participation ratio computed over T timepoints.
    (N,) — intrinsic dimensionality of each individual trajectory.
    """
    N, T, D = z_traj.shape
    pr = np.zeros(N)
    for i in range(N):
        X   = z_traj[i] - z_traj[i].mean(axis=0, keepdims=True)
        pca = PCA(n_components=min(D, T - 1))
        pca.fit(X)
        ev      = pca.explained_variance_
        ev      = ev[ev > 0]
        pr[i]   = float(ev.sum() ** 2 / (ev ** 2).sum())
    return pr


@torch.no_grad()
def compute_confidences(
    z_pool:         torch.Tensor,   # (N, D)
    z_gnn_pool:     torch.Tensor,   # (N, D//2)
    labels:         torch.Tensor,   # (N,)
    feat_extractor: torch.nn.Module,
    classifier:     torch.nn.Module,
    batch_size:     int = 256,
) -> dict[str, np.ndarray]:
    """Compute per-sample softmax confidence of the true class"""
    N = z_pool.shape[0]
    conf = {"combined": [], "traj_only": [], "gnn_only": []}

    for start in range(0, N, batch_size):
        end    = min(start + batch_size, N)
        zp     = z_pool[start:end]
        zgp    = z_gnn_pool[start:end]
        lbl    = labels[start:end]

        for cond, zp_in, zgp_in in [
            ("combined",  zp,                      zgp),
            ("traj_only", zp,                      torch.zeros_like(zgp)),
            ("gnn_only",  torch.zeros_like(zp),    zgp),
        ]:
            z_comb  = torch.cat([zp_in, zgp_in], dim=-1)
            logits  = classifier(z_comb)
            probs   = F.softmax(logits, dim=-1)
            # Confidence = probability assigned to the true class
            true_conf = probs[torch.arange(len(lbl)), lbl].cpu().numpy()
            conf[cond].append(true_conf)

    return {k: np.concatenate(v) for k, v in conf.items()}


def within_task_correlation(
    geometry:    np.ndarray,    # (N_class,)
    confidence:  np.ndarray,    # (N_class,)
    measure_name: str,
    conf_name:    str,
) -> dict:
    """Spearman and Pearson correlation within a single task's samples."""
    if len(geometry) < 5:
        return {"skipped": True, "n": len(geometry)}
    rho, p_rho = stats.spearmanr(geometry, confidence)
    r,   p_r   = stats.pearsonr(geometry,  confidence)
    return {
        "measure":    measure_name,
        "confidence": conf_name,
        "rho":        float(rho),
        "rho_p":      float(p_rho),
        "r":          float(r),
        "r_p":        float(p_r),
        "n":          int(len(geometry)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sample_level_gradient",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True, metavar="DIR",
        help="Directory containing trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--ckpt", type=Path, required=True, metavar="FILE",
        help="Path to model checkpoint (.pth).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, metavar="DIR",
        help="Output directory. Defaults to --input if not specified.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        dest="batch_size", metavar="N",
        help="Batch size for classifier inference. Default: 256.",
    )

    args = parser.parse_args()

    for required in [
        args.input / "trajectories.npz",
        args.input / "metadata.json",
        args.ckpt,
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
    logger.info("NeuroGraphDynamics | sample_level_gradient  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    sys.path.insert(0, str(Path(__file__).parent.parent))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device     : %s", device)

    # Load model components
    from omegaconf import OmegaConf
    from backbone.model_graph_ode import BrainDynamicsModel
    from lib.hcp_registry import REGISTRY

    ckpt  = torch.load(str(args.ckpt), map_location=device, weights_only=False)
    conf  = OmegaConf.create(ckpt["config"])
    model = BrainDynamicsModel(**conf.MODEL).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n_classes   = int(conf.MODEL.n_classes)
    class_names = None
    for cfg in REGISTRY.values():
        if n_classes == len(cfg.class_names):
            class_names = [cfg.class_names[i] for i in range(n_classes)]
            break
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_classes)]

    logger.info("Checkpoint : %s  (epoch %d)", args.ckpt.name,
                ckpt["epoch"] + 1)

    # Load extracted trajectories
    arrays, meta = load_trajectories(args.input)
    z_traj       = arrays["z_traj"]      # (N, T, D)
    z_pool       = arrays["z_pool"]      # (N, D)
    z_gnn_pool   = arrays["z_gnn_pool"]  # (N, D//2)
    labels       = arrays["labels"]      # (N,)

    logger.info("z_traj     : %s", z_traj.shape)

    # Compute trajectory geometry per sample
    logger.info("Computing trajectory geometry ...")
    pl = path_length(z_traj)          # (N,)
    logger.info("Computing per-sample participation ratio ...")
    pr = per_sample_pr(z_traj)        # (N,)  — slow for large N

    # Compute per-sample confidence under all three conditions
    logger.info("Computing per-sample classification confidence ...")
    z_pool_t     = torch.tensor(z_pool,     device=device)
    z_gnn_pool_t = torch.tensor(z_gnn_pool, device=device)
    labels_t     = torch.tensor(labels,     dtype=torch.long, device=device)

    conf_dict = compute_confidences(
        z_pool_t, z_gnn_pool_t, labels_t,
        model.feat_extractor, model.classifier,
        args.batch_size,
    )
    conf_combined  = conf_dict["combined"]   # (N,)
    conf_traj      = conf_dict["traj_only"]  # (N,)
    conf_gnn       = conf_dict["gnn_only"]   # (N,)
    conf_gain      = conf_combined - conf_gnn  # trajectory gain per sample

    # Per-class correlations
    results = {}
    for cls_idx, cls_name in enumerate(class_names):
        mask = labels == cls_idx
        if mask.sum() < 5:
            logger.warning("Skipping %s — only %d samples.",
                           cls_name, mask.sum())
            continue

        pl_cls   = pl[mask]
        pr_cls   = pr[mask]
        ct_cls   = conf_traj[mask]
        cg_cls   = conf_gnn[mask]
        gain_cls = conf_gain[mask]

        logger.info("  %s: %d samples", cls_name, mask.sum())

        results[cls_name] = {
            # Store arrays for plotting
            "path_lengths":       pl_cls.tolist(),
            "participation_ratios": pr_cls.tolist(),
            "traj_confidences":   ct_cls.tolist(),
            "gnn_confidences":    cg_cls.tolist(),
            "confidence_gains":   gain_cls.tolist(),
            # Correlations
            "path_length_vs_traj": within_task_correlation(
                pl_cls, ct_cls, "path_length", "traj_only"
            ),
            "path_length_vs_gain": within_task_correlation(
                pl_cls, gain_cls, "path_length", "conf_gain"
            ),
            "pr_vs_traj": within_task_correlation(
                pr_cls, ct_cls, "participation_ratio", "traj_only"
            ),
            "pr_vs_gain": within_task_correlation(
                pr_cls, gain_cls, "participation_ratio", "conf_gain"
            ),
        }

    # Cross-task: is the within-task ρ itself higher for demanding tasks?
    cross_task_rho = {
        cls: results[cls].get("path_length_vs_traj", {}).get("rho", np.nan)
        for cls in results
        if not results[cls].get("path_length_vs_traj", {}).get("skipped")
    }

    # Print summary
    print("\n--- Sample-Level Gradient Summary ---")
    print(f"  {'Class':<14} {'PL→TrajConf ρ':>15} "
          f"{'PR→TrajConf ρ':>15} {'PL→Gain ρ':>12}")
    print("  " + "-" * 60)
    for cls_name in sorted(results,
                           key=lambda c: cross_task_rho.get(c, 0),
                           reverse=True):
        r = results[cls_name]
        print(
            f"  {cls_name:<14} "
            f"{r['path_length_vs_traj'].get('rho', float('nan')):>15.4f} "
            f"{r['pr_vs_traj'].get('rho', float('nan')):>15.4f} "
            f"{r['path_length_vs_gain'].get('rho', float('nan')):>12.4f}"
        )

    # Save JSON — exclude raw arrays to keep file size manageable
    def _strip_arrays(d: dict) -> dict:
        return {
            k: v for k, v in d.items()
            if not isinstance(v, list) or k.endswith("_vs_traj")
            or k.endswith("_vs_gain")
        }

    out_json = args.output / "sample_level_gradient.json"
    out_json.write_text(json.dumps({
        "metadata":        meta,
        "cross_task_rho":  cross_task_rho,
        "results": {
            cls: _strip_arrays(r)
            for cls, r in results.items()
        },
    }, indent=2))
    logger.info("Saved      : %s", out_json)


    logger.info("Done.")


if __name__ == "__main__":
    main()


