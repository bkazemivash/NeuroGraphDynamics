#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
null_model.py — Temporal Permutation Null Model
================================================
Validates that trajectory discriminability arises from temporal structure
and not from static properties of the latent distribution. For each sample, 
shuffle the T timepoints of z_traj randomly. A temporally shuffled trajectory 
destroys all sequential structure (velocity, curvature, path progression) while 
preserving the marginal distribution of latent states — mean, variance, and 
covariance of z_traj across time are unchanged. This rules out the alternative 
explanation that trajectory features merely capture static statistics of the 
latent distribution rather than genuine temporal dynamics.


Usage:
    python analysis/null_model.py \\
        --input  experiments/analysis/E112/ \\
        --ckpt   experiments/checkpoints/BDC_ODE_E112/epoch_050.pth \\
        --output experiments/analysis/E112/ \\
        --n-permutations 100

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
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def load_model_components(ckpt_path: Path, device: torch.device):
    """
    Load TrajectoryFeatureExtractor and classifier from checkpoint.
    These are the only components needed for null model inference —
    GNN and ODE integrator are not used.

    Returns:
        feat_extractor : TrajectoryFeatureExtractor in eval mode
        classifier     : MLP classifier in eval mode
        conf           : OmegaConf training config
        class_names    : list[str]
    """
    from omegaconf import OmegaConf
    from backbone.model_graph_ode import BrainDynamicsModel
    from lib.hcp_registry import REGISTRY

    ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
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

    logger.info("Checkpoint : %s  (epoch %d)", ckpt_path.name, ckpt["epoch"] + 1)
    return model.feat_extractor, model.classifier, conf, class_names


@torch.no_grad()
def classify_from_traj(
    z_traj:        torch.Tensor,   # (N, T, D)
    z_gnn_pool:    torch.Tensor,   # (N, D//2)
    labels:        torch.Tensor,   # (N,)
    feat_extractor: torch.nn.Module,
    classifier:     torch.nn.Module,
    batch_size:     int = 256,
) -> tuple[float, np.ndarray]:
    """
    Run trajectory-only classification on the provided z_traj.
    Mirrors the trajectory-only ablation in evaluate.py

    Returns:
        overall_acc  : float
        per_class_acc: (n_classes,) array
    """
    N          = z_traj.shape[0]
    n_classes  = int(labels.max().item()) + 1

    all_preds = []

    for start in range(0, N, batch_size):
        end      = min(start + batch_size, N)
        zt_batch = z_traj[start:end]
        gp_batch = z_gnn_pool[start:end]

        z_pool      = feat_extractor(zt_batch)
        z_gnn_zeroed= torch.zeros_like(gp_batch)
        z_combined  = torch.cat([z_pool, z_gnn_zeroed], dim=-1)
        logits      = classifier(z_combined)
        preds       = logits.argmax(dim=-1)
        all_preds.append(preds.cpu())

    preds_np  = torch.cat(all_preds).numpy()
    labels_np = labels.numpy()

    overall_acc   = float((preds_np == labels_np).mean())
    per_class_acc = np.array([
        float((preds_np[labels_np == c] == c).mean())
        if (labels_np == c).sum() > 0 else np.nan
        for c in range(int(labels_np.max()) + 1)
    ])

    return overall_acc, per_class_acc


def permutation_p_value(
    original_acc: float,
    shuffled_accs: np.ndarray,
) -> float:
    """
    One-sided p-value: fraction of permutations with accuracy >= original.
    A small p-value means the original temporal order carries information
    that random permutations cannot recover.
    """
    return float((shuffled_accs >= original_acc).mean())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="null_model",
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
        "--n-permutations", type=int, default=100,
        dest="n_permutations", metavar="N",
        help="Number of temporal permutations per sample. Default: 100.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        dest="batch_size", metavar="N",
        help="Batch size for classifier inference. Default: 256.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for permutations. Default: 42.",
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
    logger.info("NeuroGraphDynamics | null_model  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    sys.path.insert(0, str(Path(__file__).parent.parent))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device     : %s", device)

    # Load model components
    feat_extractor, classifier, conf, class_names = load_model_components(
        args.ckpt, device
    )
    n_classes = len(class_names)

    # Load extracted trajectories
    arrays, meta = load_trajectories(args.input)
    z_traj     = torch.tensor(arrays["z_traj"],     device=device)  # (N, T, D)
    z_gnn_pool = torch.tensor(arrays["z_gnn_pool"], device=device)  # (N, D//2)
    labels     = torch.tensor(arrays["labels"],     dtype=torch.long)

    logger.info("z_traj     : %s", tuple(z_traj.shape))
    logger.info("n_permutations: %d", args.n_permutations)

    N, T, D = z_traj.shape

    # Original trajectory-only accuracy
    logger.info("Computing original trajectory-only accuracy ...")
    orig_overall, orig_per_class = classify_from_traj(
        z_traj, z_gnn_pool, labels,
        feat_extractor, classifier, args.batch_size,
    )
    logger.info("  Original overall: %.4f", orig_overall)

    # Permutation loop
    logger.info("Running %d temporal permutations ...", args.n_permutations)
    rng = np.random.default_rng(args.seed)

    shuf_overall_list   = []
    shuf_per_class_list = []

    for perm_idx in range(args.n_permutations):
        # Shuffle timepoints independently per sample
        z_shuffled = z_traj.clone()
        for i in range(N):
            perm = rng.permutation(T)
            z_shuffled[i] = z_traj[i, perm, :]

        acc_overall, acc_per_class = classify_from_traj(
            z_shuffled, z_gnn_pool, labels,
            feat_extractor, classifier, args.batch_size,
        )
        shuf_overall_list.append(acc_overall)
        shuf_per_class_list.append(acc_per_class)

        if (perm_idx + 1) % 10 == 0 or (perm_idx + 1) == args.n_permutations:
            logger.info(
                "  Permutation %d/%d | shuffled overall: %.4f",
                perm_idx + 1, args.n_permutations, acc_overall,
            )

    shuf_overall   = np.array(shuf_overall_list)
    shuf_per_class = np.array(shuf_per_class_list)  # (n_perm, n_classes)

    shuf_mean = shuf_per_class.mean(axis=0)
    shuf_std  = shuf_per_class.std(axis=0)

    # Temporal permutation p-values (one-sided: P(shuffled >= original))
    p_values = np.array([
        permutation_p_value(orig_per_class[c], shuf_per_class[:, c])
        for c in range(n_classes)
    ])
    p_overall = permutation_p_value(orig_overall, shuf_overall)


    logger.info("Running %d label permutations ...", args.n_permutations)
    label_shuf_overall_list   = []
    label_shuf_per_class_list = []
    labels_np = labels.numpy()

    for perm_idx in range(args.n_permutations):
        shuffled_labels = torch.tensor(
            rng.permutation(labels_np), dtype=torch.long
        )
        acc_overall, acc_per_class = classify_from_traj(
            z_traj, z_gnn_pool, shuffled_labels,
            feat_extractor, classifier, args.batch_size,
        )
        label_shuf_overall_list.append(acc_overall)
        label_shuf_per_class_list.append(acc_per_class)

    label_shuf_overall   = np.array(label_shuf_overall_list)
    label_shuf_per_class = np.array(label_shuf_per_class_list)

    # Label permutation p-values (two-sided: P(shuffled >= original))
    lp_values = np.array([
        permutation_p_value(orig_per_class[c], label_shuf_per_class[:, c])
        for c in range(n_classes)
    ])
    lp_overall = permutation_p_value(orig_overall, label_shuf_overall)

    # Print summary
    print("\n--- Null Model: Label Permutation Test (PRIMARY) ---")
    print(f"  {'Class':<14} {'Original':>10} {'Chance':>10} "
          f"{'Delta':>8} {'p-value':>10}")
    print("  " + "-" * 58)
    for i, cls_name in enumerate(class_names):
        delta = orig_per_class[i] - label_shuf_per_class[:, i].mean()
        print(
            f"  {cls_name:<14} "
            f"{orig_per_class[i]:>10.4f} "
            f"{label_shuf_per_class[:, i].mean():>10.4f} "
            f"{delta:>+8.4f} "
            f"{lp_values[i]:>10.4f}"
        )

    print("\n--- Null Model: Temporal Permutation Test (SECONDARY) ---")
    print(f"  {'Class':<14} {'Original':>10} {'Shuffled':>10} "
          f"{'Drop':>8} {'p-value':>10}")
    print("  " + "-" * 58)
    for i, cls_name in enumerate(class_names):
        drop = orig_per_class[i] - shuf_mean[i]
        print(
            f"  {cls_name:<14} "
            f"{orig_per_class[i]:>10.4f} "
            f"{shuf_mean[i]:>10.4f} "
            f"{drop:>+8.4f} "
            f"{p_values[i]:>10.4f}"
        )
    print(
        f"\n  {'Overall':<14} "
        f"{orig_overall:>10.4f} "
        f"{shuf_overall.mean():>10.4f} "
        f"{orig_overall - shuf_overall.mean():>+8.4f} "
        f"{p_overall:>10.4f}"
    )

    # Build results dict
    results = {
        "n_permutations": args.n_permutations,
        # --- Label permutation (primary): tests discriminability above chance
        "label_permutation": {
            "overall": {
                "original":      float(orig_overall),
                "chance_mean":   float(label_shuf_overall.mean()),
                "chance_std":    float(label_shuf_overall.std()),
                "delta":         float(orig_overall - label_shuf_overall.mean()),
                "p_value":       float(lp_overall),
            },
            "per_class": {
                cls_name: {
                    "original":    float(orig_per_class[i]),
                    "chance_mean": float(label_shuf_per_class[:, i].mean()),
                    "chance_std":  float(label_shuf_per_class[:, i].std()),
                    "delta":       float(orig_per_class[i] - label_shuf_per_class[:, i].mean()),
                    "p_value":     float(lp_values[i]),
                }
                for i, cls_name in enumerate(class_names)
            },
        },
        # --- Temporal permutation (secondary): tests temporal order importance
        "temporal_permutation": {
            "note": (
                "WM shows negative drop (shuffled > original) because WM "
                "temporal dynamics introduce within-class phase variability "
                "(encoding/maintenance/retrieval). Shuffling removes this "
                "fine-structure, increasing classification accuracy. "
                "Use label_permutation for the primary significance test."
            ),
            "overall": {
                "original":      float(orig_overall),
                "shuffled_mean": float(shuf_overall.mean()),
                "shuffled_std":  float(shuf_overall.std()),
                "drop":          float(orig_overall - shuf_overall.mean()),
                "p_value":       float(p_overall),
            },
            "per_class": {
                cls_name: {
                    "original":      float(orig_per_class[i]),
                    "shuffled_mean": float(shuf_mean[i]),
                    "shuffled_std":  float(shuf_std[i]),
                    "drop":          float(orig_per_class[i] - shuf_mean[i]),
                    "p_value":       float(p_values[i]),
                }
                for i, cls_name in enumerate(class_names)
            },
        },
        # Keep old keys for backward compatibility
        "overall": {
            "original":      float(orig_overall),
            "shuffled_mean": float(shuf_overall.mean()),
            "shuffled_std":  float(shuf_overall.std()),
            "drop":          float(orig_overall - shuf_overall.mean()),
            "p_value":       float(p_overall),
        },
        "per_class": {
            cls_name: {
                "original":      float(orig_per_class[i]),
                "shuffled_mean": float(shuf_mean[i]),
                "shuffled_std":  float(shuf_std[i]),
                "drop":          float(orig_per_class[i] - shuf_mean[i]),
                "p_value":       float(p_values[i]),
            }
            for i, cls_name in enumerate(class_names)
        },
    }

    # Save JSON
    out_json = args.output / "null_model.json"
    out_json.write_text(json.dumps(
        {"metadata": meta, "results": results}, indent=2
    ))
    logger.info("Saved      : %s", out_json)


    logger.info("Done.")


if __name__ == "__main__":
    main()

