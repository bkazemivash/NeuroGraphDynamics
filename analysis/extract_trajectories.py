#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_trajectories.py — Trajectory Extraction for Analysis Pipeline
======================================================================
Runs a forward pass over an entire dataset split using a trained
model checkpoint and saves all latent representations needed by the 
downstream analysis scripts. Supports both ODE (deterministic) and 
SDE (stochastic) engines.


Usage:
    python analysis/extract_trajectories.py \\
        --ckpt  experiments/checkpoints/BDC_SDE_E400/epoch_060.pth \\
        --dataset data/ya_test_set.parquet \\
        --output experiments/analysis/E400/ \\
        --engine sde --n-samples 8

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "1.0.0"

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def collate_fn(batch):
    dfcs, labels, ages, genders, subjects = zip(*batch)
    lengths = torch.tensor([d.shape[0] for d in dfcs])
    T_max   = lengths.max().item()
    B, R    = len(dfcs), dfcs[0].shape[-1]
    padded  = torch.zeros(B, T_max, R, R)
    for i, dfc in enumerate(dfcs):
        padded[i, :dfc.shape[0]] = dfc
    return {
        "dfc":      padded,
        "labels":   torch.tensor(labels,  dtype=torch.long),
        "lengths":  lengths,
        "ages":     torch.tensor(ages,    dtype=torch.float32),
        "genders":  torch.tensor(genders, dtype=torch.long),
        "subjects": list(subjects),
    }


def load_checkpoint(ckpt_path: Path, device: torch.device):
    """
    Load BrainDynamicsModel model and config from a checkpoint.

    Returns:
        model       : BrainDynamicsModel in eval mode, on device
        conf        : OmegaConf config used during training
        class_names : ordered list of class name strings
    """
    from omegaconf import OmegaConf
    from backbone.model_graph_ode import BrainDynamicsModel
    from lib.hcp_registry import REGISTRY

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    conf = OmegaConf.create(ckpt["config"])

    model = BrainDynamicsModel(**conf.MODEL).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n_classes = int(conf.MODEL.n_classes)
    class_names = None
    for cfg in REGISTRY.values():
        if n_classes == len(cfg.class_names):
            class_names = [cfg.class_names[i] for i in range(n_classes)]
            break
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_classes)]

    logger.info("Checkpoint : %s", ckpt_path.name)
    logger.info("  Epoch    : %d", ckpt["epoch"] + 1)
    logger.info("  Best acc : %.4f", ckpt["best_acc"])
    logger.info("  Engine   : %s", conf.MODEL.get("engine", "ode"))
    logger.info("  Classes  : %s", class_names)

    return model, conf, class_names


@torch.no_grad()
def extract(
    model:      torch.nn.Module,
    dataloader: DataLoader,
    device:     torch.device,
    engine:     str = "ode",
    n_samples:  int = 1,
) -> dict[str, np.ndarray]:
    """
    Run forward pass over the full dataloader and collect latent tensors.

    Args:
        model      : BrainDynamicsModel in eval mode
        dataloader : DataLoader with collate_fn returning subjects
        device     : torch device
        engine     : 'ode' | 'sde'
        n_samples  : number of SDE samples to average (ignored for ODE)

    Returns:
        dict with z_traj, z_pool, z_gnn, z_gnn_pool, labels, subjects
        all as numpy arrays.
    """
    all_z_traj    = []
    all_z_pool    = []
    all_z_gnn     = []
    all_z_gnn_pool= []
    all_labels    = []
    all_subjects  = []
    all_ages      = []
    all_genders   = []

    n_batches = len(dataloader)
    t0 = time.perf_counter()

    for batch_idx, batch in enumerate(dataloader, start=1):
        dfc      = batch["dfc"].to(device)       # (B, T, R, R)
        labels   = batch["labels"]               # (B,)
        subjects = batch["subjects"]             # list[str]

        if engine == "ode" or n_samples == 1:
            out = model(dfc)
            z_traj = out.z_traj                  # (B, T, D)
            z_pool = out.z_pool                  # (B, D)
        else:
            # SDE: average z_traj over n_samples independent passes
            # z_gnn is deterministic — take from first pass only
            traj_samples = []
            pool_samples = []
            for _ in range(n_samples):
                out = model(dfc)
                traj_samples.append(out.z_traj)
                pool_samples.append(out.z_pool)
            z_traj = torch.stack(traj_samples, dim=0).mean(dim=0)  # (B, T, D)
            z_pool = torch.stack(pool_samples, dim=0).mean(dim=0)  # (B, D)
            # Rerun once more to get the deterministic GNN output cleanly
            out = model(dfc)

        all_z_traj.append(z_traj.cpu().float().numpy())
        all_z_pool.append(z_pool.cpu().float().numpy())
        all_z_gnn.append(out.z_gnn.cpu().float().numpy())
        all_z_gnn_pool.append(out.z_gnn_pool.cpu().float().numpy())
        all_labels.extend(labels.numpy().tolist())
        all_subjects.extend(subjects)
        all_ages.extend(batch["ages"].numpy().tolist())
        all_genders.extend(batch["genders"].numpy().tolist())

        if batch_idx % 10 == 0 or batch_idx == n_batches:
            elapsed = time.perf_counter() - t0
            logger.info(
                "  Batch %d/%d | %.1fs elapsed",
                batch_idx, n_batches, elapsed,
            )

    return {
        "z_traj":     np.concatenate(all_z_traj,     axis=0),  # (N, T, D)
        "z_pool":     np.concatenate(all_z_pool,     axis=0),  # (N, D)
        "z_gnn":      np.concatenate(all_z_gnn,      axis=0),  # (N, T, D)
        "z_gnn_pool": np.concatenate(all_z_gnn_pool, axis=0),  # (N, D//2)
        "labels":     np.array(all_labels,   dtype=np.int32),  # (N,)
        "subjects":   np.array(all_subjects, dtype=object),    # (N,)
        "ages":       np.array(all_ages,     dtype=np.float32),# (N,)
        "genders":    np.array(all_genders,  dtype=np.int32),  # (N,)
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="extract_trajectories",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ckpt", type=Path, required=True, metavar="FILE",
        help="Path to trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--dataset", type=Path, required=True, metavar="FILE",
        help="Path to dataset parquet file (test or full split).",
    )
    parser.add_argument(
        "--output", type=Path, required=True, metavar="DIR",
        help="Output directory. Saves trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--engine", default="ode", choices=["ode", "sde"],
        help="Model engine type. Default: ode.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=8, dest="n_samples", metavar="N",
        help="Number of SDE forward passes to average. Ignored for ODE. Default: 8.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, dest="batch_size", metavar="N",
        help="Inference batch size. Default: 32.",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, dest="num_workers", metavar="N",
        help="DataLoader worker count. Default: 4.",
    )
    parser.add_argument(
        "--device", default=None, metavar="STR",
        help="Torch device string (e.g. 'cuda:0', 'cpu'). "
             "Auto-detected if not specified.",
    )

    args = parser.parse_args()

    if not args.ckpt.is_file():
        parser.error(f"Checkpoint not found: {args.ckpt}")
    if not args.dataset.is_file():
        parser.error(f"Dataset not found: {args.dataset}")
    if args.engine == "ode":
        args.n_samples = 1

    args.output.mkdir(parents=True, exist_ok=True)
    return args


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%d-%b-%Y %H:%M:%S",
    )
    logger.info("NeuroGraphDynamics | extract_trajectories  v%s", __version__)

    args = parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device     : %s", device)

    # Load model
    sys.path.insert(0, str(Path(__file__).parent.parent))
    model, conf, class_names = load_checkpoint(args.ckpt, device)

    # Load dataset
    from lib.data_io import DynamicFunctionalConnectivityDataset

    logger.info("Dataset    : %s", args.dataset)
    dataset = DynamicFunctionalConnectivityDataset(
        data_file=str(args.dataset),
        **conf.DATASET,
    )
    logger.info("  Samples  : %d", len(dataset))

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        shuffle=False,
    )

    # Extract
    logger.info(
        "Extracting trajectories (engine=%s, n_samples=%d) ...",
        args.engine, args.n_samples,
    )
    t0 = time.perf_counter()
    arrays = extract(model, dataloader, device, args.engine, args.n_samples)
    elapsed = time.perf_counter() - t0

    # Log shapes
    logger.info("Extraction complete in %.1fs", elapsed)
    for key, arr in arrays.items():
        if hasattr(arr, "shape"):
            logger.info("  %-12s : %s  dtype=%s", key, arr.shape, arr.dtype)

    # Save trajectories.npz
    npz_path = args.output / "trajectories.npz"
    np.savez_compressed(
        npz_path,
        z_traj    = arrays["z_traj"],
        z_pool    = arrays["z_pool"],
        z_gnn     = arrays["z_gnn"],
        z_gnn_pool= arrays["z_gnn_pool"],
        labels    = arrays["labels"],
        subjects  = arrays["subjects"],
        ages      = arrays["ages"],
        genders   = arrays["genders"],
    )
    logger.info("Saved      : %s", npz_path)

    # Save metadata.json — consumed by all analysis scripts
    meta = {
        "version":      __version__,
        "ckpt":         str(args.ckpt),
        "dataset":      str(args.dataset),
        "engine":       args.engine,
        "n_samples":    args.n_samples,
        "class_names":  class_names,
        "n_classes":    len(class_names),
        "shapes": {
            "z_traj":     list(arrays["z_traj"].shape),
            "z_pool":     list(arrays["z_pool"].shape),
            "z_gnn":      list(arrays["z_gnn"].shape),
            "z_gnn_pool": list(arrays["z_gnn_pool"].shape),
            "labels":     list(arrays["labels"].shape),
            "subjects":   list(arrays["subjects"].shape),
        },
        "elapsed_s":    round(elapsed, 2),
    }
    meta_path = args.output / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    logger.info("Saved      : %s", meta_path)
    logger.info("Done.")


if __name__ == "__main__":
    main()