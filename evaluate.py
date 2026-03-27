#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation Module — Brain Dynamics Classifier
==============================================
Two modes:

  Single sample inference:
      python evaluate.py \\
          --ckpt  experiments/checkpoints/best.pth \\
          --sample path/to/sample.npy

  Full test set evaluation (all metrics + figures):
      python evaluate.py \\
          --ckpt    experiments/checkpoints/best.pth \\
          --dataset data/ya_test_set.parquet \\
          --output  experiments/results/

Supports HCP-YA (8 classes) and HCP-Aging (4 classes) automatically.
Class names are resolved from the checkpoint config via hcp_registry —
no hardcoded class lists anywhere in this module.

Metrics reported:
    Overall accuracy, per-class accuracy, macro/weighted F1,
    precision, recall, AUC-ROC (per-class + macro), Cohen's Kappa,
    Matthews Correlation Coefficient (MCC), confidence intervals
    (bootstrap, n=1000).

Component ablation:
    Trajectory-only  — classifier receives z_pool,     z_gnn_pool zeroed
    GNN-only         — classifier receives z_gnn_pool, z_pool zeroed
    Combined (full)  — standard forward pass (both components)
    Per-class breakdown for each condition.

Figures saved:
    confusion_matrix.png      — normalized + raw counts
    roc_curves.png            — per-class + macro-average ROC
    per_class_metrics.png     — F1 / Precision / Recall / AUC bar chart
    summary_dashboard.png     — one-page overview panel
    ablation_comparison.png   — trajectory vs GNN vs combined accuracy

Author: Behnam Kazemivash
"""

from __future__ import annotations

import os
import sys
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)

from lib.hcp_registry import REGISTRY

warnings.filterwarnings("ignore")

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]

PLT_STYLE = {
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.spines.top":   False,
    "axes.spines.right": False,
}
plt.rcParams.update(PLT_STYLE)


def resolve_class_names(n_classes: int) -> list[str]:
    """
    Return ordered class name list from the registry for the given
    number of classes.

    Falls back to generic 'Class_N' names for unrecognised counts.
    """
    for cfg in REGISTRY.values():
        if n_classes == len(cfg.class_names):
            return [cfg.class_names[i] for i in range(n_classes)]
    return [f"Class_{i}" for i in range(n_classes)]


# --- Collate (identical to train.py) -----------------------------------------
def collate_fn(batch):
    dfcs, labels, ages, genders, _ = zip(*batch)
    lengths = torch.tensor([d.shape[0] for d in dfcs])
    T_max   = lengths.max().item()
    B, R    = len(dfcs), dfcs[0].shape[-1]
    padded  = torch.zeros(B, T_max, R, R)
    for i, dfc in enumerate(dfcs):
        padded[i, :dfc.shape[0]] = dfc
    return {
        "dfc":     padded,
        "labels":  torch.tensor(labels,  dtype=torch.long),
        "lengths": lengths,
        "ages":    torch.tensor(ages,    dtype=torch.float32),
        "genders": torch.tensor(genders, dtype=torch.long),
    }


# --- Checkpoint loader -------------------------------------------------------
def load_checkpoint(ckpt_path: str, device: torch.device):
    """
    Load model and config from a checkpoint saved by train.py.

    Returns:
        model       — BrainDynamicsModel in eval mode
        conf        — OmegaConf config used during training
        class_names — ordered list of class name strings
    """
    sys.path.append(str(Path(ckpt_path).parent.parent.parent))

    from omegaconf import OmegaConf
    from backbone.model import BrainDynamicsModel

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    conf = OmegaConf.create(ckpt["config"])

    model = BrainDynamicsModel(**conf.MODEL).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    n_classes   = int(conf.MODEL.n_classes)
    class_names = resolve_class_names(n_classes)

    dataset_type = next(
        (k for k, cfg in REGISTRY.items()
         if len(cfg.class_names) == n_classes),
        "unknown",
    )

    print(f"Loaded checkpoint : {Path(ckpt_path).name}")
    print(f"  Epoch           : {ckpt['epoch'] + 1}")
    print(f"  Best acc        : {ckpt['best_acc']:.4f}")
    print(f"  Parameters      : {sum(p.numel() for p in model.parameters()):,}")
    print(
        f"  Dataset type    : "
        f"{REGISTRY[dataset_type].name if dataset_type in REGISTRY else 'unknown'}"
        f"  ({n_classes} classes)"
    )
    print(f"  Classes         : {class_names}")
    return model, conf, class_names


# --- Single sample inference -------------------------------------------------
def predict_single(
    model: torch.nn.Module,
    sample: np.ndarray | torch.Tensor,
    device: torch.device,
    class_names: list[str],
    top_k: int = 3,
    max_timepoints: int = 147,
    min_timepoints: int = 10,
) -> dict:
    """
    Run inference on a single dFC sequence.

    Preprocessing mirrors DynamicFunctionalConnectivityDataset exactly:
        1. float32 cast
        2. Truncation to first max_timepoints frames (onset-locked)
        3. Zero-padding if T < max_timepoints (matches collate_fn)
        4. ValueError if T < min_timepoints

    Args:
        model:          BrainDynamicsModel in eval mode
        sample:         (T, R, R) numpy array or torch tensor
        device:         torch device
        class_names:    Ordered list of class name strings
        top_k:          Top-k predictions to return (default: 3)
        max_timepoints: Max sequence length from training config
        min_timepoints: Minimum viable length — raises ValueError below

    Returns:
        dict: predicted_class, predicted_label, confidence,
              top_k_predictions, probabilities
    """
    n_classes = len(class_names)

    if isinstance(sample, np.ndarray):
        sample = torch.from_numpy(sample).float()
    else:
        sample = sample.float()

    T = sample.shape[0]

    if T < min_timepoints:
        raise ValueError(
            f"Sample has only {T} timepoints — minimum required is "
            f"{min_timepoints}. Cannot compute meaningful dFC from "
            f"sequences this short."
        )

    if T > max_timepoints:
        print(
            f"Warning: sample has {T} timepoints, exceeds "
            f"max_timepoints={max_timepoints}. "
            f"Cropping to first {max_timepoints} frames "
            f"(consistent with dataset truncation)."
        )
        sample = sample[:max_timepoints]

    elif T < max_timepoints:
        pad_len = max_timepoints - T
        print(
            f"Warning: sample has only {T} timepoints "
            f"(max_timepoints={max_timepoints}). "
            f"Zero-padding {pad_len} frames to match training distribution. "
            f"Note: the dataset class raises an error for T < max_timepoints "
            f"— consider reprocessing this sample if possible."
        )
        pad    = torch.zeros(pad_len, *sample.shape[1:])
        sample = torch.cat([sample, pad], dim=0)

    x = sample.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)
        probs  = F.softmax(output.logits, dim=-1).squeeze(0)

    top_vals, top_idx = probs.topk(min(top_k, n_classes))

    return {
        "predicted_class": top_idx[0].item(),
        "predicted_label": class_names[top_idx[0].item()],
        "confidence":      top_vals[0].item(),
        "top_k_predictions": [
            {
                "rank":        i + 1,
                "class":       idx.item(),
                "label":       class_names[idx.item()],
                "probability": val.item(),
            }
            for i, (idx, val) in enumerate(zip(top_idx, top_vals))
        ],
        "probabilities": {
            class_names[i]: probs[i].item()
            for i in range(n_classes)
        },
    }


# --- Dataset evaluation ------------------------------------------------------
@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run full forward pass over a dataloader.

    Returns:
        y_true  : (N,)    integer labels
        y_pred  : (N,)    predicted class indices
        y_probs : (N, C)  softmax probabilities
    """
    all_labels, all_preds, all_probs = [], [], []

    for batch in dataloader:
        dfc    = batch["dfc"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        output = model(dfc)
        probs  = F.softmax(output.logits, dim=-1)
        preds  = probs.argmax(dim=-1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


# --- Component ablation ------------------------------------------------------
@torch.no_grad()
def run_ablation(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: list[str],
    ) -> dict:
    """
    Evaluate classifier accuracy under three conditions:

        trajectory_only — z_pool passed to classifier, z_gnn_pool zeroed
        gnn_only        — z_gnn_pool passed to classifier, z_pool zeroed
        combined        — standard forward pass (both components)

    Also reports per-class breakdown to identify which tasks benefit
    most from dynamic trajectory features vs static FC embeddings.

    Args:
        model:       BrainDynamicsModel in eval mode
        dataloader:  Test dataloader
        device:      torch device
        class_names: Ordered list of class name strings

    Returns:
        dict with overall and per-class accuracy for each condition,
        plus traj_gain per class (combined - gnn_only)
    """
    all_labels, preds_traj, preds_gnn, preds_comb = [], [], [], []

    for batch in dataloader:
        dfc    = batch["dfc"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        output     = model(dfc)
        z_pool     = output.z_pool
        z_gnn_pool = output.z_gnn_pool

        logits_comb = model.classifier(
            torch.cat([z_pool, z_gnn_pool], dim=-1)
        )
        logits_traj = model.classifier(
            torch.cat([z_pool, torch.zeros_like(z_gnn_pool)], dim=-1)
        )
        logits_gnn = model.classifier(
            torch.cat([torch.zeros_like(z_pool), z_gnn_pool], dim=-1)
        )

        all_labels.append(labels.cpu())
        preds_traj.append(logits_traj.argmax(dim=-1).cpu())
        preds_gnn.append(logits_gnn.argmax(dim=-1).cpu())
        preds_comb.append(logits_comb.argmax(dim=-1).cpu())

    all_labels = torch.cat(all_labels)
    preds_traj = torch.cat(preds_traj)
    preds_gnn  = torch.cat(preds_gnn)
    preds_comb = torch.cat(preds_comb)

    # Overall accuracy per condition
    results = {
        "trajectory_only": (preds_traj == all_labels).float().mean().item(),
        "gnn_only":        (preds_gnn  == all_labels).float().mean().item(),
        "combined":        (preds_comb == all_labels).float().mean().item(),
    }

    # Per-class breakdown
    results["per_class"] = {}
    for c, name in enumerate(class_names):
        mask = (all_labels == c)
        results["per_class"][name] = {
            "trajectory_only": (preds_traj[mask] == c).float().mean().item(),
            "gnn_only":        (preds_gnn[mask]  == c).float().mean().item(),
            "combined":        (preds_comb[mask] == c).float().mean().item(),
            "traj_gain":       (preds_comb[mask] == c).float().mean().item()
                             - (preds_gnn[mask]  == c).float().mean().item(),
        }

    return results


# --- Bootstrap CI ------------------------------------------------------------
def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    ) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for a scalar metric."""
    rng    = np.random.default_rng(seed)
    n      = len(y_true)
    scores = [
        metric_fn(y_true[idx := rng.integers(0, n, size=n)],
                  y_pred[idx])
        for _ in range(n_boot)
    ]
    scores = np.array(scores)
    alpha  = (1 - ci) / 2
    return (
        float(np.mean(scores)),
        float(np.percentile(scores, 100 * alpha)),
        float(np.percentile(scores, 100 * (1 - alpha))),
    )


# --- Metrics -----------------------------------------------------------------
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    n_boot: int = 1000,
    ) -> dict:
    """Compute full suite of publication metrics."""
    n_classes = len(class_names)

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    acc   = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc   = matthews_corrcoef(y_true, y_pred)

    auc_macro    = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
    auc_weighted = roc_auc_score(y_true, y_probs, multi_class="ovr", average="weighted")
    auc_per_class = {
        class_names[i]: roc_auc_score(
            (y_true == i).astype(int), y_probs[:, i]
        )
        for i in range(n_classes)
    }

    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = {
        class_names[i]: float(cm[i, i] / cm[i].sum())
        for i in range(n_classes)
    }

    _, acc_lo,   acc_hi   = bootstrap_ci(y_true, y_pred, accuracy_score,    n_boot)
    _, kappa_lo, kappa_hi = bootstrap_ci(y_true, y_pred, cohen_kappa_score, n_boot)
    _, mcc_lo,   mcc_hi   = bootstrap_ci(y_true, y_pred, matthews_corrcoef, n_boot)

    return {
        "overall": {
            "accuracy":             acc,
            "accuracy_ci_95":       [acc_lo,   acc_hi],
            "cohen_kappa":          kappa,
            "kappa_ci_95":          [kappa_lo, kappa_hi],
            "mcc":                  mcc,
            "mcc_ci_95":            [mcc_lo,   mcc_hi],
            "auc_roc_macro":        auc_macro,
            "auc_roc_weighted":     auc_weighted,
            "f1_macro":             report["macro avg"]["f1-score"],
            "f1_weighted":          report["weighted avg"]["f1-score"],
            "precision_macro":      report["macro avg"]["precision"],
            "recall_macro":         report["macro avg"]["recall"],
        },
        "per_class": {
            name: {
                "accuracy":  per_class_acc[name],
                "precision": report[name]["precision"],
                "recall":    report[name]["recall"],
                "f1":        report[name]["f1-score"],
                "support":   int(report[name]["support"]),
                "auc_roc":   auc_per_class[name],
            }
            for name in class_names
        },
        "confusion_matrix": cm.tolist(),
    }


# --- Figures -----------------------------------------------------------------
def _palette(n: int) -> list[str]:
    """Return n colors, cycling PALETTE if needed."""
    return (PALETTE * ((n // len(PALETTE)) + 1))[:n]


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_dir: Path,
    ) -> None:
    n       = len(class_names)
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(max(7, n), max(6, n - 1)))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues",
                   vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Normalized count")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (normalized, raw counts annotated)")
    thresh = 0.5
    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    output_dir: Path,
    ) -> None:
    n          = len(class_names)
    pal        = _palette(n)
    fig, ax    = plt.subplots(figsize=(8, 7))
    mean_fpr   = np.linspace(0, 1, 200)
    tprs, aucs = [], []

    for i, (name, color) in enumerate(zip(class_names, pal)):
        binary      = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(binary, y_probs[:, i])
        auc         = roc_auc_score(binary, y_probs[:, i])
        aucs.append(auc)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        ax.plot(fpr, tpr, color=color, lw=1.5,
                label=f"{name}  (AUC = {auc:.3f})")

    ax.plot(mean_fpr, np.mean(tprs, axis=0),
            color="black", lw=2.5, linestyle="--",
            label=f"Macro avg  (AUC = {np.mean(aucs):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — One-vs-Rest (per class + macro average)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    path = output_dir / "roc_curves.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_class_metrics(
    metrics: dict,
    class_names: list[str],
    output_dir: Path,
    ) -> None:
    pc    = metrics["per_class"]
    f1    = [pc[n]["f1"]        for n in class_names]
    prec  = [pc[n]["precision"] for n in class_names]
    rec   = [pc[n]["recall"]    for n in class_names]
    auc   = [pc[n]["auc_roc"]   for n in class_names]
    x     = np.arange(len(class_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 1.5), 5))
    ax.bar(x - 1.5*width, f1,   width, label="F1",        color=PALETTE[0], alpha=0.85)
    ax.bar(x - 0.5*width, prec, width, label="Precision", color=PALETTE[1], alpha=0.85)
    ax.bar(x + 0.5*width, rec,  width, label="Recall",    color=PALETTE[2], alpha=0.85)
    ax.bar(x + 1.5*width, auc,  width, label="AUC-ROC",   color=PALETTE[3], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Per-class Metrics: F1 / Precision / Recall / AUC-ROC")
    ax.legend(loc="lower right")
    ax.axhline(y=1/len(class_names), color="grey", linestyle=":", lw=1)
    fig.tight_layout()
    path = output_dir / "per_class_metrics.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_summary_dashboard(
    metrics: dict,
    class_names: list[str],
    output_dir: Path,
    ) -> None:
    ov  = metrics["overall"]
    pc  = metrics["per_class"]
    pal = _palette(len(class_names))

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # Overall metrics table
    ax1 = fig.add_subplot(gs[0])
    ax1.axis("off")
    rows = [
        ["Accuracy",           f"{ov['accuracy']:.4f}"],
        ["95% CI",             f"[{ov['accuracy_ci_95'][0]:.4f}, {ov['accuracy_ci_95'][1]:.4f}]"],
        ["F1 (macro)",         f"{ov['f1_macro']:.4f}"],
        ["F1 (weighted)",      f"{ov['f1_weighted']:.4f}"],
        ["AUC-ROC (macro)",    f"{ov['auc_roc_macro']:.4f}"],
        ["AUC-ROC (weighted)", f"{ov['auc_roc_weighted']:.4f}"],
        ["Cohen's κ",          f"{ov['cohen_kappa']:.4f}"],
        ["MCC",                f"{ov['mcc']:.4f}"],
    ]
    table = ax1.table(
        cellText=rows, colLabels=["Metric", "Value"],
        cellLoc="left", loc="center", colWidths=[0.6, 0.4],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f0f0")
    ax1.set_title("Overall Metrics", fontweight="bold", pad=12)

    # Per-class accuracy
    ax2  = fig.add_subplot(gs[1])
    accs = [pc[n]["accuracy"] for n in class_names]
    bars = ax2.barh(class_names, accs, color=pal, alpha=0.85)
    ax2.set_xlim(0, 1.1)
    ax2.set_xlabel("Accuracy")
    ax2.set_title("Per-class Accuracy", fontweight="bold")
    ax2.axvline(x=1/len(class_names), color="grey", linestyle=":", lw=1)
    for bar, val in zip(bars, accs):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=9)

    # Per-class AUC-ROC
    ax3   = fig.add_subplot(gs[2])
    aucs  = [pc[n]["auc_roc"] for n in class_names]
    bars3 = ax3.barh(class_names, aucs, color=pal, alpha=0.85)
    ax3.set_xlim(0.5, 1.05)
    ax3.set_xlabel("AUC-ROC")
    ax3.set_title("Per-class AUC-ROC", fontweight="bold")
    ax3.axvline(x=0.5, color="grey", linestyle=":", lw=1)
    for bar, val in zip(bars3, aucs):
        ax3.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=9)

    path = output_dir / "summary_dashboard.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_ablation(
    ablation: dict,
    class_names: list[str],
    output_dir: Path,
    ) -> None:
    """
    Two-panel figure:
        Left  — overall accuracy: trajectory vs GNN vs combined
        Right — per-class trajectory gain (combined - gnn_only)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    labels = [
        "Trajectory only\n(ODE features)",
        "GNN only\n(FC embedding)",
        "Combined\n(full model)",
    ]
    values = [
        ablation["trajectory_only"],
        ablation["gnn_only"],
        ablation["combined"],
    ]
    bars = ax.bar(labels, values,
                  color=[PALETTE[0], PALETTE[1], PALETTE[2]],
                  alpha=0.85, width=0.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Component Ablation: Overall", fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.012, f"{val:.4f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    gain = ablation["combined"] - max(
        ablation["trajectory_only"], ablation["gnn_only"]
    )
    ax.annotate(
        f"+{gain:.4f} vs best single",
        xy=(2, ablation["combined"]),
        xytext=(1.5, ablation["combined"] + 0.06),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=10,
    )

    ax2   = axes[1]
    pc    = ablation["per_class"]
    gains = [pc[n]["traj_gain"] for n in class_names]
    pal   = _palette(len(class_names))
    bars2 = ax2.barh(class_names, gains, color=pal, alpha=0.85)
    ax2.axvline(x=0, color="black", lw=1)
    ax2.set_xlabel("Accuracy gain (combined − GNN only)")
    ax2.set_title("Per-class Trajectory Contribution", fontweight="bold")
    for bar, val in zip(bars2, gains):
        x_pos = val + 0.002 if val >= 0 else val - 0.002
        ha    = "left" if val >= 0 else "right"
        ax2.text(x_pos, bar.get_y() + bar.get_height()/2,
                 f"{val:+.4f}", va="center", ha=ha, fontsize=9)

    fig.tight_layout()
    path = output_dir / "ablation_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


# --- Report ------------------------------------------------------------------
def save_report(
    metrics: dict,
    class_names: list[str],
    ablation: dict,
    output_dir: Path,
    ) -> None:
    metrics["ablation"] = ablation
    json_path = output_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved: {json_path}")

    ov  = metrics["overall"]
    pc  = metrics["per_class"]
    abl = ablation["per_class"]

    txt = [
        "=" * 60,
        "  Brain Dynamics Classifier — Evaluation Report",
        "=" * 60, "",
        f"  Accuracy          : {ov['accuracy']:.4f}  "
        f"(95% CI [{ov['accuracy_ci_95'][0]:.4f}, {ov['accuracy_ci_95'][1]:.4f}])",
        f"  F1  (macro)       : {ov['f1_macro']:.4f}",
        f"  F1  (weighted)    : {ov['f1_weighted']:.4f}",
        f"  Precision (macro) : {ov['precision_macro']:.4f}",
        f"  Recall    (macro) : {ov['recall_macro']:.4f}",
        f"  AUC-ROC   (macro) : {ov['auc_roc_macro']:.4f}",
        f"  AUC-ROC (weighted): {ov['auc_roc_weighted']:.4f}",
        f"  Cohen's κ         : {ov['cohen_kappa']:.4f}  "
        f"(95% CI [{ov['kappa_ci_95'][0]:.4f}, {ov['kappa_ci_95'][1]:.4f}])",
        f"  MCC               : {ov['mcc']:.4f}  "
        f"(95% CI [{ov['mcc_ci_95'][0]:.4f}, {ov['mcc_ci_95'][1]:.4f}])",
        "",
        "--- Per-class Metrics ---",
        f"  {'Class':<12} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6} {'N':>5}",
        "  " + "-" * 52,
    ]
    for name in class_names:
        m = pc[name]
        txt.append(
            f"  {name:<12} "
            f"{m['accuracy']:>6.4f} "
            f"{m['precision']:>6.4f} "
            f"{m['recall']:>6.4f} "
            f"{m['f1']:>6.4f} "
            f"{m['auc_roc']:>6.4f} "
            f"{m['support']:>5d}"
        )
    txt += [
        "",
        "--- Component Ablation ---",
        f"  {'':12} {'Traj':>8} {'GNN':>8} {'Combined':>10} {'Gain':>8}",
        "  " + "-" * 52,
    ]
    for name in class_names:
        a = abl[name]
        txt.append(
            f"  {name:<12} "
            f"{a['trajectory_only']:>8.4f} "
            f"{a['gnn_only']:>8.4f} "
            f"{a['combined']:>10.4f} "
            f"{a['traj_gain']:>+8.4f}"
        )
    txt += [
        "",
        f"  {'Overall':<12} "
        f"{ablation['trajectory_only']:>8.4f} "
        f"{ablation['gnn_only']:>8.4f} "
        f"{ablation['combined']:>10.4f}",
        "",
        "=" * 60,
    ]

    summary = "\n".join(txt)
    print("\n" + summary)

    txt_path = output_dir / "evaluation_report.txt"
    with open(txt_path, "w") as f:
        f.write(summary)
    print(f"  Saved: {txt_path}")


def main(args):
    sys.path.append(os.path.dirname(__file__))
    from lib.data_io import DynamicFunctionalConnectivityDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    model, conf, class_names = load_checkpoint(args.ckpt, device)
    max_timepoints = int(conf.DATASET.max_timepoints)

    # Single sample mode
    if args.sample:
        sample = np.load(args.sample)
        print(f"\nSample shape: {sample.shape}  "
              f"(T={sample.shape[0]}, R={sample.shape[1]})")
        result = predict_single(
            model, sample, device,
            class_names=class_names,
            top_k=3,
            max_timepoints=max_timepoints,
        )
        print(f"\nPrediction : {result['predicted_label']}  "
              f"(confidence: {result['confidence']:.4f})")
        print(f"\nTop-{min(3, len(class_names))} predictions:")
        for p in result["top_k_predictions"]:
            print(f"  {p['rank']}. {p['label']:<12} {p['probability']:.4f}")
        print("\nAll class probabilities:")
        for cls, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"  {cls:<12} {prob:.4f}  {bar}")
        return

    # Full test set evaluation mode
    if not args.dataset:
        raise ValueError(
            "Provide --dataset for full evaluation "
            "or --sample for single inference."
        )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading test dataset: {args.dataset}")
    dataset = DynamicFunctionalConnectivityDataset(
        data_file=args.dataset,
        **conf.DATASET,
    )
    print(f"  Test samples  : {len(dataset):,}")
    print(
        f"  Dataset type  : "
        f"{REGISTRY[dataset.dataset_type].name if dataset.dataset_type in REGISTRY else 'unknown'}"
    )
    print(f"  Classes       : {class_names}")

    dataloader = DataLoader(
        dataset,
        batch_size=int(conf.TRAIN.batch_size),
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=device.type == "cuda",
        shuffle=False,
    )

    print("\nRunning inference ...")
    y_true, y_pred, y_probs = run_inference(model, dataloader, device)

    print("Computing metrics (bootstrap n=1000) ...")
    metrics = compute_metrics(
        y_true, y_pred, y_probs, class_names, n_boot=1000
    )

    print("Running component ablation ...")
    ablation = run_ablation(model, dataloader, device, class_names)
    print(f"  Trajectory only : {ablation['trajectory_only']:.4f}")
    print(f"  GNN only        : {ablation['gnn_only']:.4f}")
    print(f"  Combined        : {ablation['combined']:.4f}")

    print("\nGenerating figures ...")
    plot_confusion_matrix(y_true, y_pred, class_names, output_dir)
    plot_roc_curves(y_true, y_probs, class_names, output_dir)
    plot_per_class_metrics(metrics, class_names, output_dir)
    plot_summary_dashboard(metrics, class_names, output_dir)
    plot_ablation(ablation, class_names, output_dir)

    save_report(metrics, class_names, ablation, output_dir)
    print(f"\nAll results saved to: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Brain Dynamics Classifier — Evaluation",
        description=(
            "Single-sample inference or full test set evaluation. "
            "Supports HCP-YA and HCP-Aging automatically via hcp_registry."
        ),
    )
    parser.add_argument("--ckpt",    required=True,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--dataset", default=None,
                        help="Path to test parquet file (full evaluation mode)")
    parser.add_argument("--sample",  default=None,
                        help="Path to a single .npy dFC sample (single inference)")
    parser.add_argument("--output",  default="experiments/results",
                        help="Output directory (default: experiments/results)")
    args = parser.parse_args()
    main(args)