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

Metrics reported:
    Overall accuracy, per-class accuracy, macro/weighted F1,
    precision, recall, AUC-ROC (per-class + macro), Cohen's Kappa,
    Matthews Correlation Coefficient (MCC), confidence intervals
    (bootstrap, n=1000), full classification report.

Figures saved (300 DPI, publication quality):
    confusion_matrix.png   — normalized + raw counts
    roc_curves.png         — per-class + macro-average ROC
    per_class_metrics.png  — bar chart of per-class F1 / precision / recall
    summary_dashboard.png  — one-page overview panel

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

warnings.filterwarnings("ignore")


CLASS_NAMES = [
    "REST", "EMOTION", "GAMBLING", "LANGUAGE",
    "MOTOR", "RELATIONAL", "SOCIAL", "WM",
]
N_CLASSES = len(CLASS_NAMES)

# Publication style
PLT_STYLE = {
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.labelsize":   12,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  10,
    "figure.dpi":       300,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "axes.spines.top":  False,
    "axes.spines.right": False,
}
plt.rcParams.update(PLT_STYLE)

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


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


def load_checkpoint(ckpt_path: str, device: torch.device):
    """
    Load model and config from a checkpoint saved by train.py.

    Returns:
        model — BrainDynamicsModel in eval mode on device
        conf  — OmegaConf config used during training
    """
    sys.path.append(str(Path(ckpt_path).parent.parent.parent))

    from omegaconf import OmegaConf
    from backbone.model import BrainDynamicsModel

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    conf = OmegaConf.create(ckpt["config"])

    model = BrainDynamicsModel(**conf.MODEL).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print(f"Loaded checkpoint : {Path(ckpt_path).name}")
    print(f"  Epoch           : {ckpt['epoch'] + 1}")
    print(f"  Best acc        : {ckpt['best_acc']:.4f}")
    print(f"  Parameters      : {sum(p.numel() for p in model.parameters()):,}")
    return model, conf


def predict_single(
    model: torch.nn.Module,
    sample: np.ndarray | torch.Tensor,
    device: torch.device,
    top_k: int = 3,
    max_timepoints: int = 147,
    min_timepoints: int = 10,
) -> dict:
    """
    Run inference on a single dFC sequence.

    Applies the same preprocessing as DynamicFunctionalConnectivityDataset:
        - dtype cast to float32
        - truncation to first max_timepoints frames (onset-locked)
        - zero-padding if T < max_timepoints (matches collate_fn)

    Args:
        model:          Loaded BrainDynamicsModel in eval mode
        sample:         (T, R, R) numpy array or torch tensor — raw dFC sequence
        device:         torch device
        top_k:          Number of top predictions to return (default: 3)
        max_timepoints: Maximum sequence length the model accepts (default: 147,
                        matches HCP emotion task length used during training)
        min_timepoints: Minimum viable sequence length — raises ValueError
                        if T is below this (default: 10)

    Returns:
        dict with keys: predicted_class, predicted_label, confidence,
                        top_k_predictions, probabilities
    """
    # ── Preprocessing (mirrors DynamicFunctionalConnectivityDataset) ──────────

    # 1. dtype — dataset always returns float32 tensors
    if isinstance(sample, np.ndarray):
        sample = torch.from_numpy(sample).float()
    else:
        sample = sample.float()

    T = sample.shape[0]

    # 2. Guard: too short to be meaningful
    if T < min_timepoints:
        raise ValueError(
            f"Sample has only {T} timepoints — minimum required is "
            f"{min_timepoints}. Cannot compute meaningful dFC from "
            f"sequences this short."
        )

    # 3. Truncation — dataset takes the FIRST max_timepoints frames to
    #    preserve onset-locked dynamics (same logic as __getitem__)
    if T > max_timepoints:
        print(
            f"Warning: sample has {T} timepoints, exceeds "
            f"max_timepoints={max_timepoints}. "
            f"Cropping to first {max_timepoints} frames "
            f"(consistent with dataset truncation)."
        )
        sample = sample[:max_timepoints]

    # 4. Short sample — dataset raises ValueError for this case; here we
    #    warn and zero-pad instead (consistent with collate_fn) so single-
    #    sample inference can still proceed, but flag it to the user.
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


    x = sample.unsqueeze(0).to(device)   # (1, T, R, R)

    with torch.no_grad():
        output = model(x)
        probs  = F.softmax(output.logits, dim=-1).squeeze(0)

    top_vals, top_idx = probs.topk(top_k)

    return {
        "predicted_class": top_idx[0].item(),
        "predicted_label": CLASS_NAMES[top_idx[0].item()],
        "confidence":      top_vals[0].item(),
        "top_k_predictions": [
            {
                "rank":        i + 1,
                "class":       idx.item(),
                "label":       CLASS_NAMES[idx.item()],
                "probability": val.item(),
            }
            for i, (idx, val) in enumerate(zip(top_idx, top_vals))
        ],
        "probabilities": {
            CLASS_NAMES[i]: probs[i].item()
            for i in range(N_CLASSES)
        },
    }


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
        dfc    = batch["dfc"].to(device,    non_blocking=True)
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


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a scalar metric.

    Returns:
        (mean, lower, upper)
    """
    rng    = np.random.default_rng(seed)
    n      = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    scores = np.array(scores)
    alpha  = (1 - ci) / 2
    return (
        float(np.mean(scores)),
        float(np.percentile(scores, 100 * alpha)),
        float(np.percentile(scores, 100 * (1 - alpha))),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    n_boot: int = 1000,
) -> dict:
    """
    Compute full suite of metrics for a multi-class classification result.

    Returns a nested dict ready for JSON serialization.
    """
    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    acc   = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc   = matthews_corrcoef(y_true, y_pred)

    auc_macro = roc_auc_score(
        y_true, y_probs, multi_class="ovr", average="macro"
    )
    auc_weighted = roc_auc_score(
        y_true, y_probs, multi_class="ovr", average="weighted"
    )
    auc_per_class = {
        CLASS_NAMES[i]: roc_auc_score(
            (y_true == i).astype(int), y_probs[:, i]
        )
        for i in range(N_CLASSES)
    }

    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = {
        CLASS_NAMES[i]: float(cm[i, i] / cm[i].sum())
        for i in range(N_CLASSES)
    }

    acc_mean,   acc_lo,   acc_hi   = bootstrap_ci(y_true, y_pred, accuracy_score,    n_boot)
    kappa_mean, kappa_lo, kappa_hi = bootstrap_ci(y_true, y_pred, cohen_kappa_score, n_boot)
    mcc_mean,   mcc_lo,   mcc_hi   = bootstrap_ci(y_true, y_pred, matthews_corrcoef, n_boot)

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
            for name in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> None:
    """Save normalised confusion matrix with raw counts annotated."""
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues",
                   vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Normalised count")

    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (normalised, raw counts annotated)")

    thresh = 0.5
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(
                j, i,
                f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                ha="center", va="center",
                color=color, fontsize=8,
            )

    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    output_dir: Path,
) -> None:
    """Save per-class ROC curves + macro-average."""
    fig, ax = plt.subplots(figsize=(8, 7))

    mean_fpr   = np.linspace(0, 1, 200)
    tprs       = []
    auc_scores = []

    for i, (name, color) in enumerate(zip(CLASS_NAMES, PALETTE)):
        binary      = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(binary, y_probs[:, i])
        auc         = roc_auc_score(binary, y_probs[:, i])
        auc_scores.append(auc)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        ax.plot(fpr, tpr, color=color, lw=1.5,
                label=f"{name}  (AUC = {auc:.3f})")

    mean_tpr  = np.mean(tprs, axis=0)
    macro_auc = np.mean(auc_scores)
    ax.plot(
        mean_fpr, mean_tpr,
        color="black", lw=2.5, linestyle="--",
        label=f"Macro avg  (AUC = {macro_auc:.3f})",
    )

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
    output_dir: Path,
) -> None:
    """Save grouped bar chart of per-class F1, Precision, Recall, AUC-ROC."""
    pc    = metrics["per_class"]
    names = list(pc.keys())
    f1    = [pc[n]["f1"]        for n in names]
    prec  = [pc[n]["precision"] for n in names]
    rec   = [pc[n]["recall"]    for n in names]
    auc   = [pc[n]["auc_roc"]   for n in names]

    x     = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 1.5*width, f1,   width, label="F1",        color=PALETTE[0], alpha=0.85)
    ax.bar(x - 0.5*width, prec, width, label="Precision", color=PALETTE[1], alpha=0.85)
    ax.bar(x + 0.5*width, rec,  width, label="Recall",    color=PALETTE[2], alpha=0.85)
    ax.bar(x + 1.5*width, auc,  width, label="AUC-ROC",   color=PALETTE[3], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Per-class Metrics: F1 / Precision / Recall / AUC-ROC")
    ax.legend(loc="lower right")
    ax.axhline(y=1/N_CLASSES, color="grey", linestyle=":", lw=1,
               label="Chance")

    fig.tight_layout()
    path = output_dir / "per_class_metrics.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_summary_dashboard(
    metrics: dict,
    output_dir: Path,
) -> None:
    """
    Single-page summary figure combining key overall metrics.
    Useful as a quick overview panel for a paper supplement.
    """
    ov  = metrics["overall"]
    pc  = metrics["per_class"]

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # --- Panel 1: Overall metrics table ----------------------------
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
        cellText=rows,
        colLabels=["Metric", "Value"],
        cellLoc="left", loc="center",
        colWidths=[0.6, 0.4],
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

    # --- Panel 2: Per-class accuracy bar ---------------------------
    ax2 = fig.add_subplot(gs[1])
    accs = [pc[n]["accuracy"] for n in CLASS_NAMES]
    bars = ax2.barh(CLASS_NAMES, accs, color=PALETTE, alpha=0.85)
    ax2.set_xlim(0, 1.1)
    ax2.set_xlabel("Accuracy")
    ax2.set_title("Per-class Accuracy", fontweight="bold")
    ax2.axvline(x=1/N_CLASSES, color="grey", linestyle=":", lw=1)
    for bar, val in zip(bars, accs):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=9)

    # --- Panel 3: Per-class AUC-ROC bar ----------------------------
    ax3 = fig.add_subplot(gs[2])
    aucs = [pc[n]["auc_roc"] for n in CLASS_NAMES]
    bars3 = ax3.barh(CLASS_NAMES, aucs, color=PALETTE, alpha=0.85)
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


def save_report(metrics: dict, output_dir: Path) -> None:
    """Save metrics as JSON and a human-readable text summary."""

    json_path = output_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved: {json_path}")

    ov  = metrics["overall"]
    pc  = metrics["per_class"]
    txt = []
    txt.append("=" * 60)
    txt.append("  Brain Dynamics Classifier — Evaluation Report")
    txt.append("=" * 60)
    txt.append("")
    txt.append("--- Overall Metrics ----------------------------")
    txt.append(f"  Accuracy          : {ov['accuracy']:.4f}  "
               f"(95% CI [{ov['accuracy_ci_95'][0]:.4f}, "
               f"{ov['accuracy_ci_95'][1]:.4f}])")
    txt.append(f"  F1  (macro)       : {ov['f1_macro']:.4f}")
    txt.append(f"  F1  (weighted)    : {ov['f1_weighted']:.4f}")
    txt.append(f"  Precision (macro) : {ov['precision_macro']:.4f}")
    txt.append(f"  Recall    (macro) : {ov['recall_macro']:.4f}")
    txt.append(f"  AUC-ROC   (macro) : {ov['auc_roc_macro']:.4f}")
    txt.append(f"  AUC-ROC (weighted): {ov['auc_roc_weighted']:.4f}")
    txt.append(f"  Cohen's κ         : {ov['cohen_kappa']:.4f}  "
               f"(95% CI [{ov['kappa_ci_95'][0]:.4f}, "
               f"{ov['kappa_ci_95'][1]:.4f}])")
    txt.append(f"  MCC               : {ov['mcc']:.4f}  "
               f"(95% CI [{ov['mcc_ci_95'][0]:.4f}, "
               f"{ov['mcc_ci_95'][1]:.4f}])")
    txt.append("")
    txt.append("--- Per-class Metrics --------------------------")
    header = (f"  {'Class':<12} {'Acc':>6} {'Prec':>6} "
              f"{'Rec':>6} {'F1':>6} {'AUC':>6} {'N':>5}")
    txt.append(header)
    txt.append("  " + "-" * 52)
    for name in CLASS_NAMES:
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
    txt.append("")
    txt.append("=" * 60)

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

    model, conf = load_checkpoint(args.ckpt, device)
    max_timepoints = int(conf.DATASET.max_timepoints)

    # --- Single sample mode ----------------------------
    if args.sample:
        sample = np.load(args.sample)
        print(f"\nSample shape: {sample.shape}  "
              f"(T={sample.shape[0]}, R={sample.shape[1]})")

        result = predict_single(
            model, sample, device,
            top_k=3,
            max_timepoints=max_timepoints,
        )

        print(f"\nPrediction : {result['predicted_label']}  "
              f"(confidence: {result['confidence']:.4f})")
        print("\nTop-3 predictions:")
        for p in result["top_k_predictions"]:
            print(f"  {p['rank']}. {p['label']:<12} {p['probability']:.4f}")
        print("\nAll class probabilities:")
        for cls, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"  {cls:<12} {prob:.4f}  {bar}")
        return

    # --- Full test set evaluation mode ----------------------------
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
    print(f"  Test samples: {len(dataset):,}")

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
    metrics = compute_metrics(y_true, y_pred, y_probs, n_boot=1000)

    print("\nGenerating figures ...")
    plot_confusion_matrix(y_true, y_pred, output_dir)
    plot_roc_curves(y_true, y_probs, output_dir)
    plot_per_class_metrics(metrics, output_dir)
    plot_summary_dashboard(metrics, output_dir)

    save_report(metrics, output_dir)
    print(f"\nAll results saved to: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Brain Dynamics Classifier — Evaluation",
        description=(
            "Single-sample inference or full test set evaluation "
            "with publication-quality metrics and figures."
        ),
    )
    parser.add_argument(
        "--ckpt", required=True,
        help="Path to model checkpoint (.pth)"
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Path to test parquet file (full evaluation mode)"
    )
    parser.add_argument(
        "--sample", default=None,
        help="Path to a single .npy dFC sample (single inference mode)"
    )
    parser.add_argument(
        "--output", default="experiments/results",
        help="Output directory for metrics and figures "
             "(default: experiments/results)"
    )
    args = parser.parse_args()
    main(args)