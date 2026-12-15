#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
utils.py — Shared Utilities for Analysis Scripts
=================================================
Common functions used across the analysis pipeline:

    - Figure style constants
    - FDR correction across multiple statistical tests
    - Shared data loaders (trajectory contributions, trajectories.npz)

All analysis scripts import from here. Nothing in lib/ or backbone/
depends on this module.

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "1.0.0"

import json
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


NRN_STYLE = {
    # Font
    "font.family":        "Arial",
    "font.size":          7,
    "axes.titlesize":     7,
    "axes.labelsize":     7,
    "xtick.labelsize":    6,
    "ytick.labelsize":    6,
    "legend.fontsize":    6,
    # Lines
    "axes.linewidth":     0.5,
    "xtick.major.width":  0.5,
    "ytick.major.width":  0.5,
    "lines.linewidth":    1.0,
    # Resolution
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.format":     "pdf",
    # Spines
    "axes.spines.top":    False,
    "axes.spines.right":  False,
}

# Convenience width constants in inches (1mm = 0.03937 inches)
SINGLE_COL_WIDTH = 85  * 0.03937   # 3.35 inches
DOUBLE_COL_WIDTH = 180 * 0.03937   # 7.09 inches


def apply_nrn_style() -> None:
    """Apply Nature Neuroscience figure style globally."""
    plt.rcParams.update(NRN_STYLE)
    logger.debug("Applied Nature Neuroscience figure style.")


def fdr_correct(
    p_values:  dict[str, float],
    alpha:     float = 0.05,
    method:    str   = "fdr_bh",
) -> dict[str, dict]:
    """
    Apply Benjamini-Hochberg FDR correction to a dictionary of p-values.

    Args:
        p_values : dict mapping test_name → raw p-value
        alpha    : significance threshold (default 0.05)
        method   : correction method passed to statsmodels
                   'fdr_bh'  — Benjamini-Hochberg (default)
                   'fdr_by'  — Benjamini-Yekutieli (more conservative)
                   'bonferroni' — Bonferroni
    """
    try:
        from statsmodels.stats.multitest import multipletests
    except ImportError:
        raise ImportError(
            "statsmodels is required for FDR correction. "
            "Install with: pip install statsmodels"
        )

    if not p_values:
        return {}

    names  = list(p_values.keys())
    pvals  = np.array([p_values[n] for n in names])

    rejected, p_corrected, _, _ = multipletests(
        pvals, alpha=alpha, method=method
    )

    return {
        name: {
            "p_raw":       float(pvals[i]),
            "p_corrected": float(p_corrected[i]),
            "rejected":    bool(rejected[i]),
            "method":      method,
        }
        for i, name in enumerate(names)
    }


def load_trajectories(
    directory: Path,
) -> tuple[dict, dict]:
    """
    Load trajectories.npz and metadata.json from an extraction directory.

    Returns:
        arrays : dict of numpy arrays — z_traj, z_pool, z_gnn,
                 z_gnn_pool, labels, subjects, ages, genders
        meta   : dict from metadata.json — class_names, engine, shapes
    """
    directory = Path(directory)
    meta_path = directory / "metadata.json"
    npz_path  = directory / "trajectories.npz"

    if not meta_path.is_file():
        raise FileNotFoundError(f"metadata.json not found in {directory}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"trajectories.npz not found in {directory}")

    meta   = json.loads(meta_path.read_text())
    data   = np.load(npz_path, allow_pickle=True)
    arrays = {k: data[k] for k in data.files}

    logger.debug(
        "Loaded trajectories from %s  N=%d  classes=%s",
        directory, len(arrays["labels"]), meta["class_names"],
    )
    return arrays, meta


def load_contributions(ablation_json: Path) -> dict[str, float]:
    """
    Extract per-class trajectory-only accuracy from evaluate.py
    metrics.json.

    Returns:
        dict mapping class_name -> trajectory_only accuracy (float)
    """
    ablation_json = Path(ablation_json)
    metrics       = json.loads(ablation_json.read_text())
    ablation      = metrics.get("ablation", {})
    per_class     = ablation.get("per_class", {})

    if not per_class:
        raise ValueError(
            f"No per_class ablation data found in {ablation_json}. "
            f"Run evaluate.py to generate metrics.json."
        )

    return {
        cls: float(v.get("trajectory_only", 0.0))
        for cls, v in per_class.items()
    }


def sig_stars(p: float) -> str:
    """
    Convert p-value to significance stars for figure annotation.

        p < 0.001 -> '***'
        p < 0.01  -> '**'
        p < 0.05  -> '*'
        p >= 0.05 -> 'ns'
    """
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fdr_bh(p_values: np.ndarray):
    """
    Thin wrapper around fdr_correct for array-based interface.
    Returns (rejected, q_values) to match scipy-style API.
    """
    names   = [str(i) for i in range(len(p_values))]
    p_dict  = dict(zip(names, p_values.tolist()))
    result  = fdr_correct(p_dict, alpha=0.05, method="fdr_bh")
    rejected = np.array([result[n]["rejected"]    for n in names])
    q_values = np.array([result[n]["p_corrected"] for n in names])
    return rejected, q_values
