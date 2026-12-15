#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
behavioral_prediction.py — Trajectory-to-Behavior Prediction
=============================================================
Tests whether latent trajectory geometry predicts individual differences
in fluid intelligence beyond what static functional connectivity captures.

Usage:
    python analysis/behavioral_prediction.py \\
        --input      experiments/analysis/E112/ \\
        --behavioral data/hcp_behavioral.csv \\
        --output     experiments/analysis/E112/

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "2.0.0"

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from utils import apply_nrn_style, load_trajectories
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

# Per-cohort schema: subject ID column + fluid IQ column.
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


def resolve_cohort_schema(
    df_columns: list[str], cohort: str | None
) -> tuple[str, str, str]:
    """
    Determine subject ID column, fluid IQ column, and cohort label.

    Resolution order:
        1. Explicit --cohort flag — validated against COHORT_SCHEMA.
        2. Auto-detect by fluid IQ column presence.
        3. Raise on ambiguity or missing columns.
    """
    col_set = set(df_columns)

    if cohort is not None:
        cohort = cohort.lower()
        if cohort not in COHORT_SCHEMA:
            raise ValueError(
                f"Unknown cohort '{cohort}'. Valid: "
                + ", ".join(COHORT_SCHEMA.keys())
            )
        schema  = COHORT_SCHEMA[cohort]
        missing = [v for v in schema.values() if v not in col_set]
        if missing:
            raise ValueError(
                f"Cohort '{cohort}' expects columns "
                f"{list(schema.values())}, missing: {missing}.\n"
                f"  Available: {sorted(col_set)}"
            )
        return schema["subject_col"], schema["fluid_iq_col"], cohort

    present = {
        name: s for name, s in COHORT_SCHEMA.items()
        if s["fluid_iq_col"] in col_set
    }
    if len(present) == 2:
        raise ValueError(
            "Fluid IQ columns for multiple cohorts found — "
            "specify --cohort ya or --cohort aging explicitly."
        )
    if len(present) == 1:
        resolved, schema = next(iter(present.items()))
        logger.warning(
            "Cohort auto-detected as '%s' "
            "(subject_col=%s, fluid_iq_col=%s). "
            "Pass --cohort explicitly to suppress this warning.",
            resolved, schema["subject_col"], schema["fluid_iq_col"],
        )
        return schema["subject_col"], schema["fluid_iq_col"], resolved

    raise ValueError(
        "No recognized fluid IQ column found.\n"
        "Expected one of:\n"
        + "".join(
            f"  cohort={k}: fluid_iq_col={s['fluid_iq_col']}\n"
            for k, s in COHORT_SCHEMA.items()
        )
        + f"Available columns: {sorted(col_set)}"
    )


def predict_iq(
    features: np.ndarray,
    iq:       np.ndarray,
    n_splits: int = 5,
    n_boot:   int = 1000,
    seed:     int = 42,
    n_pca:    int = 50,
) -> dict:
    """
    Predict fluid intelligence using a PCA -> RidgeCV pipeline
    with k-fold cross-validation.

    Pipeline per fold:
        StandardScaler → PCA (5 components) → Ridge

    Rationale for n_pca=5 default:
        With N≈200 subjects and 256 latent features, using 50 PCA components
        gives k/N ≈ 0.26 noise-explainable variance in training folds.
        Reducing to 5 components gives k/N ≈ 0.026, allowing the model to
        find genuine signal if it exists without being overwhelmed by noise.

    Args:
        features : (N, F)
        iq       : (N,)
        n_splits : outer CV folds
        n_boot   : bootstrap iterations
        seed     : random seed
        n_pca    : PCA components before ridge — capped at min(F-1, N_train-1)

    Returns:
        dict with r, rho, r2, mae, their 95% CIs, and per-fold alpha values
    """
    N, F   = features.shape
    cv     = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng    = np.random.default_rng(seed)

    iq_pred       = np.zeros(N)
    alphas_chosen = []
    # Narrow alpha grid appropriate for 5 low-dimensional PCA components
    alpha_grid    = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

    for train_idx, test_idx in cv.split(features):
        n_train = len(train_idx)
        n_comp  = min(n_pca, F - 1, n_train - 1)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=n_comp, whiten=False,
                           random_state=seed)),
            ("ridge",  RidgeCV(alphas=alpha_grid, cv=5)),
        ])
        pipe.fit(features[train_idx], iq[train_idx])
        iq_pred[test_idx] = pipe.predict(features[test_idx])
        alphas_chosen.append(float(pipe.named_steps["ridge"].alpha_))

    # Warn if any fold hit a boundary alpha
    boundary      = {alpha_grid[0], alpha_grid[-1]}
    boundary_hits = [a for a in alphas_chosen if a in boundary]
    if boundary_hits:
        logger.warning(
            "RidgeCV hit grid boundary alpha(s) %s — "
            "results may be suboptimal.", boundary_hits
        )

    # Point estimates
    r,   p_r   = stats.pearsonr(iq, iq_pred)
    rho, p_rho = stats.spearmanr(iq, iq_pred)
    r2  = float(1 - np.sum((iq - iq_pred) ** 2)
                    / np.sum((iq - iq.mean()) ** 2))
    mae = float(np.mean(np.abs(iq - iq_pred)))

    # Bootstrap CIs on r and r2
    r_boot, r2_boot = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        if len(np.unique(iq[idx])) < 3:
            continue
        r_b, _ = stats.pearsonr(iq[idx], iq_pred[idx])
        r2_b   = float(
            1 - np.sum((iq[idx] - iq_pred[idx]) ** 2)
            / np.sum((iq[idx] - iq[idx].mean()) ** 2)
        )
        r_boot.append(r_b)
        r2_boot.append(r2_b)

    r_boot  = np.array(r_boot)
    r2_boot = np.array(r2_boot)

    return {
        "r":             float(r),
        "r_p":           float(p_r),
        "r_ci_95":       [float(np.percentile(r_boot, 2.5)),
                          float(np.percentile(r_boot, 97.5))],
        "rho":           float(rho),
        "rho_p":         float(p_rho),
        "r2":            float(r2),
        "r2_ci_95":      [float(np.percentile(r2_boot, 2.5)),
                          float(np.percentile(r2_boot, 97.5))],
        "mae":           mae,
        "n":             int(N),
        "n_pca":         int(min(n_pca, F - 1)),
        "alphas_chosen": alphas_chosen,
        "iq_pred":       iq_pred.tolist(),
        "iq_true":       iq.tolist(),
    }


def incremental_r2(r2_combined: float, r2_gnn: float) -> float:
    """Incremental R² contribution of trajectory beyond GNN-only."""
    return float(r2_combined - r2_gnn)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="behavioral_prediction",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True, metavar="DIR",
        help="Directory containing trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--behavioral", type=Path, required=True, metavar="FILE",
        help=(
            "HCP behavioral CSV. Must contain the subject ID column and "
            "fluid IQ column for the cohort "
            "(YA: Subject + CogFluidComp_Unadj; "
            "Aging: id_event + FluidIQ_Tr35_60y)."
        ),
    )
    parser.add_argument(
        "--cohort", type=str, default=None,
        choices=list(COHORT_SCHEMA.keys()),
        metavar="COHORT",
        help=(
            "HCP cohort: 'ya' or 'aging'. "
            "If omitted, cohort is inferred from the fluid IQ column present "
            "in the CSV."
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=None, metavar="DIR",
        help="Output directory. Defaults to --input if not specified.",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=5, dest="cv_folds", metavar="N",
        help="Cross-validation folds. Default: 5.",
    )
    parser.add_argument(
        "--n-boot", type=int, default=1000, dest="n_boot", metavar="N",
        help="Bootstrap iterations for CI estimation. Default: 1000.",
    )
    parser.add_argument(
        "--n-pca", type=int, default=5, dest="n_pca", metavar="N",
        help=(
            "PCA components before RidgeCV. Default: 5. "
            "With N≈200 subjects, using >10 components causes alpha→∞ "
            "in CV (pure noise regime). See predict_iq() docstring."
        ),
    )
    parser.add_argument(
        "--task", default=None, metavar="STR",
        help="Run prediction for a single task only (e.g. 'WM'). "
             "Default: all tasks.",
    )

    args = parser.parse_args()

    for required in [
        args.input / "trajectories.npz",
        args.input / "metadata.json",
        args.behavioral,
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
    logger.info("NeuroGraphDynamics | behavioral_prediction  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    # Load trajectory data
    arrays, meta = load_trajectories(args.input)
    class_names  = meta["class_names"]
    z_pool       = arrays["z_pool"]      # (N, D)
    z_gnn_pool   = arrays["z_gnn_pool"]  # (N, D//2)
    labels       = arrays["labels"]      # (N,)
    subjects     = arrays["subjects"]    # (N,)

    logger.info("z_pool     : %s", z_pool.shape)
    logger.info("Subjects   : %d", len(subjects))

    # Load behavioral data — resolve cohort schema first
    beh = pd.read_csv(args.behavioral, low_memory=False)
    subject_col, fluid_iq_col, resolved_cohort = resolve_cohort_schema(
        list(beh.columns), args.cohort
    )
    logger.info(
        "Cohort     : %s  |  subject_col: %s  |  fluid_iq_col: %s",
        resolved_cohort, subject_col, fluid_iq_col,
    )

    beh = beh[[subject_col, fluid_iq_col]].dropna()
    beh[subject_col] = beh[subject_col].astype(str)
    subject_to_iq = dict(zip(beh[subject_col], beh[fluid_iq_col]))
    logger.info(
        "Behavioral : %d subjects with %s", len(subject_to_iq), fluid_iq_col
    )

    # Filter tasks if requested
    tasks_to_run = [args.task] if args.task else class_names
    if args.task and args.task not in class_names:
        raise ValueError(
            f"Task '{args.task}' not in class_names: {class_names}"
        )

    # Run prediction per task
    results = {}
    for cls_idx, cls_name in enumerate(class_names):
        if cls_name not in tasks_to_run:
            continue

        mask = labels == cls_idx
        if mask.sum() == 0:
            logger.warning("No samples for class %s — skipping.", cls_name)
            continue

        # Match subjects to IQ scores
        subj_cls = subjects[mask]
        iq_vals, keep_idx = [], []
        for i, s in enumerate(subj_cls):
            if str(s) in subject_to_iq:
                iq_vals.append(subject_to_iq[str(s)])
                keep_idx.append(i)

        if len(keep_idx) < 20:
            logger.warning(
                "%s: only %d matched subjects — skipping (need >= 20).",
                cls_name, len(keep_idx),
            )
            continue

        keep_idx  = np.array(keep_idx)
        iq        = np.array(iq_vals, dtype=np.float64)
        feat_traj = z_pool[mask][keep_idx]
        feat_gnn  = z_gnn_pool[mask][keep_idx]
        feat_comb = np.concatenate([feat_traj, feat_gnn], axis=1)

        logger.info(
            "  %s: %d matched subjects, predicting %s ...",
            cls_name, len(keep_idx), fluid_iq_col,
        )

        results[cls_name] = {
            "trajectory_only": predict_iq(feat_traj, iq,
                                          args.cv_folds, args.n_boot,
                                          n_pca=args.n_pca),
            "gnn_only":        predict_iq(feat_gnn,  iq,
                                          args.cv_folds, args.n_boot,
                                          n_pca=args.n_pca),
            "combined":        predict_iq(feat_comb, iq,
                                          args.cv_folds, args.n_boot,
                                          n_pca=args.n_pca),
        }
        results[cls_name]["incremental_r2"] = incremental_r2(
            results[cls_name]["combined"]["r2"],
            results[cls_name]["gnn_only"]["r2"],
        )

    # Print summary table
    print("\n--- Behavioral Prediction Summary ---")
    print(f"  Cohort: {resolved_cohort}  |  IQ measure: {fluid_iq_col}")
    print(f"  {'Task':<14} {'Traj r':>8} {'Traj R²':>8} "
          f"{'GNN r':>8} {'GNN R²':>8} {'Comb R²':>8} {'Incr. R²':>10}")
    print("  " + "-" * 70)
    for cls_name in class_names:
        if cls_name not in results:
            continue
        r = results[cls_name]
        print(
            f"  {cls_name:<14} "
            f"{r['trajectory_only']['r']:>8.4f} "
            f"{r['trajectory_only']['r2']:>8.4f} "
            f"{r['gnn_only']['r']:>8.4f} "
            f"{r['gnn_only']['r2']:>8.4f} "
            f"{r['combined']['r2']:>8.4f} "
            f"{r['incremental_r2']:>+10.4f}"
        )

    # Save JSON
    out_json = args.output / "behavioral_prediction.json"
    out_json.write_text(json.dumps(
        {
            "metadata":     meta,
            "cohort":       resolved_cohort,
            "fluid_iq_col": fluid_iq_col,
            "results":      results,
        },
        indent=2,
    ))
    logger.info("Saved      : %s", out_json)
    logger.info("Done.")


if __name__ == "__main__":
    main()


