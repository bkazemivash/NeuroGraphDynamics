#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lifespan_rest.py — Lifespan Comparison of REST and Task Trajectory Geometry
============================================================================
Compares latent trajectory geometry between HCP Young Adults (HCP-YA) and
HCP-Aging cohorts across two complementary analyses.

Usage:
    python analysis/lifespan_rest.py \\
        --ya    experiments/analysis/E112/ \\
        --aging experiments/analysis/E207/ \\
        --output experiments/analysis/lifespan/

    # Custom task pairs:
    python analysis/lifespan_rest.py \\
        --ya    experiments/analysis/E112/ \\
        --aging experiments/analysis/E207/ \\
        --task-pairs "WM:CARIT,RELATIONAL:VISMOTOR,EMOTION:FACENAME" \\
        --output experiments/analysis/lifespan/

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
from scipy import stats
from utils import apply_nrn_style, sig_stars

logger = logging.getLogger(__name__)

# Default parallel task pairs: (ya_task, aging_task, label)
DEFAULT_TASK_PAIRS = [
    ("WM",         "CARIT",    "High demand"),
    ("RELATIONAL", "VISMOTOR", "Low demand"),
]

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


def compute_path_length(z_traj: np.ndarray) -> np.ndarray:
    diffs = np.diff(z_traj, axis=1)
    return np.linalg.norm(diffs, axis=-1).sum(axis=1)


def compute_mean_speed(z_traj: np.ndarray) -> np.ndarray:
    T = z_traj.shape[1]
    return compute_path_length(z_traj) / max(T - 1, 1)


def compute_tortuosity(z_traj: np.ndarray) -> np.ndarray:
    path_len  = compute_path_length(z_traj)
    displace  = np.linalg.norm(z_traj[:, -1, :] - z_traj[:, 0, :], axis=-1)
    safe_disp = np.where(displace < 1e-8, 1.0, displace)
    return path_len / safe_disp


def compute_mean_curvature(z_traj: np.ndarray) -> np.ndarray:
    diffs = np.diff(z_traj, axis=1)
    if diffs.shape[1] < 2:
        return np.zeros(z_traj.shape[0])
    v1 = diffs[:, :-1, :]
    v2 = diffs[:, 1:,  :]
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True).clip(min=1e-10)
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True).clip(min=1e-10)
    cos_sim = (v1 / n1 * v2 / n2).sum(axis=-1).clip(-1, 1)
    return (1 - cos_sim).mean(axis=1)


def participation_ratio(z_traj: np.ndarray) -> np.ndarray:
    """
    Per-sample participation ratio: dimensionality of each trajectory
    computed over its T timepoints.

    Args:
        z_traj : (N, T, D)

    Returns:
        pr : (N,)
    """
    from sklearn.decomposition import PCA
    N, T, D = z_traj.shape
    pr = np.zeros(N)
    for i in range(N):
        X  = z_traj[i]                          # (T, D)
        X  = X - X.mean(axis=0, keepdims=True)
        pca = PCA(n_components=min(D, T - 1))
        pca.fit(X)
        ev = pca.explained_variance_
        ev = ev[ev > 0]
        pr[i] = float(ev.sum() ** 2 / (ev ** 2).sum())
    return pr


def compute_all_geometry(z_traj: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "path_length":         compute_path_length(z_traj),
        "mean_speed":          compute_mean_speed(z_traj),
        "tortuosity":          compute_tortuosity(z_traj),
        "mean_curv":           compute_mean_curvature(z_traj),
        "participation_ratio": participation_ratio(z_traj),
    }


def mann_whitney(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Mann-Whitney U test with effect sizes.

    Effect sizes:
        Cohen's d: (mean_x - mean_y) / pooled_std
        r: rank-biserial correlation = 1 - 2U / (n1 * n2)
    """
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")

    # Cohen's d
    pooled_std = np.sqrt(
        (x.std() ** 2 + y.std() ** 2) / 2
    )
    d = float((x.mean() - y.mean()) / pooled_std) if pooled_std > 1e-10 else 0.0

    # rank-biserial r
    n1, n2 = len(x), len(y)
    r_rb   = float(1 - 2 * u / (n1 * n2))

    return {
        "ya_mean":   float(x.mean()),
        "ya_std":    float(x.std()),
        "aging_mean":float(y.mean()),
        "aging_std": float(y.std()),
        "U":         float(u),
        "p":         float(p),
        "cohens_d":  d,
        "r_rb":      r_rb,
        "n_ya":      n1,
        "n_aging":   n2,
    }


def age_regression(values: np.ndarray, ages: np.ndarray) -> dict:
    """
    Linear regression of a geometry measure against continuous age.
    Tests whether trajectory complexity decreases monotonically with age.
    """
    slope, intercept, r, p, se = stats.linregress(ages, values)
    rho, p_rho = stats.spearmanr(ages, values)
    return {
        "slope":     float(slope),
        "intercept": float(intercept),
        "r":         float(r),
        "r2":        float(r ** 2),
        "p":         float(p),
        "se":        float(se),
        "rho":       float(rho),
        "rho_p":     float(p_rho),
        "n":         int(len(values)),
    }


def centroid_distance(z_ya: np.ndarray, z_aging: np.ndarray) -> float:
    """
    Euclidean distance between mean REST trajectories of YA and Aging
    cohorts in the shared latent space.
    """
    c_ya    = z_ya.reshape(-1, z_ya.shape[-1]).mean(axis=0)
    c_aging = z_aging.reshape(-1, z_aging.shape[-1]).mean(axis=0)
    return float(np.linalg.norm(c_ya - c_aging))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lifespan_rest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ya", type=Path, required=True, metavar="DIR",
        help="Directory with YA trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--aging", type=Path, required=True, metavar="DIR",
        help="Directory with Aging trajectories.npz and metadata.json.",
    )
    parser.add_argument(
        "--task-pairs", type=str, default=None,
        dest="task_pairs", metavar="STR",
        help="Comma-separated parallel task pairs YA:Aging. "
             "Default: 'WM:CARIT,RELATIONAL:VISMOTOR'.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, metavar="DIR",
        help="Output directory for results.",
    )

    args = parser.parse_args()

    for required in [
        args.ya    / "trajectories.npz",
        args.ya    / "metadata.json",
        args.aging / "trajectories.npz",
        args.aging / "metadata.json",
    ]:
        if not required.is_file():
            parser.error(f"File not found: {required}")

    args.output.mkdir(parents=True, exist_ok=True)
    return args


def _load_rest(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load REST trajectories and ages from an extraction directory."""
    meta        = json.loads((directory / "metadata.json").read_text())
    class_names = meta["class_names"]
    data        = np.load(directory / "trajectories.npz", allow_pickle=True)
    z_traj      = data["z_traj"]
    labels      = data["labels"]
    subjects    = data["subjects"]
    ages        = data["ages"] if "ages" in data else np.zeros(len(labels))

    rest_idx = next(
        (i for i, c in enumerate(class_names) if c.upper() == "REST"),
        None,
    )
    if rest_idx is None:
        raise ValueError(
            f"REST class not found in class_names: {class_names}."
        )

    mask = labels == rest_idx
    logger.info(
        "  %s: %d REST samples (class_idx=%d)",
        directory.name, mask.sum(), rest_idx,
    )
    return z_traj[mask], subjects[mask], ages[mask], class_names


def _load_task(
    directory:  Path,
    task_name:  str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load trajectories and ages for a specific task class from an
    extraction directory.
    """
    meta        = json.loads((directory / "metadata.json").read_text())
    class_names = meta["class_names"]
    data        = np.load(directory / "trajectories.npz", allow_pickle=True)
    z_traj      = data["z_traj"]
    labels      = data["labels"]
    subjects    = data["subjects"]
    ages        = data["ages"] if "ages" in data else np.zeros(len(labels))

    task_upper = task_name.upper()
    task_idx   = next(
        (i for i, c in enumerate(class_names) if c.upper() == task_upper),
        None,
    )
    if task_idx is None:
        raise ValueError(
            f"Task '{task_name}' not found in class_names: {class_names} "
            f"in {directory}."
        )

    mask = labels == task_idx
    logger.info(
        "  %s / %s: %d samples (class_idx=%d)",
        directory.name, task_name, mask.sum(), task_idx,
    )
    return z_traj[mask], subjects[mask], ages[mask]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%d-%b-%Y %H:%M:%S",
    )
    logger.info("NeuroGraphDynamics | lifespan_rest  v%s", __version__)
    apply_nrn_style()

    args = parse_args()

    # Load REST trajectories for both cohorts
    logger.info("Loading YA REST trajectories ...")
    z_ya, subj_ya, ages_ya, cn_ya = _load_rest(args.ya)

    logger.info("Loading Aging REST trajectories ...")
    z_aging, subj_aging, ages_aging, cn_aging = _load_rest(args.aging)

    logger.info("YA    REST: %s", z_ya.shape)
    logger.info("Aging REST: %s", z_aging.shape)

    # Compute geometry for both cohorts
    logger.info("Computing trajectory geometry ...")
    geom_ya    = compute_all_geometry(z_ya)
    geom_aging = compute_all_geometry(z_aging)

    # Group comparison: YA vs Aging
    logger.info("Running group comparisons (Mann-Whitney U) ...")
    stats_dict = {}
    for measure in geom_ya:
        stats_dict[measure] = mann_whitney(
            geom_ya[measure], geom_aging[measure]
        )

    # Centroid distance in shared latent space
    c_dist = centroid_distance(z_ya, z_aging)
    logger.info("Centroid distance (YA vs Aging REST): %.4f", c_dist)

    # Age regression within Aging cohort — ages come from parquet directly
    age_reg = None
    ages    = None
    if ages_aging is not None and ages_aging.max() > 0:
        valid = ages_aging > 0
        if valid.sum() >= 10:
            ages    = ages_aging[valid]
            geom_aging_valid = compute_all_geometry(z_aging[valid])
            age_reg = {}
            for measure in geom_aging_valid:
                age_reg[measure] = age_regression(
                    geom_aging_valid[measure], ages
                )
            logger.info(
                "Age regression: %d Aging subjects with valid age",
                valid.sum(),
            )
        else:
            logger.warning(
                "Only %d Aging subjects with valid age — "
                "skipping age regression.", valid.sum()
            )

    # Print summary
    print("\n--- Lifespan REST: YA vs Aging ---")
    print(f"  {'Measure':<22} {'YA mean':>10} {'Aging mean':>12} "
          f"{'d':>8} {'p':>10} {'sig':>5}")
    print("  " + "-" * 72)
    for measure, st in stats_dict.items():
        p   = st["p"]
        sig = sig_stars(p)
        print(
            f"  {measure:<22} "
            f"{st['ya_mean']:>10.4f} "
            f"{st['aging_mean']:>12.4f} "
            f"{st['cohens_d']:>8.4f} "
            f"{p:>10.4f} "
            f"{sig:>5}"
        )

    if age_reg:
        print("\n--- Age Regression within Aging Cohort ---")
        print(f"  {'Measure':<22} {'slope':>10} {'r':>8} {'p':>10}")
        print("  " + "-" * 54)
        for measure, reg in age_reg.items():
            print(
                f"  {measure:<22} "
                f"{reg['slope']:>10.6f} "
                f"{reg['r']:>8.4f} "
                f"{reg['p']:>10.4f}"
            )

    print(f"\n  Centroid distance (YA vs Aging): {c_dist:.4f}")

    # Save JSON
    out_json = args.output / "lifespan_rest.json"
    out_json.write_text(json.dumps({
        "ya_dir":          str(args.ya),
        "aging_dir":       str(args.aging),
        "n_ya":            int(len(z_ya)),
        "n_aging":         int(len(z_aging)),
        "centroid_distance": c_dist,
        "group_comparison": stats_dict,
        "age_regression":  age_reg,
    }, indent=2))
    logger.info("Saved      : %s", out_json)

    # Save figure

    logger.info("Running parallel task comparison ...")

    # Parse task pairs from CLI or use defaults
    if args.task_pairs:
        raw_pairs = [p.strip() for p in args.task_pairs.split(",")]
        task_pairs = []
        for pair in raw_pairs:
            if ":" not in pair:
                logger.warning("Skipping malformed pair '%s' (expected YA:Aging)", pair)
                continue
            ya_t, ag_t = pair.split(":", 1)
            task_pairs.append((ya_t.strip(), ag_t.strip(), f"{ya_t.strip()}↔{ag_t.strip()}"))
    else:
        task_pairs = DEFAULT_TASK_PAIRS

    pair_results = []
    for ya_task, aging_task, label in task_pairs:
        logger.info("  Loading %s (YA) ...", ya_task)
        try:
            z_ya_t,    _, _ = _load_task(args.ya,    ya_task)
        except ValueError as e:
            logger.warning("  %s", e)
            continue

        logger.info("  Loading %s (Aging) ...", aging_task)
        try:
            z_aging_t, _, ages_aging_t = _load_task(args.aging, aging_task)
        except ValueError as e:
            logger.warning("  %s", e)
            continue

        # Geometry for both cohorts
        geom_ya_t    = compute_all_geometry(z_ya_t)
        geom_aging_t = compute_all_geometry(z_aging_t)

        # Statistical comparison per measure
        pair_stats = {}
        for measure in geom_ya_t:
            pair_stats[measure] = mann_whitney(
                geom_ya_t[measure], geom_aging_t[measure]
            )

        # Age regression within Aging for this task
        task_age_reg = None
        if ages_aging_t is not None and ages_aging_t.max() > 0:
            valid = ages_aging_t > 0
            if valid.sum() >= 10:
                task_age_reg = {}
                for measure in geom_aging_t:
                    task_age_reg[measure] = age_regression(
                        geom_aging_t[measure][valid], ages_aging_t[valid]
                    )

        pair_results.append({
            "ya_task":          ya_task,
            "aging_task":       aging_task,
            "label":            label,
            "n_ya":             int(len(z_ya_t)),
            "n_aging":          int(len(z_aging_t)),
            "centroid_distance":centroid_distance(z_ya_t, z_aging_t),
            "stats":            pair_stats,
            "age_regression":   task_age_reg,
            # Store path lengths for plotting
            "ya_path_lengths":   geom_ya_t["path_length"].tolist(),
            "aging_path_lengths":geom_aging_t["path_length"].tolist(),
        })

        logger.info(
            "  %s↔%s: path_length  YA=%.4f  Aging=%.4f  d=%.4f  p=%.4f",
            ya_task, aging_task,
            pair_stats["path_length"]["ya_mean"],
            pair_stats["path_length"]["aging_mean"],
            pair_stats["path_length"]["cohens_d"],
            pair_stats["path_length"]["p"],
        )

    # Print task comparison summary
    if pair_results:
        print("\n--- Parallel Task Comparison: Path Length ---")
        print(f"  {'Pair':<26} {'YA mean':>10} {'Aging mean':>12} "
              f"{'d':>8} {'p':>10} {'sig':>5}")
        print("  " + "-" * 72)
        for pr in pair_results:
            st  = pr["stats"]["path_length"]
            p   = st["p"]
            sig = sig_stars(p)
            print(
                f"  {pr['ya_task']:<12} ↔ {pr['aging_task']:<10} "
                f"{st['ya_mean']:>10.4f} "
                f"{st['aging_mean']:>12.4f} "
                f"{st['cohens_d']:>8.4f} "
                f"{p:>10.4f} "
                f"{sig:>5}"
            )

    # Save task comparison JSON
    out_tasks_json = args.output / "lifespan_tasks.json"
    # Remove raw path length lists before saving
    pairs_to_save = [
        {k: v for k, v in pr.items()
         if k not in ("ya_path_lengths", "aging_path_lengths")}
        for pr in pair_results
    ]
    out_tasks_json.write_text(json.dumps({
        "ya_dir":      str(args.ya),
        "aging_dir":   str(args.aging),
        "task_pairs":  pairs_to_save,
    }, indent=2))
    logger.info("Saved      : %s", out_tasks_json)

    # Save task comparison figure
    if pair_results:
        pass

    logger.info("Done.")


if __name__ == "__main__":
    main()
