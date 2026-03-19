#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dfc_pipeline.py — Dynamic Functional Connectivity Pipeline

Orchestrates dFC matrix generation for HCP-YA and HCP-Aging subjects
using fc_engine. Supports all three FC modes (static, dynamic,
cofluctuation) and all four connectivity metrics.

Dataset selection via --dataset flag:
    --dataset ya      HCP Young Adults  (default)
    --dataset aging   HCP Aging

All dataset-specific constants (conditions, labels, run lengths,
NIfTI patterns) live in lib/hcp_registry.py. Adding a new dataset
requires only a new entry there — this module stays unchanged.

Usage:
    python dfc_pipeline.py --root <dir> --subject <id> -o <dir> [options]

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "0.2.0"
__all__     = ["build_estimator", "load_atlas_masker", "resolve_fmri_path",
               "validate_fc"]

import argparse
import contextlib
import json
import logging
import os
import sys
import time
import numpy as np
from pathlib import Path
from nilearn import datasets
from nilearn.maskers import NiftiLabelsMasker
from fc_engine import FunctionalConnectivity
from hcp_registry import get_dataset_cfg, REGISTRY


logger = logging.getLogger(__name__)


def resolve_fmri_path(
    root: Path,
    subject: str,
    condition: str,
    dataset: str = "ya",
    ) -> Path:
    """
    Resolve the preprocessed fMRI NIfTI path for a given subject.

    Path structure is identical for HCP-YA and HCP-Aging:
        root / subject / MNINonLinear / Results / condition / <file>

    The NIfTI filename pattern differs per dataset and is read from
    hcp_registry — this function has no hardcoded dataset knowledge.

    Args:
        root      : Modality root directory supplied via --root.
        subject   : Subject ID string.
        condition : Condition string (dataset-specific).
        dataset   : Registry key — 'ya' | 'aging' (default: 'ya').

    Returns:
        Absolute Path to the NIfTI file.

    Raises:
        FileNotFoundError : Condition directory or NIfTI absent.
        RuntimeError      : More than one NIfTI match found.
    """
    cfg           = get_dataset_cfg(dataset)
    condition_dir = root / subject / "MNINonLinear" / "Results" / condition

    if not condition_dir.is_dir():
        raise FileNotFoundError(
            f"Condition directory not found: {condition_dir}"
        )

    matches = sorted(condition_dir.glob(cfg.nifti_pattern))

    # Fallback: try the other known pattern (handles mixed releases)
    if len(matches) == 0:
        other_datasets = [k for k in REGISTRY if k != dataset]
        for other in other_datasets:
            fallback_pattern = REGISTRY[other].nifti_pattern
            matches = sorted(condition_dir.glob(fallback_pattern))
            if matches:
                logger.warning(
                    "Primary pattern '%s' not found; fell back to '%s' "
                    "(from dataset '%s').",
                    cfg.nifti_pattern, fallback_pattern, other,
                )
                break

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No cleaned NIfTI found in: {condition_dir}\n"
            f"Tried pattern: '{cfg.nifti_pattern}'"
        )
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise RuntimeError(
            f"Ambiguous: {len(matches)} matches in {condition_dir}: {names}"
        )
    return matches[0]


def build_estimator(args: argparse.Namespace) -> FunctionalConnectivity:
    """Construct a FunctionalConnectivity estimator from parsed args."""
    kwargs: dict = dict(mode=args.mode, metric=args.metric, ridge=args.ridge)
    if args.mode == "dynamic":
        kwargs.update(
            window_size=args.window,
            stride=args.stride,
            taper=args.taper,
            gaussian_sigma=args.gaussian_sigma,
        )
    return FunctionalConnectivity(**kwargs)


def validate_fc(fc: np.ndarray, label: str) -> tuple[bool, str]:
    """
    Validate a computed FC array before saving.

    Checks for NaN, Inf, all-zero, and constant matrices. For dynamic
    FC (3D), also counts the number of bad windows.

    Args:
        fc    : FC array — (R, R) for static, (T, R, R) for dynamic.
        label : Human-readable identifier used in the returned reason.

    Returns:
        (is_valid, reason) — reason is empty string if valid.
    """
    if np.isnan(fc).any():
        return False, f"contains NaN ({np.isnan(fc).sum()} values)"

    if np.isinf(fc).any():
        return False, f"contains Inf ({np.isinf(fc).sum()} values)"

    if np.all(fc == 0):
        return False, "all-zero matrix — likely failed parcellation"

    if np.all(fc == fc.flat[0]):
        return False, "constant matrix — flat timeseries detected"

    if fc.ndim == 3:
        n_bad = sum(
            np.isnan(fc[t]).any() or np.isinf(fc[t]).any()
            for t in range(fc.shape[0])
        )
        if n_bad > 0:
            return False, f"{n_bad}/{fc.shape[0]} windows contain NaN/Inf"

    return True, ""


def load_atlas_masker(
    n_rois: int = 100,
    yeo_networks: int = 17,
    ) -> NiftiLabelsMasker:
    """
    Fetch the Schaefer atlas and return a configured NiftiLabelsMasker.

    HCP-YA and HCP-Aging both use 2mm MNI space, so resampling_target=None
    skips resampling entirely — the main source of memory overhead.

    Args:
        n_rois       : Number of parcels (100 - 1000).
        yeo_networks : Yeo network parcellation (7 or 17).

    Returns:
        NiftiLabelsMasker ready for fit_transform().
    """
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        atlas = datasets.fetch_atlas_schaefer_2018(
            n_rois=n_rois, yeo_networks=yeo_networks, resolution_mm=2,
        )
    masker = NiftiLabelsMasker(
        labels_img=atlas.maps,
        standardize=True,
        detrend=False,
        low_pass=None,
        high_pass=None,
        t_r=None,
        resampling_target=None,
        memory=None,
        verbose=0,
    )
    logger.info(
        "Atlas loaded: Schaefer %d ROIs, %d Yeo networks.",
        n_rois, yeo_networks,
    )
    return masker


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dfc_pipeline",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Modes:\n"
            "  static        — One FC matrix per run.\n"
            "  dynamic       — Sliding-window dFC (default).\n"
            "  cofluctuation — Per-TR event-driven FC (EDFC).\n\n"
            "(c) 2026, NeuroGraphDynamics, Behnam Kazemivash."
            " All rights reserved."
        ),
    )
    parser.add_argument(
        "--root", type=Path, required=True, metavar="DIR",
        help="Modality root containing subject folders.",
    )
    parser.add_argument(
        "--subject", required=True, metavar="ID",
        help="Subject ID. Format depends on dataset "
             "(YA: '123456', Aging: 'HCA######').",
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True, metavar="DIR",
        help="Output directory (created if absent).",
    )
    parser.add_argument(
        "--dataset", default="ya", choices=list(REGISTRY),
        help="Dataset type. Default: ya.",
    )
    parser.add_argument(
        "--condition", default=None, metavar="STR",
        help="Condition string. Defaults to REST for the selected dataset. "
             "Use --list-conditions to see valid options.",
    )
    parser.add_argument(
        "--list-conditions", action="store_true", dest="list_conditions",
        help="Print valid conditions for the selected dataset and exit.",
    )
    parser.add_argument(
        "--mode", default="dynamic",
        choices=["static", "dynamic", "cofluctuation"],
        help="FC computation mode. Default: dynamic.",
    )
    parser.add_argument(
        "-m", "--metric", default="PC",
        choices=["PC", "tangent", "partial", "covariance"],
        help="Connectivity metric. Default: PC.",
    )
    parser.add_argument(
        "-w", "--window", type=int, default=30, metavar="N",
        help="Sliding window size in TRs. Dynamic only. Default: 30.",
    )
    parser.add_argument(
        "-s", "--stride", type=int, default=1, metavar="N",
        help="Stride between windows in TRs. Dynamic only. Default: 1.",
    )
    parser.add_argument(
        "--taper", default=None, choices=["hanning", "gaussian"],
        help="Window taper. Dynamic only. Default: None.",
    )
    parser.add_argument(
        "--gaussian-sigma", type=float, default=0.5,
        dest="gaussian_sigma", metavar="F",
        help="Gaussian taper width as fraction of window. Default: 0.5.",
    )
    parser.add_argument(
        "--ridge", type=float, default=1e-3, metavar="F",
        help="Ridge for partial correlation. Default: 1e-3.",
    )
    parser.add_argument(
        "-t", "--time", type=int, default=None, metavar="N",
        help="Timepoints per run. Auto-detected from dataset + condition "
             "if not specified.",
    )
    parser.add_argument(
        "--n-rois", type=int, default=100, dest="n_rois", metavar="N",
        choices=[100, 200, 300, 400, 500, 600, 800, 1000],
        help="Schaefer atlas ROI count. Default: 100.",
    )
    parser.add_argument(
        "--yeo-networks", type=int, default=17, dest="yeo_networks",
        choices=[7, 17],
        help="Yeo network parcellation. Default: 17.",
    )
    parser.add_argument(
        "-g", "--gradient", action="store_true",
        help="Also save the temporal gradient of FC matrices.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing outputs. Default: skip existing.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", dest="dry_run",
        help="Validate inputs and print plan; do not compute.",
    )
    parser.add_argument(
        "--version", action="version",
        version=f"%(prog)s {__version__}",
    )

    args = parser.parse_args()
    cfg  = get_dataset_cfg(args.dataset)

    # list conditions
    if args.list_conditions:
        print(f"\nValid conditions for --dataset {args.dataset} ({cfg.name}):")
        for c in cfg.conditions:
            label = cfg.labels.get(c, c)
            print(f"  {c:<35} → {label}")
        sys.exit(0)

    # Default condition from registry
    if args.condition is None:
        args.condition = cfg.default_condition

    # Validate condition against selected dataset
    if args.condition not in cfg.conditions:
        parser.error(
            f"Condition '{args.condition}' is not valid for "
            f"--dataset {args.dataset} ({cfg.name}).\n"
            f"Run with --list-conditions to see valid options."
        )

    # Auto detect run length from registry
    if args.time is None:
        cond_label = cfg.labels.get(args.condition, "rest")
        args.time  = cfg.run_lengths.get(cond_label, cfg.default_time)
        logger.info(
            "Auto-selected run length: %d TRs (%s → %s)",
            args.time, args.condition, cond_label,
        )

    if not args.root.is_dir():
        parser.error(f"Root directory not found: {args.root}")
    if args.mode == "dynamic" and args.window > args.time:
        parser.error(
            f"Window size ({args.window}) exceeds "
            f"timepoints per run ({args.time})."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    return args


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%d-%m-%Y %H:%M:%S",
    )

    logger.info("NeuroGraphDynamics | dFC Pipeline  v%s", __version__)

    t_start   = time.perf_counter()
    args      = parse_arguments()
    cfg       = get_dataset_cfg(args.dataset)
    estimator = build_estimator(args)

    logger.info("Dataset   : %s", cfg.name)
    logger.info("Subject   : %s", args.subject)
    logger.info("Condition : %s", args.condition)
    logger.info("Estimator : %s", estimator)
    logger.info("Overwrite : %s", args.overwrite)

    fmri_path  = resolve_fmri_path(
        args.root, args.subject, args.condition, args.dataset
    )
    cond_label = cfg.labels.get(args.condition, args.condition)

    # --- Dry-run: validate and print plan, then exit
    if args.dry_run:
        logger.info("[DRY-RUN] Dataset    : %s", cfg.name)
        logger.info("[DRY-RUN] Root       : %s", args.root)
        logger.info("[DRY-RUN] fMRI file  : %s", fmri_path)
        logger.info("[DRY-RUN] Output dir : %s", args.output)
        logger.info("[DRY-RUN] Mode       : %s", args.mode)
        logger.info("[DRY-RUN] Metric     : %s", args.metric)
        logger.info(
            "[DRY-RUN] Runs x TRs : ? x %d (timeseries not loaded)",
            args.time,
        )
        logger.info("[DRY-RUN] Exiting — no files written.")
        return

    # --- Atlas & timeseries extraction
    masker = load_atlas_masker(args.n_rois, args.yeo_networks)
    logger.info("Extracting timeseries: %s", fmri_path)

    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        timeseries = masker.fit_transform(str(fmri_path))
    for w in caught:
        logger.warning("[nilearn] %s", str(w.message))
    logger.info("Timeseries shape: %s  (TRs x ROIs)", timeseries.shape)

    total_tp  = timeseries.shape[0]
    remainder = total_tp % args.time
    if remainder:
        logger.warning(
            "Total TPs (%d) not divisible by run length (%d); "
            "last %d TR(s) dropped.",
            total_tp, args.time, remainder,
        )
    n_runs = total_tp // args.time
    if n_runs == 0:
        raise ValueError(
            f"Insufficient timepoints: {total_tp} < run length {args.time}."
        )
    logger.info("Processing %d run(s) x %d TRs.", n_runs, args.time)
    runs = np.array_split(timeseries[: n_runs * args.time], n_runs, axis=0)

    saved, skipped, run_warnings = 0, 0, []

    for i, run_data in enumerate(runs, start=1):
        stem = (
            f"{args.subject}_{cond_label}_run{i}"
            f"_{estimator.metric_name}_{args.mode}"
        )
        path_fc   = args.output / f"{stem}.npy"
        path_grad = args.output / f"{stem}_grad.npy"

        fc_done   = path_fc.exists()
        grad_done = path_grad.exists() if args.gradient else False
        if fc_done and (not args.gradient or grad_done) and not args.overwrite:
            logger.info(
                "[Run %d/%d] Skipping — exists: %s",
                i, n_runs, path_fc.name,
            )
            skipped += 1
            continue

        logger.info("[Run %d/%d] Computing FC …", i, n_runs)
        result   = estimator.compute(run_data)
        fc, grad = (result, None) if args.mode == "static" else result

        logger.info("[Run %d/%d] FC shape   : %s", i, n_runs, fc.shape)
        if grad is not None:
            logger.info("[Run %d/%d] Grad shape : %s", i, n_runs, grad.shape)

        # --- Validate before saving
        is_valid, reason = validate_fc(fc, path_fc.name)
        if not is_valid:
            logger.warning(
                "[Run %d/%d] Skipping — invalid FC (%s): %s",
                i, n_runs, path_fc.name, reason,
            )
            run_warnings.append(
                {"run": i, "file": path_fc.name, "reason": reason}
            )
            continue

        np.save(path_fc, fc)
        logger.info("[Run %d/%d] Saved: %s", i, n_runs, path_fc.name)
        saved += 1

        if args.gradient and grad is not None:
            np.save(path_grad, grad)
            logger.info("[Run %d/%d] Saved: %s", i, n_runs, path_grad.name)

    # --- Summary report
    elapsed = time.perf_counter() - t_start
    summary = {
        "version":      __version__,
        "dataset":      args.dataset,
        "subject":      args.subject,
        "condition":    args.condition,
        "fmri_file":    str(fmri_path),
        "mode":         args.mode,
        "metric":       estimator.metric_name,
        "n_rois":       args.n_rois,
        "n_runs":       n_runs,
        "runs_saved":   saved,
        "runs_skipped": skipped,
        "warnings":     run_warnings,
        "elapsed_s":    round(elapsed, 2),
    }
    report_path = (
        args.output / f"{args.subject}_{cond_label}_dfc_summary.json"
    )
    report_path.write_text(json.dumps(summary, indent=2))

    logger.info(
        "Done. Saved: %d | Skipped: %d | Wall time: %.1fs",
        saved, skipped, elapsed,
    )
    logger.info("Summary : %s", report_path)


if __name__ == "__main__":

    try:
        from system_info import SystemInfoPrinter
        SystemInfoPrinter().print_info()
    except ImportError:
        pass

    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        sys.exit(1)