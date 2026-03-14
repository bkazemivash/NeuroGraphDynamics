#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dfc_pipeline.py — Dynamic Functional Connectivity Pipeline

Orchestrates dFC matrix generation for HCP-YA subjects using fc_engine.
Supports all three FC modes (static, dynamic, cofluctuation) and all
four connectivity metrics. Processes multi-run fMRI data and saves
per-run FC arrays with optional temporal gradients.

Usage:
    python dfc_pipeline.py --root <dir> --subject <id> -o <dir> [options]

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__     = ["build_estimator", "load_atlas_masker", "resolve_fmri_path"]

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


logger = logging.getLogger(__name__)

_HCP_CONDITIONS = [
    "rfMRI_REST",
    "rfMRI_REST1_LR", "rfMRI_REST1_RL",
    "rfMRI_REST2_LR", "rfMRI_REST2_RL",
    "tfMRI_EMOTION_LR",    "tfMRI_EMOTION_RL",
    "tfMRI_GAMBLING_LR",   "tfMRI_GAMBLING_RL",
    "tfMRI_LANGUAGE_LR",   "tfMRI_LANGUAGE_RL",
    "tfMRI_MOTOR_LR",      "tfMRI_MOTOR_RL",
    "tfMRI_RELATIONAL_LR", "tfMRI_RELATIONAL_RL",
    "tfMRI_SOCIAL_LR",     "tfMRI_SOCIAL_RL",
    "tfMRI_WM_LR",         "tfMRI_WM_RL",
]

# --- Keeps filenames readable
_CONDITION_LABELS: dict[str, str] = {
    "rfMRI_REST":          "rest",
    "rfMRI_REST1_LR":      "rest",    "rfMRI_REST1_RL":      "rest",
    "rfMRI_REST2_LR":      "rest",    "rfMRI_REST2_RL":      "rest",
    "tfMRI_EMOTION_LR":    "emotion", "tfMRI_EMOTION_RL":    "emotion",
    "tfMRI_GAMBLING_LR":   "gambling","tfMRI_GAMBLING_RL":   "gambling",
    "tfMRI_LANGUAGE_LR":   "language","tfMRI_LANGUAGE_RL":   "language",
    "tfMRI_MOTOR_LR":      "motor",   "tfMRI_MOTOR_RL":      "motor",
    "tfMRI_RELATIONAL_LR": "relational","tfMRI_RELATIONAL_RL":"relational",
    "tfMRI_SOCIAL_LR":     "social",  "tfMRI_SOCIAL_RL":     "social",
    "tfMRI_WM_LR":         "wm",      "tfMRI_WM_RL":         "wm",
}


def resolve_fmri_path(root: Path, subject: str, condition: str) -> Path:
    """
    Resolve the preprocessed fMRI NIfTI path for a given HCP-YA subject.

    Args:
        root      : Modality root directory supplied via --root.
        subject   : Subject ID string (e.g. '123456').
        condition : HCP condition string (e.g. 'rfMRI_REST').

    Returns:
        Absolute Path to the NIfTI file.

    Raises:
        FileNotFoundError : If the condition directory or NIfTI is absent.
        RuntimeError      : If more than one NIfTI match is found.
    """
    condition_dir = (
        root / subject / "MNINonLinear" / "Results" / condition
    )
    if not condition_dir.is_dir():
        raise FileNotFoundError(
            f"Condition directory not found: {condition_dir}"
        )
    matches = sorted(condition_dir.glob("*_clean_rclean_tclean.nii.gz"))
    if len(matches) == 0:
        raise FileNotFoundError(
            f"No file matching '*_clean_rclean_tclean.nii.gz'"
            f" in: {condition_dir}"
        )
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise RuntimeError(
            f"Ambiguous: {len(matches)} matches in"
            f" {condition_dir}: {names}"
        )
    return matches[0]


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
            "(c) 2025, NeuroGraphDynamics, Behnam Kazemivash."
            " All rights reserved."
        ),
    )
    parser.add_argument(
        "--root", type=Path, required=True, metavar="DIR",
        help="Modality root containing subject folders"
             " (e.g. /data/HCP-YA/rs-fMRI).",
    )
    parser.add_argument(
        "--subject", required=True, metavar="ID",
        help="HCP-YA subject ID (e.g. 123456).",
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True, metavar="DIR",
        help="Output directory (created if absent).",
    )
    parser.add_argument(
        "--condition", default="rfMRI_REST",
        choices=_HCP_CONDITIONS, metavar="STR",
        help="HCP-YA condition string. Default: rfMRI_REST.",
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
        "-t", "--time", type=int, default=1200, metavar="N",
        help="Timepoints per run. Default: 1200.",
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

    if not args.root.is_dir():
        parser.error(f"Root directory not found: {args.root}")
    if args.mode == "dynamic" and args.window > args.time:
        parser.error(
            f"Window size ({args.window}) exceeds"
            f" timepoints per run ({args.time})."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    return args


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


def load_atlas_masker(
    n_rois: int = 100, yeo_networks: int = 17
    ) -> NiftiLabelsMasker:
    """
    Fetch the Schaefer atlas and return a configured NiftiLabelsMasker.

    HCP data and the Schaefer atlas are both in 2mm MNI space, so
    resampling_target=None skips resampling entirely — the main source
    of memory overhead.

    Args:
        n_rois       : Number of parcels (100–1000).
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


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%d-%m-%Y %H:%M:%S",
    )

    logger.info("NeuroGraphDynamics | dFC Pipeline  v%s", __version__)

    t_start   = time.perf_counter()
    args      = parse_arguments()
    estimator = build_estimator(args)

    logger.info("Subject   : %s", args.subject)
    logger.info("Condition : %s", args.condition)
    logger.info("Estimator : %s", estimator)
    logger.info("Overwrite : %s", args.overwrite)

    # --- Resolve fMRI path & condition label
    fmri_path = resolve_fmri_path(args.root, args.subject, args.condition)
    cond_label = _CONDITION_LABELS.get(args.condition, args.condition)

    # --- Dry-run: validate and print plan, then exit
    if args.dry_run:
        logger.info("[DRY-RUN] Root       : %s", args.root)
        logger.info("[DRY-RUN] fMRI file  : %s", fmri_path)
        logger.info("[DRY-RUN] Output dir : %s", args.output)
        logger.info("[DRY-RUN] Mode       : %s", args.mode)
        logger.info("[DRY-RUN] Metric     : %s", args.metric)
        logger.info(
            "[DRY-RUN] Runs x TRs : ? x %d"
            " (timeseries not loaded)", args.time,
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
            "Total TPs (%d) not divisible by run length (%d);"
            " last %d TR(s) dropped.",
            total_tp, args.time, remainder,
        )
    n_runs = total_tp // args.time
    if n_runs == 0:
        raise ValueError(
            f"Insufficient timepoints: {total_tp}"
            f" < run length {args.time}."
        )
    logger.info("Processing %d run(s) x %d TRs.", n_runs, args.time)
    runs = np.array_split(
        timeseries[: n_runs * args.time], n_runs, axis=0
    )

    saved, skipped, run_warnings = 0, 0, []

    for i, run_data in enumerate(runs, start=1):
        stem      = (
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
        result = estimator.compute(run_data)
        fc, grad = (result, None) if args.mode == "static" else result

        logger.info("[Run %d/%d] FC shape   : %s", i, n_runs, fc.shape)
        if grad is not None:
            logger.info(
                "[Run %d/%d] Grad shape : %s", i, n_runs, grad.shape
            )

        np.save(path_fc, fc)
        logger.info("[Run %d/%d] Saved: %s", i, n_runs, path_fc.name)
        saved += 1

        if args.gradient and grad is not None:
            np.save(path_grad, grad)
            logger.info(
                "[Run %d/%d] Saved: %s", i, n_runs, path_grad.name
            )

    # --- Summary report
    elapsed = time.perf_counter() - t_start
    summary = {
        "version":      __version__,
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
    report_path = args.output / f"{args.subject}_{cond_label}_dfc_summary.json"
    report_path.write_text(json.dumps(summary, indent=2))

    logger.info("=" * 60)
    logger.info(
        "Done. Saved: %d | Skipped: %d | Wall time: %.1fs",
        saved, skipped, elapsed,
    )
    logger.info("Summary : %s", report_path)
    logger.info("=" * 60)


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