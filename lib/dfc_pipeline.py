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

Atlas selection via --atlas flag:
    --atlas cortical   Schaefer 2018 cortical parcellation only (default).
                       100 ROIs. No --atlas-img required.

    --atlas cortico-subcortical
                       Schaefer 2018 + Melbourne Subcortical Scale I
                       (Tian et al. 2020, Nature Neuroscience), one combined
                       NIfTI. 116 ROIs (100 cortical + 16 subcortical).
                       'merged' is accepted as the former name.
                       Requires --atlas-img pointing to the combined NIfTI.
                       Use the MNI152NLin6Asym 2mm file to match HCP BOLD
                       space exactly — no resampling needed.
                       Download: https://github.com/yetianmed/subcortex
                           Group-Parcellation/3T/Cortex-Subcortex/
                           MNIvolumetric/
                           Schaefer2018_100Parcels_7Networks_order_
                           Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz

All dataset-specific constants (conditions, labels, run lengths,
NIfTI patterns) live in lib/hcp_registry.py. Adding a new dataset
requires only a new entry there — this module stays unchanged.

Usage:
    # Cortical only (default, backward compatible):
    python dfc_pipeline.py --root <dir> --subject <id> -o <dir>

    # Cortico-subcortical (116 ROIs):
    python dfc_pipeline.py --root <dir> --subject <id> -o <dir> \\
        --atlas cortico-subcortical \\
        --atlas-img Schaefer2018_100Parcels_7Networks_order_\\
                    Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "0.5.0"
__all__     = ["AtlasConfig", "atlas_mode", "build_atlas", "build_estimator",
               "extract_timeseries", "resolve_fmri_path", "validate_fc"]

import argparse
import contextlib
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nilearn import datasets
from nilearn.maskers import NiftiLabelsMasker
from fc_engine import FunctionalConnectivity
from hcp_registry import get_dataset_cfg, REGISTRY
from task_regression import METHODS as TASK_REG_METHODS, regress_run


logger = logging.getLogger(__name__)

_ATLAS_MODES   = ("cortical", "cortico-subcortical")
_ATLAS_ALIASES = {"merged": "cortico-subcortical"}      # former name


def atlas_mode(name: str) -> str:
    """Canonical atlas mode; accepts the former name 'merged'."""
    mode = _ATLAS_ALIASES.get(name, name)
    if mode not in _ATLAS_MODES:
        raise ValueError(f"atlas mode must be one of {_ATLAS_MODES}, got '{name}'.")
    return mode


@dataclass
class AtlasConfig:
    """
    Groups the atlas masker and ROI metadata for the full parcellation.

    Produced by build_atlas() and consumed by extract_timeseries().
    Encapsulates all atlas state so nothing leaks into the call stack
    as loose variables.

    Attributes:
        mode               : 'cortical' | 'cortico-subcortical'
        masker             : Configured NiftiLabelsMasker (not yet fitted).
        n_rois_cortical    : Schaefer cortical parcel count.
        n_rois_subcortical : Subcortical parcel count.
                             0 for cortical mode.
                             Auto-detected from the extracted shape for the
                             cortico-subcortical atlas by extract_timeseries().

    Properties:
        n_rois_total : Total ROI count (cortical + subcortical).
    """
    mode:               str
    masker:             NiftiLabelsMasker
    n_rois_cortical:    int
    n_rois_subcortical: int = field(default=0)

    @property
    def n_rois_total(self) -> int:
        return self.n_rois_cortical + self.n_rois_subcortical

    def __str__(self) -> str:
        if self.mode == "cortical":
            return f"AtlasConfig(mode=cortical, ROIs={self.n_rois_cortical})"
        return (
            f"AtlasConfig(mode=cortico-subcortical, "
            f"cortical={self.n_rois_cortical}, "
            f"subcortical={self.n_rois_subcortical}, "
            f"total={self.n_rois_total})"
        )


def _make_masker(labels_img) -> NiftiLabelsMasker:
    """
    Build a NiftiLabelsMasker with project-standard settings.

    Centralises NiftiLabelsMasker configuration so all maskers in the
    pipeline are consistent: standardize=True, no detrend, no filtering,
    resampling_target=None (atlas and BOLD share MNI152NLin6Asym 2mm space).

    Args:
        labels_img : Atlas image (path string or Nifti1Image).

    Returns:
        Configured NiftiLabelsMasker (not yet fitted).
    """
    return NiftiLabelsMasker(
        labels_img=labels_img,
        standardize="zscore_sample",
        detrend=False,
        low_pass=None,
        high_pass=None,
        t_r=None,
        resampling_target=None,
        memory=None,
        verbose=0,
    )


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
    hcp_registry — no hardcoded dataset knowledge in this function.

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

    # Fallback: try patterns from other registered datasets
    # (handles mixed HCP release versions)
    if not matches:
        for other in (k for k in REGISTRY if k != dataset):
            fallback = REGISTRY[other].nifti_pattern
            matches  = sorted(condition_dir.glob(fallback))
            if matches:
                logger.warning(
                    "Primary pattern '%s' not found; fell back to '%s' "
                    "(from dataset '%s').",
                    cfg.nifti_pattern, fallback, other,
                )
                break

    if not matches:
        raise FileNotFoundError(
            f"No cleaned NIfTI found in: {condition_dir}\n"
            f"Tried pattern: '{cfg.nifti_pattern}'"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous: {len(matches)} matches in {condition_dir}: "
            + ", ".join(m.name for m in matches)
        )
    return matches[0]


def build_estimator(args: argparse.Namespace) -> FunctionalConnectivity:
    """Construct a FunctionalConnectivity estimator from parsed CLI args."""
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


def build_atlas(
    mode: str = "cortical",
    n_rois: int = 100,
    yeo_networks: int = 17,
    atlas_img: Path | None = None,
) -> AtlasConfig:
    """
    Build the atlas configuration for timeseries extraction.

    Two modes are supported:

    cortical (default):
        Schaefer 2018 fetched via nilearn. atlas_img is ignored.
        n_rois_subcortical = 0.

    cortico-subcortical ('merged' accepted as the former name):
        Combined Schaefer 2018 + Melbourne Subcortical Scale I NIfTI
        (Tian et al. 2020, Nature Neuroscience). Single masker, single
        extraction call — no runtime concatenation.
        atlas_img must point to the combined NIfTI in HCP BOLD space
        (MNI152NLin6Asym 2mm, verified externally).
        n_rois_subcortical is auto-detected by extract_timeseries().

    Args:
        mode         : 'cortical' | 'cortico-subcortical'.
        n_rois       : Schaefer cortical parcel count (100-1000).
                       For the cortico-subcortical atlas this sets n_rois_cortical in the
                       returned config; n_rois_subcortical is auto-detected.
        yeo_networks : Yeo network parcellation (7 or 17).
                       Used for cortical mode only.
        atlas_img    : Path to the combined NIfTI. Required for cortico-subcortical.
                       Ignored for cortical mode.

    Returns:
        AtlasConfig ready to pass to extract_timeseries().

    Raises:
        ValueError       : Invalid mode or missing atlas_img.
        FileNotFoundError: atlas_img path does not exist.
    """
    mode = atlas_mode(mode)
    if mode == "cortico-subcortical" and atlas_img is None:
        raise ValueError(
            "--atlas cortico-subcortical requires --atlas-img <path>.\n"
            "Download from: https://github.com/yetianmed/subcortex\n"
            "File: Group-Parcellation/3T/Cortex-Subcortex/MNIvolumetric/"
            "Schaefer2018_100Parcels_7Networks_order_"
            "Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz"
        )
    if atlas_img is not None and not atlas_img.is_file():
        raise FileNotFoundError(
            f"Atlas NIfTI not found: {atlas_img}"
        )

    if mode == "cortical":
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            schaefer = datasets.fetch_atlas_schaefer_2018(
                n_rois=n_rois, yeo_networks=yeo_networks, resolution_mm=2,
            )
        logger.info(
            "Atlas: Schaefer %d ROIs, %d Yeo networks (cortical only).",
            n_rois, yeo_networks,
        )
        return AtlasConfig(
            mode="cortical",
            masker=_make_masker(schaefer.maps),
            n_rois_cortical=n_rois,
        )

    # cortico-subcortical — single combined NIfTI, one masker
    logger.info(
        "Atlas: cortico-subcortical, Schaefer %d + Melbourne Scale I — %s.",
        n_rois, atlas_img.name,
    )
    return AtlasConfig(
        mode="cortico-subcortical",
        masker=_make_masker(str(atlas_img)),
        n_rois_cortical=n_rois,
        # n_rois_subcortical auto-detected by extract_timeseries()
    )


def extract_timeseries(
    fmri_path: Path,
    atlas: AtlasConfig,
) -> np.ndarray:
    """
    Extract parcellated timeseries from a preprocessed fMRI NIfTI.

    For the cortico-subcortical atlas, atlas.n_rois_subcortical is updated in-place from
    the extracted shape once the true parcel count is known.

    Args:
        fmri_path : Path to the preprocessed fMRI NIfTI.
        atlas     : AtlasConfig produced by build_atlas().

    Returns:
        timeseries : (T, n_rois_total) float array.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ts = atlas.masker.fit_transform(str(fmri_path))
    for w in caught:
        logger.warning("[nilearn] %s", str(w.message))

    if atlas.mode == "cortico-subcortical":
        atlas.n_rois_subcortical = ts.shape[1] - atlas.n_rois_cortical

    logger.info("Timeseries shape: %s  (%s)", ts.shape, atlas)
    return ts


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
        help="Subject ID (YA: '123456', Aging: 'HCA######').",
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
        help="Schaefer cortical parcel count. Default: 100.",
    )
    parser.add_argument(
        "--yeo-networks", type=int, default=17, dest="yeo_networks",
        choices=[7, 17],
        help="Yeo network parcellation. Default: 17.",
    )
    parser.add_argument(
        "--atlas", default="cortical", type=atlas_mode, metavar="{cortical,cortico-subcortical}",
        help=(
            "Atlas. "
            "'cortical' — Schaefer 100 only (default). "
            "'cortico-subcortical' — Schaefer 100 + Melbourne Scale I "
            "(116 ROIs) via --atlas-img ('merged' accepted as the former name)."
        ),
    )
    parser.add_argument(
        "--atlas-img", type=Path, default=None, dest="atlas_img",
        metavar="FILE",
        help=(
            "Path to the combined atlas NIfTI (MNI152NLin6Asym 2mm). "
            "Required when --atlas cortico-subcortical. Ignored for --atlas cortical."
        ),
    )
    parser.add_argument(
        "-g", "--gradient", action="store_true",
        help="Also save the temporal gradient of FC matrices.",
    )
    parser.add_argument(
        "--task-regression", default="none", choices=TASK_REG_METHODS,
        dest="task_regression",
        help=(
            "Regress task-evoked responses from the ROI time series before "
            "FC: 'fir' (finite impulse response, no HRF assumption) or "
            "'canonical' (SPM HRF + derivative). Default: none. Outputs get "
            "the suffix _taskreg-<method>; resting state is left unchanged."
        ),
    )
    parser.add_argument(
        "--ev-dir", default=None, dest="ev_dir", metavar="DIR",
        help=(
            "EV directory (FSL 3-column files). May contain {subject} and "
            "{condition}. Default: <fMRI dir>/EVs (HCP-YA layout)."
        ),
    )
    parser.add_argument(
        "--ev-files", nargs="+", default=None, dest="ev_files", metavar="FILE",
        help="EV file names to use. Default: block-level EVs from hcp_registry.",
    )
    parser.add_argument(
        "--fir-seconds", type=float, default=20.0, dest="fir_seconds",
        help="FIR window length in seconds (lags 0..ceil(s/TR)). Default: 20.",
    )
    parser.add_argument(
        "--tr", type=float, default=None,
        help="Repetition time in seconds. Default: from hcp_registry.",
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
        "--version", action="version", version=f"%(prog)s {__version__}",
    )

    args = parser.parse_args()
    cfg  = get_dataset_cfg(args.dataset)

    if args.list_conditions:
        print(f"\nValid conditions for --dataset {args.dataset} ({cfg.name}):")
        for c in cfg.conditions:
            print(f"  {c:<35} → {cfg.labels.get(c, c)}")
        sys.exit(0)

    if args.condition is None:
        args.condition = cfg.default_condition
    if args.condition not in cfg.conditions:
        parser.error(
            f"Condition '{args.condition}' is not valid for "
            f"--dataset {args.dataset} ({cfg.name}).\n"
            f"Run with --list-conditions to see valid options."
        )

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
    if args.atlas == "cortico-subcortical" and args.atlas_img is None:
        parser.error("--atlas cortico-subcortical requires --atlas-img <path>.")

    args.output.mkdir(parents=True, exist_ok=True)
    return args


def _process_runs(
    runs: list[np.ndarray],
    estimator: FunctionalConnectivity,
    output_dir: Path,
    subject: str,
    cond_label: str,
    save_gradient: bool,
    overwrite: bool,
    stem_suffix: str = "",
) -> tuple[int, int, list[dict]]:
    """
    Compute and save FC matrices for all runs of a single condition.

    Args:
        runs          : List of (T, n_rois) timeseries arrays, one per run.
        estimator     : Configured FunctionalConnectivity instance.
        output_dir    : Directory for .npy outputs.
        subject       : Subject ID (used in output filenames).
        cond_label    : Condition label (used in output filenames).
        save_gradient : Whether to save the temporal gradient alongside FC.
        overwrite     : If False, skip runs whose output files already exist.
        stem_suffix   : Appended to output file stems (e.g. "_taskreg-fir").

    Returns:
        (saved, skipped, run_warnings)
    """
    saved, skipped, run_warnings = 0, 0, []
    n_runs = len(runs)

    for i, run_data in enumerate(runs, start=1):
        stem      = (
            f"{subject}_{cond_label}_run{i}"
            f"_{estimator.metric_name}_{estimator.mode}{stem_suffix}"
        )
        path_fc   = output_dir / f"{stem}.npy"
        path_grad = output_dir / f"{stem}_grad.npy"

        if (path_fc.exists()
                and (not save_gradient or path_grad.exists())
                and not overwrite):
            logger.info(
                "[Run %d/%d] Skipping — exists: %s", i, n_runs, path_fc.name
            )
            skipped += 1
            continue

        logger.info("[Run %d/%d] Computing FC …", i, n_runs)
        result   = estimator.compute(run_data)
        fc, grad = (result, None) if estimator.mode == "static" else result

        logger.info("[Run %d/%d] FC shape   : %s", i, n_runs, fc.shape)
        if grad is not None:
            logger.info("[Run %d/%d] Grad shape : %s", i, n_runs, grad.shape)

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

        if save_gradient and grad is not None:
            np.save(path_grad, grad)
            logger.info("[Run %d/%d] Saved: %s", i, n_runs, path_grad.name)

    return saved, skipped, run_warnings


def _resolve_task_regression(args, cfg, cond_label: str, fmri_path: Path):
    """
    Settings for optional task regression of one condition, or None if off.
    Resting state (no task events) is passed through unchanged.
    """
    if args.task_regression == "none":
        return None
    plan = {"method": args.task_regression, "applied": False}
    if cond_label == "rest":
        plan["reason"] = "resting state: no task events"
        return plan

    ev_files = args.ev_files or list(cfg.task_evs.get(cond_label, ()))
    if not ev_files:
        raise ValueError(
            f"No default EVs for '{cond_label}' in {cfg.name}: "
            "pass --ev-files (and --ev-dir)."
        )
    if args.ev_dir:
        ev_dir = Path(args.ev_dir.format(subject=args.subject,
                                         condition=args.condition))
    else:
        ev_dir = fmri_path.parent / "EVs"
    missing = [f for f in ev_files if not (ev_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"EV files not found in {ev_dir}: {missing}")

    plan.update(applied=True, ev_dir=ev_dir, ev_files=ev_files,
                tr=args.tr or cfg.tr, fir_seconds=args.fir_seconds)
    return plan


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
    task_reg   = _resolve_task_regression(args, cfg, cond_label, fmri_path)
    stem_sfx   = f"_taskreg-{args.task_regression}" if task_reg else ""
    if task_reg:
        logger.info("Task reg. : %s%s", task_reg["method"],
                    "" if task_reg["applied"] else f" (skipped: {task_reg['reason']})")
        if task_reg["applied"]:
            logger.info("EVs       : %s in %s", task_reg["ev_files"], task_reg["ev_dir"])

    # Dry-run: validate inputs and print plan, then exit
    if args.dry_run:
        logger.info("[DRY-RUN] Dataset    : %s", cfg.name)
        logger.info("[DRY-RUN] fMRI file  : %s", fmri_path)
        logger.info("[DRY-RUN] Output dir : %s", args.output)
        logger.info("[DRY-RUN] Mode       : %s", args.mode)
        logger.info("[DRY-RUN] Metric     : %s", args.metric)
        logger.info("[DRY-RUN] Atlas      : %s", args.atlas)
        if args.atlas_img:
            logger.info("[DRY-RUN] Atlas img  : %s", args.atlas_img)
        logger.info(
            "[DRY-RUN] Runs x TRs : ? x %d (timeseries not loaded)",
            args.time,
        )
        logger.info("[DRY-RUN] Exiting — no files written.")
        return

    # Build atlas, extract timeseries, split into runs
    atlas      = build_atlas(
        args.atlas, args.n_rois, args.yeo_networks, args.atlas_img
    )
    timeseries = extract_timeseries(fmri_path, atlas)

    total_tp   = timeseries.shape[0]
    remainder  = total_tp % args.time
    if remainder:
        logger.warning(
            "Total TPs (%d) not divisible by run length (%d); "
            "last %d TR(s) dropped.", total_tp, args.time, remainder,
        )
    n_runs = total_tp // args.time
    if n_runs == 0:
        raise ValueError(
            f"Insufficient timepoints: {total_tp} < run length {args.time}."
        )
    logger.info("Processing %d run(s) x %d TRs.", n_runs, args.time)
    runs = np.array_split(timeseries[: n_runs * args.time], n_runs, axis=0)

    # Optional task regression (EV times are relative to the start of a
    # single task run, so exactly one run per file is required)
    task_reg_info = None
    if task_reg and task_reg["applied"]:
        if n_runs != 1:
            raise ValueError(
                f"Task regression expects one run per file, found {n_runs}."
            )
        runs[0], task_reg_info = regress_run(
            runs[0], task_reg["ev_dir"], task_reg["ev_files"],
            tr=task_reg["tr"], method=task_reg["method"],
            fir_seconds=task_reg["fir_seconds"],
        )
        task_reg_info["applied"] = True
    elif task_reg:
        task_reg_info = {k: v for k, v in task_reg.items()}

    # Compute and save FC matrices
    saved, skipped, run_warnings = _process_runs(
        runs, estimator, args.output,
        args.subject, cond_label,
        save_gradient=args.gradient,
        overwrite=args.overwrite,
        stem_suffix=stem_sfx,
    )

    # Summary report
    elapsed     = time.perf_counter() - t_start
    report_path = args.output / f"{args.subject}_{cond_label}{stem_sfx}_dfc_summary.json"
    report_path.write_text(json.dumps({
        "version":            __version__,
        "dataset":            args.dataset,
        "subject":            args.subject,
        "condition":          args.condition,
        "fmri_file":          str(fmri_path),
        "mode":               args.mode,
        "metric":             estimator.metric_name,
        "atlas":              atlas.mode,
        "n_rois_cortical":    atlas.n_rois_cortical,
        "n_rois_subcortical": atlas.n_rois_subcortical,
        "n_rois_total":       atlas.n_rois_total,
        "atlas_img":          str(args.atlas_img) if args.atlas_img else None,
        "n_runs":             n_runs,
        "task_regression":    task_reg_info,
        "runs_saved":         saved,
        "runs_skipped":       skipped,
        "warnings":           run_warnings,
        "elapsed_s":          round(elapsed, 2),
    }, indent=2))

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