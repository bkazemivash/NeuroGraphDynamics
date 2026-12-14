#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task Regression for dFC (optional)
==================================
Removes task-evoked responses from parcellated BOLD time series before
functional connectivity is computed, so that connectivity estimates are not
inflated by co-activation locked to the stimulus schedule.

Usage (from lib/dfc_pipeline.py):
    events = load_events(ev_dir, ev_files)
    X      = build_design(events, n_scans=T, tr=0.72, method="fir")
    Y_res, r2 = regress_out(Y, X)

Author: Behnam Kazemivash
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

METHODS = ("none", "fir", "canonical")


def load_events(ev_dir: Path, ev_files: Iterable[str]) -> pd.DataFrame:
    """
    Read FSL 3-column EV files into one events table.

    Args:
        ev_dir:   Directory holding the EV files.
        ev_files: File names to use (trial_type = file stem).

    Returns:
        DataFrame with columns onset, duration, modulation, trial_type.

    Raises:
        FileNotFoundError: Directory or a listed EV file is missing.
        ValueError:        No events were found.
    """
    ev_dir = Path(ev_dir)
    if not ev_dir.is_dir():
        raise FileNotFoundError(f"EV directory not found: {ev_dir}")

    frames = []
    for name in ev_files:
        path = ev_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"EV file not found: {path}")
        if path.stat().st_size == 0:
            logger.warning("Empty EV file skipped: %s", path.name)
            continue
        arr = np.loadtxt(path, ndmin=2)
        if arr.shape[1] < 2:
            raise ValueError(f"{path}: expected onset, duration[, amplitude]")
        amp = arr[:, 2] if arr.shape[1] > 2 else np.ones(len(arr))
        frames.append(pd.DataFrame({
            "onset": arr[:, 0], "duration": arr[:, 1],
            "modulation": amp, "trial_type": path.stem,
        }))
    if not frames:
        raise ValueError(f"No events found in {ev_dir} for {list(ev_files)}")
    return pd.concat(frames, ignore_index=True)


def build_design(
    events: pd.DataFrame,
    n_scans: int,
    tr: float,
    method: str = "fir",
    fir_seconds: float = 20.0,
) -> np.ndarray:
    """
    Design matrix (n_scans x P) for the given events, including an intercept.

    Args:
        events:      Output of load_events().
        n_scans:     Number of volumes in the run.
        tr:          Repetition time in seconds.
        method:      'fir' | 'canonical'.
        fir_seconds: FIR window length (lags 0 .. ceil(fir_seconds / tr)).

    Returns:
        Design matrix as a float array.
    """
    from nilearn.glm.first_level import make_first_level_design_matrix

    if method not in ("fir", "canonical"):
        raise ValueError(f"method must be 'fir' or 'canonical', got '{method}'")

    frame_times = np.arange(n_scans) * tr
    if method == "fir":
        n_lags = int(np.ceil(fir_seconds / tr))
        n_reg = events["trial_type"].nunique() * (n_lags + 1) + 1
        if n_reg >= n_scans:
            raise ValueError(
                f"FIR design would have {n_reg} regressors for {n_scans} volumes; "
                "reduce the EV set or fir_seconds, or use method='canonical'."
            )
        dm = make_first_level_design_matrix(
            frame_times, events, hrf_model="fir",
            fir_delays=list(range(n_lags + 1)), drift_model=None,
        )
    else:
        dm = make_first_level_design_matrix(
            frame_times, events, hrf_model="spm + derivative", drift_model=None,
        )
    X = dm.to_numpy(dtype=float)
    # Drop all-zero columns (e.g. lags beyond the end of the run)
    X = X[:, np.abs(X).sum(axis=0) > 0]
    if X.shape[1] >= n_scans:
        raise ValueError(
            f"Design has {X.shape[1]} regressors for {n_scans} volumes; "
            "reduce the EV set or fir_seconds, or use method='canonical'."
        )
    if X.shape[1] > 0.5 * n_scans:
        logger.warning(
            "Design uses %d regressors for %d volumes (> 50%%); residual "
            "dFC will have reduced degrees of freedom.", X.shape[1], n_scans,
        )
    return X


def regress_out(
    ts: np.ndarray, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Residualize time series against a design matrix (intercept included).

    Args:
        ts:     (T, R) time series.
        design: (T, P) design matrix.

    Returns:
        residuals (T, R), z-scored per region; r2 (R,) variance explained.
    """
    if ts.shape[0] != design.shape[0]:
        raise ValueError(f"Length mismatch: ts {ts.shape[0]} vs design {design.shape[0]}")
    X = np.column_stack([design, np.ones(len(design))])
    beta, *_ = np.linalg.lstsq(X, ts, rcond=None)
    resid = ts - X @ beta
    var_y = ts.var(axis=0)
    r2    = 1.0 - resid.var(axis=0) / np.where(var_y > 0, var_y, 1.0)
    sd    = resid.std(axis=0, ddof=1)
    resid = (resid - resid.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return resid, r2


def regress_run(
    ts: np.ndarray,
    ev_dir: Path,
    ev_files: Iterable[str],
    tr: float,
    method: str = "fir",
    fir_seconds: float = 20.0,
) -> tuple[np.ndarray, dict]:
    """
    Load EVs, build the design, and residualize one run.

    Returns:
        residual time series and a summary dict for the run report.
    """
    ev_files = list(ev_files)
    events   = load_events(ev_dir, ev_files)
    design   = build_design(events, ts.shape[0], tr, method, fir_seconds)
    resid, r2 = regress_out(ts, design)
    info = {
        "method": method, "ev_dir": str(ev_dir), "ev_files": ev_files,
        "n_events": int(len(events)), "n_regressors": int(design.shape[1]),
        "n_scans": int(ts.shape[0]), "tr": tr,
        "fir_seconds": fir_seconds if method == "fir" else None,
        "r2_mean": float(r2.mean()), "r2_max": float(r2.max()),
        "r2_chance": float(design.shape[1] / (ts.shape[0] - 1)),
    }
    logger.info(
        "Task regression (%s): %d EVs, %d events, %d regressors / %d scans, "
        "mean R2 = %.3f (chance %.3f)", method, len(ev_files), info["n_events"],
        info["n_regressors"], info["n_scans"], info["r2_mean"], info["r2_chance"],
    )
    return resid, info
