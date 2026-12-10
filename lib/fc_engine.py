#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_engine.py — Functional Connectivity Engine

General-purpose module for computing static and dynamic functional
connectivity (FC / dFC) from fMRI timeseries data.

Modes:
    static        — One matrix over the full timeseries → (n_rois, n_rois).
                    Implemented as a special case of dynamic (window = T).
    dynamic       — Sliding-window dFC → (n_windows, n_rois, n_rois)
                    + gradient. Supports optional Hanning or Gaussian taper.
    cofluctuation — Event-Driven FC (EDFC): per-TR outer product of z-scored
                    BOLD → (n_timepoints, n_rois, n_rois) + gradient.
                    No window length hyperparameter; maximum temporal
                    resolution.

Supported metrics (static / dynamic modes):
    PC          — Pearson Correlation
    tangent     — Tangent Space parametrisation
    partial     — Partial Correlation
    covariance  — Sample Covariance

Author: Behnam Kazemivash
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__     = ["FunctionalConnectivity"]

from abc import ABC, abstractmethod
from typing import Literal, Optional, Tuple, Union
import logging
import numpy as np
import numpy.typing as npt
from scipy.linalg import sqrtm, logm, expm, inv
from scipy.signal.windows import gaussian as gaussian_window


logger = logging.getLogger(__name__)
Mode       = Literal["static", "dynamic", "cofluctuation"]
Metric     = Literal["PC", "tangent", "partial", "covariance"]
Taper      = Literal["hanning", "gaussian"]
FloatArray = npt.NDArray[np.float64]
FCMatrix   = FloatArray   # (n_rois, n_rois) or (n_frames, n_rois, n_rois)


class _ConnectivityMetric(ABC):
    @abstractmethod
    def compute(self, windows: FloatArray) -> FloatArray:
        """(n_windows, window_size, n_rois) → (n_windows, n_rois, n_rois)"""

    @property
    @abstractmethod
    def name(self) -> str: ...


class _PearsonCorrelation(_ConnectivityMetric):
    def compute(self, windows: FloatArray) -> FloatArray:
        return np.stack([np.corrcoef(w.T) for w in windows])

    @property
    def name(self) -> str:
        return "PC"


class _Covariance(_ConnectivityMetric):
    def compute(self, windows: FloatArray) -> FloatArray:
        return np.stack([np.cov(w.T) for w in windows])

    @property
    def name(self) -> str:
        return "covariance"


class _PartialCorrelation(_ConnectivityMetric):
    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge

    def _pcorr(self, data: FloatArray) -> FloatArray:
        precision = inv(
            np.cov(data.T) + self.ridge * np.eye(data.shape[1])
        )
        d    = np.maximum(np.sqrt(np.abs(np.diag(precision))), 1e-10)
        pcor = -precision / np.outer(d, d)
        np.fill_diagonal(pcor, 1.0)
        return pcor

    def compute(self, windows: FloatArray) -> FloatArray:
        return np.stack([self._pcorr(w) for w in windows])

    @property
    def name(self) -> str:
        return "partial"


class _TangentSpace(_ConnectivityMetric):
    """
    Tangent space parametrisation of covariance matrices.

    Each covariance C_i is mapped to the tangent space at the geometric
    (Frechet) mean M:  T_i = logm(M^{-1/2} @ C_i @ M^{-1/2}).
    Geometric mean approximated iteratively (max 30 steps).
    """

    def compute(self, windows: FloatArray) -> FloatArray:
        covs       = np.stack([np.cov(w.T) for w in windows])
        M_inv_sqrt = inv(sqrtm(self._geometric_mean(covs))).real
        return np.stack(
            [logm(M_inv_sqrt @ C @ M_inv_sqrt).real for C in covs]
        )

    @staticmethod
    def _geometric_mean(
        covs: FloatArray, n_iter: int = 30, tol: float = 1e-7
    ) -> FloatArray:
        M = M_new = covs.mean(axis=0)
        for _ in range(n_iter):
            M_inv_sqrt = inv(sqrtm(M)).real
            M_sqrt     = sqrtm(M).real
            mean_log   = np.mean(
                [logm(M_inv_sqrt @ C @ M_inv_sqrt).real for C in covs],
                axis=0,
            )
            M_new = (M_sqrt @ expm(mean_log) @ M_sqrt).real
            if np.linalg.norm(M_new - M) < tol:
                return M_new
            M = M_new
        logger.warning(
            "Tangent space geometric mean did not converge in %d iterations"
            " (final norm: %.2e). Result may be inaccurate.",
            n_iter,
            np.linalg.norm(M_new - M),
        )
        return M

    @property
    def name(self) -> str:
        return "tangent"


_METRIC_REGISTRY: dict[str, _ConnectivityMetric] = {
    "PC":         _PearsonCorrelation(),
    "tangent":    _TangentSpace(),
    "partial":    _PartialCorrelation(),
    "covariance": _Covariance(),
}


class FunctionalConnectivity:
    """
    General-purpose functional connectivity estimator.

    Modes:
        static        — One (n_rois, n_rois) matrix over the full timeseries.
        dynamic       — Sliding-window dFC: (n_windows, n_rois, n_rois).
                        Optional Hanning or Gaussian taper per window.
        cofluctuation — Per-TR EDFC: (n_timepoints, n_rois, n_rois).

    Dynamic and cofluctuation modes return a (fc, gradient) tuple where the
    gradient is the temporal finite difference along the first axis.

    Args:
        mode           : 'static', 'dynamic', or 'cofluctuation'.
        metric         : 'PC', 'tangent', 'partial', or 'covariance'.
                         Ignored in cofluctuation mode.
        window_size    : Window length in TRs. Dynamic mode only.
        stride         : Step between consecutive windows. Default: 1.
        taper          : Optional taper: 'hanning' or 'gaussian'.
                         Dynamic mode only. Default: None.
        gaussian_sigma : Gaussian taper width as a fraction of window_size.
                         Default: 0.5.
        ridge          : Ridge regularisation for partial correlation.
                         Default: 1e-3. Ignored for other metrics.
    """

    def __init__(
        self,
        mode: Mode = "dynamic",
        metric: Union[Metric, _ConnectivityMetric] = "PC",
        window_size: int = 30,
        stride: int = 1,
        taper: Optional[Taper] = None,
        gaussian_sigma: float = 0.5,
        ridge: float = 1e-3,
    ) -> None:
        if mode not in ("static", "dynamic", "cofluctuation"):
            raise ValueError(
                f"mode must be 'static', 'dynamic', or 'cofluctuation',"
                f" got '{mode}'."
            )
        if stride <= 0:
            raise ValueError(f"stride must be > 0, got {stride}.")
        if mode == "dynamic" and window_size <= 0:
            raise ValueError(
                f"window_size must be > 0, got {window_size}."
            )
        if taper is not None and taper not in ("hanning", "gaussian"):
            raise ValueError(
                f"taper must be 'hanning', 'gaussian', or None,"
                f" got '{taper}'."
            )
        if not (0 < gaussian_sigma <= 1):
            raise ValueError(
                f"gaussian_sigma must be in (0, 1], got {gaussian_sigma}."
            )
        if taper is not None and mode != "dynamic":
            raise ValueError(
                "taper is only applicable in 'dynamic' mode."
            )
        if ridge <= 0:
            raise ValueError(f"ridge must be > 0, got {ridge}.")

        self.mode           = mode
        self.window_size    = window_size
        self.stride         = stride
        self.taper          = taper
        self.gaussian_sigma = gaussian_sigma
        self.ridge          = ridge

        if isinstance(metric, _ConnectivityMetric):
            self._metric = metric
        elif metric == "partial":
            self._metric = _PartialCorrelation(ridge=ridge)
        elif metric in _METRIC_REGISTRY:
            self._metric = _METRIC_REGISTRY[metric]
        else:
            raise ValueError(
                f"Unknown metric '{metric}'."
                f" Choose from: {list(_METRIC_REGISTRY.keys())}."
            )

    @property
    def metric_name(self) -> str:
        return self._metric.name

    @property
    def is_dynamic(self) -> bool:
        return self.mode == "dynamic"

    def _effective_window(self, n_timepoints: int) -> Tuple[int, int]:
        return (
            (n_timepoints, n_timepoints) if self.mode == "static"
            else (self.window_size, self.stride)
        )

    def get_n_windows(self, n_timepoints: int) -> int:
        """Number of windows / frames for a given timeseries length.

        Raises:
            NotImplementedError: In static mode, where a single matrix
                covers the full timeseries and the concept of multiple
                windows does not apply.
        """
        if self.mode == "static":
            raise NotImplementedError(
                "get_n_windows is not defined for static mode."
                " A single matrix covers the full timeseries."
            )
        if self.mode == "cofluctuation":
            return n_timepoints
        w, s = self._effective_window(n_timepoints)
        return max(0, (n_timepoints - w) // s + 1)

    def get_window_indices(self, n_timepoints: int) -> list[Tuple[int, int]]:
        """List of (start, end) index pairs for every sliding window.

        Raises:
            NotImplementedError: In static or cofluctuation mode, where
                the concept of a sliding window does not apply.
        """
        if self.mode == "static":
            raise NotImplementedError(
                "get_window_indices is not defined for static mode."
                " A single matrix covers the full timeseries."
            )
        if self.mode == "cofluctuation":
            raise NotImplementedError(
                "get_window_indices is not defined for cofluctuation mode."
                " Each TR is its own frame;"
                " use range(n_timepoints) instead."
            )
        w, s = self._effective_window(n_timepoints)
        return [
            (i * s, i * s + w)
            for i in range(self.get_n_windows(n_timepoints))
        ]

    def _build_taper(self, window_size: int) -> FloatArray:
        """
        Scale-preserving 1-D taper (mean = 1).

        Hanning  — tapers to 0 at both edges; strong spectral leakage
                   suppression.
        Gaussian — bell curve; gaussian_sigma controls fall-off as a
                   fraction of window_size.
        """
        w = (
            np.hanning(window_size) if self.taper == "hanning"
            else gaussian_window(
                window_size, std=self.gaussian_sigma * window_size
            )
        )
        if w.sum() < 1e-10:
            raise ValueError(
                "Taper weights sum to near-zero."
                " Increase gaussian_sigma or use a wider window."
            )
        return w / w.mean()

    def compute(
        self, timeseries: FloatArray
    ) -> Union[FCMatrix, Tuple[FCMatrix, FCMatrix]]:
        """
        Compute FC / dFC / EDFC from a timeseries.

        Args:
            timeseries : (n_timepoints, n_rois) float array.

        Returns:
            static        → (n_rois, n_rois)
            dynamic       → Tuple[ (n_windows,   n_rois, n_rois),
                                   (n_windows-1, n_rois, n_rois) ]
            cofluctuation → Tuple[ (n_timepoints,   n_rois, n_rois),
                                   (n_timepoints-1, n_rois, n_rois) ]
        """
        if timeseries.ndim != 2:
            raise ValueError(
                f"timeseries must be 2-D (n_timepoints, n_rois),"
                f" got shape {timeseries.shape}."
            )
        if self.mode == "dynamic" and timeseries.shape[0] < self.window_size:
            raise ValueError(
                f"timeseries length ({timeseries.shape[0]})"
                f" < window_size ({self.window_size})."
            )

        timeseries = np.asarray(timeseries, dtype=np.float64)

        if self.mode == "cofluctuation":
            mu  = timeseries.mean(0)
            std = timeseries.std(0, ddof=1) + 1e-10  # ddof=1 for consistency
            z   = (timeseries - mu) / std
            fc  = z[:, :, None] * z[:, None, :]    # (T, n_rois, n_rois)
            return fc, np.diff(fc, axis=0)

        T = timeseries.shape[0]
        indices = (
            [(0, T)] if self.mode == "static"
            else self.get_window_indices(T)
        )
        windows = np.stack([timeseries[s:e] for s, e in indices])
        if self.taper is not None:
            taper   = self._build_taper(windows.shape[1])
            windows = windows * taper[None, :, None]

        matrices = self._metric.compute(windows)
        return (
            matrices[0] if self.mode == "static"
            else (matrices, np.diff(matrices, axis=0))
        )

    def __repr__(self) -> str:
        if self.mode == "static":
            return (
                f"FunctionalConnectivity("
                f"mode='static', metric='{self.metric_name}')"
            )
        if self.mode == "cofluctuation":
            return "FunctionalConnectivity(mode='cofluctuation')"
        taper_str = f", taper='{self.taper}'" if self.taper else ""
        if self.taper == "gaussian":
            taper_str += f", gaussian_sigma={self.gaussian_sigma}"
        ridge_str = (
            f", ridge={self.ridge}"
            if self.metric_name == "partial" else ""
        )
        return (
            f"FunctionalConnectivity(mode='dynamic',"
            f" metric='{self.metric_name}',"
            f" window_size={self.window_size},"
            f" stride={self.stride}"
            f"{taper_str}{ridge_str})"
        )


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print(" 🚨 Smoke test on fc engine.\n")
    rng  = np.random.default_rng(42)
    ts   = rng.standard_normal((200, 100))
    W, S = 30, 1
    EW   = (200 - W) // S + 1

    def _fc(mode, **kw):
        return FunctionalConnectivity(
            mode=mode, metric="PC", window_size=W, stride=S, **kw
        )

    FC   = FunctionalConnectivity
    cofl = FC(mode="cofluctuation")

    try:
        FC(mode="cofluctuation").get_window_indices(200)
        _cofl_guard = False
    except NotImplementedError:
        _cofl_guard = True

    try:
        FC(mode="static").get_n_windows(200)
        _static_n_guard = False
    except NotImplementedError:
        _static_n_guard = True

    try:
        FC(mode="static").get_window_indices(200)
        _static_idx_guard = False
    except NotImplementedError:
        _static_idx_guard = True

    tests = [
        ("static shape",
         lambda: _fc("static").compute(ts).shape == (100, 100)),
        ("dynamic dfc shape",
         lambda: _fc("dynamic").compute(ts)[0].shape == (EW, 100, 100)),
        ("dynamic grad shape",
         lambda: _fc("dynamic").compute(ts)[1].shape == (EW - 1, 100, 100)),
        ("hanning differs from rectangular",
         lambda: not np.allclose(
             _fc("dynamic").compute(ts)[0],
             _fc("dynamic", taper="hanning").compute(ts)[0])),
        ("gaussian differs from hanning",
         lambda: not np.allclose(
             _fc("dynamic", taper="hanning").compute(ts)[0],
             _fc("dynamic", taper="gaussian").compute(ts)[0])),
        ("cofluctuation shape",
         lambda: cofl.compute(ts)[0].shape == (200, 100, 100)),
        ("cofluctuation symmetric",
         lambda: np.allclose(
             cofl.compute(ts)[0],
             cofl.compute(ts)[0].transpose(0, 2, 1))),
        ("no NaN (all modes)",
         lambda: not any(
             np.isnan(
                 FC(mode=m, metric="PC", window_size=W, stride=S)
                 .compute(ts) if m == "static" else
                 FC(mode=m, metric="PC", window_size=W, stride=S)
                 .compute(ts)[0]
             ).any()
             for m in ("static", "dynamic", "cofluctuation"))),
        ("partial ridge exposed",
         lambda: FC(
             mode="dynamic", metric="partial",
             window_size=W, stride=S, ridge=1e-2,
         ).compute(ts)[0].shape == (EW, 100, 100)),
        ("get_window_indices cofluctuation raises NotImplementedError",
         lambda: _cofl_guard),
        ("get_n_windows static raises NotImplementedError",
         lambda: _static_n_guard),
        ("get_window_indices static raises NotImplementedError",
         lambda: _static_idx_guard),
        ("ddof=1 consistency",
         lambda: np.isfinite(
             cofl.compute(rng.standard_normal((50, 10)))[0]
         ).all()),
    ]

    logging.info("\n🔔 fc_engine test | 200 TRs x 100 ROIs\n")
    passed = 0
    for label, fn in tests:
        try:    ok = fn()
        except Exception as ex: ok = False; label += f"  ({ex})"
        logging.info(f"  {'✅' if ok else '❌'} {label}")
        passed += ok

    logging.info(
        f"\n{'🎉' if passed == len(tests) else '🚨 '}"
        f" {passed}/{len(tests)} passed\n"
    )
    sys.exit(0 if passed == len(tests) else 1)