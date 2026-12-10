import numpy as np
import pytest

from lib.hcp_registry import REGISTRY
from lib.task_regression import build_design, load_events, regress_out, regress_run

TR, T = 0.72, 300


def _write_evs(tmp_path):
    """Two alternating 20 s block conditions, FSL 3-column format."""
    (tmp_path / "a.txt").write_text("10 20 1\n70 20 1\n130 20 1\n")
    (tmp_path / "b.txt").write_text("40 20\n100 20\n160 20\n")      # no amplitude column
    return ["a.txt", "b.txt"]


def test_load_events(tmp_path):
    ev = load_events(tmp_path, _write_evs(tmp_path))
    assert len(ev) == 6
    assert set(ev.trial_type) == {"a", "b"}
    assert (ev.modulation == 1).all()
    with pytest.raises(FileNotFoundError):
        load_events(tmp_path, ["missing.txt"])


def test_design_shapes(tmp_path):
    ev = load_events(tmp_path, _write_evs(tmp_path))
    X_fir = build_design(ev, T, TR, "fir", fir_seconds=20)
    X_can = build_design(ev, T, TR, "canonical")
    assert X_fir.shape[0] == T and X_can.shape[0] == T
    assert X_fir.shape[1] > X_can.shape[1]
    with pytest.raises(ValueError):                    # more regressors than scans
        build_design(ev, 40, TR, "fir", fir_seconds=60)


def test_regression_removes_evoked_coactivation(tmp_path):
    """
    Two regions sharing only a block-locked evoked response: their correlation
    is inflated by the shared response and drops to ~0 after regression.
    """
    rng = np.random.default_rng(0)
    ev  = load_events(tmp_path, _write_evs(tmp_path))
    X   = build_design(ev, T, TR, "canonical")
    evoked = X[:, :2] @ np.array([3.0, -2.0])          # shared stimulus-locked signal
    ts = np.column_stack([evoked + rng.normal(size=T),
                          evoked + rng.normal(size=T)])
    r_before = np.corrcoef(ts.T)[0, 1]

    resid, r2 = regress_out(ts, X)
    r_after = np.corrcoef(resid.T)[0, 1]
    assert r_before > 0.5 and abs(r_after) < 0.15
    assert (r2 > 0.3).all()
    assert np.allclose(resid.mean(0), 0, atol=1e-8) and np.allclose(resid.std(0, ddof=1), 1)


def test_regress_run_summary(tmp_path):
    ts = np.random.default_rng(1).normal(size=(T, 5))
    resid, info = regress_run(ts, tmp_path, _write_evs(tmp_path), TR, "fir", 20)
    assert resid.shape == ts.shape
    assert info["n_events"] == 6 and info["n_regressors"] > 0 and info["method"] == "fir"


def test_registry_default_evs():
    ya = REGISTRY["ya"].task_evs
    assert set(ya) == {"emotion", "gambling", "language", "motor",
                       "relational", "social", "wm"}
    assert all(f.endswith(".txt") for files in ya.values() for f in files)
    assert REGISTRY["aging"].task_evs == {}
