"""FunctionalConnectivity: shapes, tapers, symmetry and guards of every mode."""
import numpy as np
import pytest

from lib.fc_engine import FunctionalConnectivity as FC

T, N, W, S = 200, 100, 30, 1
EW = (T - W) // S + 1                       # number of sliding windows


@pytest.fixture(scope="module")
def ts():
    return np.random.default_rng(42).standard_normal((T, N))


def dyn(**kw):
    return FC(mode="dynamic", metric="PC", window_size=W, stride=S, **kw)


def test_static_shape(ts):
    assert FC(mode="static", metric="PC", window_size=W, stride=S).compute(ts).shape == (N, N)


def test_dynamic_shapes(ts):
    dfc, grad = dyn().compute(ts)
    assert dfc.shape == (EW, N, N)
    assert grad.shape == (EW - 1, N, N)


def test_tapers_differ(ts):
    rect, hann, gauss = (dyn(**kw).compute(ts)[0]
                         for kw in ({}, {"taper": "hanning"}, {"taper": "gaussian"}))
    assert not np.allclose(rect, hann)
    assert not np.allclose(hann, gauss)


def test_cofluctuation_shape_and_symmetry(ts):
    c = FC(mode="cofluctuation").compute(ts)[0]
    assert c.shape == (T, N, N)
    assert np.allclose(c, c.transpose(0, 2, 1))


@pytest.mark.parametrize("mode", ["static", "dynamic", "cofluctuation"])
def test_no_nan(ts, mode):
    out = FC(mode=mode, metric="PC", window_size=W, stride=S).compute(ts)
    assert not np.isnan(out if mode == "static" else out[0]).any()


def test_partial_ridge(ts):
    fc = FC(mode="dynamic", metric="partial", window_size=W, stride=S, ridge=1e-2)
    assert fc.compute(ts)[0].shape == (EW, N, N)


@pytest.mark.parametrize("mode, method", [
    ("cofluctuation", "get_window_indices"),
    ("static", "get_n_windows"),
    ("static", "get_window_indices"),
])
def test_window_guards(mode, method):
    with pytest.raises(NotImplementedError):
        getattr(FC(mode=mode), method)(T)


def test_cofluctuation_finite_short_run():
    x = np.random.default_rng(0).standard_normal((50, 10))
    assert np.isfinite(FC(mode="cofluctuation").compute(x)[0]).all()
