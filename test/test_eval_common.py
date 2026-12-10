import sys

import numpy as np
import torch

from conftest import ROOT

sys.path.insert(0, f"{ROOT}/scripts")
from eval_common import (                                # noqa: E402
    ablate_conditions, cohort_predictions, permutation_pvalues, TimingShiftDataset,
)

COHORT_CLASSES = [list(range(8)), list(range(8, 12))]


def test_cohort_predictions_stay_in_cohort():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, 12)) * 5
    labels = np.array([0, 3, 7, 8, 10, 11])
    cohorts = np.array([0, 0, 0, 1, 1, 1])
    pred, probs = cohort_predictions(logits, labels, cohorts, COHORT_CLASSES)
    assert (pred[:3] < 8).all() and (pred[3:] >= 8).all()
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs[:3, 8:] == 0).all() and (probs[3:, :8] == 0).all()


def test_permutation_pvalues():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 50)
    perfect = permutation_pvalues(y, y.copy(), range(4), 200, rng)
    random = permutation_pvalues(y, rng.permutation(y), range(4), 200, rng)
    assert all(v["accuracy"] == 1.0 and v["p_value"] < 0.01 for v in perfect.values())
    assert all(v["p_value"] > 0.01 for v in random.values())


def test_timing_shift_dataset(cohort_parquets):
    """Shifted sequences keep length T; start mode reads later windows of the
    stored run (value at window i is (i + c)/1000), circular mode rotates."""
    from lib.data_io import DynamicFunctionalConnectivityDataset
    ya, aging = cohort_parquets
    ds = DynamicFunctionalConnectivityDataset([ya, aging], max_timepoints=100,
                                              tr_common=0.72, age_range=(22, 90))
    i_ya = int(np.where(ds.data["Cohort"].values == 0)[0][0])
    i_ag = int(np.where(ds.data["Cohort"].values == 1)[0][0])
    base = ds[i_ya][0]
    st = TimingShiftDataset(ds, "start", draw=0, seed=1)
    x = st[i_ya][0]
    assert x.shape == base.shape
    s0 = round(float(x[0, 0, 1]) * 1000) - int(ds.data.iloc[i_ya]["State"])
    assert 0 <= s0 <= 150 - 100
    assert torch.allclose(x, torch.from_numpy(
        np.load(ds.data.iloc[i_ya]["File_Path"])[s0:s0 + 100]).float())
    assert torch.equal(st[i_ya][0], x)                       # deterministic
    assert torch.equal(st[i_ag][0], ds[i_ag][0])             # off-grid cohort: unchanged
    ci = TimingShiftDataset(ds, "circular", draw=0, seed=1)[i_ya][0]
    assert ci.shape == base.shape and not torch.equal(ci, base)
    assert any(torch.equal(ci, torch.roll(base, -r, 0)) for r in range(1, 100))


def test_timing_shift_with_crop(cohort_parquets):
    """With crop_len, all modes return L windows; grid starts stay in 0..T-L."""
    from lib.data_io import DynamicFunctionalConnectivityDataset
    ds = DynamicFunctionalConnectivityDataset(list(cohort_parquets), max_timepoints=100,
                                              tr_common=0.72, age_range=(22, 90),
                                              crop_len=60)
    i_ya = int(np.where(ds.data["Cohort"].values == 0)[0][0])
    i_ag = int(np.where(ds.data["Cohort"].values == 1)[0][0])
    full = torch.from_numpy(ds.grid_sequence(i_ya)).float()
    for mode in TimingShiftDataset.MODES:
        sd = TimingShiftDataset(ds, mode, draw=1, seed=0)
        assert sd[i_ya][0].shape[0] == 60 and sd[i_ag][0].shape[0] == 60
    g = TimingShiftDataset(ds, "grid", draw=1, seed=0)
    assert g.room(i_ya) == 40 and g.room(i_ag) == 40
    x = g[i_ya][0]
    assert any(torch.equal(x, full[s:s + 60]) for s in range(41))
    st = TimingShiftDataset(ds, "start", draw=1, seed=0)
    assert st.room(i_ya) == 150 - 60 and st.room(i_ag) == 0


def test_ablate_conditions(small_model):
    torch.manual_seed(0)
    cc = [list(range(8)), list(range(8, 12))]
    m = small_model(condition_coupling=True).eval()
    with torch.no_grad():
        m.dynamics.raw_sigma.normal_()
        m.dynamics.A.normal_()
    dyn = m.dynamics
    x, e, age = torch.randn(1, 3, 22, dyn.d), m.unit_emb, torch.rand(1)

    s0 = dyn.sigma.clone()
    ablate_conditions(m, "sigma", cc)
    s1 = dyn.sigma
    for cls in cc:
        assert torch.allclose(s1[cls], s1[cls[0]].expand(len(cls), -1), atol=1e-5)
        assert torch.allclose(s1[cls[0]], s0[cls].pow(2).mean(0).sqrt(), atol=1e-4)

    with torch.no_grad():
        f0 = dyn(x, e, age)
    ablate_conditions(m, "drift", cc)
    with torch.no_grad():
        f1 = dyn(x, e, age)
    for cls in cc:
        assert torch.allclose(f1[cls], f1[cls[0]].expand_as(f1[cls]), atol=1e-6)
    assert not torch.allclose(f0[0], f0[1])
