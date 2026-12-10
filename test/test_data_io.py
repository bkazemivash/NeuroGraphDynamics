import numpy as np
import pytest
import torch

from conftest import R
from lib.data_io import DynamicFunctionalConnectivityDataset as DFCDataset


def test_single_cohort_matches_paper1(cohort_parquets):
    ya, _ = cohort_parquets
    ds = DFCDataset(ya, max_timepoints=10)
    item = ds[3]
    assert len(item) == 5                                  # no cohort index
    dfc, label, age, *_ = item
    assert dfc.shape == (10, R, R)
    assert np.allclose(dfc[:, 0, 0].numpy(), (np.arange(10) + label) / 1000.0)
    assert ds.dataset_type == "ya" and ds.n_classes == 8
    assert ds.class_names_list[0] == "REST"
    assert (ds.data["Label"] == ds.data["State"]).all()    # local labels
    assert ds.data["Age_normalized"].min() == 0.0          # file-local range


def test_joint_labels_and_cohorts(cohort_parquets):
    ds = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72,
                    age_range=(22, 90))
    assert len(ds) == 24 and ds.n_classes == 12
    assert ds.dataset_type == "ya+aging"
    assert ds.cohort_classes == [list(range(8)), list(range(8, 12))]
    assert ds.class_names_list[8] == "AG_REST"
    _, lbl, age, _, _, coh = ds[0]
    assert (lbl, coh) == (0, 0)
    assert age == pytest.approx((25 - 22) / (90 - 22))


def test_joint_time_grid_interpolation(cohort_parquets):
    ds = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72)
    dfc, lbl, _, _, _, coh = ds[len(ds) - 1]               # Aging, class 3
    assert coh == 1 and lbl == 11 and dfc.shape == (20, R, R)
    expected = (np.arange(20) * 0.72 / 0.80 + 3) / 1000.0
    assert np.allclose(dfc[:, 0, 0].numpy(), expected, atol=1e-6)


def test_tr_common_requires_max_timepoints(cohort_parquets):
    with pytest.raises(ValueError):
        DFCDataset(list(cohort_parquets), tr_common=0.72)


def test_crop_onset_and_random(cohort_parquets):
    """Window i of class c has value (i + c)/1000 (HCP-YA on the common grid)."""
    full = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72)
    on = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72, crop_len=8)
    rd = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72,
                    crop_len=8, crop_mode="random")
    i_ya = int(np.where(full.data["Cohort"].values == 0)[0][0])
    i_ag = int(np.where(full.data["Cohort"].values == 1)[0][0])
    for i in (i_ya, i_ag):
        f, o = full[i], on[i]
        assert o[0].shape[0] == 8 and torch.equal(o[0], f[0][:8])   # onset = first windows
        assert o[1:] == f[1:]                                   # labels, ages, ids, cohort
    c = int(full.data.iloc[i_ya]["State"])
    starts = set()
    for _ in range(30):
        x = rd[i_ya][0]
        s0 = round(float(x[0, 0, 1]) * 1000) - c
        assert 0 <= s0 <= 12 and torch.equal(x, full[i_ya][0][s0:s0 + 8])
        starts.add(s0)
    assert len(starts) > 1


def test_no_crop_is_unchanged(cohort_parquets):
    ya, _ = cohort_parquets
    a, b = DFCDataset(ya, max_timepoints=10), DFCDataset(ya, max_timepoints=10, crop_len=None)
    for i in range(len(a)):
        assert torch.equal(a[i][0], b[i][0]) and a[i][1:] == b[i][1:]


def test_crop_validation(cohort_parquets):
    ya, _ = cohort_parquets
    with pytest.raises(ValueError):
        DFCDataset(ya, crop_len=5)                      # needs max_timepoints
    with pytest.raises(ValueError):
        DFCDataset(ya, max_timepoints=10, crop_len=11)
    with pytest.raises(ValueError):
        DFCDataset(ya, max_timepoints=10, crop_len=5, crop_mode="middle")


def test_run_start_random(cohort_parquets):
    """Stored runs have 150 windows; 20 kept → start in 0..130, length unchanged."""
    on = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72)
    rd = DFCDataset(list(cohort_parquets), max_timepoints=20, tr_common=0.72, run_start="random")
    i_ya = int(np.where(on.data["Cohort"].values == 0)[0][0])
    i_ag = int(np.where(on.data["Cohort"].values == 1)[0][0])
    c = int(on.data.iloc[i_ya]["State"])
    starts = set()
    for _ in range(30):
        x = rd[i_ya][0]
        s0 = round(float(x[0, 0, 1]) * 1000) - c
        assert x.shape[0] == 20 and 0 <= s0 <= 130
        assert torch.allclose(x, torch.arange(s0, s0 + 20).float().view(-1, 1, 1).add(c)
                              .div(1000).expand_as(x), atol=1e-6)        # contiguous windows
        starts.add(s0)
    assert len(starts) > 5
    assert rd[i_ag][0].shape == on[i_ag][0].shape                        # interpolated cohort too
    assert rd[i_ya][1:] == on[i_ya][1:]
    g = on.grid_sequence(i_ya, start=5)
    assert np.allclose(g[:, 0, 1], (np.arange(5, 25) + c) / 1000.0)        # explicit start
    with pytest.raises(ValueError):
        DFCDataset(list(cohort_parquets), run_start="middle")
    with pytest.raises(ValueError):
        DFCDataset(list(cohort_parquets), run_start="random")             # needs max_timepoints
