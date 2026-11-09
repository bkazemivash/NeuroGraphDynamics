import numpy as np
import pytest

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
