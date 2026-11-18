import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, f"{ROOT}/scripts")
from subset_metrics import subset_metrics      # noqa: E402

NAMES = [f"YA_{n}" for n in ("REST", "A", "B", "C")] + ["AG_REST", "AG_X"]


def test_exclude_rest_restricted_and_full_head():
    # Per block: 3 task samples (A, B, C) + 1 REST sample, all YA. Repeated so
    # bootstrap resamples contain several classes (metrics such as kappa are
    # undefined for a single class).
    reps = 10
    labels = np.tile([1, 2, 3, 0], reps)
    logits = np.full((4 * reps, 6), -np.inf)
    logits[:, :4] = np.tile([[0, 5, 1, 1],      # A, correct
                             [9, 1, 5, 1],      # B, but REST is the full-head argmax
                             [0, 1, 1, 5],      # C, correct
                             [5, 0, 0, 0]],     # REST sample (excluded)
                            (reps, 1))
    res = subset_metrics(logits, labels, NAMES, "ya", {"REST"}, n_boot=20)
    assert res["classes"] == ["A", "B", "C"] and res["n_samples"] == 3 * reps
    assert res["restricted"]["overall"]["accuracy"] == 1.0
    assert abs(res["full_head"]["accuracy"] - 2 / 3) < 1e-12
    assert res["full_head"]["n_predicted_as_excluded"] == reps
