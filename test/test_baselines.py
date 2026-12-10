"""Tests for analysis/baselines.py (features, k-means summary, end-to-end run 
on synthetic data)."""
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT

sys.path.insert(0, f"{ROOT}/analysis")
from baselines import block_average, kmeans_features, shuffle_windows   # noqa: E402


def test_block_average_matches_network_units():
    from lib.network_units import NetworkUnits
    units = NetworkUnits(116)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (3, 116, 116))
    x = (x + x.transpose(0, 2, 1)) / 2
    ours = block_average(x, units.assign.numpy().astype(np.float64))
    ref = units.block_average(torch.from_numpy(x)).numpy()
    assert np.allclose(ours, ref, atol=1e-10)


def test_kmeans_features():
    s = np.array([[0, 0, 1, 1, 1, 0], [2, 2, 2, 2, 2, 2]])
    f = kmeans_features(s, 3)
    occ, trans, dwell = f[:, :3], f[:, 3:12].reshape(2, 3, 3), f[:, 12:]
    assert np.allclose(occ, [[0.5, 0.5, 0], [0, 0, 1]])
    assert np.allclose(trans[0, 0], [0.5, 0.5, 0]) and np.allclose(trans[0, 1], [1 / 3, 2 / 3, 0])
    assert np.allclose(dwell, [[1.5, 3, 0], [0, 0, 6]])


def test_shuffle_windows_permutes_within_sample():
    B = np.arange(20, dtype=float).reshape(2, 10, 1)
    s = shuffle_windows(B, 0)
    assert all(sorted(s[i, :, 0]) == list(B[i, :, 0]) for i in range(2))
    assert not np.array_equal(s, B)


def test_run_end_to_end(tmp_path):
    pytest.importorskip("hmmlearn")
    rng = np.random.default_rng(0)
    T, F = 40, 8

    def make(n, classes, off):
        B, y = [], []
        for c in classes:
            for _ in range(n):
                phi, x = 0.45 * (c - off), np.zeros((T, F))
                e = rng.normal(size=(T, F))
                for t in range(1, T):
                    x[t] = phi * x[t - 1] + e[t]
                B.append(x)
                y.append(c)
        return np.array(B, np.float32), np.array(y)

    out = {}
    for split, n in (("train", 20), ("test", 8)):
        B1, y1 = make(n, [0, 1, 2], 0)
        B2, y2 = make(n, [3, 4, 5], 3)
        B, y = np.concatenate([B1, B2]), np.concatenate([y1, y2])
        out.update({f"{split}_B": B, f"{split}_static": B.mean(1), f"{split}_y": y,
                    f"{split}_cohort": (y >= 3).astype(int),
                    f"{split}_subject": np.arange(len(y)).astype(str)})
    out.update(class_names=np.array(["A0", "A1", "A2", "B0", "B1", "B2"]), cohorts=np.array(["ya", "aging"]),
               cohort_classes=np.array([[0, 1, 2], [3, 4, 5]], dtype=object))
    cache = tmp_path / "f.npz"
    np.savez_compressed(cache, **out)
    r = subprocess.run([sys.executable, f"{ROOT}/analysis/baselines.py", "run", "--cache", str(cache),
                        "--output", str(tmp_path / "o"), "--n-pca", "4", "--hmm-states", "2",
                        "--k", "3", "--n-jobs", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    import json
    res = json.loads((tmp_path / "o" / "baselines.json").read_text())
    assert set(res) == {"ya", "aging"}
    assert set(res["ya"]) == {"static_fc", "static_net", "hmm", "hmm_center", "kmeans"}
    assert res["ya"]["static_net"]["accuracy"] == res["ya"]["static_net"]["accuracy_shuffled"]
    assert res["ya"]["hmm"]["accuracy"] > 0.6                                 # AR persistence differs
    assert res["ya"]["static_fc"]["accuracy"] == res["ya"]["static_fc"]["accuracy_shuffled"]
    ov = res["ya"]["hmm"]["metrics"]["overall"]
    assert {"f1_macro", "auc_roc_macro", "cohen_kappa", "mcc"} <= set(ov)
    assert ov["accuracy"] == res["ya"]["hmm"]["accuracy"] and 0.5 < ov["auc_roc_macro"] <= 1.0
    P = np.load(tmp_path / "o" / "predictions.npz")
    assert P["ya_hmm_prob"].shape == (len(P["ya_labels"]), 3)
    assert np.allclose(P["ya_static_fc_prob"].sum(1), 1.0)
    assert np.all(np.isin(P["aging_kmeans_pred"], [3, 4, 5]))
    # joint 12-way: one model over both cohorts
    r = subprocess.run([sys.executable, f"{ROOT}/analysis/baselines.py", "run", "--cache", str(cache),
                        "--output", str(tmp_path / "j"), "--n-pca", "4", "--hmm-states", "2",
                        "--k", "3", "--n-jobs", "1", "--joint"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp_path / "j" / "baselines.json").read_text())
    assert set(res) == {"joint"}
    assert set(res["joint"]["hmm"]["per_class"]) == {"A0", "A1", "A2", "B0", "B1", "B2"}
    assert 0.0 <= res["joint"]["hmm"]["cohort_error"] <= 1.0


def test_joint_metrics():
    sys.path.insert(0, f"{ROOT}/scripts")
    from joint_metrics import joint_metrics
    names = ["YA_REST", "YA_WM", "AG_REST", "AG_CARIT"]
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    logits = np.full((8, 4), -5.0)
    pred = np.array([0, 2, 1, 1, 2, 0, 3, 3])          # one REST swap each way
    logits[np.arange(8), pred] = 5.0
    res = joint_metrics(logits, labels, names, n_boot=10)
    assert abs(res["overall"]["overall"]["accuracy"] - 6 / 8) < 1e-9
    assert abs(res["cohort_error"] - 2 / 8) < 1e-9
    assert res["rest_swap"] == {"YA_REST→AG_REST": 0.5, "AG_REST→YA_REST": 0.5}
    assert res["ya"]["accuracy"] == 0.75 and res["aging"]["cohort_error"] == 0.25
