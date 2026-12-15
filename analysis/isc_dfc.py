"""
Inter-subject correlation (ISC) of dFC edge time series, per condition.

Tests whether stimulus-locked (task-timing) structure survives in the dFC.
Rest has no shared timing, so its ISC should be ~0. Task ISC clearly above
its circular-shift null indicates a shared, design-locked FC time course.

Usage:
    python analysis/isc_dfc.py --dataset data/ya_test_set_v1.parquet --tmax 147
    python analysis/isc_dfc.py --dataset data/aging_test_set_v1.parquet --tmax 155
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

YA = {0: "REST", 1: "EMOTION", 2: "GAMBLING", 3: "LANGUAGE",
      4: "MOTOR", 5: "RELATIONAL", 6: "SOCIAL", 7: "WM"}
AGING = {0: "REST", 1: "CARIT", 2: "FACENAME", 3: "VISMOTOR"}


def zscore(x, axis):
    x = x - x.mean(axis=axis, keepdims=True)
    return x / (x.std(axis=axis, keepdims=True) + 1e-8)


def loo_isc(X):
    """Leave-one-out ISC per subject and edge"""
    N = X.shape[0]
    total = X.sum(0)
    isc = np.empty((N, X.shape[2]), dtype=np.float32)
    for s in range(N):
        others = (total - X[s]) / (N - 1)
        isc[s] = (zscore(X[s], 0) * zscore(others, 0)).mean(0)
    return isc


def windowed_isc(X):
    """Mean across edges of the across-subject agreement at each window."""
    Xz = zscore(X, 0)                      # z-score across subjects per (t, e)
    m = Xz.mean(0)                         # group mean (T, E)
    return (Xz * m[None]).mean(axis=(0, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--tmax", type=int, required=True)
    p.add_argument("--max-subjects", type=int, default=150)
    p.add_argument("--n-null", type=int, default=20)
    p.add_argument("--output", default="isc_dfc.json")
    a = p.parse_args()

    from lib.data_io import DynamicFunctionalConnectivityDataset
    ds = DynamicFunctionalConnectivityDataset(a.dataset, max_timepoints=a.tmax,
                                              normalize_age=False)
    names = YA if ds.n_classes == 8 else AGING
    states = ds.data["State"].values
    rng = np.random.default_rng(42)
    out = {}

    for c, name in names.items():
        idx = np.where(states == c)[0][: a.max_subjects]
        X = []
        for i in idx:
            dfc = ds[i][0]
            dfc = dfc.numpy() if torch.is_tensor(dfc) else np.asarray(dfc)
            iu = np.triu_indices(dfc.shape[-1], k=1)
            X.append(dfc[:, iu[0], iu[1]].astype(np.float32))
        X = np.stack(X)                    # (N, T, E)

        isc = loo_isc(X).mean()

        # Null: random circular shift per subject (keeps autocorrelation,
        # breaks alignment to run onset)
        null = []
        for _ in range(a.n_null):
            Xs = np.stack([np.roll(x, rng.integers(1, X.shape[1]), axis=0) for x in X])
            null.append(loo_isc(Xs).mean())
        null = np.array(null)

        out[name] = {
            "n": int(len(idx)),
            "isc": float(isc),
            "null_mean": float(null.mean()),
            "null_sd": float(null.std()),
            "z": float((isc - null.mean()) / (null.std() + 1e-8)),
            "windowed_isc": windowed_isc(X).tolist(),
        }
        print(f"{name:11s} N={len(idx):3d}  ISC={isc:.3f}  "
              f"null={null.mean():.3f}±{null.std():.3f}  z={out[name]['z']:.1f}")

    json.dump(out, open(a.output, "w"), indent=1)
    print(f"Saved -> {a.output}")


if __name__ == "__main__":
    root = Path(os.environ.get("NGD_PROJECT_DIR", "")).expanduser()
    if not os.environ.get("NGD_PROJECT_DIR") or not (root / "lib").is_dir():
        sys.exit("Error: NGD_PROJECT_DIR is not set or is not the project root. "
                 "Run: set -a; source .env; set +a")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main()
