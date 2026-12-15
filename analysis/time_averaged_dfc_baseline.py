#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
time_averaged_dfc_baseline.py — Time-averaged dFC classifier
============================================================
Classifies conditions from the time-averaged dFC, the mean over the first T
windows of each stored dFC sequence (the windows the model sees), so the
classifier receives the same data as the model without their temporal order.
This is not static FC computed over the full BOLD time series.

Usage:
    python analysis/time_averaged_dfc_baseline.py \\
        --set v2 data/ya_train_set_v2.parquet data/ya_test_set_v2.parquet \\
        --set v3 data/ya_train_set_v3.parquet data/ya_test_set_v3.parquet \\
        --output experiments/analysis/time_averaged_dfc_baseline

Author: Behnam Kazemivash
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ["REST", "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR", "RELATIONAL", "SOCIAL", "WM"]


def features(parquet: str, T: int, workers: int):
    df = pd.read_parquet(parquet)

    def one(p):
        x = np.load(p, mmap_mode="r")[:T].astype(np.float64).mean(0)
        return x[np.triu_indices(x.shape[0], 1)]

    with ThreadPoolExecutor(workers) as ex:
        X = np.stack(list(ex.map(one, df["File_Path"])))
    return X, df["State"].to_numpy(int), df["Subject_ID"].astype(str).to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs=3, action="append", required=True, metavar=("NAME", "TRAIN", "TEST"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--T", type=int, default=147)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    report = {}
    for name, tr, te in args.set:
        Xtr, ytr, gtr = features(tr, args.T, args.workers)
        Xte, yte, _ = features(te, args.T, args.workers)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        gs = GridSearchCV(pipe, {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1]},
                          cv=GroupKFold(5), n_jobs=-1)
        gs.fit(Xtr, ytr, groups=gtr)
        pred = gs.predict(Xte)
        report[name] = {
            "C": gs.best_params_["logisticregression__C"],
            "cv_acc": float(gs.best_score_),
            "test_acc": float((pred == yte).mean()),
            "test_macro_f1": float(f1_score(yte, pred, average="macro")),
            "per_class": {NAMES[c]: float((pred[yte == c] == c).mean()) for c in np.unique(yte)},
        }
        print(f"{name}: test acc {report[name]['test_acc']:.4f}  macro-F1 {report[name]['test_macro_f1']:.4f}"
              f"  (C={report[name]['C']}, CV {report[name]['cv_acc']:.4f})")

    names = list(report)
    print(f"\n{'class':<12}" + "".join(f"{n:>10}" for n in names))
    for c in NAMES:
        print(f"{c:<12}" + "".join(f"{report[n]['per_class'].get(c, np.nan):>10.3f}" for n in names))
    (args.output / "time_averaged_dfc_baseline.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
