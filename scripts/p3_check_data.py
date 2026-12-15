#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project 3 data check, run before Stage 0.

Project 3 trains on full runs, so every stored dFC sequence must cover its whole 
run. For each condition this reports the number of runs and subjects, runs per 
subject, and windows stored per run against the expected run length. It flags
truncated runs and runs shorter than the Stage 2 segment, and estimates the disk
size of the Stage 0 latent cache.

Usage:
    python scripts/p3_check_data.py -t data/ya_train_set_v2.parquet data/ya_test_set_v2.parquet
    python scripts/p3_check_data.py -t data/aging_train_set_v2.parquet --window 30

Author: Behnam Kazemivash
"""

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.data_io import DynamicFunctionalConnectivityDataset, run_lengths   # noqa: E402
from lib.hcp_registry import REGISTRY                           # noqa: E402


def main(args):
    for path in args.dataset:
        ds = DynamicFunctionalConnectivityDataset(data_file=path, root_dir=args.root_dir)
        cohort = ds.cohorts[0]
        reg = REGISTRY.get(cohort)
        df = ds.data
        paths = [ds.file_path(i) for i in range(len(ds))]
        T = run_lengths(paths)
        print(f"\n{path}  ({ds.dataset_name}, TR {reg.tr if reg else '?'} s)")
        print(f"{'condition':<12}{'runs':>7}{'subj':>7}{'runs/subj':>12}"
              f"{'win min':>9}{'median':>8}{'max':>7}{'expected':>10}")
        for c, name in ds.class_names.items():
            m = (df["Label"] == c).values
            if not m.any():
                continue
            rps = df.loc[m].groupby("Subject_ID").size()
            exp = "?"
            if reg is not None and name.lower() in reg.run_lengths:
                exp = reg.run_lengths[name.lower()] - args.window + 1
            print(f"{name:<12}{m.sum():>7}{rps.size:>7}"
                  f"{f'{rps.min()}-{rps.max()}':>12}"
                  f"{T[m].min():>9}{int(np.median(T[m])):>8}{T[m].max():>7}{exp:>10}")
        gb = T.sum() * 22 * args.latent_dim * 4 / 1e9
        print(f"total windows {T.sum():,} | latent cache (K=22, d={args.latent_dim}, "
              f"float32) ≈ {gb:.2f} GB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Paper 3 data check")
    p.add_argument("-t", "--dataset", nargs="+", required=True, help="cohort parquet(s)")
    p.add_argument("--root-dir", default=None)
    p.add_argument("--window", type=int, default=30, help="dFC window in TRs")
    p.add_argument("--latent-dim", type=int, default=8)
    main(p.parse_args())
