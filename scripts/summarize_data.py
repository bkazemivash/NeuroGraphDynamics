#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dFC Dataset Summary
===================
Samples, subjects, age and sex per cohort, samples per class, and optionally the
shape of one loaded sample and a figure of the dataset statistics.

    python scripts/summarize_data.py data/ya_test_set_v2.parquet
    python scripts/summarize_data.py data/ya_train_set_v2.parquet data/aging_train_set_v2.parquet \
        --max-timepoints 147 --tr-common 0.72 --age-range 22 90 --sample --plot stats.png

Author: Behnam Kazemivash
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def plot_summary(ds, out: str, figsize=(16, 11)) -> None:
    """Figure of dataset statistics (age, sex, classes), saved to out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, names = ds.data, ds.class_names
    states = sorted(data["Label"].unique())
    n_classes = len(states)

    fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")
    fig.suptitle(f"Dataset Statistics — {ds.dataset_name}", fontsize=16, fontweight="bold")

    # Age distribution
    axes[0, 0].hist(data["Age"], bins=20, color="skyblue", edgecolor="black")
    axes[0, 0].axvline(data["Age"].mean(), color="red", linestyle="--",
                       label=f"Mean: {data['Age'].mean():.1f}")
    axes[0, 0].set(xlabel="Age (years)", ylabel="Count", title="Age Distribution")
    axes[0, 0].legend()

    # Sex distribution
    sex = data["Gender"].value_counts()
    axes[0, 1].bar(sex.index, sex.values, color=["lightcoral", "lightblue"], edgecolor="black")
    axes[0, 1].set(xlabel="Gender", ylabel="Count", title="Gender Distribution")
    for i, v in enumerate(sex.values):
        axes[0, 1].text(i, v, str(v), ha="center", va="bottom", fontweight="bold")

    # Class distribution
    counts = data["Label"].value_counts().sort_index()
    axes[0, 2].barh([names.get(s, f"Class {s}") for s in counts.index], counts.values,
                    color=plt.cm.Set3(range(n_classes)), edgecolor="black")
    axes[0, 2].invert_yaxis()                                  # first class on top
    axes[0, 2].set(xlabel="Count", title="Class Distribution")
    for i, v in enumerate(counts.values):
        axes[0, 2].text(v, i, f" {v}", va="center", fontweight="bold")

    # Age by class
    colors = plt.cm.tab10(range(n_classes))
    for i, s in enumerate(states):
        axes[1, 0].hist(data.loc[data["Label"] == s, "Age"], bins=15, alpha=0.6,
                        label=names.get(s, f"Class {s}"), edgecolor="black", color=colors[i])
    axes[1, 0].set(xlabel="Age (years)", ylabel="Count", title="Age Distribution by Class")
    axes[1, 0].legend()

    # Age by sex
    for g in ("M", "F"):
        axes[1, 1].hist(data.loc[data["Gender"] == g, "Age"], bins=15, alpha=0.6,
                        label=g, edgecolor="black")
    axes[1, 1].set(xlabel="Age (years)", ylabel="Count", title="Age Distribution by Gender")
    axes[1, 1].legend()

    # Summary text
    axes[1, 2].axis("off")
    lines = [f"Dataset:         {ds.dataset_name}",
             f"Total samples:   {len(data)}",
             f"Unique subjects: {data['Subject_ID'].nunique()}",
             f"max_timepoints:  {ds.max_timepoints or 'None (no truncation)'}", ""]
    for label, sel in (("Overall", data["Age"]),
                       ("Male", data.loc[data["Gender"] == "M", "Age"]),
                       ("Female", data.loc[data["Gender"] == "F", "Age"])):
        lines += [f"Age ({label}):",
                  f"  Range: {sel.min():.0f} - {sel.max():.0f}",
                  f"  Mean ± SD: {sel.mean():.1f} ± {sel.std():.1f}"]
    lines += ["", f"Classes ({n_classes}):"]
    lines += [f"  {names.get(s, s)}: {c}" for s, c in counts.items()]
    axes[1, 2].text(0.0, 1.0, "\n".join(lines), fontsize=9, va="top", fontfamily="monospace",
                    transform=axes[1, 2].transAxes)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out}")


def main(args):
    from lib.data_io import DynamicFunctionalConnectivityDataset
    from lib.hcp_registry import REGISTRY

    ds = DynamicFunctionalConnectivityDataset(
        data_file=args.parquets[0] if len(args.parquets) == 1 else args.parquets,
        max_timepoints=args.max_timepoints,
        tr_common=args.tr_common,
        age_range=args.age_range,
    )
    demo, names = ds.get_demographics(), ds.class_names

    print(f"\n{ds.dataset_name}  ({ds.dataset_type})")
    print(f"  Samples  : {demo['n_samples']:,}   Subjects: {demo['n_subjects']:,}"
          f"   Classes: {ds.n_classes}")
    print(f"  Windows  : {ds.max_timepoints or 'full'}"
          + (f" on a {ds.tr_common}s grid" if ds.tr_common else ""))
    if ds.normalize_age:
        print(f"  Age norm : [{ds.age_min:g}, {ds.age_max:g}] → [0, 1]")

    for c, cohort in enumerate(ds.cohorts):
        df = ds.data[ds.data["Cohort"] == c]
        print(f"\n  [{c}] {REGISTRY[cohort].name if cohort in REGISTRY else cohort}"
              f" — {len(df):,} samples, {df['Subject_ID'].nunique():,} subjects,"
              f" age {df['Age'].min():g}-{df['Age'].max():g},"
              f" F/M {int((df['Gender'] == 'F').sum())}/{int((df['Gender'] == 'M').sum())}")
        for label, n in df["Label"].value_counts().sort_index().items():
            print(f"      {label:2d} {names.get(label, label):<16s} {n:,}")
        if args.sample:
            item = ds[int(np.flatnonzero(ds.data["Cohort"].values == c)[0])]
            print(f"      sample: dfc {tuple(item[0].shape)}, label {item[1]},"
                  f" age {item[2]:.3f}")

    if args.plot:
        plot_summary(ds, args.plot)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Summarize dFC parquet datasets.")
    p.add_argument("parquets", nargs="+", help="One parquet, or one per cohort")
    p.add_argument("--max-timepoints", type=int, default=None)
    p.add_argument("--tr-common", type=float, default=None)
    p.add_argument("--age-range", type=float, nargs=2, default=None)
    p.add_argument("--sample", action="store_true",
                   help="Load one sample per cohort and report its shape")
    p.add_argument("--plot", default=None, metavar="PNG",
                   help="Save a figure of the dataset statistics to this file")
    args = p.parse_args()

    # Project root from NGD_PROJECT_DIR (.env) on the import path for lib/
    root = Path(os.environ.get("NGD_PROJECT_DIR", "")).expanduser()
    if not os.environ.get("NGD_PROJECT_DIR") or not (root / "lib").is_dir():
        sys.exit("Error: NGD_PROJECT_DIR is not set or is not the project root. "
                 "Run: set -a; source .env; set +a")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    main(args)
