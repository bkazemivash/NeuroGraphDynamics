#!/usr/bin/env python
"""
Quality check of task-regressed dFC against the original dFC
============================================================
After lib/dfc_pipeline.py --task-regression, checks the new files against the 
original ones in the same folder, per task.

Usage:
    python scripts/check_dfc.py --dir $NGD_DATA_ROOT/HCPv2/HCP-YA \\
        --suffix _taskreg-canonical --log-dir experiments/log/taskreg

Author: Behnam Kazemivash
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

TASKS = ("emotion", "gambling", "language", "motor", "relational", "social", "wm")


def index(folder: Path, suffix: str, metric: str):
    """{label: {subject: path}} for run1 files ending exactly in <suffix>.npy."""
    pat = re.compile(rf"^(\w+?)_([a-z]+)_run1_{metric}_dynamic{re.escape(suffix)}\.npy$")
    out = defaultdict(dict)
    for p in folder.glob(f"*_run1_{metric}_dynamic{suffix}.npy"):
        m = pat.match(p.name)
        if m:
            out[m.group(2)][m.group(1)] = p
    return out


def summaries(folder: Path, label: str, suffix: str):
    rows = []
    for p in folder.glob(f"*_{label}{suffix}_dfc_summary.json"):
        try:
            rows.append(json.loads(p.read_text()).get("task_regression") or {})
        except json.JSONDecodeError:
            rows.append({"corrupt": str(p)})
    return rows


def deep(new: np.ndarray, ref: np.ndarray, stride: int):
    a = np.asarray(new[::stride], dtype=np.float64)
    b = np.asarray(ref[::stride], dtype=np.float64)
    iu = np.triu_indices(a.shape[1], 1)
    ea, eb = a[:, iu[0], iu[1]], b[:, iu[0], iu[1]]
    return {
        "finite": bool(np.isfinite(a).all()),
        "asym": float(np.abs(a - a.transpose(0, 2, 1)).max()),
        "diag_err": float(np.abs(np.diagonal(a, axis1=1, axis2=2) - 1).max()),
        "range": (float(ea.min()), float(ea.max())),
        "flat_edges": int((ea.std(0) < 1e-6).sum()),
        "abs_new": float(np.abs(ea).mean()),
        "abs_ref": float(np.abs(eb).mean()),
        "static_r": float(np.corrcoef(ea.mean(0), eb.mean(0))[0, 1]),
        "std_ratio": float(ea.std(0).mean() / eb.std(0).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--suffix", default="_taskreg-canonical")
    ap.add_argument("--ref-suffix", default="")
    ap.add_argument("--metric", default="PC")
    ap.add_argument("--labels", nargs="+", default=list(TASKS))
    ap.add_argument("--sample", type=int, default=20, help="subjects per task for numeric checks")
    ap.add_argument("--stride", type=int, default=5, help="window stride for numeric checks")
    ap.add_argument("--log-dir", type=Path)
    args = ap.parse_args()

    new_idx = index(args.dir, args.suffix, args.metric)
    ref_idx = index(args.dir, args.ref_suffix, args.metric)
    rng = np.random.default_rng(0)
    issues = []

    print(f"{'task':<11}{'new':>6}{'ref':>6}{'miss':>6}{'shape':>7}"
          f"{'R2 mean':>9}{'R2 min':>8}{'chance':>8}{'notapp':>8}")
    numeric = {}
    for lab in args.labels:
        new, ref = new_idx.get(lab, {}), ref_idx.get(lab, {})
        missing = sorted(set(ref) - set(new))
        bad_shape = []
        for s, p in new.items():
            sh = np.load(p, mmap_mode="r").shape
            if s in ref and np.load(ref[s], mmap_mode="r").shape != sh:
                bad_shape.append(s)
        tr = summaries(args.dir, lab, args.suffix)
        r2 = np.array([t["r2_mean"] for t in tr if "r2_mean" in t])
        ch = np.array([t["r2_chance"] for t in tr if "r2_chance" in t])
        not_applied = [t for t in tr if not t.get("applied", False)]
        print(f"{lab:<11}{len(new):>6}{len(ref):>6}{len(missing):>6}{len(bad_shape):>7}"
              f"{(r2.mean() if r2.size else np.nan):>9.3f}{(r2.min() if r2.size else np.nan):>8.3f}"
              f"{(ch.mean() if ch.size else np.nan):>8.3f}{len(not_applied):>8}")
        if missing:
            issues.append(f"{lab}: missing {len(missing)} vs ref, e.g. {missing[:5]}")
        if bad_shape:
            issues.append(f"{lab}: shape differs from ref for {bad_shape[:5]}")
        if not_applied:
            issues.append(f"{lab}: regression not applied in {len(not_applied)} summaries, "
                          f"e.g. {not_applied[0].get('reason')}")
        if r2.size and ch.size and (r2 <= ch.max()).any():
            issues.append(f"{lab}: {(r2 <= ch.max()).sum()} subjects with R² at/below chance")

        common = sorted(set(new) & set(ref))
        pick = rng.choice(common, size=min(args.sample, len(common)), replace=False) if common else []
        numeric[lab] = [deep(np.load(new[s], mmap_mode="r"), np.load(ref[s], mmap_mode="r"),
                             args.stride) for s in pick]

    print(f"\nNumeric checks on {args.sample} subjects/task (every {args.stride}th window)")
    print(f"{'task':<11}{'finite':>7}{'asym':>9}{'diag':>9}{'min':>7}{'max':>7}{'flat':>6}"
          f"{'|r| new':>9}{'|r| ref':>9}{'static r':>10}{'std ratio':>10}")
    for lab, rows in numeric.items():
        if not rows:
            continue
        f = lambda k: np.mean([r[k] for r in rows])
        print(f"{lab:<11}{all(r['finite'] for r in rows)!s:>7}"
              f"{max(r['asym'] for r in rows):>9.1e}{max(r['diag_err'] for r in rows):>9.1e}"
              f"{min(r['range'][0] for r in rows):>7.2f}{max(r['range'][1] for r in rows):>7.2f}"
              f"{sum(r['flat_edges'] for r in rows):>6}"
              f"{f('abs_new'):>9.3f}{f('abs_ref'):>9.3f}{f('static_r'):>10.3f}{f('std_ratio'):>10.3f}")
        if not all(r["finite"] for r in rows):
            issues.append(f"{lab}: non-finite values")
        if max(r["asym"] for r in rows) > 1e-4 or max(r["diag_err"] for r in rows) > 1e-3:
            issues.append(f"{lab}: matrices not symmetric or diagonal not 1")
        if sum(r["flat_edges"] for r in rows):
            issues.append(f"{lab}: edges constant over time")

    if args.log_dir:
        logs = list(args.log_dir.glob("*.out"))
        err = [p.name for p in logs
               if re.search(r"Traceback|ERROR|Error:|CANCELLED|oom", p.read_text(errors="ignore"))]
        print(f"\nLogs: {len(logs)} files, {len(err)} with errors")
        if err:
            issues.append(f"logs with errors: {err[:5]}")

    print("\nIssues:" if issues else "\nNo issues found.")
    for i in issues:
        print("  -", i)


if __name__ == "__main__":
    main()
