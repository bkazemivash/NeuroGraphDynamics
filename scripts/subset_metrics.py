#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Metrics on a subset of classes from saved test predictions
====================================================================
Recomputes the evaluation metrics for one cohort with some classes removed,
e.g. the 7 HCP-YA tasks without REST, as reported by most HCP task-decoding
work.

Usage:
    python scripts/subset_metrics.py \\
        --pred experiments/results/P2_SDE_J116/predictions.npz \\
        --cohort ya --exclude REST

Author: Behnam Kazemivash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate import compute_metrics      # noqa: E402

COHORT_PREFIX = {"ya": "YA_", "aging": "AG_"}


def subset_metrics(logits, labels, class_names, cohort, exclude, n_boot=1000):
    prefix  = COHORT_PREFIX[cohort]
    cohort_idx = [i for i, n in enumerate(class_names) if n.startswith(prefix)]
    keep_idx   = [i for i in cohort_idx
                  if class_names[i][len(prefix):] not in exclude]
    names      = [class_names[i][len(prefix):] for i in keep_idx]

    mask   = np.isin(labels, keep_idx)
    y      = np.searchsorted(keep_idx, labels[mask])          # local 0..N-1
    lg     = torch.from_numpy(logits[mask]).double()

    # Restricted: softmax and argmax over the kept classes only
    probs_r = torch.softmax(lg[:, keep_idx], dim=1).numpy()
    pred_r  = probs_r.argmax(axis=1)

    # Full head: argmax over all cohort classes; excluded predictions are errors
    pred_full_global = np.asarray(cohort_idx)[lg[:, cohort_idx].argmax(dim=1).numpy()]
    in_kept = np.isin(pred_full_global, keep_idx)
    pred_f  = np.where(in_kept, np.searchsorted(keep_idx, pred_full_global), -1)

    res = {
        "cohort": cohort, "excluded": sorted(exclude), "classes": names,
        "n_samples": int(mask.sum()),
        "restricted": compute_metrics(y, pred_r, probs_r, names, n_boot=n_boot),
        "full_head": {
            "accuracy": float((pred_f == y).mean()),
            "n_predicted_as_excluded": int((~in_kept).sum()),
        },
    }
    return res


def main(args):
    d = np.load(args.pred, allow_pickle=True)
    res = subset_metrics(d["logits"], d["labels"], list(d["class_names"]),
                         args.cohort, set(args.exclude), args.n_boot)
    tag = "_".join(e.lower() for e in sorted(args.exclude))
    out = Path(args.pred).parent / f"subset_{args.cohort}_no_{tag}.json"
    out.write_text(json.dumps(res, indent=2))

    ov = res["restricted"]["overall"]
    print(f"\n{args.cohort.upper()} without {', '.join(res['excluded'])}: "
          f"{len(res['classes'])} classes, N = {res['n_samples']}")
    print(f"  Restricted ({len(res['classes'])}-way)")
    print(f"    Accuracy   {ov['accuracy']:.4f}  95% CI "
          f"[{ov['accuracy_ci_95'][0]:.4f}, {ov['accuracy_ci_95'][1]:.4f}]")
    print(f"    F1 macro   {ov['f1_macro']:.4f}   F1 weighted {ov['f1_weighted']:.4f}")
    print(f"    Precision  {ov['precision_macro']:.4f}   Recall      {ov['recall_macro']:.4f}")
    print(f"    AUC macro  {ov['auc_roc_macro']:.4f}   Kappa       {ov['cohen_kappa']:.4f}"
          f"   MCC {ov['mcc']:.4f}")
    print(f"  Full head (cohort-wide prediction)")
    print(f"    Accuracy   {res['full_head']['accuracy']:.4f}   "
          f"predicted as excluded: {res['full_head']['n_predicted_as_excluded']}")
    print("  Per class (restricted): " + "  ".join(
        f"{n} {m['accuracy']:.3f}" for n, m in res["restricted"]["per_class"].items()))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Metrics on a subset of classes.")
    p.add_argument("--pred", required=True, help="predictions.npz from evaluate_network_dyn.py")
    p.add_argument("--cohort", choices=list(COHORT_PREFIX), default="ya")
    p.add_argument("--exclude", nargs="+", default=["REST"],
                   help="Class names to remove (without cohort prefix)")
    p.add_argument("--n-boot", type=int, default=1000)
    main(p.parse_args())
