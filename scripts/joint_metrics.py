#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12-way metrics from saved test predictions (Paper 2)
====================================================
Recomputes the evaluation without the cohort mask with argmax 
over all conditions of both cohorts. Reads predictions.npz written 
by evaluate_network_dyn.py (no GPU).

Usage:
    python scripts/joint_metrics.py \\
        --pred experiments/results/P2_DYN_V6/predictions.npz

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


def cohort_of(names: list[str]) -> np.ndarray:
    return np.array([0 if n.startswith("YA_") else 1 for n in names])


def joint_metrics(logits: np.ndarray, labels: np.ndarray, names: list[str], n_boot: int = 1000) -> dict:
    probs = torch.softmax(torch.from_numpy(logits).double(), dim=1).numpy()
    pred = probs.argmax(1)
    coh = cohort_of(names)
    res = {"n_samples": int(len(labels)),
           "overall": compute_metrics(labels, pred, probs, names, n_boot=n_boot),
           "cohort_error": float((coh[pred] != coh[labels]).mean())}
    for c, cohort in enumerate(("ya", "aging")):
        idx = coh[labels] == c
        res[cohort] = {"accuracy": float((pred[idx] == labels[idx]).mean()),
                       "cohort_error": float((coh[pred[idx]] != c).mean())}
    if "YA_REST" in names and "AG_REST" in names:
        ya, ag = names.index("YA_REST"), names.index("AG_REST")
        res["rest_swap"] = {"YA_REST→AG_REST": float((pred[labels == ya] == ag).mean()),
                            "AG_REST→YA_REST": float((pred[labels == ag] == ya).mean())}
    return res


def main(args):
    d = np.load(args.pred, allow_pickle=True)
    names = [str(n) for n in d["class_names"]]
    if "unit_path_ll" not in d.files:
        sys.exit("predictions.npz has no unit_path_ll (masked logits only): "
                 "re-run evaluate_network_dyn.py with the current model code.")
    tau = float(d["tau"]) if "tau" in d.files else 1.0     # τ only rescales probabilities (AUC), not the argmax
    if "tau" not in d.files:
        print("Note: no tau in predictions.npz; probabilities (AUC) use τ = 1, accuracy is unaffected.")
    scores = d["unit_path_ll"].sum(-1).astype(np.float64) / tau
    scores = scores - scores.max(1, keepdims=True)        # softmax-stable, argmax unchanged
    res = joint_metrics(scores, d["labels"], names, args.n_boot)
    out = Path(args.pred).parent / "joint_12way.json"
    out.write_text(json.dumps(res, indent=2))

    ov = res["overall"]["overall"]
    print(f"\n12-way (no cohort mask), N = {res['n_samples']}")
    print(f"  Accuracy   {ov['accuracy']:.4f}  95% CI [{ov['accuracy_ci_95'][0]:.4f}, {ov['accuracy_ci_95'][1]:.4f}]")
    print(f"  F1 macro   {ov['f1_macro']:.4f}   AUC macro {ov['auc_roc_macro']:.4f}"
          f"   Kappa {ov['cohen_kappa']:.4f}   MCC {ov['mcc']:.4f}")
    print(f"  Cohort error {res['cohort_error']:.4f}  (YA {res['ya']['cohort_error']:.4f}, "
          f"Aging {res['aging']['cohort_error']:.4f})")
    print(f"  Accuracy within YA samples {res['ya']['accuracy']:.4f}, Aging samples {res['aging']['accuracy']:.4f}")
    if "rest_swap" in res:
        print("  REST swap: " + "  ".join(f"{k} {v:.3f}" for k, v in res["rest_swap"].items()))
    print("  Per class: " + "  ".join(f"{n} {m['accuracy']:.3f}"
                                      for n, m in res["overall"]["per_class"].items()))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="12-way metrics without the cohort mask.")
    p.add_argument("--pred", required=True, help="predictions.npz from evaluate_network_dyn.py")
    p.add_argument("--n-boot", type=int, default=1000)
    main(p.parse_args())
