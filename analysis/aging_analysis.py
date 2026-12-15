#!/usr/bin/env python3
"""
Aging analysis within each cohort, for one or more trained runs.

A. From saved predictions (predictions.npz of evaluate_network_dyn.py):
   - accuracy per age bin, with bootstrap 95% CIs;
   - Spearman rho between age and decision margin per cohort and per condition;
   - Spearman rho between age and the drift-to-diffusion ratio, per condition.
B. Age-input sweep: the model's age input is set to fixed values for every input
   and accuracy and mean margin are recomputed per condition. Shows how much each
   condition's decision uses the age input.

Within-cohort measures only, so nothing depends on likelihood calibration across cohorts.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

BINS = {"YA": None,                                         # tertiles
        "AG": [36, 50, 60, 70, 80, 200]}


def margin(logits: np.ndarray, y: np.ndarray, 
           coh: np.ndarray, cohort_classes) -> np.ndarray:
    m = np.empty(len(y))
    for c, cls in enumerate(cohort_classes):
        idx = np.where(coh == c)[0]
        L = logits[np.ix_(idx, cls)]
        t = np.searchsorted(cls, y[idx])
        true = L[np.arange(len(idx)), t]
        L2 = L.copy(); L2[np.arange(len(idx)), t] = -np.inf
        m[idx] = true - L2.max(1)
    return m


def boot_ci(x: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(r, [2.5, 97.5]))


def cohort_classes_from_names(names: list[str]) -> list[list[int]]:
    ya = [i for i, n in enumerate(names) if n.startswith("YA_")]
    ag = [i for i, n in enumerate(names) if n.startswith("AG_")]
    return [ya, ag]


def part_a(run_dir: Path) -> dict:
    d = np.load(run_dir / "predictions.npz", allow_pickle=True)
    names = [str(n) for n in d["class_names"]]
    y, coh, pred = d["labels"].astype(int), d["cohorts"].astype(int), d["pred"].astype(int)
    age = d["ages_years"].astype(float)
    cc = cohort_classes_from_names(names)
    mg = margin(d["logits"], y, coh, cc)
    ratio = d["ratio"].mean(1) if "ratio" in d.files and d["ratio"].size else None
    res = {}
    for c, tag in enumerate(("YA", "AG")):
        idx = coh == c
        a, hit = age[idx], (pred[idx] == y[idx]).astype(float)
        edges = (np.quantile(a, [0, 1/3, 2/3, 1]) if BINS[tag] is None else np.array(BINS[tag], float))
        edges[-1] += 1e-6
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (a >= lo) & (a < hi)
            if b.sum() == 0:
                continue
            ci = boot_ci(hit[b])
            bins.append({"age": f"{lo:.0f}–{min(hi, a.max()):.0f}", "n": int(b.sum()),
                         "acc": float(hit[b].mean()), "ci": [float(ci[0]), float(ci[1])]})
        rho, p = spearmanr(a, mg[idx])
        per = {}
        for k in cc[c]:
            s = idx & (y == k)
            r_m, p_m = spearmanr(age[s], mg[s])
            entry = {"n": int(s.sum()), "acc": float((pred[s] == k).mean()),
                     "rho_age_margin": float(r_m), "p_margin": float(p_m)}
            if ratio is not None:
                r_r, p_r = spearmanr(age[s], ratio[s])
                entry.update(rho_age_ratio=float(r_r), p_ratio=float(p_r))
            per[names[k]] = entry
        res[tag] = {"age_range": [float(a.min()), float(a.max())], "bins": bins,
                    "rho_age_margin": float(rho), "p_margin": float(p), "conditions": per}
    return res


def part_b(ckpt: str, data: list[str], ages_years: list, batch_size: int, workers: int) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from evaluate_network_dyn import load_checkpoint, run, collate_fixed_age
    from eval_common import cohort_predictions
    from train import collate_fn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ds, conf, _ = load_checkpoint(ckpt, data, dev)
    lo, hi = ds.age_min, ds.age_max
    names, cc = ds.class_names_list, ds.cohort_classes
    out = {}
    for a in ages_years:
        if a == "own":
            coll, label = collate_fn, "own"
        else:
            yrs = float(a); coll = partial(collate_fixed_age, age=(yrs - lo) / (hi - lo))
            label = f"{yrs:g} y"
        arr = run(model, DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                    collate_fn=coll, pin_memory=dev.type == "cuda"), dev)
        y, coh = arr["labels"], arr["cohorts"]
        pred, _ = cohort_predictions(arr["logits"], y, coh, cc)
        mg = margin(arr["logits"], y, coh, cc)
        out[label] = {"YA": float((pred[coh == 0] == y[coh == 0]).mean()),
                      "AG": float((pred[coh == 1] == y[coh == 1]).mean()),
                      "conditions": {names[k]: {"acc": float((pred[y == k] == k).mean()),
                                                "margin": float(mg[y == k].mean())}
                                     for k in np.unique(y)}}
        print(f"  age input {label:>7}: YA {out[label]['YA']:.4f}  Aging {out[label]['AG']:.4f}")
    return {"age_norm_range_years": [lo, hi], "sweep": out}


def report(res: dict) -> str:
    L = []
    for lab, r in res.items():
        L.append(f"################ {lab}")
        for tag, name in (("YA", "HCP-YA"), ("AG", "HCP-A")):
            a = r["A"][tag]
            L.append(f"=== {name} (age {a['age_range'][0]:.0f}–{a['age_range'][1]:.0f}) | "
                     f"ρ(age, margin) {a['rho_age_margin']:+.3f} (p {a['p_margin']:.3g})")
            L.append("  accuracy by age: " + " | ".join(
                f"{b['age']}: {b['acc']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] n={b['n']}"
                for b in a["bins"]))
            L.append(f"  {'condition':<14}{'n':>5}{'acc':>8}{'ρ margin':>10}{'p':>9}"
                     f"{'ρ ratio':>10}{'p':>9}")
            for n, e in a["conditions"].items():
                L.append(f"  {n:<14}{e['n']:>5}{e['acc']:>8.3f}{e['rho_age_margin']:>+10.3f}"
                         f"{e['p_margin']:>9.3g}"
                         + (f"{e['rho_age_ratio']:>+10.3f}{e['p_ratio']:>9.3g}"
                            if "rho_age_ratio" in e else ""))
        if "B" in r:
            sw = r["B"]["sweep"]
            labels = list(sw)
            L.append("=== age-input sweep (accuracy / mean margin)")
            L.append(f"  {'condition':<14}" + "".join(f"{l:>16}" for l in labels))
            for n in sw[labels[0]]["conditions"]:
                L.append(f"  {n:<14}" + "".join(
                    f"{sw[l]['conditions'][n]['acc']:>9.3f}/{sw[l]['conditions'][n]['margin']:<+6.2f}"
                    for l in labels))
            L.append(f"  {'cohort YA':<14}" + "".join(f"{sw[l]['YA']:>16.4f}" for l in labels))
            L.append(f"  {'cohort Aging':<14}" + "".join(f"{sw[l]['AG']:>16.4f}" for l in labels))
        L.append("")
    return "\n".join(L)


def main(args):
    from lib.env import load_env
    load_env()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    runs = dict(r.split("=", 1) for r in args.runs)
    if args.sweep and len(args.ckpts or []) != len(runs):
        raise SystemExit("--sweep needs one --ckpts entry per --runs entry, in the same order")
    res = {}
    for i, (lab, d) in enumerate(runs.items()):
        print(f"[{lab}] predictions from {d}")
        res[lab] = {"A": part_a(Path(d))}
        if args.sweep:
            print(f"[{lab}] age-input sweep on {args.ckpts[i]}")
            res[lab]["B"] = part_b(args.ckpts[i], args.data, args.sweep_ages,
                                   args.batch_size, args.workers)
    (out / "aging_analysis.json").write_text(json.dumps(res, indent=2))
    rep = report(res)
    (out / "aging_report.txt").write_text(rep)
    print("\n" + rep + f"\nSaved to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="LABEL=results_dir with predictions.npz")
    ap.add_argument("--output", default="experiments/results/aging")
    ap.add_argument("--sweep", action="store_true", help="age-input sweep (needs --ckpts, --data)")
    ap.add_argument("--ckpts", nargs="+")
    ap.add_argument("--data", nargs="+", default=["data/ya_test_set_v2.parquet",
                                                  "data/aging_test_set_v2.parquet"])
    ap.add_argument("--sweep-ages", nargs="+", default=["own", "28", "45", "60", "75", "90"],
                    help="ages in years for the age input, or 'own'")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args())

