#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation of the condition-specific SDE classifier (network_dyn).

On the test sets, reports classification per cohort (accuracy with bootstrap CI,
F1, AUC, κ, MCC, per-condition accuracy with label-permutation p-values), order
dependence from shuffled windows, the timing control with --timing-control, 
per-network evidence, and the learned dynamics. Writes metrics.json, 
evaluation_report.txt, predictions.npz and figures to <output>/<tag>/.

Usage:
    python scripts/evaluate_network_dyn.py \\
        --ckpt experiments/checkpoints/P2_DYN_V6/<best>.pth \\
        --data data/ya_test_set_v2.parquet data/aging_test_set_v2.parquet

Author: Behnam Kazemivash
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate import (                                         # noqa: E402
    compute_metrics, plot_confusion_matrix, plot_roc_curves,
    plot_per_class_metrics, plot_summary_dashboard,
)
from eval_common import (                                      # noqa: E402
    ablate_conditions, cohort_predictions, permutation_pvalues, TimingShiftDataset,
)
from train import collate_fn                                   # noqa: E402
from lib.env import load_env                                   # noqa: E402
from lib.data_io import DynamicFunctionalConnectivityDataset   # noqa: E402
from backbone.model_network_sde import NetworkDynamicsClassifier  # noqa: E402


def load_checkpoint(ckpt_path: str, data_files: list[str], device, full_length: bool = False):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    conf = ckpt["config"]
    if conf["MODEL"].get("arch") != "network_dyn":
        raise ValueError("Checkpoint is not a network_dyn model.")
    ds_kw = dict(conf["DATASET"])
    ds_kw["run_start"] = "onset"                 # evaluation: run onset
    if full_length:
        ds_kw["crop_len"] = None                 # drift has no time input: any length
    elif ds_kw.get("crop_len") is not None:
        ds_kw["crop_mode"] = "onset"
    dataset = DynamicFunctionalConnectivityDataset(
        data_file=data_files[0] if len(data_files) == 1 else data_files, **ds_kw)
    kw = {k: v for k, v in conf["MODEL"].items()
          if k not in ("arch", "n_classes", "cohort_classes")}
    kw["window_dt"] = dataset.tr_common
    model = NetworkDynamicsClassifier(n_classes=dataset.n_classes,
                                      cohort_classes=dataset.cohort_classes, **kw)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), dataset, conf, ckpt


def _shuffle(fc: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    if gen is None:
        return fc
    B, T = fc.shape[:2]
    order = torch.argsort(torch.rand(B, T, generator=gen), dim=1)
    return fc[torch.arange(B).unsqueeze(1), order]


def collate_fixed_age(batch, age: float) -> dict:
    """collate_fn with the same age input for every sample."""
    out = collate_fn(batch)
    out["ages"] = torch.full_like(out["ages"], age)
    return out


@torch.no_grad()
def run(model, loader, device, shuffle_seed=None, with_drift=False) -> dict:
    gen = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    out = {k: [] for k in ("labels", "cohorts", "logits", "unit_loglik", "unit_path_ll", "ratio")}
    lag, dt, d = model.lags[0], model.window_dt, model.z_proj.out_features
    for batch in loader:
        fc   = _shuffle(batch["dfc"], gen).to(device, non_blocking=True)
        ages = batch["ages"].to(device)
        coh  = batch["cohorts"].to(device)
        o = model(fc, ages, coh)
        out["labels"].append(batch["labels"])
        out["cohorts"].append(coh.cpu())
        out["logits"].append(o.logits.float().cpu())
        out["unit_loglik"].append(o.unit_loglik.float().cpu())
        out["unit_path_ll"].append(o.unit_path_ll.float().cpu())
        if with_drift:
            y = batch["labels"].to(device)
            f = model.dynamics(o.x, model.unit_emb, ages)       # (C,B,T,K,d)
            f_y = f[y, torch.arange(len(y), device=device)]     # (B,T,K,d)
            s_y = o.sigma[y]                                    # (B,K)
            ratio = (f_y.norm(dim=-1).mean(1) * np.sqrt(lag * dt)
                     / (s_y * np.sqrt(d)))
            out["ratio"].append(ratio.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def condition_summary(logits, y, coh, cohort_classes, names) -> dict:
    pred, probs = cohort_predictions(logits, y, coh, cohort_classes)
    logp = np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))
    return {names[c]: {"accuracy": float((pred[y == c] == c).mean()),
                       "logp_true": float(logp[y == c].mean())} for c in np.unique(y)}


def shuffle_delta(model, loader, device, y, coh, cohort_classes, names,
                  n_shuffle: int, seed: int, base_logits=None) -> dict:
    base = condition_summary(run(model, loader, device)["logits"] if base_logits is None
                             else base_logits, y, coh, cohort_classes, names)
    shuf = [condition_summary(run(model, loader, device, shuffle_seed=seed + i)["logits"],
                              y, coh, cohort_classes, names) for i in range(n_shuffle)]
    return {n: {"accuracy": base[n]["accuracy"],
                "accuracy_shuffled": float(np.mean([s[n]["accuracy"] for s in shuf])),
                "logp_drop": base[n]["logp_true"]
                - float(np.mean([s[n]["logp_true"] for s in shuf]))}
            for n in base}


def network_evidence(unit_ll, y, coh, cohort_classes, names, units) -> dict:
    """Per condition: mean over its samples of ll[true, k] − mean_{c' ≠ true} ll[c', k]."""
    res = {}
    for c in np.unique(y):
        cls = cohort_classes[int(coh[y == c][0])]
        others = [o for o in cls if o != c]
        ll = unit_ll[y == c]                                       # (n, C, K)
        ev = (ll[:, c] - ll[:, others].mean(1)).mean(0)            # (K,)
        res[names[c]] = {units[k]: float(ev[k]) for k in np.argsort(-ev)}
    return res


def write_report(r: dict, path: Path) -> str:
    L = ["=" * 66, "  Condition-Specific Dynamics Classifier — Test-Set Evaluation", "=" * 66,
         f"  Checkpoint : {r['checkpoint']}  (epoch {r['epoch']})", ""]
    for cohort, m in r["cohorts"].items():
        ov = m["overall"]
        L += [f"--- {cohort} ({len(m['per_class'])} classes, "
              f"N = {sum(v['support'] for v in m['per_class'].values())}) ---",
              f"  Accuracy   {ov['accuracy']:.4f}  95% CI "
              f"[{ov['accuracy_ci_95'][0]:.4f}, {ov['accuracy_ci_95'][1]:.4f}]",
              f"  F1 macro   {ov['f1_macro']:.4f}   AUC macro {ov['auc_roc_macro']:.4f}"
              f"   Kappa {ov['cohen_kappa']:.4f}   MCC {ov['mcc']:.4f}", ""]
    sh = r["shuffle_check"]
    L += [f"--- Per condition (p, label permutation) and shuffle check "
          f"({r['n_shuffle']} permutations) ---",
          f"  {'Condition':<16}{'acc':>8}{'p':>8}{'shuffled':>10}{'Δlogp':>9}{'σ ratio':>9}"]
    for n, v in sh.items():
        L.append(f"  {n:<16}{v['accuracy']:>8.3f}{r['permutation'][n]['p_value']:>8.3f}"
                 f"{v['accuracy_shuffled']:>10.3f}{v['logp_drop']:>9.3f}"
                 f"{r['drift_to_diffusion'][n]:>9.3f}")
    L.append("")
    tc = r.get("timing_control")
    if tc:
        L += [f"--- Timing control ({', '.join(tc['modes'])}; {tc['n_draws']} draws) ---",
              f"  {'Condition':<16}{'acc':>8}" + "".join(f"{m[:6]:>8}" for m in tc["modes"])
              + f"{'Δlogp':>9}" + "".join(f"{m[:6]:>8}" for m in tc["modes"])]
        for n, v in tc["onset"].items():
            L.append(f"  {n:<16}{v['accuracy']:>8.3f}"
                     + "".join(f"{tc[m][n]['accuracy']:>8.3f}" for m in tc["modes"])
                     + f"{v['logp_drop']:>9.3f}"
                     + "".join(f"{tc[m][n]['logp_drop']:>8.3f}" for m in tc["modes"]))
        L.append("")
    L += ["--- Network evidence (top 3 units per condition) ---"]
    for n, ev in r["network_evidence"].items():
        top = list(ev.items())[:3]
        L.append(f"  {n:<16}" + "  ".join(f"{k} {v:+.3f}" for k, v in top))
    L += ["", "=" * 66]
    text = "\n".join(L)
    path.write_text(text)
    return text


def main(args):
    load_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model, dataset, conf, ckpt = load_checkpoint(args.ckpt, args.data, device,
                                                 full_length=args.full_length)
    if args.ablate:
        ablate_conditions(model, args.ablate, dataset.cohort_classes)
    tag = conf["EXPERIMENT"]["tag"]
    suffix = (("_full" if args.full_length else "") + (f"_ablate-{args.ablate}" if args.ablate else "")
              + ("_fixage" if args.fix_age is not None else ""))
    out_dir = Path(args.output) / (tag + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    names, units, cc = dataset.class_names_list, model.units.unit_names, dataset.cohort_classes
    print(f"Evaluating {tag} (epoch {ckpt['epoch'] + 1}) on {dataset.dataset_name}: "
          f"{len(dataset):,} samples")

    collate = collate_fn
    if args.fix_age is not None:
        a0 = (float(dataset.data["Age_normalized"].median()) if args.fix_age == "median"
              else float(args.fix_age))
        print(f"Age input fixed at {a0:.3f} (normalized) for every sample")
        collate = partial(collate_fixed_age, age=a0)
    loader_kw = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                     collate_fn=collate, pin_memory=device.type == "cuda")
    loader = DataLoader(dataset, **loader_kw)
    arr = run(model, loader, device, with_drift=True)
    y, coh = arr["labels"], arr["cohorts"]
    pred, probs = cohort_predictions(arr["logits"], y, coh, cc)

    r = {"checkpoint": Path(args.ckpt).name, "epoch": int(ckpt["epoch"]) + 1,
         "datasets": [str(p) for p in args.data], "n_shuffle": args.n_shuffle,
         "joint": compute_metrics(y, pred, probs, names, n_boot=args.n_boot), "cohorts": {}}
    for c, (cohort, cls) in enumerate(zip(dataset.cohorts, cc)):
        idx = coh == c
        local = [names[k].split("_", 1)[1] for k in cls]
        y_l, p_l, pr_l = y[idx] - cls[0], pred[idx] - cls[0], probs[idx][:, cls]
        m = compute_metrics(y_l, p_l, pr_l, local, n_boot=args.n_boot)
        r["cohorts"][cohort] = m
        if not args.no_figures:
            fd = out_dir / cohort
            fd.mkdir(exist_ok=True)
            plot_confusion_matrix(y_l, p_l, local, fd)
            plot_roc_curves(y_l, pr_l, local, fd)
            plot_per_class_metrics(m, local, fd)
            plot_summary_dashboard(m, local, fd)

    rng = np.random.default_rng(args.seed)
    r["permutation"] = {}
    for cls in cc:
        idx = np.isin(y, cls)
        pv = permutation_pvalues(y[idx], pred[idx], cls, args.n_perm, rng)
        r["permutation"].update({names[c]: v for c, v in pv.items()})

    print(f"Shuffle check: {args.n_shuffle} permutations ...")
    r["shuffle_check"] = shuffle_delta(model, loader, device, y, coh, cc, names,
                                       args.n_shuffle, args.seed, base_logits=arr["logits"])

    if args.timing_control:
        print(f"Timing control: {', '.join(args.timing_modes)}, {args.n_draws} draws ...")
        tc = {"modes": list(args.timing_modes), "n_draws": args.n_draws,
              "onset": r["shuffle_check"]}
        for mode in args.timing_modes:
            draws = [shuffle_delta(model, DataLoader(TimingShiftDataset(dataset, mode, k, args.seed),
                                                     **loader_kw),
                                   device, y, coh, cc, names, args.n_shuffle, args.seed)
                     for k in range(args.n_draws)]
            tc[mode] = {n: {key: float(np.mean([dd[n][key] for dd in draws]))
                            for key in ("accuracy", "logp_drop")} for n in draws[0]}
        r["timing_control"] = tc

    r["network_evidence"] = network_evidence(arr["unit_loglik"], y, coh, cc, names, units)
    r["drift_to_diffusion"] = {names[c]: float(arr["ratio"][y == c].mean()) for c in np.unique(y)}
    r["dynamics"] = {
        "unit_names": units, "class_names": names,
        "sigma": model.dynamics.sigma.detach().cpu().tolist(),
        "coupling": model.dynamics.coupling.detach().cpu().tolist(),
        "ratio_per_unit": {names[c]: arr["ratio"][y == c].mean(0).tolist() for c in np.unique(y)},
    }

    (out_dir / "metrics.json").write_text(json.dumps(r, indent=2))
    np.savez_compressed(out_dir / "predictions.npz",
                        subject_ids=dataset.data["Subject_ID"].astype(str).values,
                        ages_years=dataset.data["Age"].values, pred=pred, probs=probs,
                        class_names=np.array(names), unit_names=np.array(units),
                        tau=float(model.log_tau.exp()), **arr)
    print("\n" + write_report(r, out_dir / "evaluation_report.txt"))
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate a network_dyn checkpoint.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, nargs="+",
                    help="Test parquets in training order: HCP-YA, HCP-Aging")
    ap.add_argument("--output", default="experiments/results")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-shuffle", type=int, default=2)
    ap.add_argument("--timing-control", action="store_true")
    ap.add_argument("--timing-modes", nargs="+", default=["grid", "start"],
                    choices=TimingShiftDataset.MODES)
    ap.add_argument("--n-draws", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--full-length", action="store_true",
                    help="score full-length sequences even if training used crops")
    ap.add_argument("--ablate", choices=["drift", "sigma"], default=None,
                    help="drift: equal drifts within each cohort; sigma: equal σ")
    ap.add_argument("--fix-age", default=None,
                    help="'median' or a normalized age: same age input for every sample "
                         "(tests whether the age input separates the cohorts)")
    main(ap.parse_args())
