#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project 3 — Evaluation on Held-out Runs
========================================================================
Scores the main model (Stage 2), and optionally the condition-specific 
rival, on the same segments of the cached test (or val) runs.

Author: Behnam Kazemivash
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backbone.diffeq_engines import transition_loglik_control                       # noqa: E402
from backbone.model_network_cde import (ConditionSpecificRival, ForecastBaseline,   # noqa: E402
                                        NetworkCDEModel, path_measures)
from lib.data_io import LatentCache, LatentSegments, drop_windows                   # noqa: E402


BINS = [0, 5, 10, 25, 50, 75, 10 ** 6]             # transition-start bins (windows); last = "75+"


def subject_ci(values: np.ndarray, subjects: np.ndarray, n_boot: int, rng) -> list:
    """Mean of subject means and its 95% CI from resampling subjects."""
    subs, inv = np.unique(subjects, return_inverse=True)
    per_sub = np.bincount(inv, values) / np.bincount(inv)
    boot = per_sub[rng.integers(0, len(subs), (n_boot, len(subs)))].mean(1)
    return [float(per_sub.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def run_accuracy(logits: np.ndarray, run: np.ndarray, labels_run: np.ndarray, runs) -> float:
    """Accuracy over the given runs with logits averaged over each run's segments."""
    n = int(run.max()) + 1
    agg = np.zeros((n, logits.shape[1]))
    np.add.at(agg, run, logits)
    return float((agg[runs].argmax(1) == labels_run[runs]).mean())


def msr_from_ll(ll: torch.Tensor, var: torch.Tensor, d: int) -> torch.Tensor:
    """Mean squared residual per unit (summed over d) from a Gaussian log-likelihood with
    known variance: ll (n_lags, B, K), var broadcastable to it → (B, n_lags, K)."""
    return (-(2 * ll + d * torch.log(2 * math.pi * var)) * var).permute(1, 0, 2)


@torch.no_grad()
def residual_pass(model, rival, bases, X, y, chunk):
    """Mean squared residuals per segment, lag and unit for every model, (S, n_lags, K) each."""
    d, intr = X.shape[-1], model.intrinsic
    h = torch.tensor([lag * model.dt for lag in model.lags], device=X.device).view(-1, 1, 1)
    var_sde = intr.sigma.pow(2).view(1, 1, -1) * h                         # (n_lags, 1, K)
    out = {}
    for s in range(0, len(X), chunk):
        x, yy = X[s:s + chunk], y[s:s + chunk]
        add = lambda k, v: out.setdefault(k, []).append(v)
        add("main", msr_from_ll(model(x, yy).ll, var_sde, d))
        ll0, _ = transition_loglik_control(x, lambda z, t: intr(z), intr.sigma,
                                           model.lags, model.dt, model.max_substep)
        add("intrinsic", msr_from_ll(ll0, var_sde, d))
        if rival is not None:
            o = rival(x)
            nl, _, B, K = o["ll"].shape
            llt = o["ll"].gather(1, yy.view(1, 1, -1, 1).expand(nl, 1, B, K))[:, 0]
            add("rival", msr_from_ll(llt, rival.dynamics.sigma[yy].pow(2).unsqueeze(0) * h, d))
        for bname, b in bases.items():
            add(bname, msr_from_ll(b(x)["ll"], torch.exp(2 * b.log_sd).unsqueeze(1), d))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def calibrated(msr: np.ndarray, v: np.ndarray, d: int) -> np.ndarray:
    """Calibrated −ll per segment and lag, (S, n_lags): variance v (n_lags, K) refit on val."""
    return (0.5 * (msr / v + d * np.log(2 * np.pi * v))).mean(-1)


@torch.no_grad()
def main(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = NetworkCDEModel.from_checkpoint(args.main, device)
    rival = None
    if args.rival:
        rival, ckr = ConditionSpecificRival.from_checkpoint(args.rival, device)
        if (tuple(rival.lags), rival.max_substep, rival.dt) != (model.lags, model.max_substep, model.dt):
            raise ValueError(f"Rival lags/dt {rival.lags}, {rival.dt} differ from the main model "
                             f"{model.lags}, {model.dt}.")
    perturbed = args.drop_frac > 0 or args.stride > 1
    if perturbed and (args.calibrate or args.baselines):
        raise ValueError("--drop-frac/--stride are not combined with --calibrate or --baselines.")
    lags_phys = tuple(int(l) for l in args.eval_lags) if args.eval_lags else model.lags
    if any(l % args.stride for l in lags_phys):
        raise ValueError(f"Lags {lags_phys} must be multiples of --stride {args.stride} "
                         f"(set --eval-lags, e.g. 10 30).")
    lags = tuple(l // args.stride for l in lags_phys)
    model.lags, model.dt = lags, model.dt * args.stride
    if rival is not None:
        rival.lags, rival.dt = lags, rival.dt * args.stride
    if args.max_substep is not None:            # longest Euler step, in (strided) windows
        model.max_substep = float(args.max_substep)
        if rival is not None:
            rival.max_substep = float(args.max_substep)
    bases = {}
    for path in args.baselines:
        b, ckb = ForecastBaseline.from_checkpoint(path, device)
        if (b.lags, b.max_substep) != (model.lags, model.max_substep):
            raise ValueError(f"Baseline {path} has lags {b.lags}, evaluation uses {model.lags}; "
                             f"train it with --set STAGE1.DYN.lags=[...] to match.")
        bases[os.path.basename(os.path.dirname(os.path.abspath(path)))] = b
    cache = LatentCache(args.cache or ck["cache_dir"], args.split)
    names = cache.class_names
    if rival is not None and ckr["class_names"] != names:
        raise ValueError("Rival and main model were trained on different classes.")
    L = int(args.seg_len or ck["config"]["DATA"]["seg_len"])
    seg = LatentSegments(cache, device)
    X, y, run, start = seg.eval_segments(L, args.per_run)
    print(f"{args.split}: {seg.n_runs} runs, {len(X):,} segments of {L} windows "
          f"({L * cache.window_dt:.0f} s) | lags {lags_phys} | m={model.m}")
    if args.stride > 1:
        X = X[:, ::args.stride].contiguous()
        print(f"stride {args.stride}: {X.shape[1]} windows per segment, Δt {model.dt:.2f} s, "
              f"lags {model.lags} (same horizons, {[round(l * model.dt, 2) for l in model.lags]} s)")
    XE = X
    if args.drop_frac > 0:
        XE, obs = drop_windows(X, args.drop_frac, args.drop_seed, args.drop_burst)
        print(f"drop {args.drop_frac:.2f} in gaps of {args.drop_burst} (seed {args.drop_seed}): "
              f"encoder sees {obs.float().mean():.3f} of windows, missing ones filled forward")

    keys = ["nll_main", "kl", "nll_int", "cost_rate", "complexity", "complexity_intrinsic",
            "cost", "static_cost", "static_shift"]
    res = {k: [] for k in keys + ["nll_main_lag", "logits", "probe_logits"]}
    if rival is not None:
        res.update({"nll_rival": [], "nll_rival_lag": [], "logits_rival": []})
        prof = {lag: [] for lag in model.lags}                          
    for bname in bases:
        res[f"nll_base_{bname}_lag"] = []
    intr = model.intrinsic
    for s in range(0, len(X), args.chunk):
        x, yy, xe = X[s:s + args.chunk], y[s:s + args.chunk], XE[s:s + args.chunk]
        out = model(x, yy, x_enc=xe)             
        res["nll_main_lag"].append(-out.ll.mean(-1).T)                          
        res["nll_main"].append(-out.ll.mean(-1).mean(0))
        res["kl"].append(out.kl.mean(-1).mean(0))
        res["cost_rate"].append(out.cost_rate)
        res["logits"].append(out.logits); res["probe_logits"].append(out.probe_logits)
        ll0, _ = transition_loglik_control(x, lambda z, t: intr(z), intr.sigma,
                                           model.lags, model.dt, model.max_substep)
        res["nll_int"].append(-ll0.mean(-1).mean(0))
        for k, v in path_measures(model, x, yy, x_enc=xe).items():
            res[k].append(v)
        for bname, b in bases.items():
            res[f"nll_base_{bname}_lag"].append(-b(x)["ll"].mean(-1).T)        # (B, n_lags)
        if rival is not None:
            o = rival(x)
            nl, _, B, K = o["ll"].shape
            llt = o["ll"].gather(1, yy.view(1, 1, -1, 1).expand(nl, 1, B, K))[:, 0]
            res["nll_rival_lag"].append(-llt.mean(-1).T)
            res["nll_rival"].append(-llt.mean(-1).mean(0))
            res["logits_rival"].append(o["logits"])
            fm = model.drift_fn(model.encoder(xe, yy))
            lm, starts = transition_loglik_control(x, fm, intr.sigma, model.lags, model.dt,
                                                   model.max_substep, reduce=False,
                                                   substep_aware=model.substep_aware)
            lr, _ = transition_loglik_control(x, lambda z, t: rival.true_drift(z, yy),
                                              rival.dynamics.sigma[yy], model.lags, model.dt,
                                              model.max_substep, reduce=False)
            for lag, a, b in zip(model.lags, lm, lr):
                prof[lag].append((b - a).mean(-1))                      # (B, S_ℓ) main − rival
    seg_out = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
    if rival is not None:
        for lag in model.lags:
            seg_out[f"gap_lag{lag}"] = torch.cat(prof[lag]).cpu().numpy()
            seg_out[f"starts_lag{lag}"] = starts[model.lags.index(lag)].cpu().numpy()
    lab, run_np = y.cpu().numpy(), run.cpu().numpy()
    subj = cache.subject_ids[run_np]
    seg_out.update(labels=lab, run=run_np, start=start.cpu().numpy(), subject=subj)

    cal = None
    if args.calibrate:
        d = X.shape[-1]
        val = LatentSegments(LatentCache(args.cache or ck["cache_dir"], "val"), device)
        Xv, yv, _, _ = val.eval_segments(L, args.per_run)
        print(f"calibration: variance per model, lag and unit refit on {len(Xv):,} val segments")
        v_star = {k: m.mean(0) / d for k, m in residual_pass(model, rival, bases, Xv, yv, args.chunk).items()}
        msr_test = residual_pass(model, rival, bases, X, y, args.chunk)
        cal = {k: calibrated(msr_test[k], v_star[k], d) for k in msr_test}         # (S, n_lags)
        mse = {k: msr_test[k].mean(-1) / d for k in msr_test}                      # (S, n_lags)
        for k in cal:
            seg_out[f"cal_nll_{k}"], seg_out[f"mse_{k}"] = cal[k], mse[k]

    # ---- summary
    rng = np.random.default_rng(0)
    labels_run = cache.labels
    rest = names.index("REST") if "REST" in names else None
    rest_base = (float(seg_out["complexity_intrinsic"][lab == rest].mean())
                 if rest is not None else float("nan"))
    summary = {"main": os.path.abspath(args.main), "rival": args.rival and os.path.abspath(args.rival),
               "split": args.split, "seg_len": L, "n_segments": int(len(lab)),
               "lags": list(model.lags), "rest_baseline_complexity": rest_base,
               "perturbation": {"drop_frac": args.drop_frac, "drop_seed": args.drop_seed,
                                "drop_burst": args.drop_burst,
                                "stride": args.stride, "dt": model.dt,
                                "max_substep": float(model.max_substep),
                                "horizons_s": [round(l * model.dt, 3) for l in model.lags]},
               "conditions": {}}
    groups = [(n, lab == c) for c, n in enumerate(names)] + [("ALL", np.ones_like(lab, bool))]
    for name, msk in groups:
        runs = np.unique(run_np[msk])
        g = {"n_runs": int(len(runs)), "n_segments": int(msk.sum())}
        for k in ("nll_main", "kl", "nll_int", "cost_rate", "complexity", "complexity_intrinsic",
                  "static_shift", "static_cost"):
            g[k] = float(seg_out[k][msk].mean())
        g["objective"] = g["nll_main"] + g["kl"]
        g["nll_main_per_lag"] = seg_out["nll_main_lag"][msk].mean(0).tolist()
        g["complexity_change_from_rest"] = g["complexity"] - rest_base
        g["acc"] = run_accuracy(seg_out["logits"], run_np, labels_run, runs)
        g["probe_acc"] = run_accuracy(seg_out["probe_logits"], run_np, labels_run, runs)
        for bname in bases:
            bl = seg_out[f"nll_base_{bname}_lag"][msk]
            g.setdefault("baselines", {})[bname] = {
                "nll": float(bl.mean()), "nll_per_lag": bl.mean(0).tolist(),
                "main_minus": subject_ci(seg_out["nll_main"][msk] - bl.mean(1), subj[msk],
                                         args.n_boot, rng),
                "main_minus_per_lag": (seg_out["nll_main_lag"][msk] - bl).mean(0).tolist()}
        g["control_vs_intrinsic"] = subject_ci(seg_out["nll_main"][msk] - seg_out["nll_int"][msk],
                                               subj[msk], args.n_boot, rng)
        if rival is not None:
            g["nll_rival"] = float(seg_out["nll_rival"][msk].mean())
            g["nll_rival_per_lag"] = seg_out["nll_rival_lag"][msk].mean(0).tolist()
            g["acc_rival"] = run_accuracy(seg_out["logits_rival"], run_np, labels_run, runs)
            d = seg_out["nll_main"][msk] - seg_out["nll_rival"][msk]
            g["main_minus_rival"] = subject_ci(d, subj[msk], args.n_boot, rng)
            g["main_minus_rival_strict"] = subject_ci(d + seg_out["kl"][msk], subj[msk], args.n_boot, rng)
            lag0 = model.lags[0]
            st, gp = seg_out[f"starts_lag{lag0}"], seg_out[f"gap_lag{lag0}"][msk]
            g[f"gap_by_start_lag{lag0}"] = {(f"{a}-{b}" if b < 10 ** 6 else f"{a}+"):
                                            float(gp[:, (st >= a) & (st < b)].mean())
                                           for a, b in zip(BINS[:-1], BINS[1:]) if ((st >= a) & (st < b)).any()}
        if cal is not None:
            g["calibrated"] = {k: {"nll": float(cal[k][msk].mean()),
                                   "nll_per_lag": cal[k][msk].mean(0).tolist(),
                                   "mse_per_lag": mse[k][msk].mean(0).tolist()} for k in cal}
            g["calibrated_main_minus"] = {
                k: {"ci": subject_ci(cal["main"][msk].mean(1) - cal[k][msk].mean(1), subj[msk],
                                     args.n_boot, rng),
                    "per_lag": (cal["main"][msk] - cal[k][msk]).mean(0).tolist(),
                    "mse_ratio_per_lag": (mse["main"][msk].mean(0) / mse[k][msk].mean(0)).tolist()}
                for k in cal if k != "main"}
        summary["conditions"][name] = g

    # ---- report
    print(f"\nHeld-out −log-likelihood per transition and unit (nats; lower is better)")
    hdr = f"{'condition':<12}{'main':>8}{'+KL':>8}{'intrins.':>9}"
    hdr += f"{'rival':>8}{'main−rival [95% CI]':>27}{'strict':>9}" if rival is not None else ""
    print(hdr)
    for name, g in summary["conditions"].items():
        line = f"{name:<12}{g['nll_main']:>8.3f}{g['objective']:>8.3f}{g['nll_int']:>9.3f}"
        if rival is not None:
            m, lo, hi = g["main_minus_rival"]
            line += f"{g['nll_rival']:>8.3f}{f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]':>27}" \
                    f"{g['main_minus_rival_strict'][0]:>+9.3f}"
        print(line)
    print(f"\nAccuracy (runs), control cost and complexity (rest baseline {rest_base:.3f} nats/s)")
    print(f"{'condition':<12}{'acc':>7}{'probe':>7}" + (f"{'rival':>7}" if rival is not None else "")
          + f"{'cost':>8}{'static':>8}{'cmplx':>8}{'Δ rest':>8}{'shift':>7}")
    for name, g in summary["conditions"].items():
        print(f"{name:<12}{g['acc']:>7.3f}{g['probe_acc']:>7.3f}"
              + (f"{g['acc_rival']:>7.3f}" if rival is not None else "")
              + f"{g['cost_rate']:>8.3f}{g['static_cost']:>8.3f}{g['complexity']:>8.3f}"
              f"{g['complexity_change_from_rest']:>+8.3f}{g['static_shift']:>7.2f}")

    for bname in bases:
        print(f"\nMain − {bname} (overall [95% CI] | per lag {model.lags})")
        for cname, g in summary["conditions"].items():
            b = g["baselines"][bname]; m, lo, hi = b["main_minus"]
            print(f"{cname:<12}{f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]':>26}   "
                  + " ".join(f"{v:+.3f}" for v in b["main_minus_per_lag"]))
    if rival is not None:
        lag0 = model.lags[0]
        bins = list(summary["conditions"]["ALL"][f"gap_by_start_lag{lag0}"])
        print(f"\nMain − rival by transition start within the segment (lag {lag0}; windows)")
        print(f"{'condition':<12}" + "".join(f"{b:>9} " for b in bins))
        for name, g in summary["conditions"].items():
            print(f"{name:<12}" + "".join(f"{g[f'gap_by_start_lag{lag0}'][b]:>+9.3f} " for b in bins))

    if cal is not None:
        others = [k for k in cal if k != "main"]
        print(f"\nCalibrated −ll (variance refit on val): main − other, mean over lags [95% CI]")
        print(f"{'condition':<12}" + "".join(f"{k[:22]:>28}" for k in others))
        for cname, g in summary["conditions"].items():
            print(f"{cname:<12}" + "".join(
                f"{'{:+.3f} [{:+.3f}, {:+.3f}]'.format(*g['calibrated_main_minus'][k]['ci']):>28}" for k in others))
        print(f"\nPoint forecast, MSE ratio main / other per lag {model.lags} (ALL; < 1 = main better)")
        for k in others:
            r = summary["conditions"]["ALL"]["calibrated_main_minus"][k]["mse_ratio_per_lag"]
            print(f"  {k:<30}" + " ".join(f"{v:6.3f}" for v in r))

    tag = (f"_drop{args.drop_frac:g}" + (f"b{args.drop_burst}" if args.drop_burst > 1 else "")
           + f"s{args.drop_seed}" if args.drop_frac > 0 else "") \
        + (f"_stride{args.stride}" if args.stride > 1 else "") \
        + (f"_sub{args.max_substep:g}" if args.max_substep is not None else "")
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.main)),
                                       f"eval_{args.split}{tag}")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "segments.npz"), class_names=np.array(names, dtype="U"), **seg_out)
    Path(out_dir, "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved → {out_dir}/segments.npz, summary.json")


if __name__ == "__main__":
    from lib.env import load_env
    load_env()
    p = argparse.ArgumentParser(description="Paper 3 evaluation on held-out runs")
    p.add_argument("--main", required=True, help="Stage 2 best.pt")
    p.add_argument("--rival", default=None, help="rival best.pt (same cache and lags)")
    p.add_argument("--baselines", nargs="*", default=[], help="forecasting baseline best.pt files")
    p.add_argument("--split", default="test", choices=["train", "val", "test"],
                   help="train: fit diagnostics (under- vs overfitting; use --per-run)")
    p.add_argument("--eval-lags", type=int, nargs="*", default=None,
                   help="score every model at these lags (windows), e.g. 3 10 30 60")
    p.add_argument("--calibrate", action="store_true",
                   help="also score every model with its variance per lag and unit refit on val")
    p.add_argument("--drop-frac", type=float, default=0.0,
                   help="irregular sampling: fraction of windows missing for the encoder")
    p.add_argument("--drop-seed", type=int, default=0, help="seed of the drop pattern")
    p.add_argument("--drop-burst", type=int, default=1,
                   help="windows per gap (1 = independent; e.g. 10 = 7 s gaps)")
    p.add_argument("--stride", type=int, default=1,
                   help="coarser sampling: every k-th window, lags divided by k")
    p.add_argument("--max-substep", type=float, default=None,
                   help="longest Euler step in windows (default: as trained, 3); with --stride k, "
                        "3/k keeps the trained step of 2.16 s")
    p.add_argument("--cache", default=None, help="default: the cache of the main model")
    p.add_argument("--seg-len", type=int, default=None, help="default: STAGE2.DATA.seg_len")
    p.add_argument("--per-run", type=int, default=None,
                   help="evenly spaced segments per run (default: all non-overlapping)")
    p.add_argument("--chunk", type=int, default=32, help="segments per forward pass")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    main(p.parse_args())
