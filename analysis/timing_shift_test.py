#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
timing_shift_test.py — Random-start control for task timing
===========================================================
Tests whether a trained BDC model depends on where its windows fall in the
task block schedule, which is identical across subjects within a task.

Usage:
    python analysis/timing_shift_test.py \\
        --ckpt    experiments/checkpoints/BDC_ODE_E300/epoch_038_...pth \\
        --dataset data/ya_test_set_v2.parquet \\
        --output  experiments/analysis/E300/timing_shift

Author: Behnam Kazemivash
"""
from __future__ import annotations

__version__ = "1.0.0"

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from extract_trajectories import collate_fn, load_checkpoint  # noqa: E402

logger = logging.getLogger(__name__)


@torch.no_grad()
def run(model, dfc: torch.Tensor, labels: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-sample outputs for one batch of (B, T, R, R) sequences."""
    out = model(dfc)
    zg = torch.zeros_like(out.z_gnn_pool)
    logits_traj = model.classifier(torch.cat([out.z_pool, zg], dim=-1))
    idx = torch.arange(len(labels), device=dfc.device)
    lab = labels.to(dfc.device)
    z_traj, z_gnn = out.z_traj.float(), out.z_gnn.float()
    return {
        "pred":      out.logits.argmax(-1).cpu().numpy(),
        "pred_traj": logits_traj.argmax(-1).cpu().numpy(),
        "conf_traj": F.softmax(logits_traj, -1)[idx, lab].cpu().numpy(),
        "gap":       (z_gnn.mean(1) - z_traj.mean(1)).norm(dim=-1).cpu().numpy(),
        "path":      (z_traj[:, 1:] - z_traj[:, :-1]).norm(dim=-1).sum(1).cpu().numpy(),
    }


def summarize(r: dict, labels: np.ndarray, names: list[str]) -> dict:
    out = {"acc": float((r["pred"] == labels).mean()),
           "acc_traj": float((r["pred_traj"] == labels).mean()), "per_class": {}}
    for c, n in enumerate(names):
        m = labels == c
        if not m.any():
            continue
        rho = stats.spearmanr(r["path"][m], r["conf_traj"][m])[0] if m.sum() > 4 else np.nan
        out["per_class"][n] = {
            "acc":      float((r["pred"][m] == c).mean()),
            "acc_traj": float((r["pred_traj"][m] == c).mean()),
            "gap":      float(r["gap"][m].mean()),
            "path":     float(r["path"][m].mean()),
            "rho_path_conf": float(rho),
        }
    return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s)


def compare(ref: dict, test: dict, ref_r: dict, test_r: dict, labels, names) -> dict:
    cls = [n for n in names if n in ref["per_class"]]
    g_ref = [ref["per_class"][n]["gap"] for n in cls]
    g_tst = [test["per_class"][n]["gap"] for n in cls]
    sgn = [np.sign(ref["per_class"][n]["rho_path_conf"]) == np.sign(test["per_class"][n]["rho_path_conf"])
           for n in cls]
    res = {
        "gap_rank_spearman": float(stats.spearmanr(g_ref, g_tst)[0]),
        "gap_order_ref":  sorted(cls, key=lambda n: ref["per_class"][n]["gap"]),
        "gap_order_test": sorted(cls, key=lambda n: test["per_class"][n]["gap"]),
        "regime_sign_agreement": f"{sum(sgn)}/{len(cls)}",
    }
    if "WM" in names and "RELATIONAL" in names:
        w, rl = names.index("WM"), names.index("RELATIONAL")
        for tag, r in (("ref", ref_r), ("test", test_r)):
            a, b = r["gap"][labels == w], r["gap"][labels == rl]
            res[f"wm_vs_relational_d_{tag}"] = cohens_d(a, b)
            res[f"wm_vs_relational_p_{tag}"] = float(stats.mannwhitneyu(a, b).pvalue)
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s",
                        datefmt="%d-%b-%Y %H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--crop", type=int, default=100, help="windows per cropped sequence")
    ap.add_argument("--n-starts", type=int, default=5, help="random starts per sample")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, conf, names = load_checkpoint(args.ckpt, device)

    from lib.data_io import DynamicFunctionalConnectivityDataset
    ds = DynamicFunctionalConnectivityDataset(data_file=str(args.dataset), **conf.DATASET)
    dl = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_fn,
                    num_workers=args.num_workers, shuffle=False, pin_memory=device.type == "cuda")

    T = int(conf.DATASET.max_timepoints)
    L, max_start = args.crop, T - args.crop
    if max_start < 1:
        raise ValueError(f"--crop must be < {T}")
    rng = np.random.default_rng(args.seed)
    conds = ["full", "crop0"] + [f"rand{k}" for k in range(args.n_starts)]
    acc = {c: {} for c in conds}
    labels_all = []
    logger.info("T=%d  crop=%d  start in [0, %d]  starts=%d", T, L, max_start, args.n_starts)

    for bi, batch in enumerate(dl, 1):
        dfc, lab = batch["dfc"].to(device), batch["labels"]
        if dfc.shape[1] < T:
            raise ValueError("sequence shorter than max_timepoints")
        labels_all.append(lab.numpy())
        views = {"full": dfc, "crop0": dfc[:, :L]}
        for k in range(args.n_starts):
            s = rng.integers(0, max_start + 1, size=len(lab))
            views[f"rand{k}"] = torch.stack([dfc[i, s[i]:s[i] + L] for i in range(len(lab))])
        for c, v in views.items():
            for key, val in run(model, v, lab).items():
                acc[c].setdefault(key, []).append(val)
        if bi % 10 == 0 or bi == len(dl):
            logger.info("  batch %d/%d", bi, len(dl))

    labels = np.concatenate(labels_all)
    res = {c: {k: np.concatenate(v) for k, v in d.items()} for c, d in acc.items()}

    # Random starts: accuracies averaged over draws, per-sample measures averaged too
    rand = [res[f"rand{k}"] for k in range(args.n_starts)]
    rand_mean = {k: np.mean([r[k] for r in rand], 0) for k in ("gap", "path", "conf_traj")}
    rand_acc = [summarize(r, labels, names) for r in rand]

    summary = {c: summarize(res[c], labels, names) for c in ("full", "crop0")}
    rs = summarize({**rand[0], **rand_mean}, labels, names)   # gap/path/rho from averaged draws
    rs["acc"] = float(np.mean([a["acc"] for a in rand_acc]))
    rs["acc_sd"] = float(np.std([a["acc"] for a in rand_acc]))
    rs["acc_traj"] = float(np.mean([a["acc_traj"] for a in rand_acc]))
    for n in rs["per_class"]:
        rs["per_class"][n]["acc"] = float(np.mean([a["per_class"][n]["acc"] for a in rand_acc]))
        rs["per_class"][n]["acc_traj"] = float(np.mean([a["per_class"][n]["acc_traj"] for a in rand_acc]))
    summary["random"] = rs

    comparison = {
        "random_vs_crop0": compare(summary["crop0"], rs, res["crop0"], {**rand[0], **rand_mean}, labels, names),
        "crop0_vs_full":   compare(summary["full"], summary["crop0"], res["full"], res["crop0"], labels, names),
    }
    report = {"version": __version__, "ckpt": str(args.ckpt), "dataset": str(args.dataset),
              "T": T, "crop": L, "max_start": max_start, "n_starts": args.n_starts,
              "summary": summary, "comparison": comparison}
    (args.output / "timing_shift_test.json").write_text(json.dumps(report, indent=2))

    print(f"\nAccuracy        full {summary['full']['acc']:.4f} | crop0 {summary['crop0']['acc']:.4f}"
          f" | random {rs['acc']:.4f} ± {rs['acc_sd']:.4f}")
    print(f"Traj-only acc   full {summary['full']['acc_traj']:.4f} | crop0 {summary['crop0']['acc_traj']:.4f}"
          f" | random {rs['acc_traj']:.4f}")
    print(f"\n{'class':<12}" + "".join(f"{c+' '+m:>14}" for c in ("crop0", "random")
                                      for m in ("acc", "gap", "rho")))
    for n in summary["crop0"]["per_class"]:
        row = [summary[c]["per_class"][n][k] for c in ("crop0", "random") for k in ("acc", "gap", "rho_path_conf")]
        print(f"{n:<12}" + "".join(f"{v:>14.3f}" for v in row))
    for k, v in comparison.items():
        print(f"\n{k}:")
        for kk, vv in v.items():
            print(f"  {kk}: {vv}")


if __name__ == "__main__":
    main()
