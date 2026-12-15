#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project 3 — Staged Training (one entry point for every stage)
===========================================================
    --stage 0      encoder + decoder of B(t) on single windows (all conditions, 
                   no labels in the loss)
    --stage cache  frozen Stage 0 states of every full run <STAGE0.tag>/cache
    --stage 1      intrinsic SDE on cached rest (or another base class, for the 
                   base swap)
    --stage 2      main model: frozen intrinsic system + causal CDE control + 
                   modulation
    --stage rival  condition-specific SDEs (Paper 2 class), uncentered, on the 
                   same states
    --stage baseline   black-box causal forecaster (GRU, transformer, linear), 
                       no label
    --stage joint  Stage 3: from a Stage 2 model, train the intrinsic system 
                   jointly with the control encoder, modulation, classifier and 
                   probe (intrinsic at a lower learning rate), so the intrinsic 
                   system no longer has to carry the inputs
    --stage transfer   held-out-task transfer: from a Stage 2 model trained 
                       without a task, freeze intrinsic system and control 
                       encoder, refit only the modulation, classifier and probe 
                       on all tasks

Usage:                       
    python scripts/train_staged.py -c config/config_p3_ya.yaml --stage 0 -t data/ya_train_set_v2.parquet
    python scripts/train_staged.py -c config/config_p3_ya.yaml --stage cache --test data/ya_test_set_v2.parquet
    python scripts/train_staged.py -c config/config_p3_ya.yaml --stage 1 --seed 0
    python scripts/train_staged.py -c config/config_p3_ya.yaml --stage 2 --seed 0
    python scripts/train_staged.py -c config/config_p3_ya.yaml --stage rival --seed 0

Author: Behnam Kazemivash
"""

import argparse
import copy
import logging
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backbone.diffeq_engines import IntrinsicNetworkDrift, transition_loglik_control  # noqa: E402
from backbone.losses import (P3AutoencoderLoss, P3ControlLoss, P3ForecastLoss,       # noqa: E402
                             P3RivalLoss, stationary_loss)
from backbone.model_network_cde import (ConditionSpecificRival,                      # noqa: E402
                                        ConnectivityAutoencoder, ForecastBaseline,
                                        NetworkCDEModel)
from lib.data_io import (DynamicFunctionalConnectivityDataset, LatentCache,  # noqa: E402
                         LatentSegments, run_lengths, subject_split)
from lib.hcp_registry import REGISTRY                                     # noqa: E402


def setup_run(out_dir: str, seed: int):
    os.makedirs(out_dir, exist_ok=True)
    for h in list(logging.root.handlers):
        logging.root.removeHandler(h)
    logging.basicConfig(level=logging.INFO, format="[ %(asctime)s ] %(message)s",
                        datefmt="%d-%b-%y %H:%M:%S",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(os.path.join(out_dir, "train.log"))])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def run_tag(tag: str, suffix: str = None, seed: int = None) -> str:
    return tag + (f"_{suffix}" if suffix else "") + ("" if seed is None else f"_s{seed}")


def optimizer_for(params, T, epochs):
    opt = torch.optim.AdamW(params, lr=float(T.base_lr), weight_decay=float(T.weight_decay))
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)


class EarlyStop:
    def __init__(self, patience: int, higher_better: bool):
        self.best, self.wait, self.patience, self.sign = None, 0, int(patience), 1 if higher_better else -1

    def step(self, score: float) -> tuple[bool, bool]:
        """Returns (improved, stop)."""
        if self.best is None or self.sign * (score - self.best) > 1e-4:
            self.best, self.wait = score, 0
            return True, False
        self.wait += 1
        return False, self.wait >= self.patience


def stage0(full, args, device):
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

    S = full.STAGE0
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA,
                             "MODEL": S.MODEL, "TRAIN": S.TRAIN})
    conf.DATA.root_dir = full.COMMON.get("root_dir")
    D, M, T = conf.DATA, conf.MODEL, conf.TRAIN
    seed = int(args.seed if args.seed is not None else T.get("seed", 0))
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, args.suffix))
    setup_run(out_dir, seed)
    if not args.dataset:
        raise ValueError("--stage 0 needs -t <training parquet>.")

    ds = DynamicFunctionalConnectivityDataset(
        data_file=os.path.expanduser(args.dataset), root_dir=D.root_dir,
        normalize_age=False, window_sample=int(D.n_windows), window_mode="random")
    val_base = copy.copy(ds)
    val_base.window_sample, val_base.window_mode = int(D.n_windows_val), "even"
    labels = ds.data["Label"].values.astype(int)
    train_s, val_s = subject_split(ds.data["Subject_ID"], float(D.val_frac), seed=42)
    sids = ds.data["Subject_ID"].astype(str).values
    tr = np.flatnonzero(np.isin(sids, list(train_s)))
    va = np.flatnonzero(np.isin(sids, list(val_s)))
    sampler = None
    if D.get("balance_conditions", True):
        counts = np.bincount(labels[tr], minlength=ds.n_classes).astype(float)
        sampler = WeightedRandomSampler(torch.as_tensor(1.0 / counts[labels[tr]]),
                                        num_samples=len(tr), replacement=True)
    kw = dict(batch_size=int(T.batch_size), num_workers=int(T.workers),
              pin_memory=device.type == "cuda")
    loaders = {"train": DataLoader(Subset(ds, tr), sampler=sampler, shuffle=sampler is None,
                                   drop_last=True, **kw),
               "val": DataLoader(Subset(val_base, va), shuffle=False, **kw)}
    cohort, window_dt = ds.cohorts[0], REGISTRY[ds.cohorts[0]].tr
    logging.info(f"Stage 0 | {S.tag} | {ds.dataset_name} | TR {window_dt} s | {device}")
    logging.info(f"Runs: train {len(tr):,} ({len(train_s)} subj) | val {len(va):,} ({len(val_s)} subj)")

    model = ConnectivityAutoencoder(**OmegaConf.to_container(M)).to(device)
    criterion = P3AutoencoderLoss()
    epochs = int(T.epochs)
    opt, sched = optimizer_for(model.parameters(), T, epochs)
    stop = EarlyStop(T.patience, higher_better=False)

    def run_epoch(loader, train):
        model.train(train)
        tot, n = np.zeros(2), 0
        with torch.set_grad_enabled(train):
            for fc, *_ in loader:
                fc = fc.to(device, non_blocking=True)
                t = criterion(model(fc))
                if train:
                    opt.zero_grad(set_to_none=True)
                    t["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                tot += np.array([t["L_rec"].item(), t["R2"].item()]) * fc.shape[0]
                n += fc.shape[0]
        return tot / max(n, 1)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        trm, vam = run_epoch(loaders["train"], True), run_epoch(loaders["val"], False)
        sched.step()
        logging.info(f"ep {ep:3d} | train L_rec {trm[0]:.4f} R2 {trm[1]:.3f} | val L_rec {vam[0]:.4f} "
                     f"R2 {vam[1]:.3f} | σ_obs {model.log_sigma_obs.exp().item():.4f} | {time.time() - t0:.0f}s")
        improved, done = stop.step(vam[0])
        if improved:
            torch.save({"stage": 0, "epoch": ep, "val": {"L_rec": vam[0], "R2": vam[1]},
                        "state_dict": model.state_dict(), "config": OmegaConf.to_container(conf),
                        "dataset": os.path.abspath(os.path.expanduser(args.dataset)),
                        "cohort": cohort, "window_dt": window_dt, "class_names": ds.class_names_list,
                        "train_subjects": sorted(train_s), "val_subjects": sorted(val_s)},
                       os.path.join(out_dir, "best.pt"))
            logging.info(f"  saved best.pt (val L_rec {vam[0]:.4f})")
        if done:
            logging.info(f"Early stop at epoch {ep}")
            break


@torch.no_grad()
def stage_cache(full, args, device):
    ckpt_path = args.stage0_ckpt or os.path.join(args.save_dir, full.STAGE0.tag, "best.pt")
    model, ckpt = ConnectivityAutoencoder.from_checkpoint(ckpt_path, device)
    out_dir = args.out or os.path.join(os.path.dirname(ckpt_path), "cache")
    os.makedirs(out_dir, exist_ok=True)
    root_dir = ckpt["config"]["DATA"].get("root_dir")
    load = lambda f: DynamicFunctionalConnectivityDataset(data_file=f, root_dir=root_dir,
                                                          normalize_age=False)
    train = load(ckpt["dataset"])
    sids = train.data["Subject_ID"].astype(str).values
    splits = {"train": (train, np.flatnonzero(np.isin(sids, ckpt["train_subjects"]))),
              "val": (train, np.flatnonzero(np.isin(sids, ckpt["val_subjects"])))}
    if args.test:
        test = load(os.path.expanduser(args.test))
        overlap = set(test.data["Subject_ID"].astype(str)) & set(sids)
        if overlap:
            raise ValueError(f"{len(overlap)} test subjects also in the training parquet.")
        splits["test"] = (test, np.arange(len(test)))

    K, d = model.n_units, model.latent_dim
    for split, (ds, rows) in splits.items():
        if args.splits and split not in args.splits:
            continue
        df = ds.data.iloc[rows]
        paths = [ds.file_path(i) for i in rows]
        lens = run_lengths(paths)
        off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        x = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_x.npy"), mode="w+",
                                      dtype=np.float32, shape=(int(lens.sum()), K, d))
        t0 = time.time()
        for i, p in enumerate(paths):
            arr = np.load(p, mmap_mode="r")
            for s in range(0, arr.shape[0], args.chunk):
                fc = torch.from_numpy(np.asarray(arr[s:s + args.chunk], dtype=np.float32)).to(device)
                x[off[i] + s: off[i] + s + fc.shape[0]] = model.encode(fc.unsqueeze(0))[0].cpu().numpy()
            if (i + 1) % 200 == 0 or i + 1 == len(paths):
                print(f"  {split}: {i + 1}/{len(paths)} runs ({time.time() - t0:.0f}s)", flush=True)
        x.flush()
        np.savez(os.path.join(out_dir, f"{split}_meta.npz"), offsets=off,
                 labels=df["Label"].values.astype(np.int64),
                 subject_ids=df["Subject_ID"].astype(str).values.astype("U"),
                 ages=df["Age"].values.astype(np.float32), file_paths=np.array(paths, dtype="U"),
                 class_names=np.array(ckpt["class_names"], dtype="U"),
                 window_dt=np.float64(ckpt["window_dt"]),
                 encoder_ckpt=np.array(os.path.abspath(ckpt_path), dtype="U"))
        print(f"  {split}: {len(paths)} runs, {lens.sum():,} windows → {out_dir}")


def kept_classes(cache: LatentCache, args):
    """Class indices without --exclude-class (None = all)."""
    if not args.exclude_class:
        return None
    if args.exclude_class not in cache.class_names:
        raise ValueError(f"--exclude-class {args.exclude_class} not in {cache.class_names}.")
    return [i for i, n in enumerate(cache.class_names) if n != args.exclude_class]


def cache_dir_of(full, args) -> str:
    return args.cache or os.path.join(args.save_dir, full.STAGE0.tag, "cache")


@torch.no_grad()
def eval_intrinsic(drift, seg: LatentSegments, lags, dt, max_sub, chunk=4):
    """Mean transition log-likelihood per lag over full runs (grouped by length)."""
    drift.eval()
    tot, n = torch.zeros(len(lags), device=seg.device), 0
    lens = seg.len.cpu().numpy()
    for T in np.unique(lens):
        ids = np.flatnonzero(lens == T)
        for s in range(0, len(ids), chunk):
            x = torch.stack([seg.run(i) for i in ids[s:s + chunk]])
            ll, _ = transition_loglik_control(x, lambda y, t: drift(y), drift.sigma, lags, dt, max_sub)
            tot += ll.mean(-1).sum(-1)
            n += x.shape[0]
    return (tot / n).cpu().numpy()


def stage1(full, args, device):
    from omegaconf import OmegaConf

    S = full.STAGE1
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA, "MODEL": S.MODEL,
                             "DYN": S.DYN, "TRAIN": S.TRAIN})
    D, M, Y, T = conf.DATA, conf.MODEL, conf.DYN, conf.TRAIN
    base = args.base_class or D.rest_class
    conf.DATA.base_class, conf.DATA.crop, conf.DATA.crop_seed = base, args.crop, args.crop_seed
    conf.DATA.max_runs_per_class = args.max_runs_per_class
    seed = int(args.seed if args.seed is not None else T.get("seed", 0))
    suffix = args.suffix or (None if base == D.rest_class and args.crop is None
                             else f"base{base}" + (f"_crop{args.crop}c{args.crop_seed}" if args.crop else "")
                             + (f"_no{args.exclude_class}" if args.exclude_class else "")
                             + (f"_n{args.max_runs_per_class}" if args.max_runs_per_class else ""))
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, suffix, seed))
    setup_run(out_dir, seed)

    cache_dir = cache_dir_of(full, args)
    tr, va = LatentCache(cache_dir, "train"), LatentCache(cache_dir, "val")
    all_states = base == "ALL"                  # shared system of every condition
    classes = kept_classes(tr, args) if all_states else [tr.class_names.index(base)]
    if args.exclude_class and not all_states:
        raise ValueError("--exclude-class needs --base-class ALL.")
    seg_tr = LatentSegments(tr, device, classes, args.crop, args.crop_seed,
                            max_runs_per_class=args.max_runs_per_class)
    seg_va = LatentSegments(va, device, classes)
    K, d = seg_tr.X.shape[1:]
    dt, lags, max_sub, L = tr.window_dt, [int(l) for l in Y.lags], int(Y.max_substep), int(D.seg_len)
    L = min(L, int(seg_tr.len.min()))
    if max(lags) >= L:
        raise ValueError(f"Segments of {L} windows are too short for lag {max(lags)}.")
    logging.info(f"Stage 1 | {out_dir} | base {base} | cache {cache_dir} | {device}")
    logging.info(f"Runs: train {seg_tr.n_runs} ({'crop ' + str(args.crop) if args.crop else 'full'}"
                 f"{', ≤ ' + str(args.max_runs_per_class) + ' per class' if args.max_runs_per_class else ''}) | "
                 f"val {seg_va.n_runs} | K={K}, d={d} | lags {lags} | segments {L} × {dt} s")

    drift = IntrinsicNetworkDrift(n_units=K, latent_dim=d, **OmegaConf.to_container(M)).to(device)
    with torch.no_grad():
        drift.mu.copy_(seg_tr.X.mean(0))                                # data-driven center
    epochs = int(T.epochs)
    opt, sched = optimizer_for(drift.parameters(), T, epochs)
    stop = EarlyStop(T.patience, higher_better=True)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        drift.train()
        tot = np.zeros(2)
        for _ in range(int(T.steps_per_epoch)):
            x, _ = seg_tr.sample(int(T.batch_size), L, balanced=all_states)
            ll, _ = transition_loglik_control(x, lambda y, t: drift(y), drift.sigma, lags, dt, max_sub)
            l_gen, l_stat = -ll.mean(), stationary_loss(x, drift.sigma, drift.theta)
            loss = l_gen + float(T.lambda_stat) * l_stat
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drift.parameters(), 1.0)
            opt.step()
            tot += [l_gen.item(), l_stat.item()]
        sched.step()
        tot /= int(T.steps_per_epoch)
        val = eval_intrinsic(drift, seg_va, lags, dt, max_sub, int(T.val_chunk))
        tau = 1.0 / drift.theta.detach()
        logging.info(f"ep {ep:3d} | train L_gen {tot[0]:.4f} L_stat {tot[1]:.4f} | val ll {val.mean():.4f} "
                     f"({' '.join(f'{v:.3f}' for v in val)}) | 1/θ {tau.median():.1f} s "
                     f"[{tau.min():.1f}, {tau.max():.1f}] | σ {drift.sigma.mean():.3f} | {time.time() - t0:.0f}s")
        improved, done = stop.step(float(val.mean()))
        if improved:
            torch.save({"stage": 1, "epoch": ep, "seed": seed, "val_ll": val.tolist(),
                        "state_dict": drift.state_dict(), "config": OmegaConf.to_container(conf),
                        "cache_dir": os.path.abspath(cache_dir), "K": K, "d": d, "window_dt": dt,
                        "base_class": base, "excluded": args.exclude_class,
                        "rest_class": None if all_states else classes[0]},
                       os.path.join(out_dir, "best.pt"))
            logging.info(f"  saved best.pt (val ll {val.mean():.4f})")
        if done:
            logging.info(f"Early stop at epoch {ep}")
            break


@torch.no_grad()
def eval_stage2(model, seg: LatentSegments, L: int, per_run: int, chunk: int = 64) -> dict:
    """Segment-level objective terms and run-level accuracy."""
    model.eval()
    x, y, r, _ = seg.eval_segments(L, per_run)
    acc = {"L_nll": 0.0, "L_kl": 0.0, "cost_rate": 0.0}
    logits, probe = [], []
    for s in range(0, len(x), chunk):
        out = model(x[s:s + chunk], y[s:s + chunk])
        n = out.u.shape[0]
        acc["L_nll"] += -out.ll.mean(0).mean(-1).sum().item()
        acc["L_kl"] += out.kl.mean(0).mean(-1).sum().item()
        acc["cost_rate"] += out.cost_rate.sum().item()
        logits.append(out.logits); probe.append(out.probe_logits)
    res = {k: v / len(x) for k, v in acc.items()}
    res["objective"] = res["L_nll"] + res["L_kl"]
    for name, lg in (("acc", torch.cat(logits)), ("probe_acc", torch.cat(probe))):
        run_lg = torch.zeros(seg.n_runs, lg.shape[1], device=lg.device).index_add_(0, r, lg)
        res[name] = (run_lg.argmax(-1) == seg.labels).float().mean().item()
    return res


def fit_control(model, seg_tr, seg_va, conf, out_dir, seed, meta: dict, warmup: int,
                param_groups=None):
    """
    Stage 2 loop: only parameters with requires_grad are trained; param_groups 
    (AdamW groups with their own lr) override the single group.
    """
    D, T = conf.DATA, conf.TRAIN
    L = int(D.seg_len)
    epochs = int(T.epochs)
    opt, sched = optimizer_for(param_groups or [p for p in model.parameters() if p.requires_grad],
                               T, epochs)
    stop = EarlyStop(T.patience, higher_better=False)
    criterion = P3ControlLoss(beta=0.0, lambda_cls=float(T.lambda_cls))
    keys = ("loss", "L_nll", "L_kl", "L_cls", "acc", "probe_acc", "cost_rate")
    from omegaconf import OmegaConf
    for ep in range(1, epochs + 1):
        t0 = time.time()
        beta = float(T.beta) * min(1.0, ep / max(warmup, 1))
        criterion.beta = beta
        model.train()
        tot = dict.fromkeys(keys, 0.0)
        for _ in range(int(T.steps_per_epoch)):
            x, y = seg_tr.sample(int(T.batch_size), L, balanced=bool(D.balance_conditions))
            t = criterion(model(x, y), y)
            opt.zero_grad(set_to_none=True)
            t["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k in keys:
                tot[k] += t[k].item() / int(T.steps_per_epoch)
        sched.step()
        val = eval_stage2(model, seg_va, L, int(D.val_segments))
        logging.info(f"ep {ep:3d} | β {beta:.2f} | train nll {tot['L_nll']:.4f} kl {tot['L_kl']:.4f} "
                     f"cls {tot['L_cls']:.3f} acc {tot['acc']:.3f} | val obj {val['objective']:.4f} "
                     f"(nll {val['L_nll']:.4f} kl {val['L_kl']:.4f}) acc {val['acc']:.3f} "
                     f"probe {val['probe_acc']:.3f} cost {val['cost_rate']:.3f} nats/s | "
                     f"{time.time() - t0:.0f}s")
        improved, done = stop.step(val["objective"]) if ep >= warmup else (True, False)
        if improved:
            torch.save({"stage": 2, "epoch": ep, "seed": seed, "val": val,
                        "state_dict": model.state_dict(), "config": OmegaConf.to_container(conf),
                        **meta}, os.path.join(out_dir, "best.pt"))
            logging.info(f"  saved best.pt (val objective {val['objective']:.4f})")
        if done:
            logging.info(f"Early stop at epoch {ep}")
            break


def stage2(full, args, device):
    from omegaconf import OmegaConf

    S = full.STAGE2
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA, "MODEL": S.MODEL,
                             "TRAIN": S.TRAIN})
    M, T = conf.MODEL, conf.TRAIN
    seed = int(args.seed if args.seed is not None else T.get("seed", 0))
    suffix = args.suffix or (f"no{args.exclude_class}" if args.exclude_class else None)
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, suffix, seed))
    setup_run(out_dir, seed)
    intr_path = args.intrinsic or os.path.join(
        args.save_dir, run_tag(full.STAGE1.tag, None, int(S.intrinsic_seed)), "best.pt")
    intrinsic, ck1 = IntrinsicNetworkDrift.from_checkpoint(intr_path, device)
    if args.exclude_class and ck1.get("excluded") != args.exclude_class:
        logging.warning(f"Intrinsic system was trained with excluded={ck1.get('excluded')}, "
                        f"not {args.exclude_class}.")

    cache_dir = ck1["cache_dir"] if args.cache is None else args.cache
    tr, va = LatentCache(cache_dir, "train"), LatentCache(cache_dir, "val")
    classes = kept_classes(tr, args)
    seg_tr, seg_va = LatentSegments(tr, device, classes), LatentSegments(va, device, classes)
    model = NetworkCDEModel(intrinsic, n_classes=len(tr.class_names),
                            lags=ck1["config"]["DYN"]["lags"],
                            max_substep=ck1["config"]["DYN"]["max_substep"],
                            window_dt=ck1["window_dt"], **OmegaConf.to_container(M)).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Stage 2 | {out_dir} | intrinsic {intr_path} | {device}"
                 + (f" | excluded {args.exclude_class}" if args.exclude_class else ""))
    logging.info(f"Runs: train {seg_tr.n_runs} | val {seg_va.n_runs} | segments {conf.DATA.seg_len} | "
                 f"m={M.m} {M.modulation} {M.encoder} | trainable {n_par:,}")
    meta = {"intrinsic_ckpt": os.path.abspath(intr_path), "cache_dir": cache_dir,
            "n_classes": len(tr.class_names), "class_names": tr.class_names,
            "excluded": args.exclude_class}
    fit_control(model, seg_tr, seg_va, conf, out_dir, seed, meta, int(T.beta_warmup))


def stage_transfer(full, args, device):
    """
    Refit only the modulation, classifier and probe of a Stage 2 model on all 
    classes.
    """
    from omegaconf import OmegaConf

    if not args.from_ckpt:
        raise ValueError("--stage transfer needs --from <Stage 2 best.pt>.")
    model, ck2 = NetworkCDEModel.from_checkpoint(args.from_ckpt, device, frozen=False)
    model.encoder.requires_grad_(False)                                  # frozen: control encoder
    model.intrinsic.requires_grad_(False)                                # frozen: intrinsic system
    S = full.TRANSFER
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA,
                             "MODEL": ck2["config"]["MODEL"], "TRAIN": S.TRAIN})
    seed = int(args.seed if args.seed is not None else S.TRAIN.get("seed", 0))
    src = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(os.path.abspath(args.from_ckpt))))
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, args.suffix or src, seed))
    setup_run(out_dir, seed)
    tr, va = LatentCache(ck2["cache_dir"], "train"), LatentCache(ck2["cache_dir"], "val")
    seg_tr, seg_va = LatentSegments(tr, device), LatentSegments(va, device)   # all classes
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Transfer | {out_dir} | from {args.from_ckpt} (excluded {ck2.get('excluded')}) | "
                 f"trainable {n_par:,} (modulation, classifier, probe)")
    meta = {k: ck2[k] for k in ("intrinsic_ckpt", "cache_dir", "n_classes", "class_names")}
    meta.update(excluded=ck2.get("excluded"), transfer_from=os.path.abspath(args.from_ckpt))
    fit_control(model, seg_tr, seg_va, conf, out_dir, seed, meta, int(S.TRAIN.beta_warmup))


def stage_joint(full, args, device):
    from omegaconf import OmegaConf

    if not args.from_ckpt:
        raise ValueError("--stage joint needs --from <Stage 2 best.pt>.")
    model, ck2 = NetworkCDEModel.from_checkpoint(args.from_ckpt, device, frozen=False)
    model.requires_grad_(True)
    S = full.JOINT
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA,
                             "MODEL": ck2["config"]["MODEL"], "TRAIN": S.TRAIN})
    T = conf.TRAIN
    seed = int(args.seed if args.seed is not None else T.get("seed", 0))
    src = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(os.path.abspath(args.from_ckpt))))
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, args.suffix or src, seed))
    setup_run(out_dir, seed)
    cache_dir = args.cache or ck2["cache_dir"]
    tr, va = LatentCache(cache_dir, "train"), LatentCache(cache_dir, "val")
    seg_tr, seg_va = LatentSegments(tr, device), LatentSegments(va, device)
    intr = [p for p in model.intrinsic.parameters()]
    ids = {id(p) for p in intr}
    rest = [p for p in model.parameters() if id(p) not in ids]
    lr = float(T.base_lr)
    groups = [{"params": rest, "lr": lr},
              {"params": intr, "lr": lr * float(T.intrinsic_lr_scale)}]
    logging.info(f"Joint | {out_dir} | from {args.from_ckpt} | intrinsic lr × {T.intrinsic_lr_scale} | "
                 f"β {T.beta} | trainable {sum(p.numel() for p in model.parameters()):,} "
                 f"(intrinsic {sum(p.numel() for p in intr):,})")
    meta = {k: ck2[k] for k in ("intrinsic_ckpt", "n_classes", "class_names")}
    meta.update(cache_dir=cache_dir, excluded=ck2.get("excluded"),
                joint_from=os.path.abspath(args.from_ckpt))
    fit_control(model, seg_tr, seg_va, conf, out_dir, seed, meta, int(T.beta_warmup), groups)


@torch.no_grad()
def eval_rival(model, seg: LatentSegments, L: int, per_run: int, chunk: int = 16) -> dict:
    model.eval()
    x, y, r, _ = seg.eval_segments(L, per_run)
    nll, logits = 0.0, []
    for s in range(0, len(x), chunk):
        out = model(x[s:s + chunk])
        yy = y[s:s + chunk]
        idx = yy.view(1, 1, -1, 1).expand(out["ll"].shape[0], 1, -1, out["ll"].shape[-1])
        nll += -out["ll"].gather(1, idx)[:, 0].mean(0).mean(-1).sum().item()
        logits.append(out["logits"])
    lg = torch.cat(logits)
    run_lg = torch.zeros(seg.n_runs, lg.shape[1], device=lg.device).index_add_(0, r, lg)
    return {"L_nll": nll / len(x), "acc": (run_lg.argmax(-1) == seg.labels).float().mean().item()}


def stage_rival(full, args, device):
    from omegaconf import OmegaConf

    S = full.RIVAL
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA, "MODEL": S.MODEL,
                             "DYN": full.STAGE1.DYN, "TRAIN": S.TRAIN})
    D, M, Y, T = conf.DATA, conf.MODEL, conf.DYN, conf.TRAIN
    seed = int(args.seed if args.seed is not None else T.get("seed", 0))
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, args.suffix, seed))
    setup_run(out_dir, seed)
    cache_dir = cache_dir_of(full, args)
    tr, va = LatentCache(cache_dir, "train"), LatentCache(cache_dir, "val")
    seg_tr, seg_va = LatentSegments(tr, device), LatentSegments(va, device)
    K, d = seg_tr.X.shape[1:]
    C, L = len(tr.class_names), int(D.seg_len)
    model = ConditionSpecificRival(K, d, C, lags=Y.lags, max_substep=Y.max_substep,
                                   window_dt=tr.window_dt, **OmegaConf.to_container(M)).to(device)
    with torch.no_grad():                       # start at the data: centers and stationary σ
        win_cls = seg_tr.labels[seg_tr.run_of]
        mu = torch.stack([seg_tr.X[win_cls == c].mean(0) for c in range(C)])
        var = torch.zeros(C, K, device=device)
        for _ in range(16):                     # within-segment variance, as in L_stat
            x, y = seg_tr.sample(256, L, balanced=True)
            var.index_add_(0, y, x.var(dim=1).mean(-1))
            cnt = torch.bincount(y, minlength=C) if _ == 0 else cnt + torch.bincount(y, minlength=C)
        model.init_stationary(mu, var / cnt.clamp_min(1).unsqueeze(1))
    logging.info(f"Rival init: σ {model.dynamics.sigma.mean():.3f} "
                 f"[{model.dynamics.sigma.min():.3f}, {model.dynamics.sigma.max():.3f}]")
    logging.info(f"Rival | {out_dir} | cache {cache_dir} | C={C} | segments {L} | "
                 f"trainable {sum(p.numel() for p in model.parameters()):,}")
    epochs = int(T.epochs)
    opt, sched = optimizer_for(model.parameters(), T, epochs)
    stop = EarlyStop(T.patience, higher_better=False)
    criterion = P3RivalLoss(float(T.lambda_gen), float(T.lambda_stat),
                            float(T.get("lambda_cls", 1.0)))
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = np.zeros(4)
        for _ in range(int(T.steps_per_epoch)):
            x, y = seg_tr.sample(int(T.batch_size), L, balanced=bool(D.balance_conditions))
            t = criterion(model(x), x, y)
            opt.zero_grad(set_to_none=True)
            t["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += [t["L_cls"].item(), t["L_nll"].item(), t["L_stat"].item(), t["acc"].item()]
        sched.step()
        tot /= int(T.steps_per_epoch)
        val = eval_rival(model, seg_va, L, int(D.val_segments))
        logging.info(f"ep {ep:3d} | train cls {tot[0]:.3f} nll {tot[1]:.4f} stat {tot[2]:.4f} "
                     f"acc {tot[3]:.3f} | val nll {val['L_nll']:.4f} acc {val['acc']:.3f} | "
                     f"{time.time() - t0:.0f}s")
        improved, done = stop.step(val["L_nll"])
        if improved:
            torch.save({"stage": "rival", "epoch": ep, "seed": seed, "val": val,
                        "state_dict": model.state_dict(), "config": OmegaConf.to_container(conf),
                        "cache_dir": os.path.abspath(cache_dir), "K": K, "d": d, "n_classes": C,
                        "window_dt": tr.window_dt, "class_names": tr.class_names},
                       os.path.join(out_dir, "best.pt"))
            logging.info(f"  saved best.pt (val nll {val['L_nll']:.4f})")
        if done:
            logging.info(f"Early stop at epoch {ep}")
            break


@torch.no_grad()
def eval_baseline(model, seg: LatentSegments, L: int, per_run: int, chunk: int = 64) -> float:
    model.eval()
    x, _, _, _ = seg.eval_segments(L, per_run)
    return sum(-model(x[s:s + chunk])["ll"].mean(0).mean(-1).sum().item()
               for s in range(0, len(x), chunk)) / len(x)


def stage_baseline(full, args, device):
    from omegaconf import OmegaConf

    S = full.BASELINE
    conf = OmegaConf.create({"EXPERIMENT": {"tag": S.tag}, "DATA": S.DATA, "MODEL": S.MODEL,
                             "DYN": full.STAGE1.DYN, "TRAIN": S.TRAIN})
    D, M, Y, T = conf.DATA, conf.MODEL, conf.DYN, conf.TRAIN
    seed = int(args.seed if args.seed is not None else T.get("seed", 0))
    out_dir = os.path.join(args.save_dir, run_tag(S.tag, args.suffix or M.kind, seed))
    setup_run(out_dir, seed)
    cache_dir = cache_dir_of(full, args)
    tr, va = LatentCache(cache_dir, "train"), LatentCache(cache_dir, "val")
    seg_tr, seg_va = LatentSegments(tr, device), LatentSegments(va, device)
    K, d = seg_tr.X.shape[1:]
    L = int(D.seg_len)
    model = ForecastBaseline(K, d, lags=Y.lags, max_substep=Y.max_substep,
                             **OmegaConf.to_container(M)).to(device)
    logging.info(f"Baseline {M.kind} | {out_dir} | cache {cache_dir} | segments {L} | "
                 f"trainable {sum(p.numel() for p in model.parameters()):,}")
    epochs = int(T.epochs)
    opt, sched = optimizer_for(model.parameters(), T, epochs)
    stop, criterion = EarlyStop(T.patience, higher_better=False), P3ForecastLoss()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for _ in range(int(T.steps_per_epoch)):
            x, _ = seg_tr.sample(int(T.batch_size), L, balanced=bool(D.balance_conditions))
            t = criterion(model(x, all_starts=True))
            opt.zero_grad(set_to_none=True)
            t["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += t["L_nll"].item() / int(T.steps_per_epoch)
        sched.step()
        val = eval_baseline(model, seg_va, L, int(D.val_segments))
        logging.info(f"ep {ep:3d} | train nll {tot:.4f} | val nll {val:.4f} | {time.time() - t0:.0f}s")
        improved, done = stop.step(val)
        if improved:
            torch.save({"stage": "baseline", "epoch": ep, "seed": seed, "val": {"L_nll": val},
                        "state_dict": model.state_dict(), "config": OmegaConf.to_container(conf),
                        "cache_dir": os.path.abspath(cache_dir), "K": K, "d": d,
                        "class_names": tr.class_names}, os.path.join(out_dir, "best.pt"))
            logging.info(f"  saved best.pt (val nll {val:.4f})")
        if done:
            logging.info(f"Early stop at epoch {ep}")
            break


STAGES = {"0": stage0, "cache": stage_cache, "1": stage1, "2": stage2, "rival": stage_rival,
          "baseline": stage_baseline, "transfer": stage_transfer, "joint": stage_joint}


def main(args):
    from omegaconf import OmegaConf

    full = OmegaConf.load(os.path.expanduser(args.config))
    if args.set:
        full = OmegaConf.merge(full, OmegaConf.from_dotlist(args.set))
    if "COMMON" not in full:
        full.COMMON = {}
    args.save_dir = os.path.expanduser(args.save_dir)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    STAGES[args.stage](full, args, device)


if __name__ == "__main__":
    from lib.env import load_env
    load_env()
    p = argparse.ArgumentParser(description="Paper 3 staged training (see module docstring)")
    p.add_argument("-c", "--config", required=True, help="config/config_p3_ya.yaml")
    p.add_argument("--stage", required=True, choices=list(STAGES))
    p.add_argument("--seed", type=int, default=None, help="overrides TRAIN.seed")
    p.add_argument("--set", nargs="*", default=None, help="config overrides, e.g. STAGE2.MODEL.m=4")
    p.add_argument("--suffix", default=None, help="appended to the run tag")
    ckpt_default = os.environ.get("NGD_CKPT_DIR")
    p.add_argument("-s", "--save_dir", default=ckpt_default, required=ckpt_default is None)
    p.add_argument("--device", default=None)
    g = p.add_argument_group("stage 0 / cache")
    g.add_argument("-t", "--dataset", default=None, help="training parquet (stage 0)")
    g.add_argument("--test", default=None, help="test parquet (cache)")
    g.add_argument("--stage0-ckpt", default=None, help="default <save_dir>/<STAGE0.tag>/best.pt")
    g.add_argument("--out", default=None, help="cache dir (default <stage0 ckpt dir>/cache)")
    g.add_argument("--splits", nargs="*", default=None, help="subset of train val test")
    g.add_argument("--chunk", type=int, default=256, help="windows per encoder call")
    g = p.add_argument_group("stages 1, 2, rival")
    g.add_argument("--cache", default=None, help="default <save_dir>/<STAGE0.tag>/cache")
    g.add_argument("--base-class", default=None,
                   help="stage 1 base: default REST; a task (base swap); ALL (every condition, "
                        "sampled evenly)")
    g.add_argument("--crop", type=int, default=None, help="stage 1: windows kept per run (matched)")
    g.add_argument("--crop-seed", type=int, default=0)
    g.add_argument("--max-runs-per-class", type=int, default=None,
                   help="stage 1: at most this many runs per class (data-matched shared base)")
    g.add_argument("--intrinsic", default=None, help="stage 2: Stage 1 best.pt "
                                                     "(default <STAGE1.tag>_s<intrinsic_seed>)")
    g.add_argument("--exclude-class", default=None,
                   help="stages 1 (with --base-class ALL) and 2: leave one condition out (transfer)")
    g.add_argument("--from", dest="from_ckpt", default=None, help="transfer, joint: Stage 2 best.pt")
    main(p.parse_args())
