"""
Ground-truth simulation: latent cache with known dynamics and inputs
============================================================================
The run structure (subjects, runs, lengths, splits, start states) is copied 
from a real cache and the dynamics are replaced. The output uses the LatentCache 
format, so Stages 1 and 2, the rival and evaluate_staged.py run on it unchanged.
In the shared scenario, every state follows one known system plus a known 
low-dimensional input with a pattern per state.

Usage:
    python scripts/p3_simulate.py --intrinsic $NGD_CKPT_DIR/P3_S1_YA_baseALL_s0/best.pt \\
        --like-cache $NGD_CKPT_DIR/P3_S0_YA/cache --out $NGD_CKPT_DIR/P3_SIM_shared/cache \\
        --scenario shared --m-true 4 --cost 0.03

Author: Behnam Kazemivash
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backbone.diffeq_engines import IntrinsicNetworkDrift   # noqa: E402
from lib.data_io import LatentCache                         # noqa: E402

SPLITS = ("train", "val", "test")


def block_envelope(T: int, rng: np.random.Generator, smooth: int = 10) -> np.ndarray:
    """On/off task blocks, random phase, smoothed."""
    env, on = np.zeros(T + 60), rng.random() < 0.5
    t = 0
    while t < len(env):
        n = int(rng.integers(25, 46) if on else rng.integers(10, 26))
        env[t:t + n] = float(on)
        t, on = t + n, not on
    k = np.ones(smooth) / smooth
    return np.convolve(env, k, mode="same")[:T]


def ou_path(T: int, m: int, rng: np.random.Generator, tau: float = 30.0, sd: float = 0.15):
    """Slow fluctuation (OU, time constant tau windows, stationary SD)."""
    a = np.exp(-1.0 / tau)
    z = np.zeros((T, m))
    z[0] = rng.normal(0, sd, m)
    for t in range(1, T):
        z[t] = a * z[t - 1] + rng.normal(0, sd * np.sqrt(1 - a * a), m)
    return z


def input_paths(cache: LatentCache, mu: np.ndarray, rest_class: int, rng,
                zero_mean: bool = False) -> list:
    """
    u*(t) of every run (list of (T_i, m) arrays). zero_mean removes each run's 
    time average, so states differ only in how the input changes within a run, 
    not in its mean.
    """
    out = []
    for i in range(cache.n_runs):
        T, c = int(cache.lengths[i]), int(cache.labels[i])
        env = np.ones(T) if c == rest_class else block_envelope(T, rng)
        scale = rng.normal(1.0, 0.1)
        u = scale * env[:, None] * mu[c][None] + ou_path(T, mu.shape[1], rng)
        out.append(u - u.mean(0, keepdims=True) if zero_mean else u)
    return out


@torch.no_grad()
def simulate(f: IntrinsicNetworkDrift, cache: LatentCache, us, effect, mods, dt: float,
             n_sub: int, seed: int, device, chunk: int = 512) -> list:
    """
    Euler-Maruyama with n_sub substeps per window, from each run's own first window,
    runs batched in chunks (padded to the longest run of the chunk).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    sig = f.sigma.to(device)[:, None]
    h = dt / n_sub
    if effect is not None:
        Lam, v = (torch.tensor(e, dtype=torch.float32, device=device) for e in effect)
    lens, labels = cache.lengths.astype(int), cache.labels.astype(int)
    out = [None] * cache.n_runs
    order = np.argsort(lens, kind="stable")              # similar lengths per chunk
    for c0 in range(0, cache.n_runs, chunk):
        idx = order[c0:c0 + chunk]
        Tm = int(lens[idx].max())
        x = torch.tensor(np.stack([cache.run(i)[0] for i in idx]), dtype=torch.float32, device=device)
        kw = {}
        if mods is not None:
            kw = {k: torch.stack([mods[labels[i]][k] for i in idx]) for k in ("theta_scale", "dA")}
        if us is not None:
            U = np.zeros((len(idx), Tm, us[idx[0]].shape[1]), dtype=np.float32)
            for j, i in enumerate(idx):
                U[j, :lens[i]] = us[i]
            U = torch.tensor(U, device=device)
        xs = torch.empty(len(idx), Tm, *x.shape[1:], device=device)
        for t in range(Tm):
            xs[:, t] = x
            add = None if us is None else torch.einsum("bm,km,md->bkd", U[:, t], Lam, v)
            for _ in range(n_sub):
                noise = torch.randn(x.shape, generator=g).to(device)
                x = x + f(x, add=add, **kw) * h + sig * np.sqrt(h) * noise
        xs = xs.cpu().numpy()
        for j, i in enumerate(idx):
            out[i] = xs[j, :lens[i]]
    return out


def write_split(out: str, split: str, cache: LatentCache, runs: list, truth: dict):
    np.save(os.path.join(out, f"{split}_x.npy"), np.concatenate(runs).astype(np.float32))
    np.savez(os.path.join(out, f"{split}_meta.npz"), offsets=cache.offsets, labels=cache.labels,
             subject_ids=cache.subject_ids, ages=cache.ages, file_paths=cache.file_paths,
             class_names=np.array(cache.class_names), window_dt=cache.window_dt,
             encoder_ckpt="simulated")
    np.savez(os.path.join(out, f"{split}_truth.npz"), **truth)


def main(args):
    device = torch.device(args.device)
    f, _ = IntrinsicNetworkDrift.from_checkpoint(args.intrinsic, device=device)
    rng = np.random.default_rng(args.seed)
    tr = LatentCache(args.like_cache, "train")
    names, K, d, dt = tr.class_names, tr.x.shape[1], tr.x.shape[2], tr.window_dt
    C, rest = len(names), names.index("REST") if "REST" in names else 0
    sig2 = (f.sigma.cpu().numpy() ** 2)[:, None]
    os.makedirs(args.out, exist_ok=True)
    params = {"scenario": args.scenario, "class_names": names, "seed": args.seed,
              "intrinsic": os.path.abspath(args.intrinsic), "dt": dt, "n_sub": args.n_sub}

    if args.scenario == "shared":
        m = args.m_true
        Lam, v = rng.normal(0, 1, (K, m)), rng.normal(0, 1, (m, d)) / np.sqrt(d)
        mu = rng.normal(0, 1, (C, m))
        effect = lambda u: np.einsum("tm,km,md->tkd", u, Lam, v)
        probe = input_paths(tr, mu, rest, np.random.default_rng(args.seed + 1), args.zero_mean)
        cost = np.mean([(0.5 * effect(u) ** 2 / sig2).sum((1, 2)).mean() for u in probe])
        scale = float(np.sqrt(args.cost / cost))
        params.update(zero_mean=args.zero_mean)
        params.update(m_true=m, Lam=Lam.tolist(), v=v.tolist(), mu=(mu * scale).tolist(),
                      input_scale=scale, cost_target=args.cost, input_cost={})
    else:
        mods = {}
        for c in range(C):
            ts = torch.tensor(np.exp(rng.normal(0, args.theta_sd, K)), dtype=torch.float32)
            dA = torch.tensor(rng.normal(0, args.coupling_sd, (K, K)) * (1 - np.eye(K)),
                              dtype=torch.float32)
            mods[c] = {"theta_scale": ts.to(device), "dA": dA.to(device)}
        params.update(theta_sd=args.theta_sd, coupling_sd=args.coupling_sd)

    for k, split in enumerate(SPLITS):
        cache = LatentCache(args.like_cache, split)
        if args.max_runs_per_class:                  # smaller simulation
            keep = np.concatenate([cache.runs_of([c])[:args.max_runs_per_class] for c in range(C)])
            cache = _subset(cache, np.sort(keep))
        if args.scenario == "shared":
            us = [scale * u for u in input_paths(cache, mu, rest, np.random.default_rng(args.seed + 10 + k),
                                                 args.zero_mean)]
            runs = simulate(f, cache, us, (Lam, v), None, dt, args.n_sub, args.seed + 100 + k, device)
            adds = [effect(u) for u in us]
            truth = {"u": np.concatenate(us).astype(np.float32),
                     "add": np.concatenate(adds).astype(np.float32)}
            costs = [(0.5 * a ** 2 / sig2).sum((1, 2)).mean() for a in adds]
            params["input_cost"][split] = float(np.mean(costs))
            print(f"{split}: {cache.n_runs} runs | input cost {np.mean(costs):.4f} nats/s "
                  f"(target {args.cost})")
        else:
            runs = simulate(f, cache, None, None, mods, dt, args.n_sub, args.seed + 100 + k, device)
            truth = {"labels": cache.labels}
            print(f"{split}: {cache.n_runs} runs | state-specific dynamics")
        write_split(args.out, split, cache, runs, truth)
    with open(os.path.join(args.out, "truth.json"), "w") as fh:
        json.dump(params, fh)
    print(f"Saved → {args.out}")


class _subset(LatentCache):
    """A LatentCache restricted to some runs (in memory)."""

    def __init__(self, cache: LatentCache, runs: np.ndarray):
        lens = cache.lengths[runs]
        self.offsets = np.concatenate([[0], np.cumsum(lens)])
        self.x = np.concatenate([cache.run(i) for i in runs])
        self.labels, self.subject_ids = cache.labels[runs], cache.subject_ids[runs]
        self.ages, self.file_paths = cache.ages[runs], cache.file_paths[runs]
        self.class_names, self.window_dt = cache.class_names, cache.window_dt
        self.encoder_ckpt = cache.encoder_ckpt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--intrinsic", required=True, help="Stage 1 checkpoint used as the true system f*")
    p.add_argument("--like-cache", required=True, help="real cache: runs, labels, lengths, start states")
    p.add_argument("--out", required=True)
    p.add_argument("--scenario", choices=["shared", "specific"], default="shared")
    p.add_argument("--m-true", type=int, default=4)
    p.add_argument("--cost", type=float, default=0.05, help="input control cost, nats/s (0: no input)")
    p.add_argument("--zero-mean", action="store_true",
                   help="shared: remove each run's mean input (states differ only within runs)")
    p.add_argument("--theta-sd", type=float, default=0.3, help="specific: SD of log θ scaling")
    p.add_argument("--coupling-sd", type=float, default=0.05, help="specific: SD of dA entries")
    p.add_argument("--n-sub", type=int, default=4, help="Euler–Maruyama substeps per window")
    p.add_argument("--max-runs-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())
