"""
Simulation recovery: inferred vs true system and inputs
===============================================================
Compares a Stage 2 model trained on a simulated cache with the known truth, on 
non-overlapping test segments. It reports how well the model recovers the shared 
system, the input, the input's latent structure up to a linear map, and the 
control cost.

Usage:
    python scripts/p3_simulation_recovery.py --main $NGD_CKPT_DIR/P3_S2_YA_simc10_s0/best.pt

Author: Behnam Kazemivash
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backbone.diffeq_engines import IntrinsicNetworkDrift               # noqa: E402
from backbone.model_network_cde import NetworkCDEModel, path_measures   # noqa: E402
from lib.data_io import LatentCache                                     # noqa: E402


def r2(pred: np.ndarray, true: np.ndarray, center: bool = False) -> float:
    """1 − SSE/SST over all entries; center removes each array's mean per feature first."""
    p, t = pred.reshape(len(pred), -1), true.reshape(len(true), -1)
    if center:
        p, t = p - p.mean(0), t - t.mean(0)
    sst = ((t - t.mean(0)) ** 2).sum()
    return float(1 - ((p - t) ** 2).sum() / sst) if sst > 0 else float("nan")   # nan: no input


def segments(cache: LatentCache, truth: dict, L: int):
    """Non-overlapping segments: x (S, L, K, d), u* (S, L, m), a* (S, L, K, d), labels, subjects."""
    xs, us, adds, ys, subs = [], [], [], [], []
    for i in range(cache.n_runs):
        o, T = int(cache.offsets[i]), int(cache.lengths[i])
        for s in range(0, T - L + 1, L):
            xs.append(np.asarray(cache.x[o + s:o + s + L]))
            us.append(truth["u"][o + s:o + s + L]); adds.append(truth["add"][o + s:o + s + L])
            ys.append(int(cache.labels[i])); subs.append(cache.subject_ids[i])
    return np.stack(xs), np.stack(us), np.stack(adds), np.array(ys), np.array(subs)


@torch.no_grad()
def knn_mean(Xq: torch.Tensor, Xr: torch.Tensor, Yr: torch.Tensor, k: int, chunk: int = 2048):
    """Mean of Yr over the k nearest rows of Xr (Euclidean) for every row of Xq."""
    out = []
    for s in range(0, len(Xq), chunk):
        d = torch.cdist(Xq[s:s + chunk], Xr)
        idx = d.topk(k, largest=False).indices
        out.append(Yr[idx].mean(1))
    return torch.cat(out)


@torch.no_grad()
def unit_shares(eff: np.ndarray, y: np.ndarray, classes) -> dict:
    """Per state: mean over windows of ‖eff_k‖ (over d), normalized over units k."""
    out = {}
    for c in classes:
        m = np.linalg.norm(eff[y == c], axis=-1).mean(0)
        out[c] = m / m.sum() if m.sum() > 0 else m
    return out


def operational(args, cache_dir, X, A, f_int, f_star, n_hat, n_star, a_hat, y, names, device) -> dict:
    """Scores against the decomposition identifiable from data (see module docstring)."""
    rng = np.random.default_rng(1)
    tr = LatentCache(cache_dir, "train")
    a_tr = np.load(os.path.join(cache_dir, "train_truth.npz"))["add"]
    ref = rng.choice(len(tr.x), min(args.knn_ref, len(tr.x)), replace=False)
    Xr = torch.tensor(np.asarray(tr.x)[ref].reshape(len(ref), -1), device=device)
    Yr = torch.tensor(a_tr[ref].reshape(len(ref), -1), device=device)
    flat = lambda z: z.reshape(-1, *z.shape[2:])
    q = rng.choice(len(flat(X)), min(args.knn_query, len(flat(X))), replace=False)
    Xq = torch.tensor(flat(X)[q].reshape(len(q), -1), device=device)
    E = knn_mean(Xq, Xr, Yr, args.knn).cpu().numpy().reshape(len(q), *A.shape[2:])
    h = len(ref) // 2                                       # split-half reliability of E
    E1 = knn_mean(Xq, Xr[:h], Yr[:h], args.knn).cpu().numpy()
    E2 = knn_mean(Xq, Xr[h:], Yr[h:], args.knn).cpu().numpy()
    Aq = flat(A)[q]
    yq = np.repeat(y, X.shape[1])[q]
    cls = [int(c) for c in np.unique(yq)]
    s_hat, s_op, s_gen = (unit_shares(e, yq, cls) for e in (flat(a_hat)[q], Aq - E, Aq))
    corr = lambda s1, s2: {names[c]: float(np.corrcoef(s1[c], s2[c])[0, 1]) for c in cls}
    maps_op, maps_gen = corr(s_hat, s_op), corr(s_hat, s_gen)
    mism = {names[c]: float(np.mean([np.corrcoef(s_hat[c], s_op[o])[0, 1] for o in cls if o != c]))
            for c in cls}
    dev = lambda s: {c: s[c] - np.mean([s[o] for o in cls], 0) for c in cls}
    d_hat, d_op, d_gen = dev(s_hat), dev(s_op), dev(s_gen)
    dev_op, dev_gen = corr(d_hat, d_op), corr(d_hat, d_gen)
    return {"op_dev_maps_r_by_state": dev_op, "op_dev_maps_r_mean": float(np.mean(list(dev_op.values()))),
            "gen_dev_maps_r_mean": float(np.mean(list(dev_gen.values()))),
            "op_maps_r_mismatched_by_state": mism,
            "op_maps_r_mismatched_mean": float(np.mean(list(mism.values()))),
            "op_maps_specificity": float(np.mean(list(maps_op.values())) - np.mean(list(mism.values()))),"op_maps_r_by_state": maps_op, "op_maps_r_mean": float(np.mean(list(maps_op.values()))),
            "gen_maps_r_by_state": maps_gen, "gen_maps_r_mean": float(np.mean(list(maps_gen.values()))),
            "op_k": args.knn, "op_n_ref": int(len(ref)), "op_n_query": int(len(q)),
            "op_E_reliability": r2(E1, E2),
            "op_input_var_share_x": float(((E - E.reshape(len(q), -1).mean(0).reshape(E.shape[1:])) ** 2).sum()
                                          / ((Aq - Aq.mean(0)) ** 2).sum()),
            "op_intrinsic_r2": r2(flat(f_int)[q], flat(f_star)[q] + E),
            "op_nonlinear_r2": r2(flat(n_hat)[q], flat(n_star)[q] + E),
            "op_input_r2": r2(flat(a_hat)[q], Aq - E),
            "op_input_r2_centered": r2(flat(a_hat)[q], Aq - E, center=True)}


@torch.no_grad()
def main(args):
    device = torch.device(args.device)
    model, ck = NetworkCDEModel.from_checkpoint(args.main, device)
    cache_dir = args.cache or ck["cache_dir"]
    info = json.load(open(os.path.join(cache_dir, "truth.json")))
    if info["scenario"] != "shared":
        raise ValueError("Recovery needs the shared scenario (known inputs).")
    f_true, _ = IntrinsicNetworkDrift.from_checkpoint(info["intrinsic"], device)
    cache = LatentCache(cache_dir, args.split)
    truth = dict(np.load(os.path.join(cache_dir, f"{args.split}_truth.npz")))
    L = args.seg_len or ck["config"]["DATA"]["seg_len"]
    X, U, A, y, subj = segments(cache, truth, L)
    names = cache.class_names
    print(f"{args.split}: {len(X):,} segments of {L} windows | m = {model.m} (true {info['m_true']})")

    lin = lambda f, x: f.theta.unsqueeze(-1) * (x - f.mu)
    u_hat, a_hat, f_int, f_mod, f_star, n_hat, n_star, cost = [], [], [], [], [], [], [], []
    for s in range(0, len(X), args.chunk):
        x = torch.tensor(X[s:s + args.chunk], device=device)
        u = model.encoder(x)
        mod = model.modulation(u)
        if mod["add"] is None:
            raise ValueError("Recovery of a* needs an additive modulation (additive or both).")
        u_hat.append(u.cpu().numpy()); a_hat.append(mod["add"].cpu().numpy())
        f_int.append(model.intrinsic(x).cpu().numpy())
        f_mod.append(model.intrinsic(x, **mod).cpu().numpy())
        f_star.append(f_true(x).cpu().numpy())
        n_hat.append((model.intrinsic(x) + lin(model.intrinsic, x)).cpu().numpy())
        n_star.append((f_true(x) + lin(f_true, x)).cpu().numpy())
        cost.append(path_measures(model, x)["cost"].cpu().numpy())
    u_hat, a_hat, f_int, f_mod, f_star, n_hat, n_star, cost = map(
        np.concatenate, (u_hat, a_hat, f_int, f_mod, f_star, n_hat, n_star, cost))
    sig2 = (f_true.sigma.cpu().numpy() ** 2)[:, None]
    flat = lambda z: z.reshape(-1, *z.shape[2:])
    res = {"drift_intrinsic_r2": r2(flat(f_int), flat(f_star)),
           "drift_total_r2": r2(flat(f_mod), flat(f_star + A)),
           "drift_nonlinear_r2": r2(flat(n_hat), flat(n_star)),
           "cost_inferred": float(cost.mean()),
           "cost_true": float((0.5 * A ** 2 / sig2).sum((-2, -1)).mean()),
           "input_r2": r2(flat(a_hat), flat(A)),
           "input_r2_centered": r2(flat(a_hat), flat(A), center=True)}

    res["input_r2_centered_by_state"] = {
        names[c]: r2(flat(a_hat[y == c]), flat(A[y == c]), center=True) for c in np.unique(y)}
    res["input_r2_centered_by_shift"] = {
        int(tau): r2(flat(a_hat[:, tau:]), flat(A[:, :L - tau]), center=True)
        for tau in range(0, args.max_shift + 1)}

    # control
    rng = np.random.default_rng(0)
    su = np.unique(subj); rng.shuffle(su)
    fit = np.isin(subj, su[: len(su) // 2])
    Zf, Zt = flat(u_hat[fit]), flat(u_hat[~fit])
    Zf1, Zt1 = (np.c_[z, np.ones(len(z))] for z in (Zf, Zt))
    W = np.linalg.lstsq(Zf1, flat(U[fit]), rcond=None)[0]
    pred = Zt1 @ W
    res["control_r2_heldout"] = r2(pred, flat(U[~fit]))
    res["control_r2_heldout_per_dim"] = [r2(pred[:, j:j + 1], flat(U[~fit])[:, j:j + 1])
                                         for j in range(U.shape[-1])]

    if args.knn > 0:
        res.update(operational(args, cache_dir, X, A, f_int, f_star, n_hat, n_star, a_hat, y, names, device))

    best = max(res["input_r2_centered_by_shift"], key=res["input_r2_centered_by_shift"].get)
    print(f"drift   intrinsic vs f*        R² {res['drift_intrinsic_r2']:.3f}")
    print(f"        modulated vs f* + a*   R² {res['drift_total_r2']:.3f}")
    print(f"        nonlinear + coupling   R² {res['drift_nonlinear_r2']:.3f}")
    print(f"cost    inferred {res['cost_inferred']:.4f} | true {res['cost_true']:.4f} nats/s")
    print(f"input   â vs a*                R² {res['input_r2']:.3f}  centered {res['input_r2_centered']:.3f}")
    print("        by state (centered)   " + "  ".join(f"{k} {v:.2f}" for k, v in res["input_r2_centered_by_state"].items()))
    print(f"        best shift {best} windows ({best * cache.window_dt:.1f} s): "
          f"R² {res['input_r2_centered_by_shift'][best]:.3f}")
    print(f"control u → u* (held-out subj) R² {res['control_r2_heldout']:.3f}  per dim "
          + " ".join(f"{v:.2f}" for v in res["control_r2_heldout_per_dim"]))
    if args.knn > 0:
        print(f"operational  E[a*|x] share of input variance {res['op_input_var_share_x']:.3f} "
              f"| split-half reliability R² {res['op_E_reliability']:.3f} (k = {args.knn})")
        print(f"             intrinsic vs f* + E[a*|x]          R² {res['op_intrinsic_r2']:.3f}")
        print(f"             nonlinear + coupling               R² {res['op_nonlinear_r2']:.3f}")
        print(f"             input â vs a* − E[a*|x]            R² {res['op_input_r2']:.3f}  "
              f"centered {res['op_input_r2_centered']:.3f}")
        print(f"maps    r across units (mean over states): operational {res['op_maps_r_mean']:.3f} | "
              f"generative {res['gen_maps_r_mean']:.3f}")
        print("        operational by state  " + "  ".join(f"{k} {v:.2f}" for k, v in res["op_maps_r_by_state"].items()))
        print(f"        deviation maps r: operational {res['op_dev_maps_r_mean']:.3f} | generative "
              f"{res['gen_dev_maps_r_mean']:.3f} | by state "
              + " ".join(f"{k} {v:.2f}" for k, v in res["op_dev_maps_r_by_state"].items()))
        print(f"        specificity: matched {res['op_maps_r_mean']:.3f} − mismatched "
              f"{res['op_maps_r_mismatched_mean']:.3f} = {res['op_maps_specificity']:+.3f}")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.main)), f"recovery_{args.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"Saved → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", required=True, help="Stage 2 checkpoint trained on the simulated cache")
    p.add_argument("--cache", default=None, help="default: the main model's cache")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--seg-len", type=int, default=None)
    p.add_argument("--max-shift", type=int, default=15)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--knn", type=int, default=64, help="operational decomposition: k (0 = skip)")
    p.add_argument("--knn-ref", type=int, default=200000, help="training windows used as neighbours")
    p.add_argument("--knn-query", type=int, default=50000, help="test windows scored")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())
