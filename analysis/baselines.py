#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baselines for network_dyn
===================================
Established methods on the same data, test set and onset windows as the
condition-specific SDE model. Features per sample (147 onset windows on the 
common grid, as the model).

    static_fc   Logistic regression on region-level static FC (no dynamics)
    static_net  Same on network-level static FC: mean of B(t), the information 
                that SDE model sees without order.
    hmm         One Gaussian HMM per condition on B(t) (PCA), classification by
                the highest log-likelihood: the classic generative classifier
                for time series. Variants: raw B(t), and B(t) centred per
                sample.
    kmeans      Sliding-window dFC states: k-means on pooled training windows
                of B(t), features = fractional occupancy, transition
                probabilities, mean dwell time -> logistic regression


Metrics: the same `compute_metrics` as the model's evaluation (accuracy with
bootstrap CI, F1 macro, AUC macro, κ, MCC; n_boot 1000, seed 42), on the
same per-cohort decision. Class scores for AUC: logistic-regression
probabilities (static FC, k-means), softmax of the per-condition
log-likelihoods (HMM).

Author: Behnam Kazemivash
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):       # evaluate.py (compute_metrics)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def triu(K: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(K, k=offset)


def block_average(dfc: np.ndarray, assign: np.ndarray) -> np.ndarray:
    """Mean over region pairs of each unit pair, self-pairs excluded."""
    mask = 1.0 - np.eye(dfc.shape[-1])
    counts = assign @ mask @ assign.T
    return np.einsum("kr,trs,ls->tkl", assign, dfc * mask, assign) / counts


def sample_features(ds, idx: int, assign: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B(t) upper triangle (T, K(K+1)/2) and region-level static FC (R(R-1)/2,)."""
    dfc = np.asarray(ds.grid_sequence(idx, start=0), dtype=np.float64)    # onset windows
    K, R = assign.shape
    iu_k, iu_r = triu(K, 0), triu(R, 1)
    B = block_average(dfc, assign)[:, iu_k[0], iu_k[1]]
    static = dfc.mean(0)[iu_r[0], iu_r[1]]
    return B.astype(np.float32), static.astype(np.float32)


def extract(args):
    from joblib import Parallel, delayed
    from omegaconf import OmegaConf
    from lib.data_io import DynamicFunctionalConnectivityDataset
    from lib.network_units import NetworkUnits

    conf = OmegaConf.load(args.config)
    ds_kw = OmegaConf.to_container(conf.DATASET)
    ds_kw.update(crop_len=None, run_start="onset")
    assign = NetworkUnits(int(conf.MODEL.n_rois)).assign.numpy().astype(np.float64)

    out = {}
    for split, files in (("train", args.train), ("test", args.test)):
        ds = DynamicFunctionalConnectivityDataset(
            data_file=files[0] if len(files) == 1 else files, **ds_kw)
        print(f"{split}: {len(ds):,} samples ({ds.dataset_name})", flush=True)
        feats = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(sample_features)(ds, i, assign) for i in range(len(ds)))
        out[f"{split}_B"] = np.stack([f[0] for f in feats])
        out[f"{split}_static"] = np.stack([f[1] for f in feats])
        out[f"{split}_y"] = ds.data["Label"].to_numpy(int)
        out[f"{split}_cohort"] = ds.data["Cohort"].to_numpy(int)
        out[f"{split}_subject"] = ds.data["Subject_ID"].astype(str).to_numpy()
        out["class_names"] = np.array(ds.class_names_list)
        out["cohorts"] = np.array(ds.cohorts)
        out["cohort_classes"] = np.array(ds.cohort_classes, dtype=object)
    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.cache, **out)
    print(f"Saved {args.cache}")


def shuffle_windows(B: np.ndarray, seed: int) -> np.ndarray:
    """Permute windows independently within each sample. B: (N, T, F)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random(B.shape[:2]), axis=1)
    return np.take_along_axis(B, order[:, :, None], axis=1)


def per_class(y, pred, classes) -> dict:
    return {int(c): float((pred[y == c] == c).mean()) for c in classes if (y == c).any()}


def logreg(n_jobs: int):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=np.logspace(-4, 1, 8), cv=5, max_iter=2000, scoring="accuracy",
                                              n_jobs=n_jobs))


def proba_in_order(clf, X, classes) -> np.ndarray:
    """predict_proba with columns in the order of `classes`."""
    P = clf.predict_proba(X)
    col = {int(c): j for j, c in enumerate(clf.classes_)}
    return np.stack([P[:, col[int(c)]] for c in classes], 1)


def softmax(a: np.ndarray) -> np.ndarray:
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def run_static(F_tr, y_tr, F_te, classes, n_jobs):
    clf = logreg(n_jobs).fit(F_tr, y_tr)
    return clf.predict(F_te), proba_in_order(clf, F_te, classes)


def fit_pca(B_tr: np.ndarray, n_comp: int, seed: int = 0):
    from sklearn.decomposition import PCA
    flat = B_tr.reshape(-1, B_tr.shape[-1])
    rng = np.random.default_rng(seed)
    sub = flat[rng.choice(len(flat), min(len(flat), 200_000), replace=False)]
    return PCA(n_components=n_comp, random_state=seed).fit(sub)


def project(pca, B: np.ndarray) -> np.ndarray:
    N, T, F = B.shape
    return pca.transform(B.reshape(-1, F)).reshape(N, T, -1)


def _fit_hmm(Z: np.ndarray, n_states: int, seed: int):
    from hmmlearn.hmm import GaussianHMM
    m = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100,
                    tol=1e-3, random_state=seed)
    m.fit(Z.reshape(-1, Z.shape[-1]), lengths=[Z.shape[1]] * len(Z))
    return m


def _score_all(models, Z: np.ndarray) -> np.ndarray:
    """Log-likelihood of every sample under every model → (N, n_models)."""
    return np.array([[m.score(z) for m in models] for z in Z])


def run_hmm(B_tr, y_tr, B_te, classes, n_states, n_comp, center, n_jobs, seed, n_shuffle):
    from joblib import Parallel, delayed
    if center:
        B_tr = B_tr - B_tr.mean(1, keepdims=True)
        B_te = B_te - B_te.mean(1, keepdims=True)
    pca = fit_pca(B_tr, n_comp, seed)
    Z_tr, Z_te = project(pca, B_tr), project(pca, B_te)
    models = Parallel(n_jobs=min(n_jobs, len(classes)))(
        delayed(_fit_hmm)(Z_tr[y_tr == c], n_states, seed) for c in classes)
    chunks = np.array_split(np.arange(len(Z_te)), max(1, n_jobs))
    ll = np.concatenate(Parallel(n_jobs=n_jobs)(
        delayed(_score_all)(models, Z_te[ch]) for ch in chunks if len(ch)))
    shuffled = []
    for s in range(n_shuffle):
        Zs = shuffle_windows(Z_te, seed + 1 + s)
        shuffled.append(np.concatenate(Parallel(n_jobs=n_jobs)(
            delayed(_score_all)(models, Zs[ch]) for ch in chunks if len(ch))))
    return np.asarray(classes)[ll.argmax(1)], ll, shuffled


def kmeans_features(states: np.ndarray, k: int) -> np.ndarray:
    """Occupancy (k), transition probabilities (k·k), mean dwell time in windows (k)."""
    N, T = states.shape
    occ = np.stack([(states == j).mean(1) for j in range(k)], 1)
    trans = np.zeros((N, k, k))
    np.add.at(trans, (np.repeat(np.arange(N), T - 1), states[:, :-1].ravel(), states[:, 1:].ravel()), 1)
    trans = trans / np.maximum(trans.sum(2, keepdims=True), 1)
    dwell = np.zeros((N, k))
    for n in range(N):
        runs, cur, length = {j: [] for j in range(k)}, states[n, 0], 1
        for s in states[n, 1:]:
            if s == cur:
                length += 1
            else:
                runs[cur].append(length)
                cur, length = s, 1
        runs[cur].append(length)
        dwell[n] = [np.mean(runs[j]) if runs[j] else 0.0 for j in range(k)]
    return np.concatenate([occ, trans.reshape(N, -1), dwell], 1)


def run_kmeans(B_tr, y_tr, B_te, classes, k, n_comp, n_jobs, seed, n_shuffle):
    from sklearn.cluster import KMeans
    pca = fit_pca(B_tr, n_comp, seed)
    Z_tr, Z_te = project(pca, B_tr), project(pca, B_te)
    flat = Z_tr.reshape(-1, Z_tr.shape[-1])
    rng = np.random.default_rng(seed)
    sub = flat[rng.choice(len(flat), min(len(flat), 200_000), replace=False)]
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sub)
    lab = lambda Z: km.predict(Z.reshape(-1, Z.shape[-1])).reshape(Z.shape[:2])
    clf = logreg(n_jobs).fit(kmeans_features(lab(Z_tr), k), y_tr)
    F_te = kmeans_features(lab(Z_te), k)
    pred, prob = clf.predict(F_te), proba_in_order(clf, F_te, classes)
    shuf = [clf.predict(kmeans_features(lab(shuffle_windows(Z_te, seed + 1 + s)), k))
            for s in range(n_shuffle)]
    return pred, prob, shuf


def run(args):
    from evaluate import compute_metrics
    D = np.load(args.cache, allow_pickle=True)
    names = list(D["class_names"])
    cohorts = list(D["cohorts"])
    cohort_classes = [list(c) for c in D["cohort_classes"]]
    class_cohort = {c: i for i, cls in enumerate(cohort_classes) for c in cls}
    if args.joint:
        cohorts, cohort_classes = ["joint"], [sorted(c for cls in cohort_classes for c in cls)]
    saved = {}
    results, lines = {}, ["Baselines (same test set and onset windows as the SDE model)"
                          + (", 12-way without cohort mask" if args.joint else ""), ""]

    for ci, (cohort, classes) in enumerate(zip(cohorts, cohort_classes)):
        if args.joint:
            tr, te = np.ones(len(D["train_y"]), bool), np.ones(len(D["test_y"]), bool)
        else:
            tr, te = D["train_cohort"] == ci, D["test_cohort"] == ci
        y_tr, y_te = D["train_y"][tr], D["test_y"][te]
        B_tr, B_te = D["train_B"][tr].astype(np.float64), D["test_B"][te].astype(np.float64)
        res = {}
        print(f"[{cohort}] {tr.sum():,} train / {te.sum():,} test", flush=True)

        if "static_fc" in args.methods:
            pred, prob = run_static(D["train_static"][tr], y_tr, D["test_static"][te], classes, args.n_jobs)
            res["static_fc"] = {"pred": pred, "prob": prob, "shuffled": [pred] * args.n_shuffle}

        if "static_net" in args.methods:
            pred, prob = run_static(B_tr.mean(1), y_tr, B_te.mean(1), classes, args.n_jobs)
            res["static_net"] = {"pred": pred, "prob": prob, "shuffled": [pred] * args.n_shuffle}

        for center in (False, True):
            key = "hmm_center" if center else "hmm"
            if key not in args.methods:
                continue
            pred, ll, sh = run_hmm(B_tr, y_tr, B_te, classes, args.hmm_states, args.n_pca,
                                   center, args.n_jobs, args.seed, args.n_shuffle)
            idx = np.searchsorted(classes, y_te)
            true_ll = ll[np.arange(len(y_te)), idx] / B_te.shape[1]                 # per window
            sh_ll = [s[np.arange(len(y_te)), idx] / B_te.shape[1] for s in sh]
            res[key] = {"pred": pred, "prob": softmax(ll),
                        "shuffled": [np.asarray(classes)[s.argmax(1)] for s in sh],
                        "logp_drop": {int(c): float((true_ll - np.mean(sh_ll, 0))[y_te == c].mean())
                                      for c in classes}}

        if "kmeans" in args.methods:
            pred, prob, sh = run_kmeans(B_tr, y_tr, B_te, classes, args.k, args.n_pca, args.n_jobs,
                                        args.seed, args.n_shuffle)
            res["kmeans"] = {"pred": pred, "prob": prob, "shuffled": sh}

        lines.append(f"=== {cohort} ({len(classes)} classes, N = {te.sum()}) ===")
        lines.append(f"{'method':<12}{'accuracy [95% CI]':>24}{'F1':>8}{'AUC':>8}{'κ':>8}{'MCC':>8}{'shuffled':>10}")
        results[cohort] = {}
        loc = {int(c): j for j, c in enumerate(classes)}
        local_names = [names[c] for c in classes]
        y_loc = np.array([loc[int(c)] for c in y_te])
        saved[f"{cohort}_labels"] = y_te
        for m, r in res.items():
            p_loc = np.array([loc[int(c)] for c in r["pred"]])
            met = compute_metrics(y_loc, p_loc, r["prob"], local_names, n_boot=args.n_boot)
            ov = met["overall"]
            acc, (lo, hi) = ov["accuracy"], ov["accuracy_ci_95"]
            acc_sh = float(np.mean([(s == y_te).mean() for s in r["shuffled"]])) if r["shuffled"] else float("nan")
            saved[f"{cohort}_{m}_pred"], saved[f"{cohort}_{m}_prob"] = r["pred"], r["prob"]
            results[cohort][m] = {"accuracy": acc, "ci": [lo, hi], "accuracy_shuffled": acc_sh,
                                  "metrics": met,
                                  "per_class": {names[c]: v for c, v in per_class(y_te, r["pred"], classes).items()},
                                  "per_class_shuffled": {names[c]: float(np.mean([per_class(y_te, s, classes)[c]
                                                                                  for s in r["shuffled"]]))
                                                         for c in classes}}
            if args.joint:
                pc = np.array([class_cohort[int(p)] for p in r["pred"]])
                results[cohort][m]["cohort_error"] = float((pc != D["test_cohort"][te]).mean())
            if "logp_drop" in r:
                results[cohort][m]["logp_drop"] = {names[c]: v for c, v in r["logp_drop"].items()}
            lines.append(f"{m:<12}{acc:>8.4f} [{lo:.4f}, {hi:.4f}]{ov['f1_macro']:>8.4f}"
                         f"{ov['auc_roc_macro']:>8.4f}{ov['cohen_kappa']:>8.4f}{ov['mcc']:>8.4f}{acc_sh:>10.4f}"
                         + (f"   cohort error {results[cohort][m]['cohort_error']:.3f}" if args.joint else ""))
        lines.append(f"Per condition (accuracy / shuffled{' / HMM Δlogp per window' if any('logp_drop' in r for r in res.values()) else ''}):")
        for c in classes:
            row = f"  {names[c]:<16}"
            for m in res:
                v = results[cohort][m]
                row += f"  {m}: {v['per_class'][names[c]]:.3f}/{v['per_class_shuffled'][names[c]]:.3f}"
                if "logp_drop" in v:
                    row += f"/{v['logp_drop'][names[c]]:+.3f}"
            lines.append(row)
        lines.append("")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "predictions.npz", class_names=np.array(names), **saved)
    report = "\n".join(lines)
    (out / "baselines_report.txt").write_text(report)
    print(report)
    print(f"Saved to {out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--config", required=True)
    e.add_argument("--train", nargs="+", required=True)
    e.add_argument("--test", nargs="+", required=True)
    e.add_argument("--cache", required=True)
    e.add_argument("--n-jobs", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--cache", required=True)
    r.add_argument("--output", default="experiments/baselines")
    r.add_argument("--methods", nargs="+",
                   default=["static_fc", "static_net", "hmm", "hmm_center", "kmeans"],
                   choices=["static_fc", "static_net", "hmm", "hmm_center", "kmeans"])
    r.add_argument("--n-pca", type=int, default=20, help="PCA components of B(t) for HMM and k-means")
    r.add_argument("--hmm-states", type=int, default=6)
    r.add_argument("--k", type=int, default=6, help="k-means states")
    r.add_argument("--n-shuffle", type=int, default=2)
    r.add_argument("--n-boot", type=int, default=1000, help="bootstrap samples for the CIs")
    r.add_argument("--joint", action="store_true",
                   help="one model over both cohorts, 12-way decision without cohort mask")
    r.add_argument("--n-jobs", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    extract(a) if a.cmd == "extract" else run(a)
