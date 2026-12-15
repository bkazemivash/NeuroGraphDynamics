#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared evaluation helpers
===================================
    cohort_predictions   — predictions restricted to each sample's cohort classes
    per_class_accuracy   — accuracy per class
    permutation_pvalues  — per-class accuracy p-values against label permutation
    TimingShiftDataset   — sequences moved off the shared task schedule, same
                           length (modes: grid, start, circular)

Author: Behnam Kazemivash
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import Dataset


def cohort_predictions(logits, labels, cohorts, cohort_classes):
    """Predictions restricted to each sample's own cohort classes."""
    probs = np.zeros_like(logits, dtype=np.float64)
    pred  = np.zeros_like(labels)
    for c, cls in enumerate(cohort_classes):
        idx = cohorts == c
        if idx.any():
            sub = torch.from_numpy(logits[idx][:, cls]).double()
            p   = torch.softmax(sub, dim=1).numpy()
            probs[np.ix_(idx, cls)] = p
            pred[idx] = np.asarray(cls)[p.argmax(axis=1)]
    return pred, probs


def per_class_accuracy(y, pred, classes):
    return {c: float((pred[y == c] == c).mean()) for c in classes if (y == c).any()}


def permutation_pvalues(y, pred, classes, n_perm: int, rng) -> dict:
    """Per-class accuracy p-values against within-cohort label permutation."""
    obs  = per_class_accuracy(y, pred, classes)
    null = {c: np.empty(n_perm) for c in obs}
    for i in range(n_perm):
        yp = rng.permutation(y)
        for c in obs:
            null[c][i] = (pred[yp == c] == c).mean()
    return {c: {"accuracy": obs[c],
                "chance_mean": float(null[c].mean()),
                "p_value": float((1 + (null[c] >= obs[c]).sum()) / (1 + n_perm))}
            for c in obs}


@torch.no_grad()
def ablate_conditions(model, mode: str, cohort_classes) -> None:
    """
    Remove one source of condition differences in a network_dyn model, in place.

        drift  every condition of a cohort gets the cohort's mean condition
               embedding, so the drifts are equal and only sigma differs
        sigma  every condition of a cohort gets the cohort's RMS diffusion per
               unit, so only the drift differs
    """
    dyn = model.dynamics
    for cls in cohort_classes:
        idx = torch.as_tensor(list(cls), device=dyn.cond_emb.device)
        if mode == "drift":
            dyn.cond_emb[idx] = dyn.cond_emb[idx].mean(0)
            if dyn.A.dim() == 3:
                dyn.A[idx] = dyn.A[idx].mean(0)
            if getattr(dyn, "ou_backbone", False):
                dyn.raw_theta[idx] = dyn.raw_theta[idx].mean(0)
        elif mode == "sigma":
            if dyn.raw_sigma.shape[0] == 1:
                return
            s = dyn.sigma[idx].pow(2).mean(0).sqrt() - dyn.sigma_min 
            dyn.raw_sigma[idx] = torch.log(torch.expm1(s.clamp_min(1e-6)))
        else:
            raise ValueError(f"Unknown ablation '{mode}' (drift | sigma).")


class TimingShiftDataset(Dataset):
    """
    Wraps the evaluation dataset and moves each sequence off the shared task
    schedule while keeping its length L.
    """

    MODES = ("grid", "start", "circular")

    def __init__(self, base, mode: str, draw: int, seed: int):
        if mode not in self.MODES:
            raise ValueError(mode)
        self.base, self.mode, self.draw, self.seed = base, mode, draw, seed
        self.L = base.crop_len or base.max_timepoints

    def __len__(self):
        return len(self.base)

    def _path(self, idx: int) -> str:
        path = self.base.data.iloc[idx]["File_Path"]
        return os.path.join(self.base.root_dir, path) if self.base.root_dir else path

    def stored_windows(self, idx: int) -> int:
        """Windows in the stored run when it is on the common grid, else 0."""
        b      = self.base
        cohort = b.cohorts[int(b.data.iloc[idx]["Cohort"])]
        if b.tr_common is not None and not abs(b._cohort_tr(cohort) - b.tr_common) < 1e-9:
            return 0
        return int(np.load(self._path(idx), mmap_mode="r").shape[0])

    def room(self, idx: int) -> int:
        """Largest start offset available to this mode."""
        if self.mode == "grid":
            return self.base.max_timepoints - self.L
        if self.mode == "start":
            return max(self.stored_windows(idx) - self.L, 0)
        return self.L - 1

    def __getitem__(self, idx: int):
        rng, L = np.random.default_rng([self.seed, self.draw, idx]), self.L
        if self.mode == "circular":
            dfc = np.roll(self.base.grid_sequence(idx)[:L], -int(rng.integers(1, L)), axis=0)
        elif self.mode == "grid":
            s0  = int(rng.integers(0, self.room(idx) + 1))
            dfc = self.base.grid_sequence(idx)[s0:s0 + L]
        else:
            r = self.room(idx)
            if r > 0:
                s0  = int(rng.integers(0, r + 1))
                dfc = np.array(np.load(self._path(idx), mmap_mode="r")[s0:s0 + L])
                if self.base.transform:
                    dfc = self.base.transform(dfc)
            else:
                dfc = self.base.grid_sequence(idx)[:L]
        return self.base.make_item(idx, dfc)
