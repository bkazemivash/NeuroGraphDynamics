"""Shared pytest setup: project root on sys.path, small synthetic helpers."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

R, K = 116, 22          # 116-ROI atlas, 22 network units


def sym_fc(*shape):
    """Random symmetric correlation-like tensor in 
    (-1, 1), shape (..., R, R)."""
    x = torch.tanh(torch.randn(*shape))
    return (x + x.transpose(-1, -2)) / 2


@pytest.fixture
def small_model():
    """Factory for a tiny NetworkSDEModel (CPU-fast)."""
    from backbone.model_network_sde import NetworkSDEModel

    def make(**kw):
        cfg = dict(gnn_hidden_dim=8, gnn_layers=2, gnn_heads=2, gnn_out_dim=8,
                   unit_emb_dim=4, latent_dim=4, ctx_dim=4, sde_hidden_dim=16,
                   msg_dim=4, temporal_emb_dim=4, readout_hidden_dim=8,
                   gnn_chunk_size=64, n_samples_eval=2)
        cfg.update(kw)
        return NetworkSDEModel(**cfg)
    return make


@pytest.fixture
def cohort_parquets(tmp_path):
    """
    Synthetic HCP-YA (8 classes) and HCP-Aging (4 classes) parquets.
    dFC value at window i of class c equals (i + c) / 1000, so time-grid
    interpolation can be checked exactly.
    """
    def write(cohort, n_subj, n_cls, T=150):
        rows = []
        for s in range(n_subj):
            for c in range(n_cls):
                arr = ((np.arange(T, dtype=np.float32)[:, None, None] + c)
                       * np.ones((1, R, R), np.float32) / 1000.0)
                path = tmp_path / f"{cohort}_{s}_{c}.npy"
                np.save(path, arr)
                sid = f"HCA{s:05d}" if cohort == "aging" else f"{100000 + s}"
                rows.append(dict(File_Path=str(path), Subject_ID=sid,
                                 Age=(25 + s if cohort == "ya" else 50 + s),
                                 Gender="M" if s % 2 else "F", Race="x",
                                 Ethnicity="x", State=c))
        p = tmp_path / f"{cohort}.parquet"
        pd.DataFrame(rows).to_parquet(p)
        return str(p)
    return write("ya", 2, 8), write("aging", 2, 4)
