"""
Current code reproduces a reference copy exactly.

Runs only when NGD_P1_REFERENCE points to the reference project root,
skipped otherwise.
"""
import importlib
import os
import sys

import pytest
import torch

from conftest import ROOT
from lib.env import load_env

load_env()
REF = os.environ.get("NGD_P1_REFERENCE")
pytestmark = pytest.mark.skipif(
    not REF or not os.path.isdir(REF), reason="NGD_P1_REFERENCE not set")


def _load(root):
    """Import the Project 1 model and losses from a given project root."""
    saved = {k: v for k, v in sys.modules.items()
             if k == "backbone" or k.startswith("backbone.")}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, root)
    try:
        try:
            model = importlib.import_module("backbone.model_graph_ode")
        except ModuleNotFoundError:
            model = importlib.import_module("backbone.model")
        return model, importlib.import_module("backbone.losses")
    finally:
        sys.path.remove(root)
        for k in [k for k in sys.modules if k == "backbone" or k.startswith("backbone.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_bdc_identical_to_reference():
    ref_model, ref_loss = _load(REF)
    new_model, new_loss = _load(ROOT)
    cfg = dict(n_rois=20, z_dim=16, n_classes=4, engine="ode", gnn_hidden_dim=8,
               gnn_layers=3, gnn_heads=2, gnn_edge_threshold=0.2, gnn_chunk_size=16,
               z0_hidden_dim=16, de_hidden_dim=16, de_use_adjoint=False,
               feat_hidden_dim=16, clf_hidden_dim=16)
    torch.manual_seed(0); m_ref = ref_model.BrainDynamicsModel(**cfg).eval()
    torch.manual_seed(0); m_new = new_model.BrainDynamicsModel(**cfg).eval()
    assert list(m_ref.state_dict()) == list(m_new.state_dict())
    m_new.load_state_dict(m_ref.state_dict(), strict=True)

    fc = torch.tanh(torch.randn(3, 10, 20, 20)); fc = (fc + fc.transpose(-1, -2)) / 2
    lbl = torch.tensor([0, 1, 3])
    with torch.no_grad():
        o, n = m_ref(fc), m_new(fc)
    for k in ("logits", "z_pool", "z_gnn_pool", "z_gnn", "z_traj"):
        assert torch.equal(getattr(o, k), getattr(n, k)), k
    lo, ln = ref_loss.ModelLoss()(o, lbl), new_loss.ModelLoss()(n, lbl)
    assert all(torch.equal(lo[k], ln[k]) for k in lo)
