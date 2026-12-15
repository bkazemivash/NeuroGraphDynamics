"""Loss (ModelLoss): terms per engine and gradient flow."""
import pytest
import torch

from backbone.losses import ModelLoss
from backbone.model_graph_ode import BrainDynamicsModel
from conftest import sym_fc


@pytest.mark.parametrize("engine", ["ode", "sde"])
def test_model_loss_terms_and_backward(engine):
    torch.manual_seed(0)
    model = BrainDynamicsModel(
        n_rois=20, z_dim=16, n_classes=4, engine=engine, gnn_hidden_dim=8,
        gnn_layers=3, gnn_heads=2, gnn_edge_threshold=0.2, gnn_chunk_size=16,
        z0_hidden_dim=16, de_hidden_dim=16, de_use_adjoint=False,
        feat_hidden_dim=16, clf_hidden_dim=16, de_sde_samples=2)
    fc, lbl = sym_fc(4, 6, 20, 20), torch.tensor([0, 1, 2, 3])
    terms = ModelLoss(lambda_con=0.1, lambda_fit=0.1, lambda_align=0.1,
                      lambda_kl=0.01)(model(fc), lbl)

    for k in ("loss", "L_cls", "L_con", "L_fit", "L_align"):
        assert k in terms and torch.isfinite(terms[k])
    assert ("L_kl" in terms) == (engine == "sde")
    terms["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
