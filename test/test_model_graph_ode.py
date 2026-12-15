"""Paper 1 model (BDC): output shapes, loss terms and gradient flow for each engine."""
import pytest
import torch

from backbone.losses import ModelLoss
from backbone.model_graph_ode import BrainDynamicsModel
from conftest import sym_fc

B, T, R, C, D = 4, 6, 20, 4, 16


@pytest.mark.parametrize("engine", ["ode", "sde"])
def test_model_outputs_loss_and_backward(engine):
    torch.manual_seed(0)
    model = BrainDynamicsModel(
        n_rois=R, z_dim=D, n_classes=C, engine=engine, gnn_hidden_dim=8,
        gnn_layers=3, gnn_heads=2, gnn_edge_threshold=0.2, gnn_chunk_size=16,
        z0_hidden_dim=16, de_hidden_dim=16, de_use_adjoint=False,
        feat_hidden_dim=16, clf_hidden_dim=16, de_sde_samples=2)
    out = model(sym_fc(B, T, R, R))

    assert out.logits.shape == (B, C)
    assert out.z_gnn.shape == out.z_traj.shape == (B, T, D)
    assert out.z_pool.shape == (B, D)
    assert out.z_gnn_pool.shape == (B, D // 2)
    if engine == "sde":
        assert out.diffusion is not None and out.diffusion.shape == (B, T, D)
    else:
        assert out.diffusion is None

    terms = ModelLoss(lambda_con=0.1, lambda_fit=0.1, lambda_align=0.1,
                      lambda_kl=0.01)(out, torch.arange(B) % C)
    for k in ("loss", "L_cls", "L_con", "L_fit", "L_align"):
        assert k in terms and torch.isfinite(terms[k])
    assert ("L_kl" in terms) == (engine == "sde")
    terms["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
