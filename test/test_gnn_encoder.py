import pytest
import torch
from torch_geometric.data import Batch

from backbone.gnn_encoder import SpatialGNNEncoder
from conftest import sym_fc


def test_defaults_match_paper1():
    enc = SpatialGNNEncoder(n_rois=20, z_dim=8, hidden_dim=4, n_layers=2,
                            n_heads=2, chunk_size=16)
    assert not hasattr(enc, "node_proj")
    assert not any(k.startswith(("node_proj", "_offdiag")) for k in enc.state_dict())
    assert enc(sym_fc(2, 3, 20, 20)).shape == (2, 3, 8)


def test_shapes_and_gradient():
    m = SpatialGNNEncoder(n_rois=20, z_dim=8, hidden_dim=4, n_layers=2,
                          n_heads=2, chunk_size=8)
    fc = sym_fc(2, 5, 20, 20).requires_grad_()
    assert m(fc).shape == (2, 5, 8)
    assert m(fc[0]).shape == (1, 5, 8)                       # unbatched input
    m(fc).sum().backward()
    assert fc.grad is not None and fc.grad.norm() > 0


def test_corr_profile_nodes():
    enc = SpatialGNNEncoder(n_rois=20, z_dim=8, hidden_dim=4, n_layers=2,
                            n_heads=2, chunk_size=16, edge_threshold=0.2,
                            node_features="corr_profile", return_nodes=True)
    fc = sym_fc(2, 3, 20, 20).requires_grad_()
    z = enc(fc)
    assert z.shape == (2, 3, 20, 8)
    z.sum().backward()
    assert fc.grad is not None and fc.grad.abs().sum() > 0


@pytest.mark.parametrize("threshold", [None, 0.2])
@pytest.mark.parametrize("mode", ["embedding", "corr_profile"])
def test_build_batch_matches_from_data_list(threshold, mode):
    """Vectorized graph construction equals the per-graph PyG collation."""
    enc = SpatialGNNEncoder(n_rois=20, z_dim=8, hidden_dim=4, n_layers=2, n_heads=2,
                            edge_threshold=threshold, node_features=mode)
    fc = sym_fc(6, 20, 20)
    x_nodes = enc._node_inputs(fc)
    ref = Batch.from_data_list([
        enc._build_graph(fc[i], None if x_nodes is None else x_nodes[i])
        for i in range(6)])
    new = enc._build_batch(fc, x_nodes)
    assert torch.equal(ref.edge_index, new.edge_index)
    assert torch.equal(ref.edge_attr, new.edge_attr)
    assert torch.equal(ref.x, new.x)
    assert torch.equal(ref.batch, new.batch)
