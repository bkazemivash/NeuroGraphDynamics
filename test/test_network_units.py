import torch

from conftest import R, K, sym_fc
from lib.network_units import NetworkUnits, UNIT_NAMES


def test_units_cover_all_rois():
    nu = NetworkUnits()
    assert nu.n_units == K == len(UNIT_NAMES)
    assert int(nu.unit_sizes().sum()) == R
    assert int(nu.unit_sizes().min()) >= 2


def test_subcortical_columns_first():
    nu = NetworkUnits()
    sub = set(nu.roi_to_unit[:16].tolist())
    assert all(not nu.is_cortical[u] for u in sub)
    assert all(nu.is_cortical[u] for u in nu.roi_to_unit[16:].tolist())


def test_block_average_matches_definition():
    nu = NetworkUnits()
    fc = sym_fc(3, R, R)
    B = nu.block_average(fc)
    assert B.shape == (3, K, K)
    assert torch.allclose(B, B.transpose(-1, -2), atol=1e-6)
    i, j = nu.roi_to_unit == 0, nu.roi_to_unit == 1
    assert torch.allclose(B[0, 0, 1], fc[0][i][:, j].mean(), atol=1e-6)
    # within-unit entry excludes self-pairs
    m = fc[0][i][:, i]
    n = m.shape[0]
    assert torch.allclose(B[0, 0, 0], (m.sum() - m.diagonal().sum()) / (n * n - n), atol=1e-6)


def test_pool_nodes():
    nu = NetworkUnits()
    h = torch.randn(2, R, 5)
    Z = nu.pool_nodes(h)
    assert torch.allclose(Z[:, 3], h[:, nu.roi_to_unit == 3].mean(dim=1), atol=1e-6)
