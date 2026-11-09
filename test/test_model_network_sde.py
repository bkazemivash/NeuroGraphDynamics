import torch

from conftest import R, K, sym_fc


def test_forward_shapes_and_cohort_mask(small_model):
    torch.manual_seed(0)
    model = small_model().train()
    B, T = 4, 6
    out = model(sym_fc(B, T, R, R), torch.rand(B), torch.tensor([0, 0, 1, 1]))
    assert out.logits.shape == (B, 12)
    assert torch.isinf(out.logits[:2, 8:]).all() and torch.isinf(out.logits[2:, :8]).all()
    assert out.z.shape == (1, B, T, K, 4) and out.sigma.shape == (1, B, T, K)
    assert out.alpha_topo.shape == (B, K, 12) and out.alpha_temp.shape == (B, K, 12)
    assert (out.sigma > 0).all()


def test_window_permutation(small_model):
    """Topological logits invariant to window order; temporal logits not."""
    torch.manual_seed(0)
    model = small_model().eval()
    B, T = 2, 8
    fc, ages, coh = sym_fc(B, T, R, R), torch.rand(B), torch.tensor([0, 1])
    perm = torch.randperm(T)
    with torch.no_grad():
        torch.manual_seed(1); a = model(fc, ages, coh)
        torch.manual_seed(1); b = model(fc[:, perm], ages, coh)
    fin = torch.isfinite(a.logits_topo)
    assert torch.allclose(a.logits_topo[fin], b.logits_topo[fin], atol=1e-4)
    assert not torch.allclose(a.logits_temp[fin], b.logits_temp[fin], atol=1e-4)


def test_rep_dropout_never_both(small_model):
    """With p = 0.5 every sample keeps exactly one representation."""
    torch.manual_seed(0)
    model = small_model(rep_dropout=0.5).train()
    B = 16
    out = model(sym_fc(B, 4, R, R), torch.rand(B), torch.zeros(B, dtype=torch.long))
    lg, tp, tm = (x[:, :8] for x in (out.logits, out.logits_topo, out.logits_temp))
    only_topo = torch.isclose(lg, tp, atol=1e-6).all(dim=1)
    only_temp = torch.isclose(lg, tm, atol=1e-6).all(dim=1)
    assert (only_topo ^ only_temp).all()
