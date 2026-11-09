import torch

from conftest import R, sym_fc
from backbone.losses import P2Loss

COHORT_CLASSES = [list(range(8)), list(range(8, 12))]


def test_no_gradient_across_cohorts():
    crit = P2Loss(COHORT_CLASSES)
    logits = torch.randn(4, 12, requires_grad=True)
    labels, cohorts = torch.tensor([0, 7, 8, 11]), torch.tensor([0, 0, 1, 1])
    crit._classification(logits, labels, cohorts).backward()
    assert (logits.grad[:2, 8:] == 0).all() and (logits.grad[2:, :8] == 0).all()


def test_full_loss_backward(small_model):
    torch.manual_seed(0)
    model = small_model().train()
    B = 4
    cohorts, labels = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 7, 8, 11])
    out = model(sym_fc(B, 6, R, R), torch.rand(B), cohorts)
    terms = P2Loss(model.cohort_classes, lambda_con=0.5)(out, labels, cohorts)
    assert set(terms) >= {"L_cls", "L_rec_sde", "L_rec_gnn", "L_kl", "L_con", "loss"}
    assert all(torch.isfinite(v) for v in terms.values())
    terms["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)
