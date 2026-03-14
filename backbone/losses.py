#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss Functions for Brain Dynamics Modeling
===========================================
Multi-term loss for the BrainDynamicsModel, supporting both
Neural ODE and Neural SDE training objectives.

Loss structure:
    Scenario 1 (ODE):  L = L_cls + λ_con.L_con + λ_fit.L_fit
    Scenario 2 (SDE):  L = L_cls + λ_con.L_con + λ_fit.L_fit + λ_kl.L_kl

Terms:
    L_cls — cross entropy on logits vs. labels
    L_con — supervised NT-Xent contrastive loss on z_pool 
            (Normalized Temperature-scaled Cross Entropy)
    L_fit — MSE between z_gnn and z_traj (trajectory fitting)
    L_kl  — KL regulariser on SDE diffusion magnitude (SDE only)
            activates automatically when ModelOutput.diffusion is not None

Classes:
--------
    ModelLoss  — computes all loss terms from a ModelOutput

Author: Behnam Kazemivash
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as dist_all_gather

from .model import ModelOutput


class ModelLoss(nn.Module):
    """
    Multi-term loss computed from a ModelOutput.

    Designed to work with both engines — L_kl activates automatically
    when output.diffusion is not None (i.e. engine='sde'), so the same
    criterion instance can be used across both scenarios without modification.

    Args:
        lambda_con:  Weight for contrastive loss       (default: 0.1).
        lambda_fit:  Weight for trajectory fit loss    (default: 0.1).
        lambda_kl:   Weight for KL diffusion loss      (default: 0.01).
        temperature: NT-Xent contrastive temperature   (default: 0.07).
    """

    def __init__(
        self,
        lambda_con: float = 0.1,
        lambda_fit: float = 0.1,
        lambda_kl: float = 0.01,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.lambda_con  = lambda_con
        self.lambda_fit  = lambda_fit
        self.lambda_kl   = lambda_kl
        self.temperature = temperature

    def _classification_loss(
        self, logits: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
        """Standard cross-entropy."""
        return F.cross_entropy(logits, labels, label_smoothing=0.1)

    def _contrastive_loss(
        self, z: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
        """
        Supervised NT-Xent on L2-normalised z_gnn_pool embeddings.

        Uses GNN embeddings (not trajectory features) so the loss has a
        meaningful signal from epoch 1, before the ODE learns diverse 
        trajectories. Under DDP, embeddings and labels are all-gathered 
        across ranks to give the loss the full global batch — essential for 
        contrastive learning.

        Args:
            z: (B, D) — GNN pooled embeddings (gathered to B x world_size 
                        under DDP)
            labels: (B,) — integer class indices  (gathered to B x world_size 
                        under DDP)
        Returns:
            scalar loss
        """
        if dist.is_available() and dist.is_initialized():
            z_list   = dist_all_gather(z.contiguous())
            lbl_list = [torch.zeros_like(labels) for _ in range(dist.get_world_size())]
            dist.all_gather(lbl_list, labels.contiguous())
            z      = torch.cat(z_list,   dim=0)
            labels = torch.cat(lbl_list, dim=0)

        z = F.normalize(z, dim=-1)
        sim = torch.matmul(z, z.T) / self.temperature

        lbl = labels.unsqueeze(1)
        pos_mask = lbl.eq(lbl.T).float()
        pos_mask.fill_diagonal_(0)

        sim = sim - sim.detach().max(dim=1, keepdim=True).values

        self_mask = torch.eye(sim.size(0), device=sim.device).bool()
        log_prob  = sim - torch.logsumexp(
            sim.masked_fill(self_mask, float("-inf")), dim=1, keepdim=True
            )

        n_pos = pos_mask.sum(dim=1).clamp(min=1)
        loss  = -(pos_mask * log_prob).sum(dim=1) / n_pos
        return loss.mean()

    def _fit_loss(
        self, z_traj: torch.Tensor, z_gnn: torch.Tensor
        ) -> torch.Tensor:
        """
        Trajectory fit loss.

        Encourages the integrator to reproduce the GNN embedding sequence.
        z_gnn is detached so gradients flow only into the integrator, not
        back through the GNN via this term.

        Args:
            z_traj: (B, T, D) — integrated trajectory
            z_gnn:  (B, T, D) — GNN output (target, detached)
        Returns:
            scalar MSE loss
        """
        return F.mse_loss(z_traj, z_gnn.detach())

    def _kl_diffusion_loss(self, diffusion: torch.Tensor) -> torch.Tensor:
        """
        KL regulariser on SDE diffusion magnitude.

        Penalises g_φ for deviating from unit scale, preventing the model
        from routing all signal through the noise term and collapsing the
        drift into a trivial vector field.

        Derivation: KL(N(0, σ²) ‖ N(0, 1)) = 0.5 · (σ² - 1 - log σ²)

        Args:
            diffusion: (B, T, D) — per-step, per-dim diffusion std (from SDE MC paths)
        Returns:
            scalar loss
        """
        # Clamp var from below before log — prevents -inf when σ → 0,
        # which occurs early in training when SDE paths are nearly identical
        # (std across MC samples collapses to zero for some timesteps).
        var = diffusion.pow(2).clamp(min=1e-6)
        return 0.5 * (var - 1 - var.log()).mean()

    def forward(
        self,
        output: ModelOutput,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute all applicable loss terms and their weighted sum.

        Args:
            output: ModelOutput from BrainDynamicsModel.forward()
            labels: (B,) integer class indices

        Returns:
            Dictionary of scalar tensors:
                'loss'  — weighted total (use this for .backward())
                'L_cls' — classification loss
                'L_con' — contrastive loss
                'L_fit' — trajectory fit loss
                'L_kl'  — KL diffusion loss (only present for engine='sde')
        """
        terms: dict[str, torch.Tensor] = {}

        terms["L_cls"] = self._classification_loss(output.logits, labels)
        terms["L_con"] = self._contrastive_loss(output.z_gnn_pool, labels)
        terms["L_fit"] = self._fit_loss(output.z_traj, output.z_gnn)

        if output.diffusion is not None:
            terms["L_kl"] = self._kl_diffusion_loss(output.diffusion)

        total = (
            terms["L_cls"]
            + self.lambda_con * terms["L_con"]
            + self.lambda_fit * terms["L_fit"]
        )
        if "L_kl" in terms:
            total = total + self.lambda_kl * terms["L_kl"]

        terms["loss"] = total
        return terms


if __name__ == "__main__":
    from .model import BrainDynamicsModel
    # --- Smoke tests -----------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f" 🚨 losses.py  —  smoke tests  ({device})")
    print(f"{'='*60}\n")

    B, T, R, C = 4, 20, 100, 8
    fc  = torch.randn(B, T, R, R, device=device)
    lbl = torch.randint(0, C, (B,), device=device)

    criterion = ModelLoss(lambda_con=0.1, lambda_fit=0.1, lambda_kl=0.01)

    for engine in ("ode", "sde"):
        print(f"[ ModelLoss — engine='{engine}' ]")
        model = BrainDynamicsModel(
            n_rois=R, z_dim=64, n_classes=C,
            engine=engine,
            gnn_chunk_size=32,
            de_use_adjoint=False,
            de_sde_samples=4,
        ).to(device)

        out   = model(fc)
        terms = criterion(out, lbl)

        assert "loss"  in terms
        assert "L_cls" in terms
        assert "L_con" in terms
        assert "L_fit" in terms

        if engine == "sde":
            assert "L_kl" in terms, "L_kl missing for SDE engine"
            print(f"  L_kl:  {terms['L_kl'].item():.4f}  ✓")
        else:
            assert "L_kl" not in terms, "L_kl should be absent for ODE engine"

        print(f"  L_cls: {terms['L_cls'].item():.4f}  ✓")
        print(f"  L_con: {terms['L_con'].item():.4f}  ✓")
        print(f"  L_fit: {terms['L_fit'].item():.4f}  ✓")
        print(f"  loss:  {terms['loss'].item():.4f}  ✓")

        terms["loss"].backward()
        print(f"  backward ✓\n")

    print(f"{'='*60}")
    print("  All tests passed ✓")
    print(f"{'='*60}\n")