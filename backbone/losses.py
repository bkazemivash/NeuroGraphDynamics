#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss Functions for Brain Dynamics Modeling
===========================================
Multi-term loss for the BrainDynamicsModel, supporting both
Neural ODE and Neural SDE training objectives.

Terms:
    L_cls   — cross entropy on logits vs. labels
    L_con   — supervised NT-Xent on z_gnn_pool (GNN connectivity embeddings)
    L_fit   — MSE between z_gnn and z_traj (trajectory fitting — annealed in train.py)
    L_align — cross-modal contrastive: aligns z_pool and z_gnn_pool semantically
              without forcing the same geometric trajectory shape. Allows ODE to
              develop independent dynamics while staying class-discriminative.
    L_kl    — KL regulariser on SDE diffusion magnitude (SDE only)

Classes:
--------
    ModelLoss         — computes all loss terms from a ModelOutput
    P2DynLoss         — L_cls + λ_gen L_gen + λ_rec L_rec_gnn
    P3AutoencoderLoss — L_rec of B(t) (Stage 0)
    P3ControlLoss     — (-ll) + β KL + λ_cls CE + probe CE (Stage 2)
    P3RivalLoss       — CE + λ_gen (-ll true) + λ_stat L_stat (rival)
    P3ForecastLoss    — (-ll) of a forecasting baseline

Functions:
    gaussian_nll_triu — Gaussian NLL of connectivity over the upper triangle
    stationary_loss   — OU stationary variance vs observed path variance

Author: Behnam Kazemivash
"""

from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as dist_all_gather

from .model_graph_ode import ModelOutput


class ModelLoss(nn.Module):
    """
    Multi-term loss computed from a ModelOutput.

    Designed to work with both engines, L_kl activates automatically
    when output.diffusion is not None (i.e. engine='sde'), so the same
    criterion instance can be used across both scenarios without modification.

    Args:
        lambda_con:    Weight for GNN contrastive loss        (default: 0.1)
        lambda_fit:    Weight for trajectory fit loss         (default: 0.1)
        lambda_align:  Weight for cross-modal contrastive     (default: 0.1)
        lambda_kl:     Weight for KL diffusion loss           (default: 0.01)
        temperature:   NT-Xent contrastive temperature        (default: 0.07)
    """

    def __init__(
        self,
        lambda_con:    float = 0.1,
        lambda_fit:    float = 0.1,
        lambda_align:  float = 0.1,
        lambda_kl:     float = 0.01,
        temperature:   float = 0.07,
    ):
        super().__init__()
        self.lambda_con    = lambda_con
        self.lambda_fit    = lambda_fit
        self.lambda_align  = lambda_align
        self.lambda_kl     = lambda_kl
        self.temperature   = temperature

    def _classification_loss(
        self, logits: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
        """Standard cross-entropy."""
        return F.cross_entropy(logits, labels, label_smoothing=0.1)

    def _contrastive_loss(
        self, z: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
        """
        Supervised NT-Xent on L2-normalised embeddings.

        Reused for both GNN pool (z_gnn_pool) and trajectory pool (z_pool).
        Under DDP, embeddings and labels are all-gathered across ranks to
        give the loss the full global batch — essential for contrastive
        learning effectiveness.

        Args:
            z:      (B, D) — embeddings to contrast
            labels: (B,)   — integer class indices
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
        back through the GNN via this term. Annealed externally in train.py:
        full strength for first 20 epochs (geometric scaffold), then decays
        to 10% by epoch 100 — giving the ODE geometric guidance early and
        semantic freedom late.

        Args:
            z_traj: (B, T, D) — integrated trajectory
            z_gnn:  (B, T, D) — GNN output (target, detached)
        Returns:
            scalar MSE loss
        """
        return F.mse_loss(z_traj, z_gnn.detach())

    def _cross_modal_contrastive(
        self,
        z_pool:     torch.Tensor,
        z_gnn_pool: torch.Tensor,
        labels:     torch.Tensor,
        ) -> torch.Tensor:
        """
        Cross-modal contrastive alignment between trajectory and GNN embeddings.

        Aligns z_pool (ODE trajectory features) and z_gnn_pool (GNN connectivity 
        embeddings) semantically — same-class pairs across modalities are pulled 
        together, different-class pairs pushed apart — without forcing the ODE 
        to reproduce the GNN's geometric trajectory shape. This allows the ODE to 
        develop genuinely independent dynamics while remaining semantically 
        consistent with GNN connectivity representations. Under DDP, all tensors 
        are gathered across ranks before computing loss.

        Args:
            z_pool:     (B, D)    — ODE trajectory features
            z_gnn_pool: (B, D//2) — GNN pool embeddings
            labels:     (B,)      — integer class indices
        Returns:
            scalar loss
        """
        if dist.is_available() and dist.is_initialized():
            zp_list  = dist_all_gather(z_pool.contiguous())
            zg_list  = dist_all_gather(z_gnn_pool.contiguous())
            lb_list  = [torch.zeros_like(labels)
                        for _ in range(dist.get_world_size())]
            dist.all_gather(lb_list, labels.contiguous())
            z_pool     = torch.cat(zp_list, dim=0)
            z_gnn_pool = torch.cat(zg_list, dim=0)
            labels     = torch.cat(lb_list, dim=0)

        B = z_pool.shape[0]

        # L2-normalise both embeddings
        zp = F.normalize(z_pool,     dim=-1)   # (B, D)
        zg = F.normalize(z_gnn_pool, dim=-1)   # (B, D//2)

        # Zero-pad z_gnn_pool to match z_pool dimension for dot product
        pad = torch.zeros(B, zp.shape[-1] - zg.shape[-1], device=zg.device)
        zg  = F.normalize(torch.cat([zg, pad], dim=-1), dim=-1)  # (B, D)

        # Cross-modal similarity: z_pool rows vs z_gnn_pool columns
        sim = torch.matmul(zp, zg.T) / self.temperature           # (B, B)

        # Positive mask: same class across modalities
        lbl      = labels.unsqueeze(1)
        pos_mask = lbl.eq(lbl.T).float()
        pos_mask.fill_diagonal_(0)

        sim = sim - sim.detach().max(dim=1, keepdim=True).values

        self_mask = torch.eye(B, device=sim.device).bool()
        log_prob  = sim - torch.logsumexp(
            sim.masked_fill(self_mask, float("-inf")), dim=1, keepdim=True
        )

        n_pos = pos_mask.sum(dim=1).clamp(min=1)
        loss  = -(pos_mask * log_prob).sum(dim=1) / n_pos
        return loss.mean()

    def _kl_diffusion_loss(self, diffusion: torch.Tensor) -> torch.Tensor:
        """
        KL regulariser on SDE diffusion magnitude.

        Penalises g_φ for deviating from unit scale, preventing the model
        from routing all signal through the noise term and collapsing the
        drift into a trivial vector field.

        Args:
            diffusion: (B, T, D) — per-step, per-dim diffusion std (from SDE MC paths)
        Returns:
            scalar loss
        """
        var = diffusion.pow(2).clamp(min=1e-6)
        return 0.5 * (var - 1 - var.log()).mean()

    def forward(
        self,
        output: ModelOutput,
        labels: torch.Tensor,
        **_,
    ) -> dict[str, torch.Tensor]:
        """
        Compute all applicable loss terms and their weighted sum.

        Args:
            output: ModelOutput from BrainDynamicsModel.forward()
            labels: (B,) integer class indices

        Returns:
            Dictionary of scalar tensors:
                'loss'    — weighted total (use this for .backward())
                'L_cls'   — classification loss
                'L_con'   — GNN contrastive loss
                'L_fit'   — trajectory fit loss (lambda annealed externally)
                'L_align' — cross-modal contrastive alignment
                'L_kl'    — KL diffusion loss (only present for engine='sde')
        """
        terms: dict[str, torch.Tensor] = {}

        terms["L_cls"]   = self._classification_loss(output.logits, labels)
        terms["L_con"]   = self._contrastive_loss(output.z_gnn_pool, labels)
        terms["L_fit"]   = self._fit_loss(output.z_traj, output.z_gnn)
        terms["L_align"] = self._cross_modal_contrastive(
            output.z_pool, output.z_gnn_pool, labels
        )

        if output.diffusion is not None:
            terms["L_kl"] = self._kl_diffusion_loss(output.diffusion)

        total = (
            terms["L_cls"]
            + self.lambda_con   * terms["L_con"]
            + self.lambda_fit   * terms["L_fit"]
            + self.lambda_align * terms["L_align"]
        )
        if "L_kl" in terms:
            total = total + self.lambda_kl * terms["L_kl"]

        terms["loss"] = total
        return terms


def gaussian_nll_triu(pred: torch.Tensor, target: torch.Tensor,
                      log_sigma: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL of (..., K, K) connectivity over the upper triangle incl. diagonal."""
    K = pred.shape[-1]
    i, j = torch.triu_indices(K, K, device=pred.device)
    r = (pred[..., i, j] - target[..., i, j]) / log_sigma.exp()
    return (0.5 * r.pow(2) + log_sigma + 0.5 * math.log(2 * math.pi)).mean()


def stationary_loss(x: torch.Tensor, sigma: torch.Tensor, theta: torch.Tensor,
                    eta: torch.Tensor = None) -> torch.Tensor:
    """
    Squared log ratio of the OU stationary variance to the observed (detached) 
    variance of each unit's path, so the SDE is fitted to the data.

    Args:
        x:      (N, T, K, d) paths
        sigma:  (K,) shared or (N, K) per sample (e.g. the sample's condition)
        theta:  same shape as sigma
        eta:    (K,) observation-noise SD, or None
    """
    v_obs = x.detach().var(dim=1).mean(-1).clamp_min(1e-8)
    v_mod = sigma.pow(2) / (2.0 * theta)
    if eta is not None:
        v_mod = v_mod + eta.pow(2).view(1, -1)
    return (v_mod.log() - v_obs.log()).pow(2).mean()


class P2DynLoss(nn.Module):
    """
    Loss of the condition-specific dynamics classifier.

    L_cls     cross-entropy within each sample's cohort classes (label smoothing)
    L_gen     score of the true condition: generative fit of its dynamics
    L_rec_gnn Gaussian NLL of B(t) decoded from the encoded states (upper triangle)
    L_stat    with the OU backbone: squared log ratio of the model variance of 
              the true condition to the observed variance of each unit's path 
              (mean over dimensions); the observed variance is detached, so the 
              term fits the SDE to the data, not the reverse

    Args:
        cohort_classes:   global class indices per cohort
        lambda_gen:       weight of the generative term
        lambda_rec:       weight of the reconstruction term
        lambda_stat:      weight of the stationary-variance term (0 = off)
        label_smoothing:  for L_cls (default 0.1)
    """

    def __init__(self, cohort_classes, lambda_gen: float = 0.1,
                 lambda_rec: float = 1.0, label_smoothing: float = 0.1,
                 lambda_stat: float = 0.0):
        super().__init__()
        self.cohort_classes  = [list(c) for c in cohort_classes]
        self.lambda_gen      = lambda_gen
        self.lambda_rec      = lambda_rec
        self.label_smoothing = label_smoothing
        self.lambda_stat     = lambda_stat

    def _classification(self, logits, labels, cohorts):
        """Cross-entropy over each cohort's own classes, averaged per sample."""
        total = logits.new_zeros(())
        for c, cls in enumerate(self.cohort_classes):
            idx = cohorts == c
            if idx.any():
                total = total + F.cross_entropy(
                    logits[idx][:, cls], labels[idx] - cls[0],
                    label_smoothing=self.label_smoothing, reduction="sum")
        return total / labels.numel()

    @staticmethod
    def _nll(pred, target, log_sigma):
        return gaussian_nll_triu(pred, target, log_sigma)

    def forward(self, output, labels: torch.Tensor, cohorts: torch.Tensor,
                **_) -> dict[str, torch.Tensor]:
        terms = {
            "L_cls": self._classification(output.logits, labels, cohorts),
            "L_gen": -output.scores.gather(1, labels.view(-1, 1)).mean(),
            "L_rec_gnn": self._nll(output.B_hat_gnn, output.B_obs, output.log_sigma_obs),
        }
        terms["loss"] = (terms["L_cls"] + self.lambda_gen * terms["L_gen"]
                         + self.lambda_rec * terms["L_rec_gnn"])
        theta = getattr(output, "theta", None)
        if self.lambda_stat > 0 and theta is not None:
            terms["L_stat"] = self._stationary(output.x, output.sigma, theta, labels,
                                               getattr(output, "eta", None))
            terms["loss"] = terms["loss"] + self.lambda_stat * terms["L_stat"]
        return terms

    @staticmethod
    def _stationary(x, sigma, theta, labels, eta=None):
        """Squared log ratio of true condition to the observed path variance."""
        return stationary_loss(x, sigma[labels], theta[labels], eta)


class P3AutoencoderLoss(nn.Module):
    """
    Stage 0: Gaussian NLL of the block-averaged connectivity B(t) (upper triangle),
    with the learned observation noise of the model output.
    """

    def forward(self, out: dict) -> dict[str, torch.Tensor]:
        nll = gaussian_nll_triu(out["B_hat"], out["B_obs"], out["log_sigma_obs"])
        K = out["B_hat"].shape[-1]
        i, j = torch.triu_indices(K, K, device=nll.device)
        p, t = out["B_hat"][..., i, j].detach(), out["B_obs"][..., i, j]
        r2 = 1.0 - (p - t).pow(2).sum() / (t - t.mean()).pow(2).sum().clamp_min(1e-12)
        return {"loss": nll, "L_rec": nll, "R2": r2}


class P3ControlLoss(nn.Module):
    """
    Stage 2 (main model), from a CDEOutput.

    ll and KL are means over the same transitions (KL = control cost in nats), so
    beta = 1 needs no tuning weight; the trainer warms beta up by setting self.beta.
    The probe reads the detached control, so its term trains only the probe head.
    Also returns objective = -ll + KL (beta = 1, minimum-control objective), accuracies
    and the control cost rate (nats/s).
    """

    def __init__(self, beta: float = 1.0, lambda_cls: float = 0.1):
        super().__init__()
        self.beta, self.lambda_cls = beta, lambda_cls

    def forward(self, out, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        t = {"L_nll": -out.ll.mean(), "L_kl": out.kl.mean(),
             "L_cls": F.cross_entropy(out.logits, labels),
             "L_probe": F.cross_entropy(out.probe_logits, labels)}
        t["loss"] = t["L_nll"] + self.beta * t["L_kl"] + self.lambda_cls * t["L_cls"] + t["L_probe"]
        t["objective"] = (t["L_nll"] + t["L_kl"]).detach()
        t["acc"] = (out.logits.argmax(-1) == labels).float().mean()
        t["probe_acc"] = (out.probe_logits.argmax(-1) == labels).float().mean()
        t["cost_rate"] = out.cost_rate.mean().detach()
        return t


class P3RivalLoss(nn.Module):
    """Rival (condition-specific SDEs on the frozen states)"""

    def __init__(self, lambda_gen: float = 1.0, lambda_stat: float = 0.1, lambda_cls: float = 1.0):
        super().__init__()
        self.lambda_gen, self.lambda_stat, self.lambda_cls = lambda_gen, lambda_stat, lambda_cls

    def forward(self, out: dict, x: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        L, _, _, K = out["ll"].shape
        ll_true = out["ll"].gather(1, labels.view(1, 1, -1, 1).expand(L, 1, -1, K))[:, 0]
        t = {"L_cls": F.cross_entropy(out["logits"], labels), "L_nll": -ll_true.mean(),
             "L_stat": stationary_loss(x, out["sigma"][labels], out["theta"][labels])}
        t["loss"] = self.lambda_cls * t["L_cls"] + self.lambda_gen * t["L_nll"] + self.lambda_stat * t["L_stat"]
        t["acc"] = (out["logits"].argmax(-1) == labels).float().mean()
        return t


class P3ForecastLoss(nn.Module):
    """Forecasting baseline: -ll (mean over lags, transitions and units)."""

    def forward(self, out: dict) -> dict[str, torch.Tensor]:
        nll = -out["ll"].mean()
        return {"loss": nll, "L_nll": nll}
