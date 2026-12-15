#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Condition-Specific Dynamics Classifier
================================================
Each cognitive state has its own coupled stochastic dynamics over K network
units. A dFC sequence is classified by which condition's dynamics best
explain its transitions between windows.

Classes:
--------
    DynOutput                 — named container for the forward-pass tensors
    NetworkDynamicsClassifier — full model (MODEL.arch: network_dyn)

Author: Behnam Kazemivash
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import math
import torch
import torch.nn as nn

from .blocks import BilinearDecoder, per_sample_augment, zca_whiten
from .gnn_encoder import SpatialGNNEncoder
from .diffeq_engines import ConditionalNetworkDrift, transition_loglik_lags
from lib.network_units import NetworkUnits


DEFAULT_COHORT_CLASSES = [list(range(0, 8)), list(range(8, 12))]


@dataclass
class DynOutput:
    """
    Attributes (C global classes, K units):
        logits        (B, C)        scores / tau, cohort-masked
        scores        (B, C)        mean transition log-likelihood per condition
        unit_loglik   (B, C, K)     per-unit contribution (scores = mean over K)
        unit_path_ll  (B, C, K)     per-unit path log-likelihood, transitions weighted
                                    as in the logits (logits · tau = sum over K)
        u             (B, T, K, d)  encoded unit states
        x             (B, T, K, d)  whitened unit states
        B_obs         (B, T, K, K)  block-averaged dFC (target)
        B_hat_gnn     (B, T, K, K)  decoded from u
        sigma         (C, K)        diffusion per condition and unit
        theta         (C, K)        relaxation rate (1/s) with the OU backbone, else None
        eta           (K,)          observation noise SD with obs_noise, else None
        log_sigma_obs scalar        observation noise (log std)
    """
    logits:        torch.Tensor
    scores:        torch.Tensor
    unit_loglik:   torch.Tensor
    u:             torch.Tensor
    x:             torch.Tensor
    B_obs:         torch.Tensor
    B_hat_gnn:     torch.Tensor
    sigma:         torch.Tensor
    log_sigma_obs: torch.Tensor
    theta:         Optional[torch.Tensor] = None
    eta:           Optional[torch.Tensor] = None
    unit_path_ll:  Optional[torch.Tensor] = None


class NetworkDynamicsClassifier(nn.Module):
    """
    Each condition has its own stochastic dynamics over K network units. A
    dFC sequence is classified by which condition's dynamics best explain
    its transitions between windows.

    Args:
        n_rois, n_classes, cohort_classes: as NetworkSDEModel
        gnn_*:              GNN encoder (edge threshold None = all edges)
        unit_emb_dim:       network-identity embedding size
        latent_dim:         d per unit
        cond_dim:           condition embedding size
        drift_hidden_dim:   MLP width of drift and messages
        msg_dim:            message size
        window_dt:          seconds between windows
        lags:               transition lags in windows; lags > max_substep integrate
                            the drift in substeps (one drift for every time scale)
        max_substep:        longest single Euler step, in windows
        condition_coupling: condition-specific coupling A_c
        sigma_shared:       diffusion per unit shared by all conditions
        whiten_mode:        normalization of each unit's path over T, per sample:
                              zca     remove mean and covariance (transitions only)
                              center  remove the mean only (transitions and variability)
                              none    keep the static mean as well (ablation reference)
        whiten_eps:         whitening regularization (zca)
        sigma_min:          diffusion floor
        drift_dropout:      dropout in the message and drift MLPs
        ou_backbone:        drift = −θ x + bounded neural correction (stable SDEs)
        theta_init:         initial relaxation rate θ in 1/s
        obs_noise:          per-unit observation noise eta
        eta_init:           initial eta
        input_noise:        training only: std of a symmetric offset added to every
                            window of a sample (one draw per sample)
        edge_drop:          training only: fraction of edges set to 0 in every window
                            of a sample (one mask per sample)
                            Both are constant over windows, so they regularize the
                            encoder without adding jitter to the transitions; the
                            reconstruction target B(t) uses the clean dFC.
    """

    def __init__(
        self,
        n_rois: int = 116,
        n_classes: int = 12,
        cohort_classes: Optional[Sequence[Sequence[int]]] = None,
        gnn_hidden_dim: int = 64,
        gnn_layers: int = 3,
        gnn_heads: int = 4,
        gnn_dropout: float = 0.2,
        gnn_edge_threshold: Optional[float] = None,
        gnn_chunk_size: int = 384,
        gnn_out_dim: int = 64,
        unit_emb_dim: int = 16,
        latent_dim: int = 8,
        cond_dim: int = 16,
        drift_hidden_dim: int = 128,
        msg_dim: int = 32,
        window_dt: float = 0.72,
        lags: Sequence[int] = (3,),
        max_substep: int = 3,
        condition_coupling: bool = False,
        sigma_shared: bool = False,
        whiten_mode: str = "zca",
        whiten_eps: float = 1e-3,
        sigma_min: float = 1e-3,
        drift_dropout: float = 0.0,
        ou_backbone: bool = False,
        theta_init: float = 0.08,
        obs_noise: bool = False,
        eta_init: float = 0.05,
        input_noise: float = 0.0,
        edge_drop: float = 0.0,
        tau_init: float = 10.0,
    ):
        super().__init__()
        self.units = NetworkUnits(n_rois)
        K = self.units.n_units
        self.n_units, self.n_classes = K, n_classes
        self.window_dt, self.lags = window_dt, tuple(int(l) for l in lags)
        self.max_substep = int(max_substep)
        if whiten_mode not in ("zca", "center", "none"):
            raise ValueError(f"whiten_mode must be zca, center or none, got '{whiten_mode}'.")
        self.whiten_mode, self.whiten_eps = whiten_mode, whiten_eps
        if not (0.0 <= edge_drop < 1.0) or input_noise < 0.0:
            raise ValueError("edge_drop must be in [0, 1) and input_noise >= 0.")
        self.input_noise, self.edge_drop = float(input_noise), float(edge_drop)

        cohort_classes = cohort_classes or DEFAULT_COHORT_CLASSES
        mask = torch.zeros(len(cohort_classes), n_classes, dtype=torch.bool)
        for c, cls in enumerate(cohort_classes):
            mask[c, list(cls)] = True
        self.register_buffer("cohort_mask", mask)
        self.cohort_classes = [list(c) for c in cohort_classes]

        self.gnn = SpatialGNNEncoder(
            n_rois=n_rois, z_dim=gnn_out_dim, hidden_dim=gnn_hidden_dim,
            n_layers=gnn_layers, n_heads=gnn_heads, dropout=gnn_dropout,
            edge_threshold=gnn_edge_threshold, chunk_size=gnn_chunk_size,
            node_features="corr_profile", return_nodes=True,
        )
        self.unit_emb = nn.Parameter(0.1 * torch.randn(K, unit_emb_dim))
        self.z_proj   = nn.Linear(gnn_out_dim, latent_dim)
        self.decoder  = BilinearDecoder(latent_dim, K)
        self.log_sigma_obs = nn.Parameter(torch.tensor(-2.0))
        self.dynamics = ConditionalNetworkDrift(
            n_units=K, latent_dim=latent_dim, emb_dim=unit_emb_dim,
            n_conditions=n_classes, cond_dim=cond_dim, hidden_dim=drift_hidden_dim,
            msg_dim=msg_dim, condition_coupling=condition_coupling,
            sigma_shared=sigma_shared, sigma_min=sigma_min, dropout=drift_dropout,
            ou_backbone=ou_backbone, theta_init=theta_init,
            obs_noise=obs_noise, eta_init=eta_init,
        )

        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    def _mask(self, s: torch.Tensor, cohorts: torch.Tensor) -> torch.Tensor:
        return s.masked_fill(~self.cohort_mask[cohorts], float("-inf"))

    def augment(self, fc_seq: torch.Tensor) -> torch.Tensor:
        """Per-sample edge dropout and offset, the same for every window."""
        if not self.training:
            return fc_seq
        return per_sample_augment(fc_seq, self.edge_drop, self.input_noise)

    def whiten(self, u: torch.Tensor) -> torch.Tensor:
        """(B, T, K, d) -> normalized over T per sample and unit."""
        if self.whiten_mode == "zca":
            return zca_whiten(u.transpose(1, 2), eps=self.whiten_eps).transpose(1, 2)
        if self.whiten_mode == "center":
            return u - u.mean(dim=1, keepdim=True)
        return u

    def forward(self, fc_seq: torch.Tensor, ages: torch.Tensor,
                cohorts: torch.Tensor, **_) -> DynOutput:
        if fc_seq.shape[1] <= max(self.lags):
            raise ValueError("Sequence shorter than the largest lag.")
        nodes = self.gnn(self.augment(fc_seq))                    # (B,T,R,g)
        Z     = self.units.pool_nodes(nodes)                      # (B,T,K,g)
        B_obs = self.units.block_average(fc_seq)                  # (B,T,K,K)
        u     = self.z_proj(Z)                                    # (B,T,K,d)
        B_hat = self.decoder(u)

        x     = self.whiten(u)
        drift = self.dynamics(x, self.unit_emb, ages)             # (C,B,T,K,d)
        sigma = self.dynamics.sigma                               # (C,K)
        per_lag, counts = transition_loglik_lags(
            x, drift, sigma, self.lags, self.window_dt,
            drift_fn=lambda y: self.dynamics.drift_at(y, self.unit_emb, ages),
            max_substep=self.max_substep,
            obs_var=None if self.dynamics.eta is None else self.dynamics.eta ** 2)  # (L,C,B,K)
        unit_ll = per_lag.mean(0).permute(1, 0, 2)                # (B,C,K)
        scores  = unit_ll.mean(-1)                                # (B,C), per step and unit
        # Logits: path log-likelihood (summed over transitions and units) of
        # each lag, averaged over lags (Bayes rule with equal priors).
        # L_gen keeps the mean-scale scores, so every lag weighs equally there.
        n = torch.tensor(counts, dtype=per_lag.dtype, device=per_lag.device)
        unit_path = (per_lag * n.view(-1, 1, 1, 1)).mean(0).permute(1, 0, 2)  # (B,C,K)
        path_ll = unit_path.sum(-1)                                # (B,C)
        logits  = path_ll / self.log_tau.exp()

        return DynOutput(
            logits=self._mask(logits, cohorts), scores=scores, unit_loglik=unit_ll,
            u=u, x=x, B_obs=B_obs, B_hat_gnn=B_hat, sigma=sigma,
            log_sigma_obs=self.log_sigma_obs, theta=self.dynamics.theta,
            eta=self.dynamics.eta, unit_path_ll=unit_path,
        )

