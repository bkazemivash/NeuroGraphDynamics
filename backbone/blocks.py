#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reusable Neural Network Building Blocks
========================================
Shared architectural primitives used across all project modules
(diffeq_engines, GNN, main model, etc.).

Classes:
--------
    MLP                — Standard feedforward network with configurable depth,
                        width, activation, dropout, and optional LayerNorm.
    ResidualMLP        — MLP with additive skip connections every two layers;
                        forces in_dim == hidden_dim for clean residual paths.
    BilinearDecoder    — symmetric B_kl = tanh(u_k^T W u_l + b_kl)
    zca_whiten         — per-sequence whitening over time
    per_sample_augment — edge dropout and symmetric offset of dFC, one draw per
                         sample, the same for all its windows


Author: Behnam Kazemivash
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class MLP(nn.Module):
    """
    Multi-Layer Perceptron.

    Architecture (one hidden block, repeated `depth` times):
        Linear(in) -> [LayerNorm] -> Activation -> [Dropout] -> Linear(out)

    The first layer projects in_dim -> hidden_dim; the last layer projects
    hidden_dim -> out_dim. All intermediate layers are hidden_dim -> hidden_dim.

    Args:
        in_dim:      Input feature dimension.
        hidden_dim:  Width of all hidden layers.
        out_dim:     Output feature dimension.
        depth:       Number of hidden layers (>=1). Depth=1 means a single
                     hidden layer between input and output projections.
        activation:  Nonlinearity instance (default: nn.Tanh()).
        dropout:     Dropout probability applied after each activation
                     (0.0 = disabled).
        norm:        If True, apply LayerNorm before each activation (Pre-LN).
        bias:        Include bias terms in Linear layers (default: True).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        depth: int = 2,
        activation: Optional[nn.Module] = None,
        dropout: float = 0.0,
        norm: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        act = activation or nn.Tanh()
        drop = nn.Dropout(dropout) if dropout > 0.0 else None

        layers: list[nn.Module] = []

        def _add_hidden_block(d_in: int, d_out: int) -> None:
            layers.append(nn.Linear(d_in, d_out, bias=bias))
            if norm:
                layers.append(nn.LayerNorm(d_out))
            layers.append(act)
            if drop is not None:
                layers.append(drop)

        # Input projection + first activation
        _add_hidden_block(in_dim, hidden_dim)

        # Remaining hidden layers
        for _ in range(depth - 1):
            _add_hidden_block(hidden_dim, hidden_dim)

        # Output projection (no activation, no norm — let the caller decide)
        layers.append(nn.Linear(hidden_dim, out_dim, bias=bias))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., in_dim)
        Returns:
            (..., out_dim)
        """
        return self.net(x)


class ResidualMLP(nn.Module):
    """
    MLP with additive residual connections every two hidden layers.

    Because residual paths require matched dimensions, in_dim and out_dim
    are both fixed to hidden_dim. An optional input projection is added
    automatically when in_dim != hidden_dim.

    Architecture per residual block (repeated `n_blocks` times):
        x -> Linear -> [LN] -> Act -> [Drop] -> Linear -> [LN] -> + x -> Act

    Args:
        in_dim:      Input feature dimension.
        hidden_dim:  Width of all layers (= output dimension).
        depth:       Total number of hidden layers. Must be even so that
                     they pair cleanly into residual blocks (rounded up if odd).
        activation:  Nonlinearity instance (default: nn.Tanh()).
        dropout:     Dropout probability (0.0 = disabled).
        norm:        Apply LayerNorm inside each residual block (Pre-LN).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        depth: int = 4,
        activation: Optional[nn.Module] = None,
        dropout: float = 0.0,
        norm: bool = False,
    ):
        super().__init__()
        if depth < 2:
            raise ValueError(f"ResidualMLP depth must be >= 2, got {depth}")

        self.act = activation or nn.Tanh()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

        # Project input to hidden_dim if needed
        self.input_proj = (
            nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        )

        # Build paired residual blocks  (2 linears per block)
        n_blocks = max(1, depth // 2)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            block = nn.ModuleDict({
                "lin1": nn.Linear(hidden_dim, hidden_dim),
                "lin2": nn.Linear(hidden_dim, hidden_dim),
                "norm1": nn.LayerNorm(hidden_dim) if norm else nn.Identity(),
                "norm2": nn.LayerNorm(hidden_dim) if norm else nn.Identity(),
            })
            self.blocks.append(block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., in_dim)
        Returns:
            (..., hidden_dim)
        """
        h = self.input_proj(x)
        for blk in self.blocks:
            residual = h
            h = blk["lin1"](h)
            h = blk["norm1"](h)
            h = self.act(h)
            if self.drop is not None:
                h = self.drop(h)
            h = blk["lin2"](h)
            h = blk["norm2"](h)
            h = h + residual    # additive skip
            h = self.act(h)
        return h


class BilinearDecoder(nn.Module):
    """
    Symmetric bilinear decoder of between-network connectivity.

    Args:
        dim:      state dimension per unit
        n_units:  K
    """

    def __init__(self, dim: int, n_units: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim, dim) / dim)
        self.b = nn.Parameter(torch.zeros(n_units, n_units))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (..., K, dim) → (..., K, K) in (-1, 1)."""
        W = 0.5 * (self.W + self.W.T)
        b = 0.5 * (self.b + self.b.T)
        return torch.tanh(torch.einsum("...kd,de,...le->...kl", u, W, u) + b)


def per_sample_augment(fc: torch.Tensor, edge_drop: float = 0.0,
                       input_noise: float = 0.0) -> torch.Tensor:
    """
    Encoder regularization for dFC sequences (B, T, R, R): edges set to 0 with
    probability edge_drop and a symmetric offset added, one draw per sample and 
    the same for every window, so the transitions get no extra jitter. Values 
    are clamped to [-1, 1]. Returns fc when both are 0.
    """
    if edge_drop == 0.0 and input_noise == 0.0:
        return fc
    B, _, R, _ = fc.shape
    iu = torch.triu_indices(R, R, offset=1, device=fc.device)
    x = fc
    if edge_drop > 0.0:
        keep = torch.ones(B, R, R, device=x.device, dtype=x.dtype)
        m = (torch.rand(B, iu.shape[1], device=x.device) >= edge_drop).to(x.dtype)
        keep[:, iu[0], iu[1]] = m
        keep[:, iu[1], iu[0]] = m
        x = x * keep.unsqueeze(1)
    if input_noise > 0.0:
        off = torch.zeros(B, R, R, device=x.device, dtype=x.dtype)
        n = input_noise * torch.randn(B, iu.shape[1], device=x.device, dtype=x.dtype)
        off[:, iu[0], iu[1]] = n
        off[:, iu[1], iu[0]] = n
        x = (x + off.unsqueeze(1)).clamp(-1.0, 1.0)
    return x


def zca_whiten(x: torch.Tensor, eps: float = 1e-3, n_iter: int = 15) -> torch.Tensor:
    """
    Whiten each sequence over time: remove its mean and covariance.
    Applied independently to every leading index (e.g. each sample and
    network unit). Σ^{-1/2} is computed by the coupled Newton-Schulz
    iteration (stable gradients, unlike an eigendecomposition with near-equal
    eigenvalues), with Σ regularized as Σ + eps.(tr Σ / d).I 
    The regularization caps the amplification of near-zero-variance directions,
    so whitening is exact up to condition numbers of about 1/eps.

    Args:
        x: (..., T, d)
    Returns:
        (..., T, d), zero mean and approximately identity covariance over T
    """
    T, d = x.shape[-2], x.shape[-1]
    xc  = x - x.mean(dim=-2, keepdim=True)
    cov = xc.transpose(-1, -2) @ xc / max(T - 1, 1)             # (..., d, d)
    eye = torch.eye(d, device=x.device, dtype=x.dtype)
    tr  = cov.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) 
    cov = cov + eps * (tr / d + 1e-8) * eye
    tr  = cov.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1)
    Y   = cov / tr                                                   
    Zm  = eye.expand_as(Y)
    for _ in range(n_iter):
        Tm = 0.5 * (3.0 * eye - Zm @ Y)
        Y, Zm = Y @ Tm, Tm @ Zm
    return xc @ (Zm / tr.sqrt())