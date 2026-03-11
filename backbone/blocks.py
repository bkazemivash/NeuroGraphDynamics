#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reusable Neural Network Building Blocks
========================================
Shared architectural primitives used across all project modules
(diffeq_engines, GNN, main model, etc.).

Classes:
--------
    MLP           — Standard feedforward network with configurable depth,
                    width, activation, dropout, and optional LayerNorm.
    ResidualMLP   — MLP with additive skip connections every two layers;
                    forces in_dim == hidden_dim for clean residual paths.

Design notes:
-------------
- All blocks accept arbitrary leading batch dimensions (..., in_dim).
- Activations are passed as instances, not strings, for full flexibility.
- LayerNorm is applied *before* the activation (Pre-LN convention) when
  enabled, which stabilises training in deep networks.

Author: Behnam Kazemivash
"""

import torch
import torch.nn as nn
from typing import Optional


class MLP(nn.Module):
    """
    Multi-Layer Perceptron.

    Architecture (one hidden block, repeated `depth` times):
        Linear(in) → [LayerNorm] → Activation → [Dropout] → Linear(out)

    The first layer projects in_dim → hidden_dim; the last layer projects
    hidden_dim → out_dim. All intermediate layers are hidden_dim → hidden_dim.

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

    Example:
        >>> mlp = MLP(64, 128, 64, depth=2, activation=nn.GELU(), dropout=0.1)
        >>> mlp(torch.randn(4, 64)).shape
        torch.Size([4, 64])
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
        x → Linear → [LN] → Act → [Drop] → Linear → [LN] → + x → Act

    Args:
        in_dim:      Input feature dimension.
        hidden_dim:  Width of all layers (= output dimension).
        depth:       Total number of hidden layers. Must be even so that
                     they pair cleanly into residual blocks (rounded up if odd).
        activation:  Nonlinearity instance (default: nn.Tanh()).
        dropout:     Dropout probability (0.0 = disabled).
        norm:        Apply LayerNorm inside each residual block (Pre-LN).

    Example:
        >>> rmlp = ResidualMLP(64, 128, depth=4)
        >>> rmlp(torch.randn(4, 64)).shape
        torch.Size([4, 128])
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


if __name__ == "__main__":
    # --- Smoke tests -----------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*55}")
    print(f" 🚨 blocks.py  —  Smoke tests  ({device})")
    print(f"{'='*55}\n")

    B, D = 8, 64

    print("[ MLP — basic ]")
    mlp = MLP(D, 128, D, depth=2).to(device)
    x = torch.randn(B, D, device=device)
    assert mlp(x).shape == (B, D);  print(f"  ({B},{D}) -> {mlp(x).shape}  ✓")

    print("[ MLP — with norm + dropout ]")
    mlp2 = MLP(D, 128, 32, depth=3, activation=nn.GELU(), dropout=0.1, norm=True).to(device)
    assert mlp2(x).shape == (B, 32);  print(f"  ({B},{D}) -> {mlp2(x).shape}  ✓")

    print("[ MLP — 3-D input (..., D) ]")
    T = 20
    x3 = torch.randn(B, T, D, device=device)
    assert mlp(x3).shape == (B, T, D);  print(f"  ({B},{T},{D}) -> {mlp(x3).shape}  ✓")

    print("[ MLP — gradient flow ]")
    x_g = torch.randn(B, D, device=device, requires_grad=True)
    mlp(x_g).sum().backward()
    assert x_g.grad is not None and x_g.grad.norm() > 0
    print(f"  grad_norm: {x_g.grad.norm().item():.4f}  ✓")

    print("[ ResidualMLP — same dim ]")
    rmlp = ResidualMLP(D, D, depth=4).to(device)
    assert rmlp(x).shape == (B, D);  print(f"  ({B},{D}) -> {rmlp(x).shape}  ✓")

    print("[ ResidualMLP — projection (in != hidden) ]")
    rmlp2 = ResidualMLP(D, 128, depth=4, norm=True).to(device)
    assert rmlp2(x).shape == (B, 128);  print(f"  ({B},{D}) -> {rmlp2(x).shape}  ✓")

    print("[ ResidualMLP — gradient flow ]")
    x_g2 = torch.randn(B, D, device=device, requires_grad=True)
    rmlp(x_g2).sum().backward()
    assert x_g2.grad is not None and x_g2.grad.norm() > 0
    print(f"  grad_norm: {x_g2.grad.norm().item():.4f}  ✓")

    print(f"\n{'='*55}")
    print("  All tests passed ✓")
    print(f"{'='*55}\n")