#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatial GNN Encoder for Brain Dynamics Modeling
=================================================
Encodes dynamic functional connectivity (FC) matrices into a sequence of
latent node embeddings.  Output is consumed by the trajectory integrators
in diffeq_engines.py (NeuralODE / NeuralSDE).

Pipeline position:
    FC matrices (B, T, R, R)  →  SpatialGNNEncoder  →  z (B, T, z_dim)

Classes:
--------
    SpatialGNNEncoder  — GATv2-based graph encoder with gradient checkpointing,
                         optional edge thresholding, and chunked batch processing.

Author: Behnam Kazemivash
"""

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data, Batch


class SpatialGNNEncoder(nn.Module):
    """
    GAT encoder: dynamic FC matrices → latent node embeddings.

    Constructs one graph per (subject, timestep) where nodes are ROIs,
    edge weights are FC values, and node features are learnable ROI
    embeddings shared across all subjects and timepoints.

    Each GNN layer is wrapped in gradient checkpointing to keep GPU memory
    manageable when processing long sequences or large batches.

    Args:
        n_rois:          Number of brain regions (graph nodes).
        z_dim:           Output latent dimension per ROI / timestep.
        hidden_dim:      Internal GAT hidden width (before the final layer).
        n_layers:        Number of GATv2 layers (>=2).
        n_heads:         Attention heads for all-but-last layers.
        dropout:         Dropout applied inside GAT and after activations.
        edge_threshold:  If set, edges with |FC| < threshold are pruned.
        chunk_size:      Max graphs processed per Batch.from_data_list call.
                         Tune down if OOM during graph construction.

    Forward:
        fc_seq: (B, T, n_rois, n_rois)  or  (T, n_rois, n_rois)
        returns: (B, T, z_dim)          — always preserves batch dimension
    """

    def __init__(
        self,
        n_rois: int = 100,
        z_dim: int = 128,
        hidden_dim: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.1,
        edge_threshold: Optional[float] = None,
        chunk_size: int = 384,
    ):
        super().__init__()
        self.n_rois = n_rois
        self.z_dim = z_dim
        self.edge_threshold = edge_threshold
        self.chunk_size = chunk_size

        # Learnable ROI embeddings — shared across all subjects and timepoints
        self.roi_embeddings = nn.Parameter(torch.randn(n_rois, hidden_dim))

        # Cache undirected edge indices from the upper triangle (fixed graph topology)
        src, dst = torch.triu_indices(n_rois, n_rois, offset=1)
        self.register_buffer(
            "_edge_cache",
            torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
        )

        # GATv2 layers: all intermediate layers use n_heads + concat,
        # final layer collapses to a single head output of size z_dim
        dims = [hidden_dim] + [hidden_dim * n_heads] * (n_layers - 1)
        self.gat_layers = nn.ModuleList([
            GATv2Conv(
                in_channels=dims[i],
                out_channels=z_dim if i == n_layers - 1 else hidden_dim,
                heads=1 if i == n_layers - 1 else n_heads,
                dropout=dropout,
                concat=i < n_layers - 1,
                edge_dim=1,
            )
            for i in range(n_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(z_dim if i == n_layers - 1 else hidden_dim * n_heads)
            for i in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ELU()


    def _build_graph(self, fc_matrix: torch.Tensor) -> Data:
        """
        Build a PyG Data object from a single (n_rois, n_rois) FC matrix.

        Args:
            fc_matrix: (n_rois, n_rois)
        Returns:
            PyG Data with x, edge_index, edge_attr
        """
        edge_index = self._edge_cache
        edge_attr = fc_matrix[edge_index[0], edge_index[1]].unsqueeze(1)

        if self.edge_threshold is not None:
            mask = edge_attr.abs().squeeze(1) >= self.edge_threshold
            edge_index = edge_index[:, mask]
            edge_attr = edge_attr[mask]

        return Data(x=self.roi_embeddings, edge_index=edge_index, edge_attr=edge_attr)


    def _layer_forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        gat: GATv2Conv,
        norm: nn.LayerNorm,
        is_last: bool,
    ) -> torch.Tensor:
        """Single GATv2 layer forward — wrapped by checkpoint."""
        x = norm(gat(x, edge_index, edge_attr=edge_attr))
        if not is_last:
            x = self.activation(self.dropout(x))
        return x

    def _process_batch(self, batch_data: Batch) -> torch.Tensor:
        """
        Run all GNN layers on a batched PyG graph, return pooled node embeddings.

        Returns:
            (n_graphs, z_dim)
        """
        x          = batch_data.x
        edge_index = batch_data.edge_index
        edge_attr  = batch_data.edge_attr
        batch      = batch_data.batch

        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.norms)):
            is_last = i == len(self.gat_layers) - 1
            x = checkpoint(
                self._layer_forward,
                x, edge_index, edge_attr, gat, norm, is_last,
                use_reentrant=False,
            )

        return global_mean_pool(x, batch)   # (n_graphs, z_dim)


    def forward(self, fc_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fc_seq: (B, T, n_rois, n_rois)  or  (T, n_rois, n_rois)

        Returns:
            z: (B, T, z_dim)
        """
        if fc_seq.ndim == 3:
            fc_seq = fc_seq.unsqueeze(0)          # (1, T, R, R)

        B, T   = fc_seq.shape[:2]
        device = fc_seq.device
        fc_flat = fc_seq.reshape(B * T, self.n_rois, self.n_rois)

        chunks = []
        for start in range(0, B * T, self.chunk_size):
            end       = min(start + self.chunk_size, B * T)
            data_list = [self._build_graph(fc_flat[i]) for i in range(start, end)]
            batch_obj = Batch.from_data_list(data_list).to(device)
            chunks.append(self._process_batch(batch_obj))

        z = torch.cat(chunks, dim=0).reshape(B, T, self.z_dim)
        return z


if __name__ == "__main__":
    # --- Smoke tests -----------------------------------    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f" 🚨 gnn_encoder.py  —  smoke tests  ({device})")
    print(f"{'='*60}\n")

    B, T, R = 4, 20, 100

    print("[ SpatialGNNEncoder — batched input (B,T,R,R) ]")
    model = SpatialGNNEncoder(n_rois=R, z_dim=128, chunk_size=64).to(device)
    fc = torch.randn(B, T, R, R, device=device)
    z  = model(fc)
    assert z.shape == (B, T, 128), f"Expected ({B},{T},128), got {z.shape}"
    print(f"  ({B},{T},{R},{R}) -> {z.shape}  ✓")

    print("[ SpatialGNNEncoder — unbatched input (T,R,R) ]")
    fc_single = torch.randn(T, R, R, device=device)
    z_single  = model(fc_single)
    assert z_single.shape == (1, T, 128)
    print(f"  ({T},{R},{R}) -> {z_single.shape}  ✓")

    print("[ SpatialGNNEncoder — edge thresholding ]")
    model_thresh = SpatialGNNEncoder(n_rois=R, 
                                     z_dim=128, 
                                     edge_threshold=0.3).to(device)
    z_thresh = model_thresh(fc)
    assert z_thresh.shape == (B, T, 128)
    print(f"  threshold=0.3  output: {z_thresh.shape}  ✓")

    print("[ SpatialGNNEncoder — gradient flow ]")
    fc_g = torch.randn(B, T, R, R, device=device, requires_grad=True)
    model(fc_g).sum().backward()
    assert fc_g.grad is not None and fc_g.grad.norm() > 0
    print(f"  grad_norm: {fc_g.grad.norm().item():.4f}  ✓")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Parameters: {n_params:,}  ✓")
    print(f"\n{'='*60}")
    print("  All tests passed ✓")
    print(f"{'='*60}\n")