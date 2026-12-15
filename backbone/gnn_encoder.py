#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatial GNN Encoder for Brain Dynamics Modeling
=================================================
Encodes dynamic functional connectivity (FC) matrices into a sequence of
latent node embeddings.  Output is consumed by the trajectory integrators
in diffeq_engines.py (NeuralODE, NeuralSDE, etc).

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
    GAT encoder: dynamic FC matrices -> latent node embeddings.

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
        chunk_size:      Max graphs per batched GNN pass (graphs are built
                         vectorized by _build_batch). Tune down if OOM.
        node_features:   'embedding' (Project 1, default): learnable ROI
                         embeddings only.
                         'corr_profile' (Project 2): each node gets its full
                         correlation row C_i·(t) concatenated with its ROI 
                         embedding, linearly projected to hidden_dim.
        return_nodes:    False (default): mean-pool nodes -> (B, T, z_dim).
                         True: return node embeddings -> (B, T, n_rois, z_dim).

    Defaults reproduce the Project 1 encoder exactly (same parameters, same
    state_dict keys, same outputs).

    Forward:
        fc_seq:  (B, T, n_rois, n_rois)  or  (T, n_rois, n_rois)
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
        node_features: str = "embedding",
        return_nodes: bool = False,
    ):
        super().__init__()
        if node_features not in ("embedding", "corr_profile"):
            raise ValueError(f"Unknown node_features '{node_features}'")
        self.n_rois = n_rois
        self.z_dim = z_dim
        self.edge_threshold = edge_threshold
        self.chunk_size = chunk_size
        self.node_features = node_features
        self.return_nodes = return_nodes

        if node_features == "corr_profile":
            self.node_proj = nn.Linear(n_rois + hidden_dim, hidden_dim)
            self.register_buffer("_offdiag", 1.0 - torch.eye(n_rois))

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


    def _node_inputs(self, fc_flat: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Node features for 'corr_profile' mode, vectorized over graphs.

        Args:
            fc_flat: (N, n_rois, n_rois)
        Returns:
            (N, n_rois, hidden_dim), or None in 'embedding' mode.
        """
        if self.node_features == "embedding":
            return None
        emb = self.roi_embeddings.expand(fc_flat.shape[0], -1, -1)
        return self.node_proj(torch.cat([fc_flat * self._offdiag, emb], dim=-1))

    def _build_graph(
        self, fc_matrix: torch.Tensor, x: Optional[torch.Tensor] = None
    ) -> Data:
        """
        Build a PyG Data object from a single (n_rois, n_rois) FC matrix.

        Args:
            fc_matrix: (n_rois, n_rois)
            x:         (n_rois, hidden_dim) node features; None = ROI embeddings
        Returns:
            PyG Data with x, edge_index, edge_attr
        """
        edge_index = self._edge_cache
        edge_attr = fc_matrix[edge_index[0], edge_index[1]].unsqueeze(1)

        if self.edge_threshold is not None:
            mask = edge_attr.abs().squeeze(1) >= self.edge_threshold
            edge_index = edge_index[:, mask]
            edge_attr = edge_attr[mask]

        x = self.roi_embeddings if x is None else x
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


    def _build_batch(
        self, fc_chunk: torch.Tensor, x_nodes: Optional[torch.Tensor] = None
    ) -> Data:
        """
        Vectorized equivalent of Batch.from_data_list over _build_graph.

        Builds the disjoint union of N graphs directly with tensor ops on
        the input device: same node order, same edge order (graph by graph,
        cached edge order, threshold mask), same batch vector.

        Args:
            fc_chunk: (N, n_rois, n_rois)
            x_nodes:  (N, n_rois, hidden_dim) or None (ROI embeddings)
        Returns:
            Data with x (N*R, ·), edge_index (2, E), edge_attr (E, 1), batch (N*R,)
        """
        N, R   = fc_chunk.shape[0], self.n_rois
        device = fc_chunk.device
        src, dst = self._edge_cache                              # (E0,)
        attr = fc_chunk[:, src, dst]                             # (N, E0)

        offset = (torch.arange(N, device=device) * R).unsqueeze(1)
        src_b, dst_b = src.unsqueeze(0) + offset, dst.unsqueeze(0) + offset
        if self.edge_threshold is not None:
            keep = attr.abs() >= self.edge_threshold             # (N, E0)
            src_b, dst_b, attr = src_b[keep], dst_b[keep], attr[keep]
        else:
            src_b, dst_b, attr = src_b.reshape(-1), dst_b.reshape(-1), attr.reshape(-1)

        if x_nodes is None:
            x = self.roi_embeddings.repeat(N, 1)                 # (N*R, h)
        else:
            x = x_nodes.reshape(N * R, -1)
        batch = torch.arange(N, device=device).repeat_interleave(R)
        return Data(x=x, edge_index=torch.stack([src_b, dst_b]),
                    edge_attr=attr.unsqueeze(1), batch=batch)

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
            (n_graphs, z_dim), or (n_graphs * n_rois, z_dim) node embeddings
            when return_nodes is True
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

        if self.return_nodes:
            return x                        # (n_graphs * n_rois, z_dim)
        return global_mean_pool(x, batch)   # (n_graphs, z_dim)


    def forward(self, fc_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fc_seq: (B, T, n_rois, n_rois)  or  (T, n_rois, n_rois)

        Returns:
            z: (B, T, z_dim), or (B, T, n_rois, z_dim) if return_nodes
        """
        if fc_seq.ndim == 3:
            fc_seq = fc_seq.unsqueeze(0)          # (1, T, R, R)

        B, T   = fc_seq.shape[:2]
        device = fc_seq.device
        fc_flat = fc_seq.reshape(B * T, self.n_rois, self.n_rois)

        chunks = []
        for start in range(0, B * T, self.chunk_size):
            end       = min(start + self.chunk_size, B * T)
            x_nodes   = self._node_inputs(fc_flat[start:end])
            batch_obj = self._build_batch(fc_flat[start:end].to(device), x_nodes)
            chunks.append(self._process_batch(batch_obj))

        if self.return_nodes:
            return torch.cat(chunks, dim=0).reshape(B, T, self.n_rois, self.z_dim)
        z = torch.cat(chunks, dim=0).reshape(B, T, self.z_dim)
        return z
