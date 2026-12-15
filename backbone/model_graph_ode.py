#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Brain Dynamics Classifier — Main Model
=======================================
End-to-end spatiotemporal brain dynamics classifier supporting both
Neural ODE and Neural SDE trajectory integrators.

Pipeline:
    fc_seq (B,T,R,R)
        → SpatialGNNEncoder             z_gnn   (B, T, D)
        → Z0Encoder                     z0      (B, D)
        → NeuralODE  [Scenario 1]  ─┐
          NeuralSDE  [Scenario 2]  ─┴→  z_traj  (B, T, D)
        → TrajectoryFeatureExtractor    z_pool  (B, D)
        → concat(z_pool, z_gnn_pool)    z_comb  (B, D + D//2)
        → MLP classifier                logits  (B, n_classes)

    TrajectoryFeatureExtractor state stream uses phase decomposition
    (early / mid / late) + variance — 4xD inputs vs previous 3xD.

The only difference between scenario 1 and 2 is the trajectory
integrator — all other blocks are identical. This makes cross-scenario
comparisons a clean ablation of the stochastic component.

Classes:
--------
    ModelOutput                  — named container for all forward-pass tensors
    Z0Encoder                    — maps z_gnn[:, 0] → z0 (initial condition)
    TrajectoryFeatureExtractor   — geometric features from trajectory → (B, D)
    BrainDynamicsModel           — full model, engine='ode' | 'sde'

Author: Behnam Kazemivash
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal

import torch
import torch.nn as nn

from .blocks import MLP
from .gnn_encoder import SpatialGNNEncoder
from .diffeq_engines import (
    ODEFunc, AugmentedODEFunc, NeuralODE,
    SDEFunc, NeuralSDE,
    )


@dataclass
class ModelOutput:
    """
    All tensors produced by a single forward pass.

    Attributes:
        logits:     (B, n_classes)   — raw classifier scores (no softmax)
        z_pool:     (B, D)           — pooled trajectory embedding
        z_gnn_pool: (B, D//2)        — projected GNN pool (contrastive head)
        z_gnn:      (B, T, D)        — GNN output (pre-integrator)
        z_traj:     (B, T, D)        — integrated trajectory (mean over SDE samples)
        diffusion:  (B, T, D) | None — per-step SDE diffusion magnitude; None for ODE
    """
    logits:     torch.Tensor
    z_pool:     torch.Tensor
    z_gnn_pool: torch.Tensor
    z_gnn:      torch.Tensor
    z_traj:     torch.Tensor
    diffusion:  Optional[torch.Tensor] = None


class Z0Encoder(nn.Module):
    """
    Maps the first GNN timestep to the ODE/SDE initial condition z0.

    Takes z_gnn[:, 0] — the graph embedding at t=0 — and projects it to
    the latent state dimension via a small MLP.  Using the first timestep
    as the seed is natural: it represents the brain's state at trial onset,
    from which the trajectory integrator evolves the dynamics forward.

    Args:
        in_dim:     Input dimension (= GNN z_dim).
        out_dim:    Output dimension (= integrator state_dim).
        hidden_dim: MLP hidden width.
        depth:      MLP depth.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        depth: int = 2,
    ):
        super().__init__()
        self.net = MLP(in_dim, hidden_dim, out_dim, depth=depth)

    def forward(self, z_gnn: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_gnn: (B, T, in_dim) — full GNN sequence
        Returns:
            z0: (B, out_dim)
        """
        return self.net(z_gnn[:, 0])   # seed from first timestep


class TrajectoryFeatureExtractor(nn.Module):
    """
    Dual-stream feature extractor from a latent trajectory (B, T, D).

    Two independent projection streams, then addition:
        scalar_stream:  (B, 8)  → Linear(8, D)   → (B, D)  ─┐
        state_stream:   (B, 4D) → MLP(4D, D)     → (B, D)  ─┴→ sum → (B, D)

    Each stream projects to the same dimension D, so their contributions
    are equal at initialisation. The model can learn to weight them
    differently, but neither can dominate purely by dimensionality.

    Scalar features (B, 8):
    ┌─────────────────┬─────────────────────────────────────────────────────┐
    │ path_length     │ Σ_t ‖z(t+1)-z(t)‖      total state-space distance   │
    │ displacement    │ ‖z(T)-z(0)‖            net drift over the trial     │
    │ tortuosity      │ path_length/(disp+ε)   winding vs. direct path      │
    │ mean_speed      │ path_length / T        avg rate of state change     │
    │ mean_curvature  │ mean ‖Δt̂‖              avg directional change rate  │
    │ mean_accel      │ mean ‖Δ²z‖             avg velocity change          │
    │ peak_excursion  │ max_t ‖z(t)-z̄‖         max transient departure      │
    │ temporal_asym   │ speed_1st - speed_2nd  acceleration vs deceleration │
    └─────────────────┴─────────────────────────────────────────────────────┘

    State summary features (B, 4·D):
        early_state — mean of first T//3 steps   encoding / stimulus onset
        mid_state   — mean of middle T//3 steps  maintenance / processing
        late_state  — mean of last T//3 steps    response / retrieval
        var_state   — per-dim variance           trajectory spread / dynamics

    Phase decomposition (early/mid/late) is motivated by the temporal
    structure of cognitive tasks — WM encoding, maintenance and retrieval
    unfold sequentially and are captured as distinct trajectory phases.
    Variance captures how much the brain state evolves over the trial.

    Output: (B, out_dim)  — sum of both projected streams.

    Args:
        z_dim:      Trajectory latent dimension D.
        out_dim:    Output dimension (= classifier input dim).
        hidden_dim: Hidden width for the state MLP stream.
        depth:      Depth of the state MLP stream (>=1).
        eps:        Numerical stability for tortuosity and unit tangent
                    normalisation (default: 1e-6).
    """

    N_SCALARS = 8

    def __init__(
        self,
        z_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        depth: int = 2,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps     = eps
        self.z_dim   = z_dim
        self.out_dim = out_dim

        # Scalar stream: pure linear projection without any activation
        # to keep weights directly interpretable as per-feature importances
        # for post-hoc analysis.
        self.scalar_stream = nn.Linear(self.N_SCALARS, out_dim)

        # State stream: full MLP (4.D → out_dim)
        # Inputs: early_state, mid_state, late_state, var_state
        self.state_stream = MLP(4 * z_dim, hidden_dim, out_dim, depth=depth)

    def forward(self, z_traj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_traj: (B, T, D)
        Returns:
            z_feat: (B, out_dim)
        """
        B, T, D = z_traj.shape
        half    = T // 2

        # --- Velocity, unit tangent, and acceleration -------------
        delta        = z_traj[:, 1:] - z_traj[:, :-1]          # (B, T-1, D)
        step_norms   = delta.norm(dim=-1, keepdim=True)        # (B, T-1, 1)
        unit_tangent = delta / (step_norms + self.eps)         # (B, T-1, D)
        step_norms   = step_norms.squeeze(-1)                  # (B, T-1)

        delta2       = delta[:, 1:] - delta[:, :-1]            # (B, T-2, D)
        accel_norms  = delta2.norm(dim=-1)                     # (B, T-2)

        # mean rate of change of unit tangent direction.
        # Measures how sharply the trajectory turns, independent of speed.
        tangent_delta = unit_tangent[:, 1:] - unit_tangent[:, :-1]  # (B, T-2, D)
        mean_curv     = tangent_delta.norm(dim=-1).mean(            # (B, 1)
                            dim=-1, keepdim=True)

        # --- 8 scalar features -----------------------------------
        path_length    = step_norms.sum(dim=-1, keepdim=True)            # (B,1)
        displacement   = (z_traj[:, -1] - z_traj[:, 0]).norm(
                             dim=-1, keepdim=True)                       # (B,1)
        tortuosity     = path_length / (displacement + self.eps)         # (B,1)
        mean_speed     = path_length / T                                 # (B,1)
        mean_accel     = accel_norms.mean(dim=-1, keepdim=True)          # (B,1)

        mean_state_kd  = z_traj.mean(dim=1, keepdim=True)              # (B,1,D)
        excursions     = (z_traj - mean_state_kd).norm(dim=-1)           # (B,T)
        peak_excursion = excursions.max(dim=-1).values.unsqueeze(-1)     # (B,1)

        speed_first    = step_norms[:, :half].mean(dim=-1, keepdim=True) # (B,1)
        speed_second   = step_norms[:, half:].mean(dim=-1, keepdim=True) # (B,1)
        temporal_asym  = speed_first - speed_second                      # (B,1)

        scalars = torch.cat(
            [path_length, displacement, tortuosity, mean_speed,
             mean_curv, mean_accel, peak_excursion, temporal_asym], dim=-1
        )                                                                # (B,8)

        # --- Phase decomposition + variance ----------------------
        # Divide trajectory into thirds to capture encoding / maintenance /
        # retrieval phases — directly motivated by WM temporal structure.
        # Variance captures how much the brain state evolves over the trial.
        third       = T // 3
        early_state = z_traj[:, :third].mean(dim=1)             # (B, D)
        mid_state   = z_traj[:, third:2*third].mean(dim=1)      # (B, D)
        late_state  = z_traj[:, 2*third:].mean(dim=1)           # (B, D)
        var_state   = z_traj.var(dim=1)                         # (B, D)
        states = torch.cat(
            [early_state, mid_state, late_state, var_state],
            dim=-1
        )                                                       # (B, 4D)

        # --- Dual-stream projection + sum ----------------------
        return (self.scalar_stream(scalars) +
                self.state_stream(states))                      # (B, D)


class BrainDynamicsModel(nn.Module):
    """
    End-to-end spatiotemporal brain dynamics classifier.

    Supports both Neural ODE and Neural SDE via the `engine` argument.
    All other components are shared between scenarios, making cross-scenario
    differences a clean ablation of the stochastic term.

    The classifier receives a concatenation of trajectory features (z_pool)
    and projected GNN pool embeddings (z_gnn_pool), giving it access to
    both the ODE-derived dynamics and the raw GNN representation.

    Args:
        n_rois:            Number of brain ROIs (graph nodes).
        z_dim:             GNN output / latent state dimension.
        n_classes:         Number of output classes.
        engine:            'ode' (Scenario 1) | 'sde' (Scenario 2).

        -- GNN --
        gnn_hidden_dim:    GAT hidden width.
        gnn_layers:        Number of GAT layers.
        gnn_heads:         GAT attention heads.
        gnn_dropout:       GAT dropout.
        gnn_edge_threshold: Prune edges with |FC| below this value.
        gnn_chunk_size:    Batch size for graph construction.

        -- Z0 Encoder --
        z0_hidden_dim:     MLP hidden width for z₀ encoder.
        z0_depth:          MLP depth for z₀ encoder.

        -- Trajectory Integrator --
        de_hidden_dim:     Dynamics MLP hidden width.
        de_depth:          Dynamics MLP depth.
        de_augment_time:   Use time-conditioned AugmentedODEFunc.
        de_use_adjoint:    Adjoint gradient for ODE (memory-efficient).
        de_method:         ODE solver string (e.g. 'dopri5').
        de_sde_method:     SDE solver string (e.g. 'euler').
        de_sde_dt:         SDE fixed step size.
        de_sde_samples:    SDE Monte Carlo samples (>=2 for meaningful variance).

        -- Trajectory Feature Extractor --
        feat_hidden_dim:   MLP projection hidden width.
        feat_depth:        MLP projection depth.

        -- Classifier --
        clf_hidden_dim:    MLP classifier hidden width.
        clf_depth:         MLP classifier depth.
        clf_dropout:       MLP classifier dropout.
    """

    def __init__(
        self,
        # Data
        n_rois: int = 100,
        z_dim: int = 128,
        n_classes: int = 8,
        engine: Literal["ode", "sde"] = "ode",
        # GNN
        gnn_hidden_dim: int = 64,
        gnn_layers: int = 3,
        gnn_heads: int = 4,
        gnn_dropout: float = 0.1,
        gnn_edge_threshold: Optional[float] = None,
        gnn_chunk_size: int = 384,
        # Z0 encoder
        z0_hidden_dim: int = 128,
        z0_depth: int = 2,
        # Trajectory integrator
        de_hidden_dim: int = 256,
        de_depth: int = 2,
        de_augment_time: bool = False,
        de_use_adjoint: bool = True,
        de_method: str = "dopri5",
        de_sde_method: str = "euler",
        de_sde_dt: float = 0.05,
        de_sde_samples: int = 8,
        # Trajectory feature extractor
        feat_hidden_dim: int = 256,
        feat_depth: int = 2,
        # Classifier
        clf_hidden_dim: int = 256,
        clf_depth: int = 2,
        clf_dropout: float = 0.3,
    ):
        super().__init__()
        self.engine = engine
        self.de_sde_samples = de_sde_samples

        self.gnn = SpatialGNNEncoder(
            n_rois=n_rois,
            z_dim=z_dim,
            hidden_dim=gnn_hidden_dim,
            n_layers=gnn_layers,
            n_heads=gnn_heads,
            dropout=gnn_dropout,
            edge_threshold=gnn_edge_threshold,
            chunk_size=gnn_chunk_size,
        )

        self.z0_encoder = Z0Encoder(
            in_dim=z_dim,
            out_dim=z_dim,
            hidden_dim=z0_hidden_dim,
            depth=z0_depth,
        )

        dynamics_cls = AugmentedODEFunc if de_augment_time else ODEFunc

        if engine == "ode":
            self.integrator = NeuralODE(
                dynamics=dynamics_cls(z_dim, de_hidden_dim, de_depth),
                use_adjoint=de_use_adjoint,
                method=de_method,
            )
            self._diffusion_net = None

        elif engine == "sde":
            sde_func = SDEFunc(
                state_dim=z_dim,
                hidden_dim=de_hidden_dim,
                depth=de_depth,
                time_conditioned=de_augment_time,
            )
            self.integrator = NeuralSDE(
                sde_func=sde_func,
                method=de_sde_method,
                dt=de_sde_dt,
                n_samples=de_sde_samples,
            )

            self._diffusion_net = sde_func.diffusion_net

        else:
            raise ValueError(f"engine must be 'ode' or 'sde', got '{engine}'")

        self.feat_extractor = TrajectoryFeatureExtractor(
            z_dim=z_dim,
            out_dim=z_dim,
            hidden_dim=feat_hidden_dim,
            depth=feat_depth,
        )

        # Contrastive projection head: GNN pool → (B, D//2)
        self.con_projector = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.ReLU(),
            nn.Linear(z_dim, z_dim // 2),
        )

        # Classifier receives trajectory features + GNN pool concatenated:
        #   z_pool     (B, D)      — ODE trajectory geometric features
        #   z_gnn_pool (B, D//2)   — projected GNN temporal mean
        #   z_combined (B, D+D//2) — richer input than either alone
        self.classifier = MLP(
            in_dim=z_dim + z_dim // 2,   # D + D//2
            hidden_dim=clf_hidden_dim,
            out_dim=n_classes,
            depth=clf_depth,
            dropout=clf_dropout,
        )

    def forward(self, fc_seq: torch.Tensor) -> ModelOutput:
        """
        Args:
            fc_seq: (B, T, n_rois, n_rois) — dynamic FC matrices

        Returns:
            ModelOutput with logits, z_pool, z_gnn_pool, z_gnn, z_traj, diffusion
        """
        B, T = fc_seq.shape[:2]

        # GNN: FC sequence → latent node embeddings
        z_gnn = self.gnn(fc_seq)                                # (B, T, D)

        # Z0 encoder: first timestep → initial condition
        z0 = self.z0_encoder(z_gnn).float()                     # (B, D)

        # Trajectory integration
        diffusion = None

        if self.engine == "ode":
            z_traj = self.integrator(z0, T=T)                   # (B, T, D)
        else:  # sde
            paths     = self.integrator(z0, T=T)                # (S, B, T, D)
            if paths.dim() == 3:                                # n_samples=1 → (B, T, D)
                paths = paths.unsqueeze(0)
            z_traj    = paths.mean(dim=0)                       # (B, T, D)
            # std over a single sample is undefined → no diffusion term
            diffusion = paths.std(dim=0) if paths.shape[0] > 1 else None

        # Trajectory features from ODE path
        z_pool = self.feat_extractor(z_traj)                    # (B, D)

        # GNN pool: temporal mean → contrastive projection head
        z_gnn_pool = self.con_projector(z_gnn.mean(dim=1))      # (B, D//2)

        # Classifier: trajectory features + GNN pool
        z_combined = torch.cat([z_pool, z_gnn_pool], dim=-1)    # (B, D + D//2)
        logits     = self.classifier(z_combined)                # (B, n_classes)

        return ModelOutput(
            logits=logits,
            z_pool=z_pool,
            z_gnn_pool=z_gnn_pool,
            z_gnn=z_gnn,
            z_traj=z_traj,
            diffusion=diffusion,
        )


if __name__ == "__main__":
    import time
    from .losses import ModelLoss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"\n{'='*60}")
    print(f" 🚨 Smoke tests - model.py  ({device})")
    print(f"{'='*60}\n")

    B, T, R, C = 4, 20, 100, 8
    fc  = torch.randn(B, T, R, R, device=device)
    lbl = torch.randint(0, C, (B,), device=device)

    for engine in ("ode", "sde"):
        print(f"[ BrainDynamicsModel — engine='{engine}' ]")
        model = BrainDynamicsModel(
            n_rois=R, z_dim=64, n_classes=C,
            engine=engine,
            gnn_chunk_size=32,
            de_use_adjoint=False,
            de_sde_samples=4,
        ).to(device)

        t0  = time.time()
        out = model(fc)
        print(f"  forward:  {time.time()-t0:.3f}s")

        assert out.logits.shape     == (B, C), f"logits: {out.logits.shape}"
        assert out.z_pool.shape     == (B, 64), f"z_pool: {out.z_pool.shape}"
        assert out.z_gnn_pool.shape == (B, 32), f"z_gnn_pool: {out.z_gnn_pool.shape}"
        assert out.z_gnn.shape      == (B, T, 64), f"z_gnn: {out.z_gnn.shape}"
        assert out.z_traj.shape     == (B, T, 64), f"z_traj: {out.z_traj.shape}"
        print(f"  logits:    {out.logits.shape}  ✓  (trajectory-only classifier)")
        print(f"  z_pool:    {out.z_pool.shape}  ✓")
        print(f"  z_gnn_pool:{out.z_gnn_pool.shape}  ✓  (contrastive only)")
        print(f"  z_traj:    {out.z_traj.shape}  ✓")

        if engine == "sde":
            assert out.diffusion is not None and out.diffusion.shape == (B, T, 64)
            print(f"  diffusion:{out.diffusion.shape}  ✓")
        else:
            assert out.diffusion is None
            print(f"  diffusion: None  ✓")

        criterion = ModelLoss()
        terms = criterion(out, lbl)
        terms["loss"].backward()
        print(f"  loss:     {terms['loss'].item():.4f}  ✓")
        print(f"  params:   {sum(p.numel() for p in model.parameters()):,}  ✓\n")

    if device.type == "cuda":
        print(f"  peak GPU: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

    print(f"{'='*60}")
    print("  All tests passed ✓")
    print(f"{'='*60}\n")