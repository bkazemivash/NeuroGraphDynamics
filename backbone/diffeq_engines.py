#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Differential Equation Engines for Neural Dynamics Modeling
===========================================================
Trajectory integrators for continuous-time latent dynamics.
Designed as the DE backbone for a GNN-based brain dynamics model.

— Neural ODE:
    dz/dt = f_θ(z)          (deterministic, autonomous vector field)

— Neural SDE:
    dz = f_θ(z)dt + g_φ(z)dW   (adds learnable drift-diffusion decomposition)

The GNN encoder, z₀ initializer, feature extractor, and classifier
are implemented in the main model module. This module exposes only
the trajectory integrators consumed by that model.

Classes:
--------
    ODEFunc             — Autonomous drift network  f_θ(z)
    AugmentedODEFunc    — Time-conditioned drift    f_θ(t, z)
    NeuralODE           — ODE integrator  z₀ → trajectory
    SDEFunc             — Drift + diffusion networks  f_θ, g_φ
    NeuralSDE           — SDE integrator  z₀ → trajectory

Author: Behnam Kazemivash
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from torchdiffeq import odeint, odeint_adjoint
from .blocks import MLP
import torchsde


class ODEFunc(nn.Module):
    """
    Autonomous ODE dynamics:  dz/dt = f_θ(z)

    Time-invariant vector field — appropriate when the underlying neural
    dynamics are shift-invariant within a trial/session window.

    Args:
        state_dim:  Latent dimension of z.
        hidden_dim: MLP hidden width.
        depth:      Number of hidden layers (>=1).
        activation: Nonlinearity instance (default: nn.Tanh()).
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        depth: int = 2,
        activation: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.net = MLP(state_dim, hidden_dim, state_dim, depth=depth, activation=activation)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: scalar (ignored — autonomous)
            z: (B, state_dim)
        Returns:
            dz/dt: (B, state_dim)
        """
        return self.net(z)


class AugmentedODEFunc(nn.Module):
    """
    Time-conditioned ODE dynamics:  dz/dt = f_θ(t, z)

    Concatenates a normalized scalar time feature to z so the vector
    field can vary across the integration interval (non-autonomous).
    Useful when the experimental paradigm has a known temporal structure
    (e.g., stimulus onset, block design).

    Args:
        state_dim:  Latent dimension of z.
        hidden_dim: MLP hidden width.
        depth:      Number of hidden layers.
        t_scale:    Normalization factor applied to t before concat.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        depth: int = 2,
        t_scale: float = 1.0,
    ):
        super().__init__()
        self.t_scale = t_scale
        # input = [z || t_feat], so in_dim = state_dim + 1
        self.net = MLP(state_dim + 1, hidden_dim, state_dim, depth=depth)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: scalar tensor
            z: (B, state_dim)
        Returns:
            dz/dt: (B, state_dim)
        """
        t_feat = (t * self.t_scale).expand(*z.shape[:-1], 1)
        return self.net(torch.cat([z, t_feat], dim=-1))


class NeuralODE(nn.Module):
    """
    Integrates  dz/dt = dynamics(t, z)  from t=0 to t=1.

    Takes an initial state z0 (produced by the main model's encoder)
    and returns the full latent trajectory, which the main model then
    passes to the feature extractor and classifier.

    Args:
        dynamics:    An ODEFunc or AugmentedODEFunc instance.
        use_adjoint: Adjoint sensitivity method — memory-efficient,
                     recommended for long sequences or large batches.
        method:      ODE solver (default: 'dopri5', adaptive RK45).
        rtol / atol: Solver tolerances.

    Forward:
        z0 (B, D)    -> trajectory (B, T, D)   [pass T or t_span]
        z  (B, T, D) -> trajectory (B, T, D)   [uses z[:, 0] as z0,
                                                 T inferred from input]
    """

    def __init__(
        self,
        dynamics: nn.Module,
        use_adjoint: bool = True,
        method: str = "dopri5",
        rtol: float = 1e-3,
        atol: float = 1e-4,
    ):
        super().__init__()
        self.dynamics = dynamics
        self.use_adjoint = use_adjoint
        self.method = method
        self.rtol = rtol
        self.atol = atol

    def _solver(self):
        return odeint_adjoint if self.use_adjoint else odeint

    def _adjoint_kwargs(self) -> dict:
        return {"adjoint_params": tuple(self.dynamics.parameters())} if self.use_adjoint else {}

    def forward(
        self,
        z: torch.Tensor,
        T: Optional[int] = None,
        t_span: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            z:      (B, D) initial state  -or-  (B, T, D) sequence.
            T:      Output timesteps (required when z is (B, D) and
                    t_span is not provided).
            t_span: Custom 1-D time grid (overrides T).

        Returns:
            trajectory: (B, T, D)
        """
        if z.dim() == 3:
            z0, T_out = z[:, 0], z.shape[1] if T is None else T
        elif z.dim() == 2:
            z0, T_out = z, T if T is not None else 10
        else:
            raise ValueError(f"Expected (B,D) or (B,T,D), got {z.shape}")

        z0 = z0.float()
        t = (t_span if t_span is not None
             else torch.linspace(0, 1, T_out, device=z0.device, dtype=torch.float32))

        # torchdiffeq handles the full batch — output: (T, B, D)
        traj = self._solver()(
            self.dynamics, z0, t,
            method=self.method, rtol=self.rtol, atol=self.atol,
            **self._adjoint_kwargs(),
        )
        return traj.permute(1, 0, 2)   # (B, T, D)


class SDEFunc(nn.Module):
    """
    Ito SDE with diagonal noise:  dz = f_θ(z)dt + g_φ(z) * dW

    The drift f_θ is structurally identical to ODEFunc — capturing systematic,
    deterministic dynamics. The diffusion g_φ is a separate network that
    outputs a strictly-positive per-dimension scale, modelling the irreducible
    stochasticity of each subject's neural trajectory.

    Scientific interpretation (Paper 2):
        ||g_φ(z)|| quantifies how much of the dynamics at state z is noise
        vs. lawful evolution. This decomposition enables drift-vs-diffusion
        comparisons across age, task, and subject.

    The diffusion network ends with Softplus + sigma_min to guarantee
    positivity and prevent diffusion collapse during training.

    torchsde API convention: exposes .f() and .g() rather than forward().

    Args:
        state_dim:        Latent dimension of z.
        hidden_dim:       Hidden width for both networks.
        depth:            Number of hidden MLP layers.
        sigma_min:        Diffusion floor (default: 1e-3).
        time_conditioned: If True, concatenate scalar t to both f and g inputs.

    Attributes:
        noise_type: 'diagonal' — independent Brownian driver per dimension.
        sde_type:   'ito'
    """

    noise_type: str = "diagonal"
    sde_type: str = "ito"

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        depth: int = 2,
        sigma_min: float = 1e-3,
        time_conditioned: bool = False,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.time_conditioned = time_conditioned

        in_dim = state_dim + (1 if time_conditioned else 0)
        self.drift_net     = MLP(in_dim, hidden_dim, state_dim, depth=depth)
        self.diffusion_net = MLP(in_dim, hidden_dim, state_dim, depth=depth)

    def _inp(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.time_conditioned:
            return torch.cat([y, t.expand(*y.shape[:-1], 1)], dim=-1)
        return y

    def f(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Drift:  f_θ(t, y) -> (B, D)"""
        return self.drift_net(self._inp(t, y))

    def g(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Diffusion:  g_φ(t, y) -> (B, D),  strictly positive."""
        return F.softplus(self.diffusion_net(self._inp(t, y))) + self.sigma_min


class NeuralSDE(nn.Module):
    """
    Integrates  dz = f_θ(z)dt + g_φ(z)dW  via Euler-Maruyama.

    Identical interface to NeuralODE — the main model swaps between
    Paper 1 and Paper 2 by exchanging NeuralODE <-> NeuralSDE with no
    other changes to the pipeline.

    Running n_samples > 1 forward passes on the same z0 produces different
    trajectories due to stochastic dW. Their variance at each timestep is
    the empirical estimate of g_φ²(z)dt — the diffusion magnitude that
    Paper 2 uses as the scientific readout.

    Args:
        sde_func:  An SDEFunc instance.
        method:    SDE solver — 'euler' | 'milstein' | 'srk'.
        dt:        Fixed integration step size.
        n_samples: Independent sample paths per input.
                   n_samples=1  -> (B, T, D)
                   n_samples>1  -> (n_samples, B, T, D)
    """

    def __init__(
        self,
        sde_func: SDEFunc,
        method: str = "euler",
        dt: float = 0.05,
        n_samples: int = 1,
    ):
        super().__init__()
        self.sde_func  = sde_func
        self.method    = method
        self.dt        = dt
        self.n_samples = n_samples

    def forward(
        self,
        z: torch.Tensor,
        T: Optional[int] = None,
        t_span: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            z:      (B, D) initial state  -or-  (B, T, D) sequence.
            T:      Output timesteps (when z is (B, D)).
            t_span: Custom 1-D time grid (overrides T).

        Returns:
            trajectory: (B, T, D)  or  (n_samples, B, T, D)
        """
        if z.dim() == 3:
            z0, T_out = z[:, 0], z.shape[1] if T is None else T
        elif z.dim() == 2:
            z0, T_out = z, T if T is not None else 10
        else:
            raise ValueError(f"Expected (B,D) or (B,T,D), got {z.shape}")

        ts = t_span if t_span is not None else torch.linspace(0, 1, T_out, device=z.device)

        def _integrate():
            return torchsde.sdeint(
                self.sde_func, z0, ts, method=self.method, dt=self.dt
            ).permute(1, 0, 2)   # (B, T, D)

        if self.n_samples == 1:
            return _integrate()

        return torch.stack([_integrate() for _ in range(self.n_samples)], dim=0)  # (S, B, T, D)


if __name__ == "__main__":
    # --- Smoke tests -----------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f" 🚨 diffeq_engines.py  —  smoke tests  ({device})")
    print(f"{'='*60}\n")

    B, T, D = 4, 20, 64
    t = torch.tensor(0.0, device=device)

    print("[ ODEFunc ]")
    f = ODEFunc(D, 128).to(device)
    z = torch.randn(B, D, device=device)
    assert f(t, z).shape == (B, D);  print(f"  dz/dt: {f(t, z).shape}  ✓")

    print("[ AugmentedODEFunc ]")
    fa = AugmentedODEFunc(D, 128).to(device)
    assert fa(t, z).shape == (B, D);  print(f"  dz/dt: {fa(t, z).shape}  ✓")

    print("[ NeuralODE — from z0 (B,D) ]")
    ode = NeuralODE(ODEFunc(D, 128), use_adjoint=False).to(device)
    z0  = torch.randn(B, D, device=device, requires_grad=True)
    traj = ode(z0, T=T)
    assert traj.shape == (B, T, D);  print(f"  trajectory: {traj.shape}  ✓")
    traj.sum().backward()
    print(f"  grad_norm:  {z0.grad.norm().item():.4f}  ✓")

    print("[ NeuralODE — from sequence (B,T,D) ]")
    z_seq = torch.randn(B, T, D, device=device)
    traj2 = ode(z_seq)
    assert traj2.shape == (B, T, D);  print(f"  trajectory: {traj2.shape}  ✓")

    print("\n[ SDEFunc ]")
    sde_fn = SDEFunc(D, 128).to(device)
    drift = sde_fn.f(t, z)
    diff  = sde_fn.g(t, z)
    assert drift.shape == diff.shape == (B, D)
    assert (diff > 0).all()
    print(f"  drift: {drift.shape}  diffusion: {diff.shape}  (>0 ✓)")

    print("[ NeuralSDE — n_samples=1 ]")
    sde = NeuralSDE(SDEFunc(D, 128), n_samples=1).to(device)
    traj_s = sde(z0.detach(), T=T)
    assert traj_s.shape == (B, T, D);  print(f"  trajectory: {traj_s.shape}  ✓")

    print("[ NeuralSDE — n_samples=4 (Monte Carlo) ]")
    sde_mc = NeuralSDE(SDEFunc(D, 128), n_samples=4).to(device)
    mc = sde_mc(z0.detach(), T=T)
    assert mc.shape == (4, B, T, D);  print(f"  MC paths:   {mc.shape}  ✓")
    var = mc.var(dim=0).mean(dim=-1)
    print(f"  Variance (B,T): {var.shape}  ✓")

    print(f"\n{'='*60}")
    print("  All tests passed ✓")
    print(f"{'='*60}\n")