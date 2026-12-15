#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Differential Equation Engines for Neural Dynamics Modeling
===========================================================
Trajectory integrators for continuous-time latent dynamics.
Designed as the DE backbone for a GNN-based brain dynamics model. This module 
exposes only the trajectory integrators consumed by the main model.

Classes:
--------
    ODEFunc                     — Autonomous drift network    f_θ(z)
    AugmentedODEFunc            — Time-conditioned drift      f_θ(t, z)
    NeuralODE                   — ODE integrator
    SDEFunc                     — Drift + diffusion networks  f_θ, g_φ
    NeuralSDE                   — SDE integrator

    ConditionalNetworkDrift     — condition-specific coupled drift and diffusion
                                  over network units
    transition_loglik           — Euler-Maruyama transition log-likelihood

    IntrinsicNetworkDrift       — one coupled drift and diffusion over network units
                                  (no condition input), with a resting center;
                                  accepts a coupling change dA and an additive 
                                  input
    ControlEncoder              — causal control from a path: 
                                  neural CDE | GRU | pointwise
    lag_starts                  — start windows of the transitions at one lag
    transition_loglik_control   — multi-lag likelihood with a control held fixed over
                                  each lag

Author: Behnam Kazemivash
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Optional, Sequence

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
    outputs a strictly-positive per-dimension scale, modeling the irreducible
    stochasticity of each subject's neural trajectory.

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
    Integrates the Ito SDE with diagonal noise
        dz = f_θ(t, z) dt + g_φ(t, z) ⊙ dW
    with torchsde (Euler-Maruyama by default; Milstein or SRK via method).

    Args:
        sde_func:  SDEFunc (provides f and g; t used only if time_conditioned).
        method:    SDE solver: 'euler' | 'milstein' | 'srk'.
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


class ConditionalNetworkDrift(nn.Module):
    """
    Drift and diffusion of one coupled SDE per condition over K network units.
    One drift network shared across conditions and units, conditioned on a
    learnable condition embedding. Coupling A is shared (K, K) or
    condition-specific (C, K, K), zero diagonal, initialized at zero.
    Diffusion: one positive scalar per condition and unit, or per unit only
    (sigma_shared).

    Args:
        n_units:            K
        latent_dim:         d
        emb_dim:            size of the network-identity embedding e_k
        n_conditions:       C
        cond_dim:           size of the condition embedding
        hidden_dim:         MLP width
        msg_dim:            message size
        condition_coupling: condition-specific A_c instead of shared A
        sigma_shared:       one diffusion per unit for all conditions, so
                            conditions differ only in their drift
        sigma_min:          diffusion floor
        dropout:            dropout in the message and drift MLPs
        obs_noise:          observation noise per unit, shared by all
                            conditions.
        eta_init:           initial eta
        ou_backbone:        drift: an Ornstein -Uhlenbeck backbone plus a
                            bounded neural correction (|correction| < s). Far 
                            from the data the mean-reverting term dominates, so 
                            simulated paths stay bounded; θ gives one relaxation 
                            rate per condition and unit
        theta_init:         initial θ in 1/s
    """

    def __init__(self, n_units: int, latent_dim: int, emb_dim: int, n_conditions: int,
                 cond_dim: int = 16, hidden_dim: int = 128, msg_dim: int = 32,
                 condition_coupling: bool = False, sigma_shared: bool = False,
                 sigma_min: float = 1e-3, dropout: float = 0.0,
                 ou_backbone: bool = False, theta_init: float = 0.08,
                 obs_noise: bool = False, eta_init: float = 0.05):
        super().__init__()
        K, d, C = n_units, latent_dim, n_conditions
        self.K, self.d, self.C = K, d, C
        self.sigma_min = sigma_min
        act = nn.SiLU()
        self.msg   = MLP(2 * d, hidden_dim, msg_dim, depth=1, activation=act, dropout=dropout)
        self.drift = MLP(d + msg_dim + emb_dim + cond_dim + 1, hidden_dim, d,
                         depth=2, activation=act, dropout=dropout)
        self.cond_emb = nn.Parameter(0.1 * torch.randn(C, cond_dim))
        self.A = nn.Parameter(torch.zeros(C, K, K) if condition_coupling else torch.zeros(K, K))
        self.register_buffer("_offdiag", 1.0 - torch.eye(K))
        self.raw_sigma = nn.Parameter(torch.full((1 if sigma_shared else C, K), -1.0))
        self.obs_noise = obs_noise
        if obs_noise:
            self.raw_eta = nn.Parameter(torch.full((K,), math.log(math.expm1(eta_init))))
        self.ou_backbone, self.theta_min = ou_backbone, 1e-3
        if ou_backbone:
            raw = math.log(math.expm1(theta_init - self.theta_min))
            self.raw_theta = nn.Parameter(torch.full((C, K), raw))
            self.raw_corr_scale = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))

    @property
    def coupling(self) -> torch.Tensor:
        """(K, K) or (C, K, K), zero diagonal."""
        return self.A * self._offdiag

    @property
    def eta(self) -> Optional[torch.Tensor]:
        """Observation noise SD per unit, (K,); None without observation noise."""
        return F.softplus(self.raw_eta) if self.obs_noise else None

    @property
    def theta(self) -> Optional[torch.Tensor]:
        """Relaxation rate per condition and unit, (C, K) in 1/s; None without OU backbone."""
        if not self.ou_backbone:
            return None
        return F.softplus(self.raw_theta) + self.theta_min

    def _correction(self, h: torch.Tensor) -> torch.Tensor:
        """Neural part of the drift; bounded by s when the OU backbone is on."""
        if not self.ou_backbone:
            return h
        s = F.softplus(self.raw_corr_scale)
        return s * torch.tanh(h / s)

    @property
    def sigma(self) -> torch.Tensor:
        """Diffusion per condition and unit, (C, K) (rows equal when shared)."""
        return (F.softplus(self.raw_sigma) + self.sigma_min).expand(self.C, -1)

    def forward(self, x: torch.Tensor, e: torch.Tensor, 
                age: torch.Tensor) -> torch.Tensor:
        """
        Drift of every condition at the given states.

        Args:
            x:   (N, T, K, d) states
            e:   (K, de) network-identity embedding
            age: (N,) normalized age
        Returns:
            (C, N, T, K, d)
        """
        N, T, K, d = x.shape
        C = self.C
        xi = x.unsqueeze(3).expand(N, T, K, K, d)
        xj = x.unsqueeze(2).expand(N, T, K, K, d)
        m  = self.msg(torch.cat([xi, xj], dim=-1))              # (N,T,K,K,msg)
        A  = self.coupling
        if A.dim() == 2:
            agg = torch.einsum("kj,ntkjm->ntkm", A, m).unsqueeze(0).expand(C, -1, -1, -1, -1)
        else:
            agg = torch.einsum("ckj,ntkjm->cntkm", A, m)        # (C,N,T,K,msg)
        parts = [
            x.unsqueeze(0).expand(C, -1, -1, -1, -1),
            agg,
            e.view(1, 1, 1, K, -1).expand(C, N, T, -1, -1),
            self.cond_emb.view(C, 1, 1, 1, -1).expand(-1, N, T, K, -1),
            age.view(1, N, 1, 1, 1).expand(C, -1, T, K, 1),
        ]
        f = self._correction(self.drift(torch.cat(parts, dim=-1)))
        if self.ou_backbone:
            f = f - self.theta.view(C, 1, 1, K, 1) * x.unsqueeze(0)
        return f

    def drift_at(self, y: torch.Tensor, e: torch.Tensor, age: torch.Tensor,
                 conds: Optional[Sequence[int]] = None) -> torch.Tensor:
        """
        Drift of each condition at its own states (used to integrate the SDE).

        Args:
            y:     (C', N, S, K, d) states, one set per condition
            e:     (K, de) network-identity embedding
            age:   (N,) normalized age
            conds: the C' condition indices of y (default: all C)
        Returns:
            (C', N, S, K, d)
        """
        Cp, N, S, K, d = y.shape
        idx = torch.arange(self.C, device=y.device) if conds is None else \
            torch.as_tensor(list(conds), device=y.device)
        if len(idx) != Cp:
            raise ValueError(f"y has {Cp} condition slices, conds has {len(idx)}.")
        yi = y.unsqueeze(4).expand(Cp, N, S, K, K, d)
        yj = y.unsqueeze(3).expand(Cp, N, S, K, K, d)
        m  = self.msg(torch.cat([yi, yj], dim=-1))          # (C',N,S,K,K,msg)
        A  = self.coupling
        if A.dim() == 2:
            agg = torch.einsum("kj,cnskjm->cnskm", A, m)
        else:
            agg = torch.einsum("ckj,cnskjm->cnskm", A[idx], m)
        parts = [
            y,
            agg,
            e.view(1, 1, 1, K, -1).expand(Cp, N, S, -1, -1),
            self.cond_emb[idx].view(Cp, 1, 1, 1, -1).expand(-1, N, S, K, -1),
            age.view(1, N, 1, 1, 1).expand(Cp, -1, S, K, 1),
        ]
        f = self._correction(self.drift(torch.cat(parts, dim=-1)))
        if self.ou_backbone:
            f = f - self.theta[idx].view(Cp, 1, 1, K, 1) * y
        return f


def transition_loglik(x: torch.Tensor, drift: torch.Tensor, sigma: torch.Tensor,
                      lags=(1,), dt: float = 0.72) -> torch.Tensor:
    """
    Euler-Maruyama transition log-likelihood per condition, sample and unit,
    averaged over transitions and over lags

    Args:
        x:     (N, T, K, d)
        drift: (C, N, T, K, d), drift at x for every condition
        sigma: (C, K)
        lags:  transition lags in windows
        dt:    seconds between windows
    Returns:
        (C, N, K) mean log-likelihood per transition
    """
    per_lag, _ = transition_loglik_lags(x, drift, sigma, lags, dt)
    return per_lag.mean(0)


def transition_loglik_lags(x: torch.Tensor, drift: torch.Tensor, 
                           sigma: torch.Tensor,
                           lags=(1,), dt: float = 0.72,
                           drift_fn: Optional[Callable] = None,
                           max_substep: int = 3,
                           obs_var: Optional[torch.Tensor] = None,
                           ) -> tuple[torch.Tensor, list[int]]:
    """
    Transition log-likelihood for each lag separately.

    A lag is one Euler-Maruyama step from every window. A longer lag integrates 
    the drift mean in Euler substeps (each ≤ max_substep windows) from 
    non-overlapping starts then scores the observed state against it.

    Args:
        x:           (N, T, K, d) states
        drift:       (C, N, T, K, d) drift of every condition at x
        sigma:       (C, K)
        lags:        lags in windows
        dt:          seconds between windows
        drift_fn:    (C, N, S, K, d) -> (C, N, S, K, d), drift of each condition
                     at its own states; required for lags > max_substep
        max_substep: longest single Euler step, in windows
        obs_var:     (K,) observation-noise variance
    Returns:
        (L, C, N, K) mean log-likelihood per transition for each lag,
        and the number of transitions used for each lag
    """
    d, T = x.shape[-1], x.shape[1]
    var_c = sigma ** 2                      # (C,K)
    obs = 0.0 if obs_var is None else 2.0 * obs_var.view(1, 1, 1, -1)
    out, counts = [], []
    for lag in lags:
        if lag >= T:
            raise ValueError(f"Lag {lag} needs more than {T} windows.")
        h   = lag * dt
        var = (var_c * h).view(sigma.shape[0], 1, 1, -1) + obs        # (C,1,1,K)
        if lag <= max_substep:
            step  = (x[:, lag:] - x[:, :-lag]).unsqueeze(0)           # (1,N,T',K,d)
            resid = step - drift[:, :, :-lag] * h                     # (C,N,T',K,d)
        else:
            if drift_fn is None:
                raise ValueError(f"Lag {lag} > max_substep={max_substep} needs drift_fn.")
            t0 = torch.arange(0, T - lag, lag, device=x.device)       # non-overlapping
            n  = math.ceil(lag / max_substep)
            hs = h / n
            y  = x[:, t0].unsqueeze(0) + drift[:, :, t0] * hs 
            for _ in range(n - 1):
                y = y + drift_fn(y) * hs
            resid = x[:, t0 + lag].unsqueeze(0) - y         # (C,N,S,K,d)
        ll = -0.5 * (resid.pow(2).sum(-1) / var + d * torch.log(2 * math.pi * var))
        out.append(ll.mean(dim=2))                          # (C,N,K)
        counts.append(resid.shape[2])
    return torch.stack(out), counts


class IntrinsicNetworkDrift(nn.Module):
    """
    Drift and diffusion of the intrinsic SDE over K network units.
    No condition input. Far from the resting repertoire the bounded neural
    term saturates and the drift pulls back toward mu (defined everywhere).

    Args:
        n_units, latent_dim:  K, d
        emb_dim:              network-identity embedding size
        hidden_dim, msg_dim:  MLP width, message size
        theta_init:           initial relaxation rate θ in 1/s
        sigma_init:           initial diffusion
        sigma_min:            diffusion floor
        dropout:              dropout in the MLPs (training only)
    """

    def __init__(self, n_units: int = 22, latent_dim: int = 8, emb_dim: int = 16,
                 hidden_dim: int = 128, msg_dim: int = 32, theta_init: float = 0.08,
                 sigma_init: float = 0.3, sigma_min: float = 1e-3, dropout: float = 0.0):
        super().__init__()
        K, d = n_units, latent_dim
        self.K, self.d, self.sigma_min, self.theta_min = K, d, sigma_min, 1e-3
        act = nn.SiLU()
        self.unit_emb = nn.Parameter(0.1 * torch.randn(K, emb_dim))
        self.msg = MLP(2 * d, hidden_dim, msg_dim, depth=1, activation=act, dropout=dropout)
        self.net = MLP(d + msg_dim + emb_dim, hidden_dim, d, depth=2, activation=act,
                       dropout=dropout)
        self.A = nn.Parameter(torch.zeros(K, K))
        self.register_buffer("_offdiag", 1.0 - torch.eye(K))
        self.mu = nn.Parameter(torch.zeros(K, d))
        inv = lambda v: math.log(math.expm1(v))
        self.raw_theta = nn.Parameter(torch.full((K,), inv(theta_init - self.theta_min)))
        self.raw_sigma = nn.Parameter(torch.full((K,), inv(sigma_init - sigma_min)))
        self.raw_corr_scale = nn.Parameter(torch.tensor(inv(1.0)))

    @property
    def coupling(self) -> torch.Tensor:
        """(K, K), zero diagonal."""
        return self.A * self._offdiag

    @property
    def theta(self) -> torch.Tensor:
        """Relaxation rate per unit, (K,) in 1/s."""
        return F.softplus(self.raw_theta) + self.theta_min

    @property
    def sigma(self) -> torch.Tensor:
        """Diffusion per unit, (K,)."""
        return F.softplus(self.raw_sigma) + self.sigma_min

    @property
    def n_hidden(self) -> int:
        """Hidden layers of the drift network (FiLM targets)."""
        return sum(isinstance(m, nn.SiLU) for m in self.net.net)

    @property
    def hidden_dim(self) -> int:
        return self.net.net[0].out_features

    def _net(self, z: torch.Tensor, film=None) -> torch.Tensor:
        """Drift network"""
        if film is None:
            return self.net(z)
        i = 0
        for layer in self.net.net:
            z = layer(z)
            if isinstance(layer, nn.SiLU):
                g, b = film[i]
                z = z * (1.0 + g) + b
                i += 1
        return z

    def forward(self, x: torch.Tensor, dA: Optional[torch.Tensor] = None,
                add: Optional[torch.Tensor] = None, film=None,
                theta_scale: Optional[torch.Tensor] = None,
                s_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x   :   (..., K, d) states
            dA  :  (..., K, K) coupling change, broadcast over x's leading dims
            add : (..., K, d) additive input
            film: list of landa and beta for each (..., 1, H), one per hidden layer (FiLM) 
            theta_scale: (..., K) factor on the relaxation rate θ_k (gain)
            s_scale:     (...,) factor on the bound s of the neural term (gain)
        Returns:
            (..., K, d) drift
        """
        K = self.K
        xi = x.unsqueeze(-2).expand(*x.shape[:-1], K, self.d)
        xj = x.unsqueeze(-3).expand(*x.shape[:-2], K, K, self.d)
        m = self.msg(torch.cat([xi, xj], dim=-1))
        A = self.coupling
        if dA is not None:
            A = A + dA * self._offdiag
        agg = (A.unsqueeze(-1) * m).sum(-2)
        e = self.unit_emb.expand(*x.shape[:-1], -1)
        h = self._net(torch.cat([x, agg, e], dim=-1), film)
        s = F.softplus(self.raw_corr_scale)
        if s_scale is not None:
            s = s * s_scale.unsqueeze(-1).unsqueeze(-1)
        theta = self.theta if theta_scale is None else self.theta * theta_scale
        f = s * torch.tanh(h / s) - theta.unsqueeze(-1) * (x - self.mu)
        if add is not None:
            f = f + add
        return f

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", frozen: bool = True):
        """
        Intrinsic system from a Paper 3 Stage 1 checkpoint (scripts/train_staged.py).
        Returns (model, checkpoint dict); frozen = eval mode without gradients.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("stage") != 1:
            raise ValueError(f"{path} is not a Stage 1 checkpoint.")
        model = cls(n_units=ckpt["K"], latent_dim=ckpt["d"], **ckpt["config"]["MODEL"])
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        return (model.eval().requires_grad_(False) if frozen else model), ckpt


class ControlEncoder(nn.Module):
    """
    Causal control u(t) from the path of network states; u(t) depends on
    windows ≤ t only, and the path carries relative time within the segment
    (s ∈ [0, 1]), never absolute run time.

    kind:
        cde        neural CDE, a learned linear map of the observed path; 
                   linear interpolation between windows, one RK4 step per 
                   interval; h(0) from x(0)
        gru        GRU driven by X (baseline)
        pointwise  u(t) from x(t) alone (non-dynamical bottleneck of the same size)
        label      DIAGNOSTIC ONLY: u = a learned constant per condition, from the label
                   (oracle control; separates the modulation form from inferring u)

    Args:
        n_units, latent_dim: K, d
        m:                   control dimension
        n_classes:           needed for kind 'label'
        hidden_dim:          CDE / GRU state size
        path_dim:            channels of X
        width:               MLP width
    """

    KINDS = ("cde", "gru", "pointwise", "label")

    def __init__(self, n_units: int, latent_dim: int, m: int, kind: str = "cde",
                 hidden_dim: int = 64, path_dim: int = 32, width: int = 128,
                 n_classes: Optional[int] = None):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"encoder kind must be one of {self.KINDS}, got '{kind}'.")
        in_dim, act = n_units * latent_dim, nn.SiLU()
        self.kind, self.hidden_dim, self.path_dim = kind, hidden_dim, path_dim
        if kind == "label":
            if n_classes is None:
                raise ValueError("encoder kind 'label' needs n_classes.")
            self.table = nn.Embedding(n_classes, m)
            return
        if kind == "pointwise":
            self.point = MLP(in_dim, width, hidden_dim, depth=2, activation=act)
        else:
            self.path = nn.Linear(in_dim + 1, path_dim)
            self.h0 = MLP(in_dim, width, hidden_dim, depth=1, activation=act)
            if kind == "cde":
                self.g = MLP(hidden_dim, width, hidden_dim * path_dim, depth=2, activation=act)
            else:
                self.gru = nn.GRUCell(path_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, m)

    def _field(self, h: torch.Tensor, dX: torch.Tensor) -> torch.Tensor:
        """g_ω(h) dX for one interval: (B, H), (B, p) → (B, H)."""
        G = torch.tanh(self.g(h)).view(-1, self.hidden_dim, self.path_dim)
        return torch.bmm(G, dX.unsqueeze(-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x (B, L, K, d) → u (B, L, m). labels are used only by kind 'label'."""
        B, L = x.shape[:2]
        if self.kind == "label":
            if labels is None:
                raise ValueError("encoder kind 'label' needs labels.")
            return self.table(labels).unsqueeze(1).expand(B, L, -1)
        z = x.flatten(2)
        if self.kind == "pointwise":
            return self.out(self.point(z))
        s = torch.linspace(0.0, 1.0, L, device=x.device, dtype=x.dtype).view(1, L, 1)
        X = self.path(torch.cat([z, s.expand(B, L, 1)], dim=-1))       # (B, L, p)
        h = self.h0(z[:, 0])
        hs = [h]
        for t in range(L - 1):
            if self.kind == "cde":
                dX = X[:, t + 1] - X[:, t]
                k1 = self._field(h, dX)
                k2 = self._field(h + 0.5 * k1, dX)
                k3 = self._field(h + 0.5 * k2, dX)
                k4 = self._field(h + k3, dX)
                h = h + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            else:
                h = self.gru(X[:, t + 1], h)
            hs.append(h)
        return self.out(torch.stack(hs, dim=1))


def lag_starts(T: int, lag: int, max_substep: int, device=None) -> torch.Tensor:
    """Start windows of the transitions at one lag"""
    step = 1 if lag <= max_substep else lag
    return torch.arange(0, T - lag, step, device=device)


def transition_loglik_control(x: torch.Tensor, drift_fn: Callable, sigma: torch.Tensor,
                              lags: Sequence[int], dt: float, max_substep: int = 3,
                              reduce: bool = True, substep_aware: bool = False,
                              ref_fn: Optional[Callable] = None):
    """
    Multi-lag Euler-Maruyama transition log-likelihood of one system whose drift 
    may depend on a control. Without a control it equals transition_loglik_lags
    for a single condition.

    Args:
        x:        (N, T, K, d)
        drift_fn: (y (N, S, K, d), t0 (S,) start indices) -> (N, S, K, d); with
                  substep_aware, called as drift_fn(y, t0, k, h_sub) for substep k of
                  length h_sub (a control that evolves during the lag)
        sigma:    (K,) shared, or (N, K) per sample
        lags:     in windows;  dt: seconds per window
        reduce:   False -> per-transition values instead of the mean over starts
        ref_fn:   reference drift

    Returns:
        reduce=True:  (L, N, K) mean log-likelihood per transition for each lag, and counts
        reduce=False: list over lags of (N, S_l, K), and the start indices per lag
        with ref_fn:  a third element, the path cost in the same layout
    """
    N, T, K, d = x.shape
    out, counts, starts, costs = [], [], [], []
    for lag in lags:
        if lag >= T:
            raise ValueError(f"Lag {lag} needs more than {T} windows.")
        h = lag * dt
        var = (sigma ** 2 * h).view(-1, 1, K)               # (1 or N, 1, K)
        t0 = lag_starts(T, lag, max_substep, x.device)
        n = 1 if lag <= max_substep else math.ceil(lag / max_substep)
        y, hs = x[:, t0], h / n
        cost = 0.0
        for k in range(n):
            f = drift_fn(y, t0, k, hs) if substep_aware else drift_fn(y, t0)
            if ref_fn is not None:
                cost = cost + 0.5 * (f - ref_fn(y)).pow(2).sum(-1) / (var / h) * hs
            y = y + f * hs
        resid = x[:, t0 + lag] - y                          # (N, S, K, d)
        ll = -0.5 * (resid.pow(2).sum(-1) / var + d * torch.log(2 * math.pi * var))
        out.append(ll.mean(1) if reduce else ll)
        if ref_fn is not None:
            costs.append(cost.mean(1) if reduce else cost)
        counts.append(len(t0)); starts.append(t0)
    res = (torch.stack(out), counts) if reduce else (out, starts)
    if ref_fn is not None:
        res = res + ((torch.stack(costs) if reduce else costs),)
    return res