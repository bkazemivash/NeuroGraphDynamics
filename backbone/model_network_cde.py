#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Intrinsic Network SDE with a Control Inferred by a Neural CDE
=======================================================================
Staged model:

    Stage 0  ConnectivityAutoencoder  encoder + decoder of B(t); no labels, no dynamics
    Stage 1  IntrinsicNetworkDrift    intrinsic SDE on rest; no condition input
    Stage 2  NetworkCDEModel          main model: frozen intrinsic system + causal CDE
                                      control + modulation + classifier on the control
    Rival    ConditionSpecificRival   condition-specific SDEs, uncentered,
                                      on the same frozen states.

Author: Behnam Kazemivash
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import MLP, BilinearDecoder, per_sample_augment
from .diffeq_engines import (ConditionalNetworkDrift, ControlEncoder, IntrinsicNetworkDrift,
                             lag_starts, transition_loglik_control, transition_loglik_lags)
from .gnn_encoder import SpatialGNNEncoder
from lib.network_units import NetworkUnits


class ConnectivityAutoencoder(nn.Module):
    """
    Stage 0: per-window encoder of dFC into K network-unit states, trained by
    reconstruction of the block-averaged connectivity B(t) only.

    Args:
        n_rois:              atlas size (cortico-subcortical)
        gnn_*:               GNN encoder (edge threshold None = all edges)
        latent_dim:          d per unit
        input_noise:         training only: symmetric offset std per sample
        edge_drop:           training only: fraction of edges zeroed per sample
    """

    def __init__(
        self,
        n_rois: int = 116,
        gnn_hidden_dim: int = 64,
        gnn_layers: int = 3,
        gnn_heads: int = 4,
        gnn_dropout: float = 0.2,
        gnn_edge_threshold: Optional[float] = None,
        gnn_chunk_size: int = 384,
        gnn_out_dim: int = 64,
        latent_dim: int = 8,
        input_noise: float = 0.0,
        edge_drop: float = 0.0,
    ):
        super().__init__()
        if not (0.0 <= edge_drop < 1.0) or input_noise < 0.0:
            raise ValueError("edge_drop must be in [0, 1) and input_noise >= 0.")
        self.units = NetworkUnits(n_rois)
        self.n_units, self.latent_dim = self.units.n_units, latent_dim
        self.input_noise, self.edge_drop = float(input_noise), float(edge_drop)
        self.gnn = SpatialGNNEncoder(
            n_rois=n_rois, z_dim=gnn_out_dim, hidden_dim=gnn_hidden_dim,
            n_layers=gnn_layers, n_heads=gnn_heads, dropout=gnn_dropout,
            edge_threshold=gnn_edge_threshold, chunk_size=gnn_chunk_size,
            node_features="corr_profile", return_nodes=True,
        )
        self.z_proj = nn.Linear(gnn_out_dim, latent_dim)
        self.decoder = BilinearDecoder(latent_dim, self.n_units)
        self.log_sigma_obs = nn.Parameter(torch.tensor(-2.0))

    def encode(self, fc: torch.Tensor) -> torch.Tensor:
        """(B, W, R, R) → u (B, W, K, d). Augmentation in training mode only."""
        if self.training:
            fc = per_sample_augment(fc, self.edge_drop, self.input_noise)
        return self.z_proj(self.units.pool_nodes(self.gnn(fc)))

    def forward(self, fc: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns u (B, W, K, d), B_hat and B_obs (B, W, K, K), log_sigma_obs (scalar)."""
        u = self.encode(fc)
        return {"u": u, "B_hat": self.decoder(u), "B_obs": self.units.block_average(fc),
                "log_sigma_obs": self.log_sigma_obs}

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", frozen: bool = True):
        """Stage 0 model from a checkpoint of scripts/train_staged.py; returns (model, checkpoint)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("stage") != 0:
            raise ValueError(f"{path} is not a Stage 0 checkpoint.")
        model = cls(**ckpt["config"]["MODEL"])
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        return (model.eval().requires_grad_(False) if frozen else model), ckpt


class Modulation(nn.Module):
    """
    Maps the control u to a change of the intrinsic drift. All forms are zero at
    initialization, so training starts from the intrinsic system.

    kind:
        coupling   K x K, one rank-1 change per control dimension; 
                   its effect depends on the current network states
        additive   K x d input
        both       coupling + additive
        film       scale and shift of each hidden feature of the intrinsic drift network
        gain       relaxation rate and bound of the neural term.
        gain_add   gain + additive

    Returns : a dict with dA (..., K, K), add (..., K, d), film [(landa, beta)], 
              theta_scale (..., K) and s_scale (...,), each None if unused.
    """

    KINDS = ("coupling", "additive", "both", "film", "gain", "gain_add")

    def __init__(self, n_units: int, latent_dim: int, m: int, kind: str = "coupling",
                 hidden_dim: int = 128, n_hidden: int = 2):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"modulation kind must be one of {self.KINDS}, got '{kind}'.")
        self.kind = kind
        if kind in ("coupling", "both"):
            self.a = nn.Parameter(torch.randn(m, n_units) / math.sqrt(n_units))
            self.b = nn.Parameter(torch.zeros(m, n_units))
        if kind in ("additive", "both", "gain_add"):
            self.Lam = nn.Parameter(torch.zeros(n_units, m))
            self.v = nn.Parameter(torch.randn(m, latent_dim) / math.sqrt(latent_dim))
        if kind == "film":
            self.W_g = nn.Parameter(torch.zeros(n_hidden, m, hidden_dim))
            self.W_b = nn.Parameter(torch.zeros(n_hidden, m, hidden_dim))
        if kind in ("gain", "gain_add"):
            self.w_theta = nn.Parameter(torch.zeros(m, n_units))
            self.w_s = nn.Parameter(torch.zeros(m))

    def forward(self, u: torch.Tensor) -> dict:
        """u (..., m) → {'dA', 'add', 'film', 'theta_scale', 's_scale'}."""
        out = {"dA": None, "add": None, "film": None, "theta_scale": None, "s_scale": None}
        if self.kind in ("coupling", "both"):
            out["dA"] = torch.einsum("...m,mk,mj->...kj", u, self.a, self.b)
        if self.kind in ("additive", "both", "gain_add"):
            out["add"] = torch.einsum("...m,km,md->...kd", u, self.Lam, self.v)
        if self.kind in ("gain", "gain_add"):
            out["theta_scale"] = torch.exp(u @ self.w_theta)
            out["s_scale"] = torch.exp(u @ self.w_s)
        if self.kind == "film":
            out["film"] = [(torch.einsum("...m,mh->...h", u, g).unsqueeze(-2),
                            torch.einsum("...m,mh->...h", u, b).unsqueeze(-2))
                           for g, b in zip(self.W_g, self.W_b)]
        return out

    @staticmethod
    def at(mod: dict, t0: torch.Tensor) -> dict:
        """The modulation at start windows t0 (dim 1 = time), held over each lag."""
        out = {}
        for k, v in mod.items():
            if v is None:
                out[k] = None
            elif k == "film":
                out[k] = [(g[:, t0], b[:, t0]) for g, b in v]
            else:
                out[k] = v[:, t0]
        return out


@dataclass
class CDEOutput:
    """
    Attributes (n_lags lags, B segments, L windows, K units, C classes):
        u            (B, L, m)        control
        ll           (n_lags, B, K)   mean transition log-likelihood per lag
        kl           (n_lags, B, K)   mean control cost per transition
        cost_rate    (B,)             control cost rate
        logits       (B, C)           classifier on the control
        probe_logits (B, C)           classifier on the detached control
    """
    u:            torch.Tensor
    ll:           torch.Tensor
    kl:           torch.Tensor
    cost_rate:    torch.Tensor
    logits:       torch.Tensor
    probe_logits: torch.Tensor


class NetworkCDEModel(nn.Module):
    """
    Project 3 main model: one intrinsic system learned from rest (frozen), modulated
    by a low-dimensional control inferred causally from each segment. The class
    label never enters the dynamics; classifiers read only the control.

    Args:
        intrinsic:     IntrinsicNetworkDrift from Stage 1 (frozen here)
        n_classes:     C
        m:             control dimension
        modulation:    'coupling' (main) | 'additive' | 'both' | 'film' | 'gain' | 'gain_add'
        encoder:       'cde' (main) | 'gru' | 'pointwise' | 'label' 
                       (oracle diagnostic) 
        encoder_hidden, path_dim, width: ControlEncoder sizes        
        cls_hidden:    classifier width (input: time mean and SD of u)
        lags, max_substep, window_dt: as Stage 1
        dynamic_input: the control evolves during each lag, du/ds = h(u) from 
                       its causal value u(t) (h depends on u only, so u stays an 
                       external input); h starts at zero (a held control). 
                       Requires kl_mode 'path'.
        kl_mode:       'start' — cost at each transition's start state, x lag 
                       (default; as the first runs); 'path' — cost integrated 
                       along the predicted path and the evolving control (equal 
                       to 'start' for single-step lags)
    """

    def __init__(self, intrinsic: IntrinsicNetworkDrift, n_classes: int, m: int = 8,
                 modulation: str = "coupling", encoder: str = "cde",
                 encoder_hidden: int = 64, path_dim: int = 32, width: int = 128,
                 cls_hidden: int = 64, lags: Sequence[int] = (3, 10, 30),
                 max_substep: int = 3, window_dt: float = 0.72,
                 dynamic_input: bool = False, kl_mode: str = "start"):
        super().__init__()
        self.intrinsic = intrinsic.requires_grad_(False).eval()
        K, d = intrinsic.K, intrinsic.d
        self.m, self.n_classes = m, n_classes
        self.lags, self.max_substep, self.dt = tuple(int(l) for l in lags), int(max_substep), window_dt
        self.encoder = ControlEncoder(K, d, m, encoder, encoder_hidden, path_dim, width,
                                      n_classes=n_classes)
        self.modulation = Modulation(K, d, m, modulation, hidden_dim=intrinsic.hidden_dim,
                                     n_hidden=intrinsic.n_hidden)
        if kl_mode not in ("start", "path"):
            raise ValueError(f"kl_mode must be 'start' or 'path', got '{kl_mode}'.")
        if dynamic_input and kl_mode != "path":
            raise ValueError("dynamic_input needs kl_mode 'path' (cost of the input during the lag).")
        self.kl_mode = kl_mode
        act = nn.SiLU()
        self.flow = None
        if dynamic_input:
            self.flow = MLP(m, width, m, depth=1, activation=act)
            nn.init.zeros_(self.flow.net[-1].weight); nn.init.zeros_(self.flow.net[-1].bias)
        self.classifier = MLP(2 * m, cls_hidden, n_classes, depth=1, activation=act)
        self.probe = MLP(2 * m, cls_hidden, n_classes, depth=1, activation=act)

    def train(self, mode: bool = True):
        super().train(mode)
        self.intrinsic.eval()       # frozen: no dropout in the intrinsic system
        return self

    def drifts(self, x: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulated and intrinsic drift at x under control u: (B, L, K, d) each."""
        return self.intrinsic(x, **self.modulation(u)), self.intrinsic(x)

    @property
    def substep_aware(self) -> bool:
        """Whether transition_loglik_control must pass substeps to drift_fn."""
        return self.kl_mode == "path"

    def drift_fn(self, u: torch.Tensor):
        """
        Drift for transition_loglik_control. The control starts each lag at its 
        causal value u(t); it is held there, or evolves by du/ds = h(u).
        """
        if self.flow is None:
            mod = self.modulation(u)
            return lambda y, t0, k=0, hs=0.0: self.intrinsic(y, **Modulation.at(mod, t0))
        paths = {}

        def fn(y, t0, k=0, hs=0.0):
            seq = paths.setdefault((len(t0), int(t0[0]), round(float(hs), 9)), [u[:, t0]])
            while len(seq) <= k:
                seq.append(seq[-1] + self.flow(seq[-1]) * hs)
            return self.intrinsic(y, **self.modulation(seq[k]))
        return fn

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None,
                x_enc: Optional[torch.Tensor] = None) -> CDEOutput:
        """
        labels reach only an oracle encoder (kind 'label'); every other encoder 
        ignores them. x_enc: the path the encoder reads (default x), e.g. with 
        missing windows filled forward; the dynamics are scored on x.
        """
        B, L = x.shape[:2]
        u = self.encoder(x if x_enc is None else x_enc, labels)     # (B, L, m)
        f = self.intrinsic
        f_mod, f_int = self.drifts(x, u)
        rate = 0.5 * (f_mod - f_int).pow(2).sum(-1) / f.sigma.pow(2)
        if self.kl_mode == "path":
            ll, _, kl = transition_loglik_control(x, 
                                                  self.drift_fn(u), 
                                                  f.sigma, self.lags,
                                                  self.dt, 
                                                  self.max_substep, 
                                                  substep_aware=True,
                                                  ref_fn=lambda y: f(y))
        else:
            ll, _ = transition_loglik_control(x, 
                                              self.drift_fn(u), 
                                              f.sigma, 
                                              self.lags, 
                                              self.dt,
                                              self.max_substep)
            
            kl = torch.stack([rate[:, lag_starts(L, lag, self.max_substep, x.device)].mean(1)
                              * (lag * self.dt) for lag in self.lags])  # (n_lags, B, K)
        
        pooled = torch.cat([u.mean(1), u.std(1)], dim=-1)
        return CDEOutput(u=u, ll=ll, kl=kl, cost_rate=rate.sum(-1).mean(1),
                         logits=self.classifier(pooled),
                         probe_logits=self.probe(pooled.detach()))

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", frozen: bool = True):
        """Stage 2 model with its intrinsic system."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("stage") != 2:
            raise ValueError(f"{path} is not a Stage 2 checkpoint.")
        intrinsic, ck1 = IntrinsicNetworkDrift.from_checkpoint(ckpt["intrinsic_ckpt"], device)
        dyn = ck1["config"]["DYN"]
        model = cls(intrinsic, ckpt["n_classes"], lags=dyn["lags"], max_substep=dyn["max_substep"],
                    window_dt=ck1["window_dt"], **ckpt["config"]["MODEL"])
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        return (model.eval().requires_grad_(False) if frozen else model), ckpt


@torch.no_grad()
def path_measures(model: NetworkCDEModel, x: torch.Tensor,
                  labels: Optional[torch.Tensor] = None,
                  x_enc: Optional[torch.Tensor] = None) -> dict[str, torch.Tensor]:
    """Per-path measures for each (B,)"""
    f = model.intrinsic
    sig2, th = f.sigma.pow(2), f.theta
    u = model.encoder(x if x_enc is None else x_enc, labels)
    f_mod, f_int = model.drifts(x, u)
    xbar = x.mean(1, keepdim=True)
    f_ref = -th.view(1, 1, -1, 1) * (x - xbar)
    rate = lambda a, b: (0.5 * (a - b).pow(2).sum(-1) / sig2).sum(-1).mean(1)
    f_static, _ = model.drifts(x, u.mean(1, keepdim=True).expand_as(u))
    sd = f.sigma / (2.0 * th).sqrt()
    shift = ((xbar[:, 0] - f.mu).norm(dim=-1) / (sd * math.sqrt(f.d))).mean(-1)
    return {"complexity": rate(f_mod, f_ref), "complexity_intrinsic": rate(f_int, f_ref),
            "cost": rate(f_mod, f_int), "static_cost": rate(f_static, f_int),
            "static_shift": shift}


class ConditionSpecificRival(nn.Module):
    """
    Project 2 model class on the cached, uncentered states: one drift per 
    condition (shared networks with a condition embedding), plus a center mu_c
    per condition so the OU backbone pulls toward each condition's own states.
    Decision: which condition's dynamics best explain the transitions.

    Args:
        n_units, latent_dim, n_classes: K, d, C
        emb_dim, cond_dim, hidden_dim, msg_dim, theta_init, dropout: drift sizes
            (match the intrinsic system for matched capacity)
        lags, max_substep, window_dt: as Stage 1
        tau_init: logit temperature
    """

    def __init__(self, n_units: int, latent_dim: int, n_classes: int, emb_dim: int = 16,
                 cond_dim: int = 16, hidden_dim: int = 128, msg_dim: int = 32,
                 theta_init: float = 0.08, dropout: float = 0.1,
                 lags: Sequence[int] = (3, 10, 30), max_substep: int = 3,
                 window_dt: float = 0.72, tau_init: float = 10.0):
        super().__init__()
        K, d, C = n_units, latent_dim, n_classes
        self.n_classes = C
        self.lags, self.max_substep, self.dt = tuple(int(l) for l in lags), int(max_substep), window_dt
        self.dynamics = ConditionalNetworkDrift(
            n_units=K, latent_dim=d, emb_dim=emb_dim, n_conditions=C, cond_dim=cond_dim,
            hidden_dim=hidden_dim, msg_dim=msg_dim, dropout=dropout,
            ou_backbone=True, theta_init=theta_init)
        self.unit_emb = nn.Parameter(0.1 * torch.randn(K, emb_dim))
        self.mu = nn.Parameter(torch.zeros(C, K, d))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    @torch.no_grad()
    def init_stationary(self, mu: torch.Tensor, var: torch.Tensor) -> None:
        """
        Start each condition at its data.

        Args:
            mu:  (C, K, d) mean state per condition
            var: (C, K) mean over d of the within-segment variance per condition
        """
        self.mu.copy_(mu)
        dyn = self.dynamics
        sigma = (2.0 * dyn.theta * var).sqrt().clamp_min(2 * dyn.sigma_min)
        dyn.raw_sigma.copy_(torch.log(torch.expm1(sigma - dyn.sigma_min)))

    def _drift(self, y: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
        """y (C, N, S, K, d) in state coordinates -> drift of each condition."""
        return self.dynamics.drift_at(y - self.mu[:, None, None], self.unit_emb, age)

    def true_drift(self, y: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """y (N, S, K, d) -> drift of each sample's own condition, (N, S, K, d)."""
        C = self.n_classes
        f = self._drift(y.unsqueeze(0).expand(C, -1, -1, -1, -1), y.new_zeros(y.shape[0]))
        return f[labels, torch.arange(y.shape[0], device=y.device)]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Returns:
            ll      (n_lags, C, B, K)  mean transition log-likelihood per lag and condition
            logits  (B, C)             path log-likelihood over tau
            sigma   (C, K)             diffusion per condition
            theta   (C, K)             relaxation rate per condition (1/s)
        """
        N, C = x.shape[0], self.n_classes
        age = x.new_zeros(N)                                    # no age input
        drift = self._drift(x.unsqueeze(0).expand(C, -1, -1, -1, -1), age)
        per_lag, counts = transition_loglik_lags(
            x, drift, self.dynamics.sigma, self.lags, self.dt,
            drift_fn=lambda z: self._drift(z, age), max_substep=self.max_substep)
        n = torch.tensor(counts, dtype=per_lag.dtype, device=x.device).view(-1, 1, 1, 1)
        path = (per_lag * n).mean(0).sum(-1).T                       # (B, C)
        return {"ll": per_lag, "logits": path / self.log_tau.exp(),
                "sigma": self.dynamics.sigma, "theta": self.dynamics.theta}

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", frozen: bool = True):
        """Rival from a checkpoint of scripts/train_staged.py"""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("stage") != "rival":
            raise ValueError(f"{path} is not a rival checkpoint.")
        dyn = ckpt["config"]["DYN"]
        model = cls(ckpt["K"], ckpt["d"], ckpt["n_classes"], lags=dyn["lags"],
                    max_substep=dyn["max_substep"], window_dt=ckpt["window_dt"],
                    **ckpt["config"]["MODEL"])
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        return (model.eval().requires_grad_(False) if frozen else model), ckpt


class ForecastBaseline(nn.Module):
    """
    Black-box causal forecaster of x(t + l), without the label, scored with
    the same Gaussian transition likelihood as the SDE models (per lag l, per unit;
    learned SD per lag and unit). Its prediction at t uses windows ≤ t only.

    kind:
        gru          GRU over the segment
        transformer  causal transformer encoder
        linear       one linear map per lag (VAR-type)

    Args:
        n_units, latent_dim: K, d
        lags, max_substep:   as the SDE models
        hidden_dim, n_layers, n_heads: sequence-model sizes
    """

    KINDS = ("gru", "transformer", "linear")

    def __init__(self, n_units: int, latent_dim: int, lags: Sequence[int] = (3, 10, 30),
                 max_substep: int = 3, kind: str = "gru", hidden_dim: int = 128,
                 n_layers: int = 2, n_heads: int = 4, max_len: int = 512):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"baseline kind must be one of {self.KINDS}, got '{kind}'.")
        D = n_units * latent_dim
        self.kind, self.K, self.d = kind, n_units, latent_dim
        self.lags, self.max_substep = tuple(int(l) for l in lags), int(max_substep)
        if kind == "gru":
            self.rnn = nn.GRU(D, hidden_dim, num_layers=n_layers, batch_first=True)
        elif kind == "transformer":
            self.inp = nn.Linear(D, hidden_dim)
            self.pos = nn.Parameter(0.02 * torch.randn(max_len, hidden_dim))
            layer = nn.TransformerEncoderLayer(hidden_dim, n_heads, 2 * hidden_dim,
                                               dropout=0.1, batch_first=True)
            self.tf = nn.TransformerEncoder(layer, n_layers)
        feat = D if kind == "linear" else hidden_dim
        self.heads = nn.ModuleList(nn.Linear(feat, D) for _ in self.lags)
        for h in self.heads:
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)        # start at "no change"
        self.log_sd = nn.Parameter(torch.full((len(self.lags), n_units), -1.0))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Causal features (B, L, F) from x (B, L, K, d)."""
        z = x.flatten(2)
        if self.kind == "linear":
            return z
        if self.kind == "gru":
            return self.rnn(z)[0]
        L = z.shape[1]
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=z.device), 1)
        return self.tf(self.inp(z) + self.pos[:L], mask=mask)

    def forward(self, x: torch.Tensor, all_starts: bool = False) -> dict[str, torch.Tensor]:
        """
        Returns ll (n_lags, B, K): mean transition log-likelihood per lag; 
        all_starts uses every window as a start (training), otherwise the SDE 
        models' transitions.
        """
        B, L, K, d = x.shape
        h = self.features(x)
        out = []
        for i, lag in enumerate(self.lags):
            t0 = (torch.arange(0, L - lag, device=x.device) if all_starts
                  else lag_starts(L, lag, self.max_substep, x.device))
            pred = x[:, t0] + self.heads[i](h[:, t0]).view(B, len(t0), K, d)
            var = torch.exp(2 * self.log_sd[i]).view(1, 1, K)
            r = (x[:, t0 + lag] - pred).pow(2).sum(-1)
            out.append((-0.5 * (r / var + d * torch.log(2 * math.pi * var))).mean(1))
        return {"ll": torch.stack(out)}

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", frozen: bool = True):
        """Baseline from scripts/train_staged.py"""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("stage") != "baseline":
            raise ValueError(f"{path} is not a baseline checkpoint.")
        dyn = ckpt["config"]["DYN"]
        model = cls(ckpt["K"], ckpt["d"], lags=dyn["lags"], max_substep=dyn["max_substep"],
                    **ckpt["config"]["MODEL"])
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        return (model.eval().requires_grad_(False) if frozen else model), ckpt

