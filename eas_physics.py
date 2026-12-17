"""
eas_physics.py — Differentiable Physical Models for Gas Sensor Array PINNs
(EAS Sistem Pengolahan Sinyal 2026/2027).

Starter-kit compatible interface:
  - chamber_response(c_in, tau_c=12.0, t_d=0.0, dt=1.0)
      Exact ZOH discretization of Eq. (2):
        tau_c * dc_ch/dt = c_in(t - t_d) - c_ch(t),  tau_c = V / Q = 12 s
        c[n] = a * c[n-1] + (1 - a) * c_in[n - n_d],  a = exp(-dt / tau_c)
  - MOXArray(nn.Module)
      First-order asymmetric MOX sensor array with power-law equilibrium Eq. (3):
        y_i = ln(G_i)
        y_eq_i(c_X, c_E) = g0_i + beta_i * ln(1 + k_X_i * c_X + k_E_i * c_E)
        tau_i(+-) * dy_i/dt = y_eq_i - y_i
      Methods: equilibrium(), simulate(), residual(), to_parameter_dict(), from_parameter_dict()
  - ema_tau(alpha, ts=1.0) & EMA
      First-order IIR exponential moving average filter (Section 4.4 / UCI 270):
        e[k] = (1 - alpha) * e[k-1] + alpha * (r[k] - r[k-1]),  tau = -ts / ln(1 - alpha)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

ArrayLike = Union[np.ndarray, torch.Tensor]

# Default healthy channels for UCI 322 ethylene_CO (1-based, ch2 excluded)
DEFAULT_VALID_CHANNELS_1BASED: List[int] = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


# ===========================================================================
# 1. Mixing Chamber Response — Eq. (2), Exact ZOH First-Order IIR + Transport Delay
# ===========================================================================
def chamber_response(
    c_in: ArrayLike,
    tau_c: float = 12.0,
    t_d: float = 0.0,
    dt: float = 1.0,
) -> ArrayLike:
    """Exact zero-order-hold discretization of the mixing-chamber ODE (Eq. 2).

        c[n] = a * c[n - 1] + (1 - a) * c_in[n - n_d],   a = exp(-dt / tau_c)

    Works seamlessly on both NumPy arrays and PyTorch tensors along axis 0
    (supports 1D (T,) or 2D (T, C)). Pure causal filter with initial-value padding
    for n < n_d.
    """
    is_torch = isinstance(c_in, torch.Tensor)
    n_d = int(round(float(t_d) / float(dt)))
    if n_d < 0:
        raise ValueError(f"Transport delay t_d must be non-negative, got {t_d}")

    if is_torch:
        x = c_in
        n_steps = x.shape[0]
        if n_d == 0:
            x_del = x
        elif n_d >= n_steps:
            x_del = x[0:1].expand_as(x).clone()
        else:
            pad = x[0:1].expand(n_d, *x.shape[1:])
            x_del = torch.cat([pad, x[:-n_d]], dim=0)

        if tau_c <= 0.0:
            return x_del

        a = math.exp(-float(dt) / float(tau_c))
        one_minus_a = 1.0 - a
        curr = x_del[0]
        out_list = [curr]
        for k in range(1, n_steps):
            curr = a * curr + one_minus_a * x_del[k]
            out_list.append(curr)
        return torch.stack(out_list, dim=0)

    # NumPy path
    x_np = np.asarray(c_in, dtype=np.float64)
    n_steps = x_np.shape[0]
    if n_d == 0:
        x_del = x_np.copy()
    elif n_d >= n_steps:
        x_del = np.broadcast_to(x_np[0:1], x_np.shape).copy()
    else:
        pad = np.broadcast_to(x_np[0:1], (n_d, *x_np.shape[1:]))
        x_del = np.concatenate([pad, x_np[:-n_d]], axis=0)

    if tau_c <= 0.0:
        return x_del

    a = math.exp(-float(dt) / float(tau_c))
    one_minus_a = 1.0 - a
    out = np.empty_like(x_del, dtype=np.float64)
    out[0] = x_del[0]
    for k in range(1, n_steps):
        out[k] = a * out[k - 1] + one_minus_a * x_del[k]
    return out


# ===========================================================================
# 2. First-Order Asymmetric MOX Sensor Array — Eq. (3) & Residual Eq. (5)
# ===========================================================================
class MOXArray(nn.Module):
    """Differentiable first-order MOX sensor array model with power-law equilibrium.

    For sensor i in {1, ..., n_sensors}, with state y_i = ln(G_i):
      y_eq_i(c_X, c_E) = g0_i + beta_i * ln(1 + k_{X,i} * c_X + k_{E,i} * c_E)
      tau_i(+-) * dy_i/dt = y_eq_i - y_i

    Positive physical parameters are parameterized in log space for optimization
    stability (Appendix C):
      - tau_up   = tau_min + exp(log_tau_up)   (> tau_min >= 1.0 s => Euler stable for dt=1 s)
      - tau_down = tau_up if symmetric else tau_min + exp(log_tau_down)
      - beta     = exp(log_beta) > 0
      - k_x      = exp(log_kx_norm) / scale_x > 0
      - k_e      = exp(log_ke_norm) / scale_e > 0
      - g0       = y_offset + g0_delta
    """

    def __init__(
        self,
        n_sensors: int = 15,
        channels: Optional[Sequence[int]] = None,
        tau_min: float = 1.0,
        symmetric: bool = False,
        scale_x: float = 500.0,
        scale_e: float = 20.0,
        y_offset: Optional[Union[np.ndarray, torch.Tensor]] = None,
        init_tau_up: float = 15.0,
        init_tau_down: float = 40.0,
        init_beta: float = 0.35,
    ) -> None:
        super().__init__()
        if tau_min < 0.51:
            raise ValueError(f"tau_min must be > 0.5 s for explicit Euler stability at dt=1 s, got {tau_min}")
        self.n_sensors = int(n_sensors)
        self.channels = list(channels) if channels is not None else list(DEFAULT_VALID_CHANNELS_1BASED[: self.n_sensors])
        self.tau_min = float(tau_min)
        self.symmetric = bool(symmetric)

        self.register_buffer("scale_x", torch.tensor(float(scale_x), dtype=torch.float32))
        self.register_buffer("scale_e", torch.tensor(float(scale_e), dtype=torch.float32))
        if y_offset is None:
            off = torch.zeros(self.n_sensors, dtype=torch.float32)
        else:
            off = torch.as_tensor(y_offset, dtype=torch.float32).reshape(self.n_sensors)
        self.register_buffer("y_offset", off)

        # Unconstrained O(1) learnable parameters
        self.g0_delta = nn.Parameter(torch.zeros(self.n_sensors, dtype=torch.float32))
        self.log_beta = nn.Parameter(torch.full((self.n_sensors,), math.log(init_beta), dtype=torch.float32))
        self.log_kx_norm = nn.Parameter(torch.full((self.n_sensors,), math.log(2.0), dtype=torch.float32))
        self.log_ke_norm = nn.Parameter(torch.full((self.n_sensors,), math.log(2.0), dtype=torch.float32))

        init_tu = max(init_tau_up - self.tau_min, 1.0)
        init_td = max(init_tau_down - self.tau_min, 1.0)
        self.log_tau_up = nn.Parameter(torch.full((self.n_sensors,), math.log(init_tu), dtype=torch.float32))
        if self.symmetric:
            self.log_tau_down = None
        else:
            self.log_tau_down = nn.Parameter(torch.full((self.n_sensors,), math.log(init_td), dtype=torch.float32))

    # --- Physical parameter properties (in original physical units) ---
    @property
    def g0(self) -> torch.Tensor:
        return self.y_offset + self.g0_delta

    @property
    def beta(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_beta, -8.0, 4.0))

    @property
    def kx_norm(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_kx_norm, -12.0, 8.0))

    @property
    def ke_norm(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_ke_norm, -12.0, 8.0))

    @property
    def k_x(self) -> torch.Tensor:
        return self.kx_norm / self.scale_x

    @property
    def k_e(self) -> torch.Tensor:
        return self.ke_norm / self.scale_e

    @property
    def tau_up(self) -> torch.Tensor:
        return self.tau_min + torch.exp(torch.clamp(self.log_tau_up, -6.0, 6.5))

    @property
    def tau_down(self) -> torch.Tensor:
        if self.symmetric or self.log_tau_down is None:
            return self.tau_up
        return self.tau_min + torch.exp(torch.clamp(self.log_tau_down, -6.0, 6.5))

    def equilibrium(self, c_x: torch.Tensor, c_e: torch.Tensor) -> torch.Tensor:
        """Compute equilibrium log-conductance y_eq(c_X, c_E) per Eq. (3).

        Inputs `c_x`, `c_e` are concentrations in physical ppm with arbitrary shape (...).
        Returns tensor of shape (..., n_sensors).
        """
        cx_n = torch.clamp(c_x, min=0.0) / self.scale_x
        ce_n = torch.clamp(c_e, min=0.0) / self.scale_e
        arg = cx_n.unsqueeze(-1) * self.kx_norm + ce_n.unsqueeze(-1) * self.ke_norm
        return self.g0 + self.beta * torch.log1p(torch.clamp(arg, min=0.0))

    def simulate(
        self,
        y0: torch.Tensor,
        c_x: torch.Tensor,
        c_e: torch.Tensor,
        dt: float = 1.0,
    ) -> torch.Tensor:
        """Differentiable explicit Euler ODE integration of Eq. (3).

        Supports:
          - Single trajectory: y0 (S,), c_x (W,), c_e (W,) -> returns (W, S)
          - Batched multiple shooting: y0 (B, S), c_x (B, W), c_e (B, W) -> returns (B, W, S)

        Stability condition dt < 2 * tau is guaranteed by tau >= tau_min >= 1.0 s for dt = 1 s.
        """
        single = y0.ndim == 1
        if single:
            y_curr = y0.unsqueeze(0)  # (1, S)
            cx = c_x.unsqueeze(0)     # (1, W)
            ce = c_e.unsqueeze(0)     # (1, W)
        else:
            y_curr = y0               # (B, S)
            cx = c_x                  # (B, W)
            ce = c_e                  # (B, W)

        W = cx.shape[1]
        # Transpose to (W, B, S) contiguous so each time step slices a contiguous (B, S) block
        y_eq_t = self.equilibrium(cx, ce).transpose(0, 1).contiguous()  # (W, B, S)
        dt_f = float(dt)
        inv_tau_u = dt_f / self.tau_up     # (S,)
        inv_tau_d = dt_f / self.tau_down   # (S,)

        states = [y_curr]
        for n in range(W - 1):
            diff = y_eq_t[n] - y_curr
            inv_tau = torch.where(diff >= 0.0, inv_tau_u, inv_tau_d)
            y_curr = y_curr + inv_tau * diff
            states.append(y_curr)

        out = torch.stack(states, dim=1)  # (B, W, S)
        return out.squeeze(0) if single else out

    def residual(
        self,
        y: torch.Tensor,
        dy_dt: torch.Tensor,
        c_hat: torch.Tensor,
        c_e: Optional[torch.Tensor] = None,
        scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute discrete physics residual Eq. (5) for Part 3 (P2 inverse problem).

            r_i[n] = dy_i/dt[n] - (y_eq_i(c_hat[n]) - y_i[n]) / tau_i(+-)

        Supports both starter-kit signatures:
          1. residual(y, dy_dt, c_hat)         where c_hat has shape (..., 2) = [c_CO, c_C2H4]
          2. residual(y, dy_dt, c_x, c_e)      where c_x, c_e have shape (...)

        Optional `scale` (shape (S,)) divides r_i by per-sensor sigma(dy_i/dt) so
        the residual loss is dimensionless O(1).
        """
        if c_e is None:
            if c_hat.shape[-1] != 2:
                raise ValueError(f"Expected c_hat[..., 2] when c_e is None, got shape {tuple(c_hat.shape)}")
            c_x_in = c_hat[..., 0]
            c_e_in = c_hat[..., 1]
        else:
            c_x_in = c_hat
            c_e_in = c_e

        y_eq = self.equilibrium(c_x_in, c_e_in)
        diff = y_eq - y
        tau = torch.where(diff >= 0.0, self.tau_up, self.tau_down)
        r = dy_dt - diff / tau
        if scale is not None:
            r = r / scale
        return r

    @torch.no_grad()
    def to_parameter_dict(self) -> Dict[str, Any]:
        """Export physical parameters to plain JSON-serializable lists."""
        return {
            "channels": list(self.channels),
            "n_sensors": self.n_sensors,
            "tau_min": self.tau_min,
            "symmetric": self.symmetric,
            "scale_x": float(self.scale_x.item()),
            "scale_e": float(self.scale_e.item()),
            "g0": [float(v) for v in self.g0.cpu().tolist()],
            "beta": [float(v) for v in self.beta.cpu().tolist()],
            "k_x": [float(v) for v in self.k_x.cpu().tolist()],
            "k_e": [float(v) for v in self.k_e.cpu().tolist()],
            "tau_up": [float(v) for v in self.tau_up.cpu().tolist()],
            "tau_down": [float(v) for v in self.tau_down.cpu().tolist()],
        }

    @classmethod
    @torch.no_grad()
    def from_parameter_dict(cls, params: Dict[str, Any]) -> "MOXArray":
        """Reconstruct a MOXArray directly from exported JSON parameter dictionary."""
        channels = params.get("channels", DEFAULT_VALID_CHANNELS_1BASED)
        n_sensors = int(params.get("n_sensors", len(channels)))
        tau_min = float(params.get("tau_min", 1.0))
        symmetric = bool(params.get("symmetric", False))
        scale_x = float(params.get("scale_x", 500.0))
        scale_e = float(params.get("scale_e", 20.0))

        g0 = np.asarray(params["g0"], dtype=np.float64)
        beta = np.asarray(params["beta"], dtype=np.float64)
        k_x = np.asarray(params["k_x"], dtype=np.float64)
        k_e = np.asarray(params["k_e"], dtype=np.float64)
        tau_up = np.asarray(params["tau_up"], dtype=np.float64)
        tau_down = np.asarray(params["tau_down"], dtype=np.float64)

        model = cls(
            n_sensors=n_sensors,
            channels=channels,
            tau_min=tau_min,
            symmetric=symmetric,
            scale_x=scale_x,
            scale_e=scale_e,
            y_offset=g0,
        )
        model.g0_delta.zero_()
        model.log_beta.copy_(torch.tensor(np.log(np.maximum(beta, 1e-12)), dtype=torch.float32))
        model.log_kx_norm.copy_(torch.tensor(np.log(np.maximum(k_x * scale_x, 1e-12)), dtype=torch.float32))
        model.log_ke_norm.copy_(torch.tensor(np.log(np.maximum(k_e * scale_e, 1e-12)), dtype=torch.float32))
        model.log_tau_up.copy_(torch.tensor(np.log(np.maximum(tau_up - tau_min, 1e-6)), dtype=torch.float32))
        if not symmetric and model.log_tau_down is not None:
            model.log_tau_down.copy_(torch.tensor(np.log(np.maximum(tau_down - tau_min, 1e-6)), dtype=torch.float32))
        return model


# ===========================================================================
# 3. Exponential Moving Average (EMA) IIR Filter — Section 4.4 / UCI 270
# ===========================================================================
def ema_tau(alpha: Union[float, np.ndarray], ts: float = 1.0) -> Union[float, np.ndarray]:
    """Equivalent continuous-time constant tau(alpha) = -ts / ln(1 - alpha)."""
    arr = np.asarray(alpha, dtype=np.float64)
    if np.any((arr <= 0.0) | (arr >= 1.0)):
        raise ValueError("alpha must lie strictly inside (0, 1)")
    out = -float(ts) / np.log(1.0 - arr)
    return float(out) if np.ndim(alpha) == 0 else out


class EMA:
    """First-order IIR EMA filter on resistance differences (Section 4.4 / UCI 270).

        e[k] = (1 - alpha) * e[k - 1] + alpha * (r[k] - r[k - 1])
    """

    def __init__(self, alpha: float = 0.01, ts: float = 1.0) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.ts = float(ts)

    @property
    def tau_s(self) -> float:
        return float(ema_tau(self.alpha, ts=self.ts))

    def filter(self, r: np.ndarray) -> np.ndarray:
        """Apply EMA IIR difference filter along axis 0 (pure NumPy)."""
        arr = np.asarray(r, dtype=np.float64)
        n = arr.shape[0]
        out = np.zeros_like(arr, dtype=np.float64)
        a = self.alpha
        one_minus_a = 1.0 - a
        for k in range(1, n):
            out[k] = one_minus_a * out[k - 1] + a * (arr[k] - arr[k - 1])
        return out
