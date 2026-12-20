"""Differentiable 14D Grey-Box World Model & SysID for JetBot Sumo (WSP).

State ``s`` (14D):
    ``[0:7]``  ``ax, ay, sin_a, cos_a, avx, avy, ava``  (our JetBot pose & twist in arena frame)
    ``[7:14]`` ``bx, by, sin_b, cos_b, bvx, bvy, bva``  (opponent pose & twist in arena frame)

Actions ``u_a, u_b`` (2D each):
    ``[u_left, u_right]`` motor duties in ``[-1, 1]`` (positive = forward), with fractional
    command->motor latency matching ``sumosim.realism`` (~80 ms at 20 Hz = 1.6 steps).

Physics (~16 SysID scalars, ``n_sub = 2``):
    - Non-holonomic differential drive (longitudinal drive + lateral tire scrub + yaw drive + soft Coulomb drag)
    - Symmetric two-body smooth L4-rounded-box contact SDF (captures elongated chassis+ram geometry,
      side vs front impacts, sliding friction, and off-center corner spin torques on both bots)
    - Online adaptation scalars passed at planning/rollout time:
      ``own_drive`` (battery/grip scale), ``opp_resistance`` (effective opponent mass/grip ratio),
      ``opp_charge`` & ``opp_steer`` (online-estimated opponent aggressiveness).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sumosim.realism import ARENA_RADIUS

STATE_DIM = 14
DT_STEP = 0.05  # 20 Hz control loop (frame_skip=25 * dt_mujoco=0.002)
DEFAULT_WM_PATH = Path(__file__).resolve().parent.parent / "runs" / "wsp" / "sumo_wm.json"

# Parameter clamp bounds shared identically by PyTorch SysID and NumPy BPTT
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "v_max": (0.85, 1.45),
    "w_max": (11.0, 21.0),
    "k_fwd": (3.0, 30.0),
    "k_lat": (4.0, 45.0),
    "k_yaw": (2.5, 25.0),
    "a_fwd_max": (5.0, 13.0),    # longitudinal drive/braking traction saturation [m/s^2]
    "a_lat_max": (2.5, 8.5),     # lateral glossy-floor tire scrub saturation [m/s^2]
    "w_acc_max": (35.0, 130.0),  # rotational tire-torque saturation [rad/s^2]
    "a_coul": (0.0, 2.0),
    # Physical STL contact envelope bounds (MuJoCo measured: nose-nose=0.275m, nose-side=0.203m)
    "hx": (0.095, 0.118),
    "hy": (0.060, 0.078),
    "x_off": (0.026, 0.042),
    "r_pad": (0.072, 0.098),
    "c_sdf": (55.0, 115.0),      # keep smooth gradient width (>= 1.5 cm) for clean L-BFGS contact BPTT
    "k_pen": (100.0, 420.0),
    "k_imp": (5.0, 28.0),
    "mu_col": (0.0, 0.8),
    "k_tau_a": (20.0, 85.0),
    "k_tau_b": (20.0, 85.0),
}


@dataclass(frozen=True)
class WmParams:
    """Clamped physical scalar parameters of the 14D Sumo world model (SysID-fitted WM v4 defaults)."""

    v_max: float = 1.07
    w_max: float = 15.1
    k_fwd: float = 10.2
    k_lat: float = 38.0
    k_yaw: float = 7.7
    a_fwd_max: float = 6.0
    a_lat_max: float = 4.5
    w_acc_max: float = 49.0
    a_coul: float = 0.05
    hx: float = 0.103
    hy: float = 0.072
    x_off: float = 0.035
    r_pad: float = 0.078
    c_sdf: float = 105.0
    k_pen: float = 290.0
    k_imp: float = 22.0
    mu_col: float = 0.20
    k_tau_a: float = 75.0
    k_tau_b: float = 75.0
    latency_steps: float = 1.6  # nominal 80 ms / 50 ms
    n_sub: int = 2
    dt: float = DT_STEP

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WmParams:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> WmParams:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _clamp_t(t: torch.Tensor, name: str) -> torch.Tensor:
    lo, hi = PARAM_BOUNDS[name]
    return t.clamp(lo, hi)


def _softplus_scaled_t(x: torch.Tensor, beta: float) -> torch.Tensor:
    return F.softplus(x * beta) / beta


def _l4_box_contact_torch(
    dx: torch.Tensor,
    dy: torch.Tensor,
    sb: torch.Tensor,
    cb: torch.Tensor,
    vrx: torch.Tensor,
    vry: torch.Tensor,
    hx: torch.Tensor,
    hy: torch.Tensor,
    x_off: torch.Tensor,
    r_pad: torch.Tensor,
    c_sdf: torch.Tensor,
    k_pen: torch.Tensor,
    k_imp: torch.Tensor,
    mu_col: torch.Tensor,
    k_tau_box: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-sided smooth L4-rounded-box contact of point A (at offset dx, dy) against B's box.

    Returns ``(fx_on_a, fy_on_a, tau_on_b)`` in world XY and B's yaw torque.
    """
    lx = cb * dx + sb * dy
    ly = -sb * dx + cb * dy
    cx = lx.clamp(-hx, hx)
    cy = ly.clamp(-hy, hy)
    ex = lx - cx
    ey = ly - cy

    ex2 = ex * ex
    ey2 = ey * ey
    q = ex2 * ex2 + ey2 * ey2 + 1e-10
    dist = q.pow(0.25)

    gx = ex * ex2
    gy = ey * ey2
    gn = torch.sqrt(gx * gx + gy * gy + 1e-12)
    nx_loc = gx / gn
    ny_loc = gy / gn

    nx_w = cb * nx_loc - sb * ny_loc
    ny_w = sb * nx_loc + cb * ny_loc

    zp = c_sdf * (r_pad - dist)
    pen = F.softplus(zp) / c_sdf
    sig = torch.sigmoid(zp)

    vn = vrx * nx_w + vry * ny_w
    vt = -vrx * ny_w + vry * nx_w

    fn = k_pen * pen + sig * k_imp * _softplus_scaled_t(-vn, 10.0)
    ft = -mu_col * fn * torch.tanh(vt * 8.0)

    fx = fn * nx_w - ft * ny_w
    fy = fn * ny_w + ft * nx_w

    # Force on box B in B's local frame is -R(-yaw_b) @ [fx, fy]
    flx = -(cb * fx + sb * fy)
    fly = -(-sb * fx + cb * fy)
    rx = cx + x_off
    ry = cy
    tau_b = k_tau_box * (rx * fly - ry * flx)
    return fx, fy, tau_b


class SumoWorldModel(nn.Module):
    """Differentiable 16-parameter Grey-Box Sumo World Model (PyTorch module for SysID)."""

    def __init__(self, init: WmParams | None = None) -> None:
        super().__init__()
        p = init if init is not None else WmParams()
        self.v_max = nn.Parameter(torch.tensor(float(p.v_max)))
        self.w_max = nn.Parameter(torch.tensor(float(p.w_max)))
        self.k_fwd = nn.Parameter(torch.tensor(float(p.k_fwd)))
        self.k_lat = nn.Parameter(torch.tensor(float(p.k_lat)))
        self.k_yaw = nn.Parameter(torch.tensor(float(p.k_yaw)))
        self.a_fwd_max = nn.Parameter(torch.tensor(float(p.a_fwd_max)))
        self.a_lat_max = nn.Parameter(torch.tensor(float(p.a_lat_max)))
        self.w_acc_max = nn.Parameter(torch.tensor(float(p.w_acc_max)))
        self.a_coul = nn.Parameter(torch.tensor(float(p.a_coul)))
        self.hx = nn.Parameter(torch.tensor(float(p.hx)))
        self.hy = nn.Parameter(torch.tensor(float(p.hy)))
        self.x_off = nn.Parameter(torch.tensor(float(p.x_off)))
        self.r_pad = nn.Parameter(torch.tensor(float(p.r_pad)))
        self.c_sdf = nn.Parameter(torch.tensor(float(p.c_sdf)))
        self.k_pen = nn.Parameter(torch.tensor(float(p.k_pen)))
        self.k_imp = nn.Parameter(torch.tensor(float(p.k_imp)))
        self.mu_col = nn.Parameter(torch.tensor(float(p.mu_col)))
        self.k_tau_a = nn.Parameter(torch.tensor(float(p.k_tau_a)))
        self.k_tau_b = nn.Parameter(torch.tensor(float(p.k_tau_b)))
        self.latency_steps = float(p.latency_steps)
        self.n_sub = int(p.n_sub)
        self.dt = float(p.dt)

    def to_params(self) -> WmParams:
        vals = {k: float(_clamp_t(getattr(self, k), k).detach().cpu().item()) for k in PARAM_BOUNDS}
        return WmParams(**vals, latency_steps=self.latency_steps, n_sub=self.n_sub, dt=self.dt)

    def step(
        self,
        s: torch.Tensor,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        own_drive: float | torch.Tensor = 1.0,
        own_grip: float | torch.Tensor = 1.0,
        motor_trim: float | torch.Tensor = 0.0,
        opp_drive: float | torch.Tensor = 1.0,
        opp_resistance: float | torch.Tensor = 1.0,
        opp_reach: float | torch.Tensor = 0.0,
        n_sub: int | None = None,
    ) -> torch.Tensor:
        """Advance batched 14D states ``(B, 14)`` by one 50 ms control tick."""
        nsub = self.n_sub if n_sub is None else int(n_sub)
        dt_s = self.dt / nsub

        v_max = _clamp_t(self.v_max, "v_max")
        w_max = _clamp_t(self.w_max, "w_max")
        k_fwd = _clamp_t(self.k_fwd, "k_fwd")
        k_lat = _clamp_t(self.k_lat, "k_lat")
        k_yaw = _clamp_t(self.k_yaw, "k_yaw")
        a_fwd_max = _clamp_t(self.a_fwd_max, "a_fwd_max")
        a_lat_max = _clamp_t(self.a_lat_max, "a_lat_max")
        w_acc_max = _clamp_t(self.w_acc_max, "w_acc_max")
        a_fwd_a = a_fwd_max * own_grip
        a_lat_a = a_lat_max * own_grip
        w_acc_a = w_acc_max * own_grip
        a_coul = _clamp_t(self.a_coul, "a_coul")
        hx = _clamp_t(self.hx, "hx")
        hy = _clamp_t(self.hy, "hy")
        x_off = _clamp_t(self.x_off, "x_off")
        r_pad = torch.clamp(_clamp_t(self.r_pad, "r_pad") + opp_reach, 0.055, 0.115)
        c_sdf = _clamp_t(self.c_sdf, "c_sdf")
        k_pen = _clamp_t(self.k_pen, "k_pen")
        k_imp = _clamp_t(self.k_imp, "k_imp")
        mu_col = _clamp_t(self.mu_col, "mu_col")
        k_tau_a = _clamp_t(self.k_tau_a, "k_tau_a")
        k_tau_b = _clamp_t(self.k_tau_b, "k_tau_b")

        ax, ay, sa, ca, avx, avy, ava, bx, by, sb, cb, bvx, bvy, bva = (s[:, i] for i in range(14))
        ua_l = u_a[:, 0] * (1.0 + motor_trim)
        ua_r = u_a[:, 1] * (1.0 - motor_trim)
        fa = 0.5 * (ua_l + ua_r)
        ta = 0.5 * (ua_r - ua_l)
        fb = 0.5 * (u_b[:, 0] + u_b[:, 1])
        tb = 0.5 * (u_b[:, 1] - u_b[:, 0])

        # Impulse split by effective mass/resistance ratio (m_b / m_a = opp_resistance)
        w_a = (2.0 * opp_resistance) / (1.0 + opp_resistance)
        w_b = 2.0 / (1.0 + opp_resistance)

        for _ in range(nsub):
            # --- Bot A anisotropic traction-saturated drive + floor drag ---
            vf_a = ca * avx + sa * avy
            vl_a = -sa * avx + ca * avy
            af_a = a_fwd_a * torch.tanh(k_fwd * (own_drive * v_max * fa - vf_a) / a_fwd_a)
            al_a = -a_lat_a * torch.tanh((k_lat * vl_a) / a_lat_a)
            spd_a = torch.sqrt(avx * avx + avy * avy + 1e-4)
            dd_ax = ca * af_a - sa * al_a - a_coul * avx / spd_a
            dd_ay = sa * af_a + ca * al_a - a_coul * avy / spd_a
            dd_wa = w_acc_a * torch.tanh(k_yaw * (own_drive * w_max * ta - ava) / w_acc_a)

            # --- Bot B anisotropic traction-saturated drive + floor drag ---
            vf_b = cb * bvx + sb * bvy
            vl_b = -sb * bvx + cb * bvy
            af_b = a_fwd_max * torch.tanh(k_fwd * (opp_drive * v_max * fb - vf_b) / a_fwd_max)
            al_b = -a_lat_max * torch.tanh((k_lat * vl_b) / a_lat_max)
            spd_b = torch.sqrt(bvx * bvx + bvy * bvy + 1e-4)
            dd_bx = cb * af_b - sb * al_b - a_coul * bvx / spd_b
            dd_by = sb * af_b + cb * al_b - a_coul * bvy / spd_b
            dd_wb = w_acc_max * torch.tanh(k_yaw * (opp_drive * w_max * tb - bva) / w_acc_max)

            # --- Symmetric two-body L4-box contact ---
            pax = ax + x_off * ca
            pay = ay + x_off * sa
            pbx = bx + x_off * cb
            pby = by + x_off * sb
            dx = pax - pbx
            dy = pay - pby
            vrx = avx - bvx
            vry = avy - bvy

            fx1, fy1, tau_b = _l4_box_contact_torch(
                dx, dy, sb, cb, vrx, vry, hx, hy, x_off, r_pad, c_sdf, k_pen, k_imp, mu_col, k_tau_b
            )
            fx2, fy2, tau_a = _l4_box_contact_torch(
                -dx, -dy, sa, ca, -vrx, -vry, hx, hy, x_off, r_pad, c_sdf, k_pen, k_imp, mu_col, k_tau_a
            )
            fx = 0.5 * (fx1 - fx2)
            fy = 0.5 * (fy1 - fy2)

            avx = avx + dt_s * (dd_ax + w_a * fx)
            avy = avy + dt_s * (dd_ay + w_a * fy)
            ava = ava + dt_s * (dd_wa + w_a * tau_a)

            bvx = bvx + dt_s * (dd_bx - w_b * fx)
            bvy = bvy + dt_s * (dd_by - w_b * fy)
            bva = bva + dt_s * (dd_wb + w_b * tau_b)

            ax = ax + dt_s * avx
            ay = ay + dt_s * avy
            dth_a = dt_s * ava
            cd_a, sd_a = torch.cos(dth_a), torch.sin(dth_a)
            sa_n = sa * cd_a + ca * sd_a
            ca_n = ca * cd_a - sa * sd_a
            inv_a = torch.rsqrt(sa_n * sa_n + ca_n * ca_n + 1e-12)
            sa, ca = sa_n * inv_a, ca_n * inv_a

            bx = bx + dt_s * bvx
            by = by + dt_s * bvy
            dth_b = dt_s * bva
            cd_b, sd_b = torch.cos(dth_b), torch.sin(dth_b)
            sb_n = sb * cd_b + cb * sd_b
            cb_n = cb * cd_b - sb * sd_b
            inv_b = torch.rsqrt(sb_n * sb_n + cb_n * cb_n + 1e-12)
            sb, cb = sb_n * inv_b, cb_n * inv_b

        return torch.stack([ax, ay, sa, ca, avx, avy, ava, bx, by, sb, cb, bvx, bvy, bva], dim=-1)


def apply_latency_mix(u_prev2: np.ndarray, u_prev1: np.ndarray, latency_steps: float = 1.6) -> np.ndarray:
    """Fractional motor-latency interpolation for ``1 <= latency_steps <= 2``."""
    alpha = float(np.clip(2.0 - latency_steps, 0.0, 1.0))  # 0.4 for 1.6 steps -> 0.4*u_{t-1} + 0.6*u_{t-2}
    return alpha * u_prev1 + (1.0 - alpha) * u_prev2


def _softplus_np(x: np.ndarray | float) -> np.ndarray | float:
    return np.where(x > 25.0, x, np.log1p(np.exp(np.clip(x, -40.0, 25.0))))


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(np.clip(-x, -40.0, 40.0)))


def wm_step_numpy_batch(
    s: np.ndarray,
    u_a: np.ndarray,
    u_b: np.ndarray,
    p: WmParams,
    own_drive: float = 1.0,
    own_grip: float = 1.0,
    motor_trim: float = 0.0,
    opp_drive: float = 1.0,
    opp_resistance: float = 1.0,
    opp_reach: float = 0.0,
) -> np.ndarray:
    """Vectorized NumPy step of ``SumoWorldModel`` for shape ``(K, 14)`` (exact parity with PyTorch)."""
    dt_s = p.dt / p.n_sub
    ax = s[:, 0].copy()
    ay = s[:, 1].copy()
    sa = s[:, 2].copy()
    ca = s[:, 3].copy()
    avx = s[:, 4].copy()
    avy = s[:, 5].copy()
    ava = s[:, 6].copy()
    bx = s[:, 7].copy()
    by = s[:, 8].copy()
    sb = s[:, 9].copy()
    cb = s[:, 10].copy()
    bvx = s[:, 11].copy()
    bvy = s[:, 12].copy()
    bva = s[:, 13].copy()

    ua_l = u_a[:, 0] * (1.0 + motor_trim)
    ua_r = u_a[:, 1] * (1.0 - motor_trim)
    fa = 0.5 * (ua_l + ua_r)
    ta = 0.5 * (ua_r - ua_l)
    fb = 0.5 * (u_b[:, 0] + u_b[:, 1])
    tb = 0.5 * (u_b[:, 1] - u_b[:, 0])

    w_a = (2.0 * opp_resistance) / (1.0 + opp_resistance)
    w_b = 2.0 / (1.0 + opp_resistance)

    hx, hy, x_off = p.hx, p.hy, p.x_off
    r_pad = float(np.clip(p.r_pad + opp_reach, 0.055, 0.115))
    c_sdf, k_pen, k_imp, mu_col = p.c_sdf, p.k_pen, p.k_imp, p.mu_col
    k_tau_a, k_tau_b = p.k_tau_a, p.k_tau_b

    a_fwd_max, a_lat_max, w_acc_max = p.a_fwd_max, p.a_lat_max, p.w_acc_max
    a_fwd_a = a_fwd_max * own_grip
    a_lat_a = a_lat_max * own_grip
    w_acc_a = w_acc_max * own_grip
    inv_af_a, inv_al_a, inv_wa_a = 1.0 / a_fwd_a, 1.0 / a_lat_a, 1.0 / w_acc_a
    inv_af, inv_al, inv_wa = 1.0 / a_fwd_max, 1.0 / a_lat_max, 1.0 / w_acc_max

    for _ in range(p.n_sub):
        vf_a = ca * avx + sa * avy
        vl_a = -sa * avx + ca * avy
        af_a = a_fwd_a * np.tanh(p.k_fwd * (own_drive * p.v_max * fa - vf_a) * inv_af_a)
        al_a = -a_lat_a * np.tanh((p.k_lat * vl_a) * inv_al_a)
        spd_a = np.sqrt(avx * avx + avy * avy + 1e-4)
        dd_ax = ca * af_a - sa * al_a - p.a_coul * avx / spd_a
        dd_ay = sa * af_a + ca * al_a - p.a_coul * avy / spd_a
        dd_wa = w_acc_a * np.tanh(p.k_yaw * (own_drive * p.w_max * ta - ava) * inv_wa_a)

        vf_b = cb * bvx + sb * bvy
        vl_b = -sb * bvx + cb * bvy
        af_b = a_fwd_max * np.tanh(p.k_fwd * (opp_drive * p.v_max * fb - vf_b) * inv_af)
        al_b = -a_lat_max * np.tanh((p.k_lat * vl_b) * inv_al)
        spd_b = np.sqrt(bvx * bvx + bvy * bvy + 1e-4)
        dd_bx = cb * af_b - sb * al_b - p.a_coul * bvx / spd_b
        dd_by = sb * af_b + cb * al_b - p.a_coul * bvy / spd_b
        dd_wb = w_acc_max * np.tanh(p.k_yaw * (opp_drive * p.w_max * tb - bva) * inv_wa)

        pax = ax + x_off * ca
        pay = ay + x_off * sa
        pbx = bx + x_off * cb
        pby = by + x_off * sb
        dx = pax - pbx
        dy = pay - pby
        vrx = avx - bvx
        vry = avy - bvy

        # Contact 1: A vs B's L4 box
        lx1 = cb * dx + sb * dy
        ly1 = -sb * dx + cb * dy
        cx1 = np.clip(lx1, -hx, hx)
        cy1 = np.clip(ly1, -hy, hy)
        ex1 = lx1 - cx1
        ey1 = ly1 - cy1
        ex1_2, ey1_2 = ex1 * ex1, ey1 * ey1
        q1 = ex1_2 * ex1_2 + ey1_2 * ey1_2 + 1e-10
        dist1 = q1 ** 0.25
        gx1, gy1 = ex1 * ex1_2, ey1 * ey1_2
        gn1 = np.sqrt(gx1 * gx1 + gy1 * gy1 + 1e-12)
        nxl1, nyl1 = gx1 / gn1, gy1 / gn1
        nxw1 = cb * nxl1 - sb * nyl1
        nyw1 = sb * nxl1 + cb * nyl1
        zp1 = c_sdf * (r_pad - dist1)
        pen1 = _softplus_np(zp1) / c_sdf
        sig1 = _sigmoid_np(zp1)
        vn1 = vrx * nxw1 + vry * nyw1
        vt1 = -vrx * nyw1 + vry * nxw1
        fn1 = k_pen * pen1 + sig1 * k_imp * (_softplus_np(-10.0 * vn1) * 0.1)
        ft1 = -mu_col * fn1 * np.tanh(8.0 * vt1)
        fx1 = fn1 * nxw1 - ft1 * nyw1
        fy1 = fn1 * nyw1 + ft1 * nxw1
        flx1 = -(cb * fx1 + sb * fy1)
        fly1 = -(-sb * fx1 + cb * fy1)
        tau_b = k_tau_b * ((cx1 + x_off) * fly1 - cy1 * flx1)

        # Contact 2: B vs A's L4 box
        lx2 = ca * (-dx) + sa * (-dy)
        ly2 = -sa * (-dx) + ca * (-dy)
        cx2 = np.clip(lx2, -hx, hx)
        cy2 = np.clip(ly2, -hy, hy)
        ex2 = lx2 - cx2
        ey2 = ly2 - cy2
        ex2_2, ey2_2 = ex2 * ex2, ey2 * ey2
        q2 = ex2_2 * ex2_2 + ey2_2 * ey2_2 + 1e-10
        dist2 = q2 ** 0.25
        gx2, gy2 = ex2 * ex2_2, ey2 * ey2_2
        gn2 = np.sqrt(gx2 * gx2 + gy2 * gy2 + 1e-12)
        nxl2, nyl2 = gx2 / gn2, gy2 / gn2
        nxw2 = ca * nxl2 - sa * nyl2
        nyw2 = sa * nxl2 + ca * nyl2
        zp2 = c_sdf * (r_pad - dist2)
        pen2 = _softplus_np(zp2) / c_sdf
        sig2 = _sigmoid_np(zp2)
        vn2 = (-vrx) * nxw2 + (-vry) * nyw2
        vt2 = -(-vrx) * nyw2 + (-vry) * nxw2
        fn2 = k_pen * pen2 + sig2 * k_imp * (_softplus_np(-10.0 * vn2) * 0.1)
        ft2 = -mu_col * fn2 * np.tanh(8.0 * vt2)
        fx2 = fn2 * nxw2 - ft2 * nyw2
        fy2 = fn2 * nyw2 + ft2 * nxw2
        flx2 = -(ca * fx2 + sa * fy2)
        fly2 = -(-sa * fx2 + ca * fy2)
        tau_a = k_tau_a * ((cx2 + x_off) * fly2 - cy2 * flx2)

        fx = 0.5 * (fx1 - fx2)
        fy = 0.5 * (fy1 - fy2)

        avx = avx + dt_s * (dd_ax + w_a * fx)
        avy = avy + dt_s * (dd_ay + w_a * fy)
        ava = ava + dt_s * (dd_wa + w_a * tau_a)

        bvx = bvx + dt_s * (dd_bx - w_b * fx)
        bvy = bvy + dt_s * (dd_by - w_b * fy)
        bva = bva + dt_s * (dd_wb + w_b * tau_b)

        ax = ax + dt_s * avx
        ay = ay + dt_s * avy
        dth_a = dt_s * ava
        cd_a, sd_a = np.cos(dth_a), np.sin(dth_a)
        sa_n = sa * cd_a + ca * sd_a
        ca_n = ca * cd_a - sa * sd_a
        inv_a = 1.0 / np.sqrt(sa_n * sa_n + ca_n * ca_n + 1e-12)
        sa, ca = sa_n * inv_a, ca_n * inv_a

        bx = bx + dt_s * bvx
        by = by + dt_s * bvy
        dth_b = dt_s * bva
        cd_b, sd_b = np.cos(dth_b), np.sin(dth_b)
        sb_n = sb * cd_b + cb * sd_b
        cb_n = cb * cd_b - sb * sd_b
        inv_b = 1.0 / np.sqrt(sb_n * sb_n + cb_n * cb_n + 1e-12)
        sb, cb = sb_n * inv_b, cb_n * inv_b

    return np.stack([ax, ay, sa, ca, avx, avy, ava, bx, by, sb, cb, bvx, bvy, bva], axis=-1)


def predict_opp_action_batch(
    s: np.ndarray,
    aim_xy: np.ndarray,
    opp_charge: float,
    opp_steer: float,
    ring_radius: float = ARENA_RADIUS,
) -> np.ndarray:
    """Smooth differentiable opponent motor model used during planning rollouts.

    ``aim_xy`` is the (optionally lagged) target XY ``(K, 2)`` the opponent steers toward.
    """
    bx, by, sb, cb = s[:, 7], s[:, 8], s[:, 9], s[:, 10]
    dx = aim_xy[:, 0] - bx
    dy = aim_xy[:, 1] - by
    dist = np.sqrt(dx * dx + dy * dy + 1e-4)
    cos_e = (cb * dx + sb * dy) / dist
    sin_e = (-sb * dx + cb * dy) / dist

    # Smooth proportional steering (turns harder when target is behind)
    turn_cmd = opp_steer * np.tanh(1.6 * sin_e * (1.35 - 0.35 * cos_e))

    # Smooth forward charge when facing target, reduced when near arena edge facing outward
    align_gate = _sigmoid_np(5.0 * (cos_e - 0.25))
    rb = np.sqrt(bx * bx + by * by + 1e-4)
    outward = (bx * cb + by * sb) / rb
    edge_brake = _sigmoid_np(18.0 * (ring_radius - 0.13 - rb))
    safe_gate = edge_brake + (1.0 - edge_brake) * _sigmoid_np(-4.0 * outward)
    fwd_cmd = opp_charge * align_gate * safe_gate

    u_l = np.clip(fwd_cmd - turn_cmd, -1.0, 1.0)
    u_r = np.clip(fwd_cmd + turn_cmd, -1.0, 1.0)
    return np.stack([u_l, u_r], axis=-1)


# ======================================================================
# SysID data collection & fitting against real MuJoCo JetBotSumoEnv
# ======================================================================

def collect_sysid_rollouts(
    n_episodes: int = 80,
    steps_per_ep: int = 36,
    seed: int = 42,
    randomize: bool = False,
) -> dict[str, np.ndarray]:
    """Collect rich contact + free-drive 14D state/action trajectories from MuJoCo.

    Returns dict with keys ``states`` ``(E, T+1, 14)``, ``actions_a`` ``(E, T, 2)``,
    ``actions_b`` ``(E, T, 2)`` where actions are the commanded motor duties.
    """
    from sumosim.env import JetBotSumoEnv
    from sumosim.opponents import ScriptedSumoOpponent

    env = JetBotSumoEnv(
        img_width=32,
        img_height=24,
        opponent_mode="stationary",
        randomize=randomize,
        camera_effects=False,
        max_steps=steps_per_ep + 5,
    )
    rng = np.random.default_rng(seed)
    scripted = ScriptedSumoOpponent(strength=0.85, vary_style=True)

    states = np.zeros((n_episodes, steps_per_ep + 1, STATE_DIM), dtype=np.float32)
    act_a = np.zeros((n_episodes, steps_per_ep, 2), dtype=np.float32)
    act_b = np.zeros((n_episodes, steps_per_ep, 2), dtype=np.float32)
    valid = np.zeros((n_episodes, steps_per_ep), dtype=np.float32)

    try:
        for ep in range(n_episodes):
            # Mix close-contact head-on/flank bouts (65%) and free-motion maneuvers (35%)
            mode = ep % 4
            if mode == 0:
                # Close head-on / angled ramming
                ang = rng.uniform(0.0, 2.0 * math.pi)
                d = rng.uniform(0.14, 0.28)
                ca, sa = math.cos(ang), math.sin(ang)
                ax, ay = -d * ca, -d * sa
                bx, by = d * ca, d * sa
                ya = ang + rng.uniform(-0.35, 0.35)
                yb = ang + math.pi + rng.uniform(-0.8, 0.8)
            elif mode == 1:
                # Flank / T-bone contact
                ang = rng.uniform(0.0, 2.0 * math.pi)
                d = rng.uniform(0.14, 0.26)
                ca, sa = math.cos(ang), math.sin(ang)
                ax, ay = -d * ca, -d * sa
                bx, by = d * ca, d * sa
                ya = ang + rng.uniform(-0.25, 0.25)
                yb = ang + math.pi * 0.5 * rng.choice([-1.0, 1.0]) + rng.uniform(-0.4, 0.4)
            else:
                # Arbitrary arena placement
                ax, ay = rng.uniform(-0.42, 0.42, size=2)
                bx, by = rng.uniform(-0.42, 0.42, size=2)
                if math.hypot(bx - ax, by - ay) < 0.24:
                    bx, by = -ax, -ay
                ya, yb = rng.uniform(-math.pi, math.pi, size=2)

            _, info = env.reset(seed=seed + ep, options={"start": ((ax, ay, ya), (bx, by, yb))})
            scripted.reset(rng)
            states[ep, 0] = info["wsp_state"]

            ua = np.zeros(2, dtype=np.float32)
            ub = np.zeros(2, dtype=np.float32)
            for t in range(steps_per_ep):
                if mode in (0, 1):
                    # Drive aggressively into contact with varied steering
                    sa_st = env._get_bot_state(env._bot_a_body_id)
                    sb_st = env._get_bot_state(env._bot_b_body_id)
                    to_b = math.atan2(sb_st.pos[1] - sa_st.pos[1], sb_st.pos[0] - sa_st.pos[0])
                    err = (to_b - sa_st.yaw + math.pi) % (2.0 * math.pi) - math.pi
                    turn = float(np.clip(1.2 * err, -0.8, 0.8))
                    ua = np.clip(np.array([0.9 - turn, 0.9 + turn]) + rng.normal(0.0, 0.15, 2), -1.0, 1.0).astype(np.float32)
                    if ep % 3 == 0:
                        ub = np.zeros(2, dtype=np.float32)
                    else:
                        ub = scripted.act(None, sb_st, sa_st, env.ring_radius)
                else:
                    if t % 4 == 0:
                        ua = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                        ub = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                    else:
                        ua = np.clip(0.75 * ua + 0.25 * rng.uniform(-1.0, 1.0, size=2), -1.0, 1.0).astype(np.float32)
                        ub = np.clip(0.75 * ub + 0.25 * rng.uniform(-1.0, 1.0, size=2), -1.0, 1.0).astype(np.float32)

                _, _, term, trunc, info = env.step_both(ua, ub)
                act_a[ep, t] = ua
                act_b[ep, t] = ub
                states[ep, t + 1] = info["wsp_state"]
                valid[ep, t] = 1.0
                if term or trunc:
                    break
    finally:
        env.close()

    return {"states": states, "actions_a": act_a, "actions_b": act_b, "valid": valid}


def fit_sysid(
    data: dict[str, np.ndarray],
    iters: int = 350,
    lr: float = 0.025,
    rollout_len: int = 12,
    latency_steps: float = 1.6,
    verbose: bool = True,
) -> tuple[WmParams, dict[str, float]]:
    """Fit ``SumoWorldModel`` scalars via multi-step rollout backpropagation in PyTorch."""
    wm = SumoWorldModel(WmParams(latency_steps=latency_steps))
    # Scale Adam LR by each physical scalar's range (x_off ~0.04 vs k_pen ~1200)
    param_groups = [
        {"params": [getattr(wm, name)], "lr": lr * (hi - lo)}
        for name, (lo, hi) in PARAM_BOUNDS.items()
    ]
    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    states_np = data["states"]
    ua_np = data["actions_a"]
    ub_np = data["actions_b"]
    valid_np = data["valid"]

    # Build delayed effective motor actions matching nominal latency_steps
    E, T, _ = ua_np.shape
    ua_pad = np.concatenate([np.zeros((E, 2, 2), dtype=np.float32), ua_np], axis=1)
    ub_pad = np.concatenate([np.zeros((E, 2, 2), dtype=np.float32), ub_np], axis=1)
    alpha = float(np.clip(2.0 - latency_steps, 0.0, 1.0))
    ua_eff = alpha * ua_pad[:, 1 : T + 1] + (1.0 - alpha) * ua_pad[:, 0:T]
    ub_eff = alpha * ub_pad[:, 1 : T + 1] + (1.0 - alpha) * ub_pad[:, 0:T]

    # Slice overlapping windows of length H = rollout_len (starting at t >= 2 so latency buffer is exact)
    H = min(int(rollout_len), T - 2)
    win_s, win_ua, win_ub = [], [], []
    for e in range(E):
        for t0 in range(2, T - H + 1, 2):
            if valid_np[e, t0 : t0 + H].min() > 0.5:
                win_s.append(states_np[e, t0 : t0 + H + 1])
                win_ua.append(ua_eff[e, t0 : t0 + H])
                win_ub.append(ub_eff[e, t0 : t0 + H])

    S_all = torch.from_numpy(np.asarray(win_s, dtype=np.float32))  # (N, H+1, 14)
    UA_all = torch.from_numpy(np.asarray(win_ua, dtype=np.float32))
    UB_all = torch.from_numpy(np.asarray(win_ub, dtype=np.float32))

    # Train/val split (85/15)
    n_tot = len(S_all)
    n_val = max(1, int(0.15 * n_tot))
    n_tr = n_tot - n_val
    S_tr, UA_tr, UB_tr = S_all[:n_tr], UA_all[:n_tr], UB_all[:n_tr]
    S_va, UA_va, UB_va = S_all[n_tr:], UA_all[n_tr:], UB_all[n_tr:]

    weights = torch.tensor(
        [10.0, 10.0, 3.0, 3.0, 1.5, 1.5, 0.25, 10.0, 10.0, 3.0, 3.0, 1.5, 1.5, 0.25],
        dtype=torch.float32,
    )

    for it in range(iters):
        opt.zero_grad()
        s = S_tr[:, 0]
        loss = torch.zeros((), dtype=torch.float32)
        for k in range(H):
            s = wm.step(s, UA_tr[:, k], UB_tr[:, k])
            err = (s - S_tr[:, k + 1]) * weights
            loss = loss + (err * err).mean()
        loss = loss / H
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 25.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for name, (lo, hi) in PARAM_BOUNDS.items():
                getattr(wm, name).clamp_(lo, hi)
        if verbose and (it == 0 or (it + 1) % 70 == 0 or it == iters - 1):
            print(f"  SysID iter {it + 1:3d}/{iters}: train_loss={loss.item():.5f}")

    # Validation metrics: 1-step & H-step position MAE (cm) and yaw MAE (deg)
    with torch.no_grad():
        s = S_va[:, 0]
        pos1_mae = 0.0
        for k in range(H):
            s = wm.step(s, UA_va[:, k], UB_va[:, k])
            if k == 0:
                da = torch.hypot(s[:, 0] - S_va[:, 1, 0], s[:, 1] - S_va[:, 1, 1])
                db = torch.hypot(s[:, 7] - S_va[:, 1, 7], s[:, 8] - S_va[:, 1, 8])
                pos1_mae = float(0.5 * (da.mean() + db.mean()) * 100.0)
        da_h = torch.hypot(s[:, 0] - S_va[:, H, 0], s[:, 1] - S_va[:, H, 1])
        db_h = torch.hypot(s[:, 7] - S_va[:, H, 7], s[:, 8] - S_va[:, H, 8])
        posh_mae = float(0.5 * (da_h.mean() + db_h.mean()) * 100.0)
        ya_pred = torch.atan2(s[:, 2], s[:, 3])
        ya_true = torch.atan2(S_va[:, H, 2], S_va[:, H, 3])
        dy_a = torch.abs((ya_pred - ya_true + math.pi) % (2.0 * math.pi) - math.pi)
        yawh_mae = float(torch.rad2deg(dy_a).mean())

    params = wm.to_params()
    metrics = {
        "n_windows": float(n_tot),
        "pos_1step_mae_cm": pos1_mae,
        f"pos_{H}step_mae_cm": posh_mae,
        f"yaw_{H}step_mae_deg": yawh_mae,
    }
    if verbose:
        print(
            f"SysID val ({n_val} windows): 1-step pos MAE={pos1_mae:.2f} cm | "
            f"{H}-step ({H * DT_STEP:.2f}s) pos MAE={posh_mae:.2f} cm, yaw MAE={yawh_mae:.1f} deg"
        )
    return params, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the 16-parameter L4-box Sumo World Model via SysID.")
    parser.add_argument("--episodes", type=int, default=80, help="MuJoCo episodes to collect")
    parser.add_argument("--steps", type=int, default=36, help="Control steps per episode")
    parser.add_argument("--iters", type=int, default=350, help="SysID Adam optimization steps")
    parser.add_argument("--rollout-len", type=int, default=12, help="Multi-step rollout horizon for fitting")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default=str(DEFAULT_WM_PATH), help="Output JSON path for WmParams")
    args = parser.parse_args()

    print(f"Collecting {args.episodes} MuJoCo rollouts ({args.steps} steps each)...")
    data = collect_sysid_rollouts(n_episodes=args.episodes, steps_per_ep=args.steps, seed=args.seed)
    print("Fitting 16-parameter L4-box SumoWorldModel...")
    params, metrics = fit_sysid(data, iters=args.iters, rollout_len=args.rollout_len)
    params.save(args.out)
    print(f"Saved fitted WmParams to {args.out}")
    print(json.dumps({"params": params.to_dict(), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
