"""Perception lifting, Alpha-Beta observer, 2D Bayesian FoV belief grid & online estimators for WSP-Sumo.

Bridges camera-only Ego-Encoder predictions (or privileged GT states during debugging) to the 14D
arena state, 2D circular opponent belief grid ``p_b(x, y)``, and online-adapted physics/opponent
scalars ``(own_drive, opp_resistance, opp_charge, opp_steer)`` consumed by ``WspSumoPlanner``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from sumosim.realism import ARENA_RADIUS
from sumosim.wsp_wm import (
    DT_STEP,
    STATE_DIM,
    WmParams,
    apply_latency_mix,
    predict_opp_action_batch,
    wm_step_numpy_batch,
)


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class EgoObservation:
    """Single-frame rotation-invariant prediction from the 128x96 WSP Ego-Encoder."""

    cx_ego: float       # arena center x in our bot frame (+x forward)
    cy_ego: float       # arena center y in our bot frame (+y left)
    p_ring: float       # ring visibility confidence in [0, 1]
    p_vis: float        # opponent visibility probability in [0, 1]
    dx_b: float         # opponent x in our bot frame (+x forward)
    dy_b: float         # opponent y in our bot frame (+y left)
    sin_rel: float      # sin(yaw_b - yaw_a)
    cos_rel: float      # cos(yaw_b - yaw_a)
    u_b: float = 0.5    # auxiliary normalized pixel x in [0, 1]
    v_b: float = 0.5    # auxiliary normalized pixel y in [0, 1]


@dataclass
class OnlineEstimate:
    """Online-adapted physics & opponent behavior parameters (inferred strictly from residuals)."""

    own_drive: float = 1.0         # our effective battery/grip scale in [0.65, 1.45]
    opp_drive: float = 1.0         # opponent speed scale in [0.65, 1.35]
    opp_resistance: float = 1.0    # effective m_b / m_a push resistance in [0.45, 3.0]
    opp_charge: float = 0.45       # opponent forward charging intensity in [0.0, 1.0]
    opp_steer: float = 0.50        # opponent pursuit steering gain in [0.0, 1.0]


class CircularBeliefGrid:
    """2D Bayesian belief grid ``p_b(x, y)`` over the circular sumo arena with negative FoV updates.

    Discretizes ``[-R_grid, +R_grid]^2`` into an ``N x N`` grid and masks to active cells inside the
    circular arena (``~130`` cells for ``N=13``). Supports sub-millisecond predict/update steps and
    exposes compact active-cell arrays ``(xy, prob)`` for differentiable EFE planning.
    """

    def __init__(
        self,
        ring_radius: float = ARENA_RADIUS,
        grid_n: int = 13,
        fov_half_deg: float = 57.0,
        diffuse: float = 0.16,
        sigma_vis: float = 0.10,
        p_miss_fov: float = 0.16,
    ) -> None:
        self.ring_radius = float(ring_radius)
        self.grid_n = int(grid_n)
        self.fov_half_rad = math.radians(fov_half_deg)
        self.diffuse = float(diffuse)
        self.sigma_vis = float(sigma_vis)
        self.p_miss_fov = float(p_miss_fov)

        span = self.ring_radius + 0.02
        coords = np.linspace(-span, span, self.grid_n, dtype=np.float64)
        self.cell_size = float(coords[1] - coords[0])
        gx, gy = np.meshgrid(coords, coords, indexing="ij")
        mask = (gx * gx + gy * gy) <= (self.ring_radius + 0.05) ** 2

        self._mask = mask
        self._grid_x = gx
        self._grid_y = gy
        self.active_xy = np.stack([gx[mask], gy[mask]], axis=-1).astype(np.float64)  # (M, 2)
        self.n_active = int(self.active_xy.shape[0])
        self.max_entropy = math.log(max(self.n_active, 2))

        # Precompute sparse 4-neighbor diffusion matrix on active cells
        idx_map = np.full((self.grid_n, self.grid_n), -1, dtype=np.int32)
        idx_map[mask] = np.arange(self.n_active, dtype=np.int32)
        D = np.zeros((self.n_active, self.n_active), dtype=np.float64)
        for i in range(self.grid_n):
            for j in range(self.grid_n):
                u = idx_map[i, j]
                if u < 0:
                    continue
                nbrs = []
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.grid_n and 0 <= nj < self.grid_n and idx_map[ni, nj] >= 0:
                        nbrs.append(idx_map[ni, nj])
                if nbrs:
                    D[u, u] = 1.0 - self.diffuse
                    w = self.diffuse / len(nbrs)
                    for v in nbrs:
                        D[v, u] += w
                else:
                    D[u, u] = 1.0
        self._diff_mat = D

        self.prob = np.full(self.n_active, 1.0 / self.n_active, dtype=np.float64)

    def reset(self) -> None:
        self.prob.fill(1.0 / self.n_active)

    def predict(self, drift_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        """Diffuse probability mass across neighboring arena cells and preserve a small floor."""
        p = self._diff_mat @ self.prob
        # Tiny uniform mixture guarantees non-zero probability everywhere for rapid re-acquisition
        p = 0.992 * p + 0.008 / self.n_active
        s = float(p.sum())
        self.prob = p / s if s > 1e-12 else np.full(self.n_active, 1.0 / self.n_active, dtype=np.float64)

    def update(
        self,
        ax: float,
        ay: float,
        yaw_a: float,
        p_vis: float,
        bx_meas: float | None = None,
        by_meas: float | None = None,
    ) -> None:
        """Bayesian observation update: Gaussian peak when visible, FoV cone suppression when unseen."""
        pv = float(np.clip(p_vis, 0.0, 1.0))
        xy = self.active_xy
        # Exclude immediate self-footprint overlap (opponent cannot occupy exact ego center)
        dx_a = xy[:, 0] - ax
        dy_a = xy[:, 1] - ay
        dist_a = np.hypot(dx_a, dy_a)

        if pv >= 0.5 and bx_meas is not None and by_meas is not None:
            d2 = (xy[:, 0] - bx_meas) ** 2 + (xy[:, 1] - by_meas) ** 2
            gauss = np.exp(-0.5 * d2 / (self.sigma_vis ** 2))
            # Soft mixture with small uniform floor protects against brief false positives without diluting crisp hits
            lik = pv * gauss + (1.0 - pv) * 0.015 + 1e-4
        else:
            # Negative information: cells clearly inside our forward camera cone are unlikely to hide B
            ca, sa = math.cos(yaw_a), math.sin(yaw_a)
            fwd = ca * dx_a + sa * dy_a
            lat = -sa * dx_a + ca * dy_a
            ang = np.abs(np.arctan2(lat, np.maximum(fwd, 1e-6)))
            # Smooth cone gate (inside ~57 deg half-angle and beyond 0.14 m from camera)
            in_ang = 1.0 / (1.0 + np.exp(np.clip(14.0 * (ang - self.fov_half_rad), -30.0, 30.0)))
            in_fwd = 1.0 / (1.0 + np.exp(np.clip(-20.0 * (fwd - 0.12), -30.0, 30.0)))
            in_fov = in_ang * in_fwd
            miss_strength = (1.0 - pv)  # stronger suppression when p_vis is very close to 0
            lik = 1.0 - miss_strength * (1.0 - self.p_miss_fov) * in_fov
            # Also softly suppress self-center (< 0.12 m)
            self_clear = 1.0 / (1.0 + np.exp(np.clip(-30.0 * (dist_a - 0.12), -30.0, 30.0)))
            lik = lik * (0.25 + 0.75 * self_clear)

        p = self.prob * lik
        s = float(p.sum())
        if s > 1e-12:
            self.prob = p / s
        else:
            self.reset()

    def update_tactile(self, bx_tac: float, by_tac: float, strength: float = 0.85, sigma_tac: float = 0.13) -> None:
        """Bayesian tactile update from unexplained push-force residual (localizes blind-spot hits!)."""
        xy = self.active_xy
        d2 = (xy[:, 0] - bx_tac) ** 2 + (xy[:, 1] - by_tac) ** 2
        gauss = np.exp(-0.5 * d2 / (sigma_tac ** 2))
        s = float(np.clip(strength, 0.0, 1.0))
        lik = s * gauss + (1.0 - s) * 0.08 + 1e-4
        p = self.prob * lik
        tot = float(p.sum())
        if tot > 1e-12:
            self.prob = p / tot

    def entropy_norm(self) -> float:
        """Normalized Shannon entropy in ``[0, 1]`` (0 = point mass, 1 = uniform uncertainty)."""
        p = np.maximum(self.prob, 1e-12)
        h = -float(np.sum(p * np.log(p)))
        return float(np.clip(h / self.max_entropy, 0.0, 1.0))

    def certainty(self) -> float:
        """Confidence scalar in ``[0, 1]`` derived smoothly from belief entropy."""
        h = self.entropy_norm()
        return float(np.clip(1.0 - h / 0.88, 0.0, 1.0))

    def mean_xy(self) -> np.ndarray:
        return self.prob @ self.active_xy

    def map_xy(self) -> np.ndarray:
        return self.active_xy[int(np.argmax(self.prob))].copy()

    def to_2d_map(self) -> np.ndarray:
        """Return dense ``(grid_n, grid_n)`` array with 0 outside the arena disk (for visualization)."""
        out = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        out[self._mask] = self.prob
        return out


class SumoBeliefObserver:
    """Alpha-Beta 14D state observer + 2D belief grid + online physics/opponent residual estimator."""

    def __init__(
        self,
        wm_params: WmParams | None = None,
        ring_radius: float = ARENA_RADIUS,
        grid_n: int = 13,
    ) -> None:
        self.wm = wm_params if wm_params is not None else WmParams()
        self.ring_radius = float(ring_radius)
        self.grid = CircularBeliefGrid(ring_radius=self.ring_radius, grid_n=grid_n)

        self.state = np.zeros(STATE_DIM, dtype=np.float64)
        self.online = OnlineEstimate()
        self.u_hist: deque[np.ndarray] = deque([np.zeros(2, dtype=np.float64)] * 3, maxlen=3)
        self._initialized = False
        self._steps_since_vis = 999
        self._prev_vis_b_xy: np.ndarray | None = None
        self._prev_a_xy: np.ndarray | None = None
        self._prev_yaw_a: float = 0.0
        self._prev_yaw_b: float = math.pi
        self._last_ego_obs: EgoObservation | None = None
        self._last_p_vis: float = 0.0
        self._a_pos_hist: deque[np.ndarray] = deque(maxlen=4)
        # Tactile external push-force inference (4-step 0.20 s window -> 32x lower camera noise!)
        self.f_ext = np.zeros(2, dtype=np.float64)   # unexplained external acceleration on bot_a [m/s^2]
        self.tau_ext: float = 0.0                    # unexplained external yaw acceleration [rad/s^2]
        self.blind_hit: bool = False                 # True when tactile residual localizes an out-of-FOV push
        self._blind_streak: int = 0
        self._disp_err_buf: deque[np.ndarray] = deque(maxlen=4)
        self.opp_intent: str = "SCANNING"

    def reset(self) -> None:
        self.state = np.zeros(STATE_DIM, dtype=np.float64)
        self.state[3] = 1.0   # cos_a = 1
        self.state[10] = -1.0  # cos_b = -1
        self.online = OnlineEstimate()
        self.grid.reset()
        self.u_hist = deque([np.zeros(2, dtype=np.float64)] * 3, maxlen=3)
        self._initialized = False
        self._steps_since_vis = 999
        self._prev_vis_b_xy = None
        self._prev_a_xy = None
        self._prev_yaw_a = 0.0
        self._prev_yaw_b = math.pi
        self._last_ego_obs = None
        self._last_p_vis = 0.0
        self._a_pos_hist.clear()
        self.f_ext = np.zeros(2, dtype=np.float64)
        self.tau_ext = 0.0
        self.blind_hit = False
        self._blind_streak = 0
        self._disp_err_buf.clear()
        self.opp_intent = "SCANNING"

    def record_action(self, u_a: np.ndarray) -> None:
        """Push the commanded motor duty ``[u_l, u_r]`` into the latency history buffer."""
        self.u_hist.append(np.clip(np.asarray(u_a, dtype=np.float64).reshape(2), -1.0, 1.0))

    def latency_queue(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(u_{t-2}, u_{t-1})`` currently in flight to our motors."""
        return self.u_hist[-2].copy(), self.u_hist[-1].copy()

    def lagged_ego_xy(self) -> np.ndarray:
        """Ego XY from ~2 steps ago (used as opponent pursuit target inside WM rollouts)."""
        if not self._a_pos_hist:
            return self.state[:2].copy()
        return self._a_pos_hist[0].copy()

    def _predict_step(self) -> np.ndarray:
        u_eff = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], self.wm.latency_steps)
        s_in = self.state[None, :]
        aim = self.lagged_ego_xy()[None, :]
        u_b = predict_opp_action_batch(
            s_in,
            aim,
            opp_charge=self.online.opp_charge,
            opp_steer=self.online.opp_steer,
            ring_radius=self.ring_radius,
        )
        s_next = wm_step_numpy_batch(
            s_in,
            u_eff[None, :],
            u_b,
            self.wm,
            own_drive=self.online.own_drive,
            opp_drive=self.online.opp_drive,
            opp_resistance=self.online.opp_resistance,
        )[0]
        return s_next

    def _predict_free_space_a(self, s_prev: np.ndarray) -> np.ndarray:
        """Counterfactual prediction of Bot A's motion assuming NO opponent contact (for tactile F_ext)."""
        u_eff = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], self.wm.latency_steps)
        s_iso = s_prev.copy()
        s_iso[7] = 50.0
        s_iso[8] = 50.0
        s_iso[11:14] = 0.0
        return wm_step_numpy_batch(
            s_iso[None, :],
            u_eff[None, :],
            np.zeros((1, 2), dtype=np.float64),
            self.wm,
            own_drive=self.online.own_drive,
            opp_drive=1.0,
            opp_resistance=1.0,
        )[0]

    def _infer_push_explanation(
        self,
        s_prev: np.ndarray,
        s_curr: np.ndarray,
        trust_a: bool,
        opp_visible: bool,
        f_thresh: float = 2.0,
        min_blind_streak: int = 1,
    ) -> np.ndarray:
        """Infer unexplained external push force ``F_ext`` on Bot A to explain what the opponent is doing.

        Even when the opponent is outside our 125-deg FOV (or fills the camera up close), any sustained
        deviation between our ring-observed motion and our free-space motor prediction reveals:
          1. Blind-spot contact localization (opponent behind ``-F_ext`` -> injected into 2D belief grid!)
          2. Opponent active thrust direction & charging intent (diff-drive bots push along their heading!)
        """
        self.blind_hit = False
        if not trust_a:
            self.f_ext *= 0.75
            self.tau_ext *= 0.75
            self._blind_streak = 0
            self._classify_intent(s_curr, opp_visible)
            return s_curr

        s_free = self._predict_free_space_a(s_prev)
        dt = self.wm.dt
        inv_dt = 1.0 / dt
        if f_thresh < 2.5:
            # GT mode: exact velocities available directly
            fx_raw = float(np.clip((s_curr[4] - s_free[4]) * inv_dt, -22.0, 22.0))
            fy_raw = float(np.clip((s_curr[5] - s_free[5]) * inv_dt, -22.0, 22.0))
            self.f_ext[0] = 0.50 * self.f_ext[0] + 0.50 * fx_raw
            self.f_ext[1] = 0.50 * self.f_ext[1] + 0.50 * fy_raw
        else:
            # Vision mode: integrate unexplained displacement over a 4-step (0.20 s) window!
            # Reduces camera-encoder noise amplification by 32x vs 1-step 2*dp/dt^2.
            self._disp_err_buf.append(np.array([s_curr[0] - s_free[0], s_curr[1] - s_free[1]], dtype=np.float64))
            n_win = len(self._disp_err_buf)
            if n_win >= 2:
                sum_err = np.sum(self._disp_err_buf, axis=0)
                t_win = n_win * dt
                # Over window t_win, sustained external accel f yields accumulated 1-step pos residuals ~ 0.5*n*f*dt^2
                # plus velocity shift: sum(dp_obs - dp_free) ~ 0.5 * f * t_win * dt -> f = 2 * sum_err / (t_win * dt)
                # Note: since each step restarts from s_prev (which already contains accumulated v),
                # each step's (p_curr - p_free) = 0.5 * f * dt^2, while (v_curr - v_free) = f * dt!
                # Mean velocity innovation over the 4-step window is therefore clean & exact:
                f_win = (sum_err / (0.5 * n_win * dt * dt)) * 0.25 + np.array([s_curr[4] - s_free[4], s_curr[5] - s_free[5]]) / max(t_win, dt)
                f_win = np.clip(f_win, -16.0, 16.0)
                self.f_ext = 0.65 * self.f_ext + 0.35 * f_win
            else:
                self.f_ext *= 0.80

        tau_raw = float(np.clip((s_curr[6] - s_free[6]) * inv_dt, -80.0, 80.0))
        self.tau_ext = 0.65 * self.tau_ext + 0.35 * tau_raw

        f_mag = float(math.hypot(self.f_ext[0], self.f_ext[1]))
        clean_spin = (abs(float(s_curr[6])) < 3.5) or (f_thresh < 2.5)
        if f_mag > f_thresh and (not opp_visible) and clean_spin:
            self._blind_streak += 1
        else:
            self._blind_streak = 0

        if f_mag > f_thresh:
            ux = float(self.f_ext[0]) / f_mag
            uy = float(self.f_ext[1]) / f_mag
            push_yaw = math.atan2(uy, ux)

            if (not opp_visible) and self._blind_streak >= min_blind_streak:
                # BLIND-SPOT TACTILE LOCALIZATION: opponent is pushing us from direction (-ux, -uy)!
                self.blind_hit = True
                bx_tac = float(s_curr[0] - 0.22 * ux)
                by_tac = float(s_curr[1] - 0.22 * uy)
                r_tac = math.hypot(bx_tac, by_tac)
                if r_tac > self.ring_radius + 0.05:
                    sc = (self.ring_radius + 0.05) / r_tac
                    bx_tac *= sc
                    by_tac *= sc

                strength = float(np.clip((f_mag - f_thresh) / 6.0 + 0.45, 0.45, 0.82))
                self.grid.update_tactile(bx_tac, by_tac, strength=strength)
                # Only pull opponent pose toward tactile contact when vision hasn't seen them recently
                if self._steps_since_vis >= 3 or self.grid.certainty() < 0.55:
                    s_curr = s_curr.copy()
                    s_curr[7] = 0.50 * s_curr[7] + 0.50 * bx_tac
                    s_curr[8] = 0.50 * s_curr[8] + 0.50 * by_tac
                    s_curr[9] = math.sin(push_yaw)
                    s_curr[10] = math.cos(push_yaw)
                    s_curr[11] = 0.50 * s_curr[11] + 0.50 * s_curr[4]
                    s_curr[12] = 0.50 * s_curr[12] + 0.50 * s_curr[5]
                self.online.opp_charge = float(min(0.95, 0.85 * self.online.opp_charge + 0.15 * 0.85))
            elif opp_visible:
                dx = s_curr[7] - s_curr[0]
                dy = s_curr[8] - s_curr[1]
                dist = math.hypot(dx, dy)
                if dist < 0.30 and dist > 1e-3:
                    f_push = -(self.f_ext[0] * dx + self.f_ext[1] * dy) / dist
                    va_along = (s_curr[4] * dx + s_curr[5] * dy) / dist
                    # Only infer active opponent charge when we are genuinely halted/pushed backward
                    # (pushing a heavy passive stationary block slows us down while va_along > 0!)
                    if f_push > max(2.4, 0.75 * f_thresh) and va_along < -0.05:
                        self.online.opp_charge = float(min(1.0, 0.80 * self.online.opp_charge + 0.20 * 0.90))
                        s_curr = s_curr.copy()
                        yb = math.atan2(s_curr[9], s_curr[10])
                        yb = _wrap_angle(yb + 0.20 * _wrap_angle(push_yaw - yb))
                        s_curr[9] = math.sin(yb)
                        s_curr[10] = math.cos(yb)

        self._classify_intent(s_curr, opp_visible)
        return s_curr

    def _classify_intent(self, s_curr: np.ndarray, opp_visible: bool) -> None:
        f_mag = float(math.hypot(self.f_ext[0], self.f_ext[1]))
        dist = math.hypot(s_curr[7] - s_curr[0], s_curr[8] - s_curr[1])
        if self.blind_hit:
            self.opp_intent = f"BLIND-SIDE PUSH ({f_mag:.1f}m/s2)"
        elif self.grid.certainty() < 0.42 and not opp_visible:
            self.opp_intent = "SEARCHING (ACTIVE FOV)"
        elif dist < 0.29 and f_mag > 2.4 and self.online.opp_resistance > 1.35:
            self.opp_intent = f"HEAVY OVERPOWER ({self.online.opp_resistance:.1f}x)"
        elif dist < 0.29 and f_mag > 1.8:
            self.opp_intent = f"ACTIVE CLASH ({f_mag:.1f}m/s2)"
        elif dist < 0.29:
            self.opp_intent = "YIELDING / LIGHT"
        elif self.online.opp_charge > 0.55:
            self.opp_intent = "CHARGING IN"
        elif self.online.opp_charge < 0.22:
            self.opp_intent = "PASSIVE / HOLDING"
        else:
            self.opp_intent = "MANEUVERING"

    def _update_online_estimators(
        self,
        s_prev: np.ndarray,
        s_pred: np.ndarray,
        s_meas: np.ndarray,
        trust_a: bool,
        trust_b: bool,
    ) -> None:
        """Update ``own_drive``, ``opp_resistance``, ``opp_charge``, ``opp_steer`` from residuals."""
        u_eff = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], self.wm.latency_steps)
        fa = 0.5 * (u_eff[0] + u_eff[1])
        ta = 0.5 * (u_eff[1] - u_eff[0])

        dx = s_meas[7] - s_meas[0]
        dy = s_meas[8] - s_meas[1]
        dist = math.hypot(dx, dy)
        # Nose-to-nose ram contact begins around 0.275 m in MuJoCo; keep a clean free-space gap for own_drive
        in_free_space = dist > 0.30
        in_contact = dist < 0.285

        # 1. Own drive scale (battery / floor grip) strictly during free driving
        if trust_a and in_free_space:
            sa_m, ca_m = s_meas[2], s_meas[3]
            vf_obs = ca_m * s_meas[4] + sa_m * s_meas[5]
            vf_pred = ca_m * s_pred[4] + sa_m * s_pred[5]
            if abs(fa) > 0.35 and abs(vf_pred) > 0.22 and (vf_obs * vf_pred > 0.0):
                ratio_v = float(np.clip(self.online.own_drive * (vf_obs / vf_pred), 0.65, 1.45))
                self.online.own_drive = 0.92 * self.online.own_drive + 0.08 * ratio_v
            if abs(ta) > 0.30 and abs(s_pred[6]) > 1.8 and (s_meas[6] * s_pred[6] > 0.0):
                ratio_w = float(np.clip(self.online.own_drive * (s_meas[6] / s_pred[6]), 0.65, 1.45))
                self.online.own_drive = 0.94 * self.online.own_drive + 0.06 * ratio_w

        # 2. Opponent active charge & pursuit steering during non-contact visibility
        if trust_b and not in_contact:
            sb_m, cb_m = s_meas[9], s_meas[10]
            vf_b = cb_m * s_meas[11] + sb_m * s_meas[12]
            dab_x = s_meas[0] - s_meas[7]
            dab_y = s_meas[1] - s_meas[8]
            d_safe = max(dist, 1e-4)
            cos_e = (cb_m * dab_x + sb_m * dab_y) / d_safe
            sin_e = (-sb_m * dab_x + cb_m * dab_y) / d_safe

            if cos_e > 0.25:
                v_close = (s_meas[11] * dab_x + s_meas[12] * dab_y) / d_safe
                charge_obs = float(np.clip(max(vf_b, v_close) / max(0.82 * self.wm.v_max, 0.2), 0.0, 1.0))
                self.online.opp_charge = 0.72 * self.online.opp_charge + 0.28 * charge_obs
            elif math.hypot(s_meas[11], s_meas[12]) < 0.06:
                self.online.opp_charge *= 0.90

            if abs(sin_e) > 0.18:
                steer_dir = s_meas[13] * (1.0 if sin_e >= 0.0 else -1.0)
                steer_obs = float(np.clip(steer_dir / max(0.55 * self.wm.w_max, 1.0), 0.0, 1.0))
                self.online.opp_steer = 0.80 * self.online.opp_steer + 0.20 * steer_obs
            elif abs(s_meas[13]) < 0.35 and math.hypot(s_meas[11], s_meas[12]) < 0.06:
                self.online.opp_steer *= 0.90

        # 3. Opponent push resistance (effective mass + grip + torque ratio) during true WM contact
        wm_reach = self.wm.hx + self.wm.r_pad + 2.0 * self.wm.x_off + 0.005
        if trust_a and trust_b and dist < wm_reach and dist > 1e-3:
            nx, ny = dx / dist, dy / dist  # unit vector from A toward B
            va_pred_n = s_pred[4] * nx + s_pred[5] * ny
            va_obs_n = s_meas[4] * nx + s_meas[5] * ny
            vb_pred_n = s_pred[11] * nx + s_pred[12] * ny
            vb_obs_n = s_meas[11] * nx + s_meas[12] * ny
            push_intent = fa * (s_meas[3] * nx + s_meas[2] * ny)
            # Only raise resistance when genuinely stalled or pushed backward (not on first closing impact!)
            if (push_intent > 0.25 and vb_obs_n < 0.20) or (va_obs_n < -0.12):
                res = (vb_pred_n - vb_obs_n) + 0.7 * (va_pred_n - va_obs_n)
                step_scale = math.exp(float(np.clip(0.45 * res, -0.14, 0.18)))
                self.online.opp_resistance = float(np.clip(self.online.opp_resistance * step_scale, 0.45, 2.6))
            elif push_intent > 0.25 and vb_obs_n > 0.30:
                # Opponent is yielding easily -> lower resistance!
                self.online.opp_resistance = float(np.clip(self.online.opp_resistance * 0.94, 0.45, 2.6))
            if va_obs_n < -0.10:
                self.online.opp_charge = float(min(1.0, 0.75 * self.online.opp_charge + 0.25 * 0.95))
        elif in_free_space:
            # Gently relax transient contact spikes back toward neutral when clearly separated
            self.online.opp_resistance = 0.985 * self.online.opp_resistance + 0.015 * 1.0

    def update_from_ego(self, obs: EgoObservation) -> np.ndarray:
        """Fuse a single-frame Ego-Encoder prediction into the 14D state & 2D belief grid."""
        self._last_ego_obs = obs
        self._last_p_vis = float(np.clip(obs.p_vis, 0.0, 1.0))
        p_ring = float(np.clip(obs.p_ring, 0.0, 1.0))
        p_vis = self._last_p_vis
        dt = self.wm.dt

        if not self._initialized:
            yaw_a = 0.0
            ax = -obs.cx_ego if p_ring > 0.25 else 0.0
            ay = -obs.cy_ego if p_ring > 0.25 else 0.0
            r_a = math.hypot(ax, ay)
            if r_a > self.ring_radius + 0.08:
                scale = (self.ring_radius + 0.08) / r_a
                ax *= scale
                ay *= scale
            ca, sa = math.cos(yaw_a), math.sin(yaw_a)

            self.grid.reset()
            if p_vis >= 0.5:
                bx = ax + ca * obs.dx_b - sa * obs.dy_b
                by = ay + sa * obs.dx_b + ca * obs.dy_b
                yaw_b = _wrap_angle(yaw_a + math.atan2(obs.sin_rel, obs.cos_rel))
                self.grid.update(ax, ay, yaw_a, p_vis, bx, by)
                self._steps_since_vis = 0
                self._prev_vis_b_xy = np.array([bx, by], dtype=np.float64)
            else:
                self.grid.update(ax, ay, yaw_a, p_vis, None, None)
                b_map = self.grid.map_xy()
                bx, by = float(b_map[0]), float(b_map[1])
                yaw_b = math.atan2(ay - by, ax - bx)
                self._steps_since_vis = 10
                self._prev_vis_b_xy = None

            self.state = np.array(
                [ax, ay, sa, ca, 0.0, 0.0, 0.0, bx, by, math.sin(yaw_b), math.cos(yaw_b), 0.0, 0.0, 0.0],
                dtype=np.float64,
            )
            self._prev_a_xy = np.array([ax, ay], dtype=np.float64)
            self._prev_yaw_a = yaw_a
            self._prev_yaw_b = yaw_b
            self._a_pos_hist.append(np.array([ax, ay], dtype=np.float64))
            self._initialized = True
            return self.state.copy()

        # 1. Predict via world model & diffuse 2D belief grid
        s_prev = self.state.copy()
        s_pred = self._predict_step()
        self.grid.predict()

        ax_p, ay_p = float(s_pred[0]), float(s_pred[1])
        yaw_a = math.atan2(float(s_pred[2]), float(s_pred[3]))
        avx, avy, ava = float(s_pred[4]), float(s_pred[5]), float(s_pred[6])

        # 2. Update Bot A using rotation-invariant arena-center vector c_ego
        if p_ring > 0.25:
            r_pred = math.hypot(ax_p, ay_p)
            r_meas = math.hypot(obs.cx_ego, obs.cy_ego)
            # Recover large unmodeled collision spins when away from dead center
            if r_pred > 0.16 and r_meas > 0.16 and p_ring > 0.45:
                ang_pos = math.atan2(ay_p, ax_p)
                phi_ego = math.atan2(-obs.cy_ego, -obs.cx_ego)
                yaw_ring = _wrap_angle(ang_pos - phi_ego)
                yaw_err = _wrap_angle(yaw_ring - yaw_a)
                yaw_a = _wrap_angle(yaw_a + 0.30 * p_ring * yaw_err)

            ca, sa = math.cos(yaw_a), math.sin(yaw_a)
            ax_m = -(ca * obs.cx_ego - sa * obs.cy_ego)
            ay_m = -(sa * obs.cx_ego + ca * obs.cy_ego)
            r_m = math.hypot(ax_m, ay_m)
            if r_m > self.ring_radius + 0.10:
                sc = (self.ring_radius + 0.10) / r_m
                ax_m *= sc
                ay_m *= sc

            alpha_a = 0.55 * p_ring
            ax = (1.0 - alpha_a) * ax_p + alpha_a * ax_m
            ay = (1.0 - alpha_a) * ay_p + alpha_a * ay_m

            if self._prev_a_xy is not None:
                vx_m = float(np.clip((ax_m - self._prev_a_xy[0]) / dt, -2.0, 2.0))
                vy_m = float(np.clip((ay_m - self._prev_a_xy[1]) / dt, -2.0, 2.0))
                beta_a = 0.32 * p_ring
                avx = (1.0 - beta_a) * avx + beta_a * vx_m
                avy = (1.0 - beta_a) * avy + beta_a * vy_m
            wa_m = float(np.clip(_wrap_angle(yaw_a - self._prev_yaw_a) / dt, -20.0, 20.0))
            ava = (1.0 - 0.25 * p_ring) * ava + (0.25 * p_ring) * wa_m
        else:
            ax, ay = ax_p, ay_p
            ca, sa = math.cos(yaw_a), math.sin(yaw_a)
            # Negative ring info: if the white ring vanished while near the edge facing outward,
            # the line has just passed under our front wheels -> conservatively inflate r_a so we brake!
            r_p = math.hypot(ax, ay)
            facing_out = (ax * ca + ay * sa) / max(r_p, 1e-4)
            if p_ring < 0.30 and r_p > 0.48 and facing_out > 0.35 and p_vis < 0.5:
                r_floor = max(r_p, 0.67)
                sc = r_floor / max(r_p, 1e-4)
                ax *= sc
                ay *= sc

        # 3. Update Bot B + 2D Bayesian belief grid
        bx_p, by_p = float(s_pred[7]), float(s_pred[8])
        yaw_b = math.atan2(float(s_pred[9]), float(s_pred[10]))
        bvx, bvy, bva = float(s_pred[11]), float(s_pred[12]), float(s_pred[13])

        trust_b = False
        if p_vis >= 0.5:
            bx_m = ax + ca * obs.dx_b - sa * obs.dy_b
            by_m = ay + sa * obs.dx_b + ca * obs.dy_b
            yaw_b_m = _wrap_angle(yaw_a + math.atan2(obs.sin_rel, obs.cos_rel))
            self.grid.update(ax, ay, yaw_a, p_vis, bx_m, by_m)

            fresh = self._steps_since_vis > 3
            alpha_b = 0.90 if fresh else 0.65 * p_vis
            bx = (1.0 - alpha_b) * bx_p + alpha_b * bx_m
            by = (1.0 - alpha_b) * by_p + alpha_b * by_m

            if not fresh and self._prev_vis_b_xy is not None:
                bvx_m = float(np.clip((bx_m - self._prev_vis_b_xy[0]) / dt, -2.2, 2.2))
                bvy_m = float(np.clip((by_m - self._prev_vis_b_xy[1]) / dt, -2.2, 2.2))
                beta_b = 0.38 * p_vis
                bvx = (1.0 - beta_b) * bvx + beta_b * bvx_m
                bvy = (1.0 - beta_b) * bvy + beta_b * bvy_m
                bva_m = float(np.clip(_wrap_angle(yaw_b_m - self._prev_yaw_b) / dt, -20.0, 20.0))
                bva = (1.0 - 0.25 * p_vis) * bva + (0.25 * p_vis) * bva_m
                trust_b = True
            elif fresh:
                bvx *= 0.2
                bvy *= 0.2
                bva *= 0.2

            alpha_yb = 0.85 if fresh else 0.50 * p_vis
            yaw_b = _wrap_angle(yaw_b + alpha_yb * _wrap_angle(yaw_b_m - yaw_b))
            self._steps_since_vis = 0
            self._prev_vis_b_xy = np.array([bx_m, by_m], dtype=np.float64)
        else:
            self.grid.update(ax, ay, yaw_a, p_vis, None, None)
            self._steps_since_vis += 1
            self._prev_vis_b_xy = None
            b_mean = self.grid.mean_xy()
            # Coast briefly on WM momentum, then blend gently toward belief grid mean
            pull = 0.08 if self._steps_since_vis <= 6 else 0.22
            bx = (1.0 - pull) * bx_p + pull * float(b_mean[0])
            by = (1.0 - pull) * by_p + pull * float(b_mean[1])
            bvx *= 0.88
            bvy *= 0.88
            bva *= 0.85

        s_new = np.array(
            [ax, ay, math.sin(yaw_a), math.cos(yaw_a), avx, avy, ava,
             bx, by, math.sin(yaw_b), math.cos(yaw_b), bvx, bvy, bva],
            dtype=np.float64,
        )

        self._update_online_estimators(s_prev, s_pred, s_new, trust_a=(p_ring > 0.45), trust_b=trust_b)
        s_new = self._infer_push_explanation(
            s_prev, s_new, trust_a=(p_ring > 0.70), opp_visible=(p_vis >= 0.5), f_thresh=4.2, min_blind_streak=3
        )

        self.state = s_new
        self._prev_a_xy = np.array([ax, ay], dtype=np.float64)
        self._prev_yaw_a = yaw_a
        self._prev_yaw_b = yaw_b
        self._a_pos_hist.append(np.array([ax, ay], dtype=np.float64))
        return self.state.copy()

    def update_from_gt(self, wsp_state: np.ndarray, simulate_fov: bool = False) -> np.ndarray:
        """Update observer from exact 14D MuJoCo state (for GT benchmarks & online estimator checks).

        Even in GT mode, ``own_drive``, ``opp_resistance``, ``opp_charge`` and ``opp_steer`` are
        still inferred strictly from observed motion residuals (never reading hidden MuJoCo mass/friction).
        """
        s_gt = np.asarray(wsp_state, dtype=np.float64).reshape(STATE_DIM)
        if not self._initialized:
            self.state = s_gt.copy()
            self.grid.reset()
            yaw_a = math.atan2(s_gt[2], s_gt[3])
            self.grid.update(s_gt[0], s_gt[1], yaw_a, 1.0, s_gt[7], s_gt[8])
            self._prev_a_xy = s_gt[:2].copy()
            self._prev_yaw_a = yaw_a
            self._prev_yaw_b = math.atan2(s_gt[9], s_gt[10])
            self._a_pos_hist.append(s_gt[:2].copy())
            self._steps_since_vis = 0
            self._last_p_vis = 1.0
            self._initialized = True
            return self.state.copy()

        s_prev = self.state.copy()
        s_pred = self._predict_step()
        self.grid.predict()

        yaw_a = math.atan2(s_gt[2], s_gt[3])
        if simulate_fov:
            dx = s_gt[7] - s_gt[0]
            dy = s_gt[8] - s_gt[1]
            fwd = s_gt[3] * dx + s_gt[2] * dy
            lat = -s_gt[2] * dx + s_gt[3] * dy
            in_fov = fwd > 0.05 and abs(math.atan2(lat, fwd)) <= self.grid.fov_half_rad
            if in_fov:
                self.grid.update(s_gt[0], s_gt[1], yaw_a, 1.0, s_gt[7], s_gt[8])
                self._steps_since_vis = 0
                self._last_p_vis = 1.0
                self.state = s_gt.copy()
                self._update_online_estimators(s_prev, s_pred, s_gt, trust_a=True, trust_b=True)
                self._infer_push_explanation(s_prev, self.state, trust_a=True, opp_visible=True, f_thresh=1.6)
            else:
                self.grid.update(s_gt[0], s_gt[1], yaw_a, 0.0, None, None)
                self._steps_since_vis += 1
                self._last_p_vis = 0.0
                b_mean = self.grid.mean_xy()
                s_mix = s_gt.copy()
                pull = 0.08 if self._steps_since_vis <= 6 else 0.22
                s_mix[7] = (1.0 - pull) * s_pred[7] + pull * float(b_mean[0])
                s_mix[8] = (1.0 - pull) * s_pred[8] + pull * float(b_mean[1])
                s_mix[9:11] = s_pred[9:11]
                s_mix[11:14] = s_pred[11:14] * 0.88
                self._update_online_estimators(s_prev, s_pred, s_mix, trust_a=True, trust_b=False)
                self.state = self._infer_push_explanation(s_prev, s_mix, trust_a=True, opp_visible=False, f_thresh=1.6)
        else:
            self.grid.update(s_gt[0], s_gt[1], yaw_a, 1.0, s_gt[7], s_gt[8])
            self._steps_since_vis = 0
            self._last_p_vis = 1.0
            self.state = s_gt.copy()
            self._update_online_estimators(s_prev, s_pred, s_gt, trust_a=True, trust_b=True)
            self._infer_push_explanation(s_prev, self.state, trust_a=True, opp_visible=True, f_thresh=1.6)

        self._prev_a_xy = self.state[:2].copy()
        self._prev_yaw_a = math.atan2(self.state[2], self.state[3])
        self._prev_yaw_b = math.atan2(self.state[9], self.state[10])
        self._a_pos_hist.append(self.state[:2].copy())
        return self.state.copy()

    def diagnostics(self) -> dict[str, Any]:
        """Snapshot of belief, tactile push-force explanation & online adaptation for overlays."""
        return {
            "p_vis": self._last_p_vis,
            "steps_since_vis": self._steps_since_vis,
            "entropy_norm": self.grid.entropy_norm(),
            "certainty": self.grid.certainty(),
            "own_drive": self.online.own_drive,
            "opp_resistance": self.online.opp_resistance,
            "opp_charge": self.online.opp_charge,
            "opp_steer": self.online.opp_steer,
            "f_ext": self.f_ext.copy(),
            "f_ext_mag": float(math.hypot(self.f_ext[0], self.f_ext[1])),
            "tau_ext": self.tau_ext,
            "blind_hit": self.blind_hit,
            "opp_intent": self.opp_intent,
            "belief_map": self.grid.to_2d_map(),
        }
