"""Perception lifting, Alpha-Beta observer, 2D Bayesian FoV belief grid & online estimators for WSP-Sumo.

Bridges camera-only Ego-Encoder predictions (or privileged GT states during debugging) to the 14D
arena state, 2D circular opponent belief grid ``p_b(x, y)``, and 5 orthogonal online-adapted
physics/opponent scalars ``(own_drive, own_grip, opp_resistance, opp_charge, opp_steer)``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from sumosim.realism import ARENA_RADIUS
from sumosim.wsp_wm import (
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
    """Rotation-invariant prediction from the 128x96 WSP Ego-Encoder."""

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
    """5 orthogonal online-adapted physics & opponent parameters (inferred strictly from residuals)."""

    own_drive: float = 1.0         # our effective battery/speed scale in [0.65, 1.45]
    own_grip: float = 1.0          # our effective floor traction scale in [0.55, 1.55] (scales drive + CBF braking)
    opp_resistance: float = 1.0    # effective m_b / m_a push resistance in [0.45, 2.5]
    opp_charge: float = 0.45       # opponent forward charging intensity in [0.0, 1.0]
    opp_steer: float = 0.50        # opponent pursuit steering gain in [0.0, 1.0]


class CircularBeliefGrid:
    """2D Bayesian belief grid ``p_b(x, y)`` over the circular sumo arena with negative FoV updates.

    Discretizes ``[-R_grid, +R_grid]^2`` into an ``N x N`` grid masked to active cells inside the
    circular arena (``~130`` cells for ``N=13``). Exposes compact ``(active_xy, prob)`` arrays
    consumed directly by differentiable epistemic Active-Inference planning.
    """

    def __init__(
        self,
        ring_radius: float = ARENA_RADIUS,
        grid_n: int = 13,
        fov_half_deg: float = 57.0,
        diffuse: float = 0.08,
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

        self.active_xy = np.stack([gx[mask], gy[mask]], axis=-1).astype(np.float64)  # (M, 2)
        self.n_active = int(self.active_xy.shape[0])
        self.max_entropy = math.log(max(self.n_active, 2))

        # Precompute 4-neighbor diffusion matrix on active cells
        idx_map = np.full((self.grid_n, self.grid_n), -1, dtype=np.int32)
        idx_map[mask] = np.arange(self.n_active, dtype=np.int32)
        D = np.zeros((self.n_active, self.n_active), dtype=np.float64)
        for i in range(self.grid_n):
            for j in range(self.grid_n):
                u = idx_map[i, j]
                if u < 0:
                    continue
                nbrs = [
                    idx_map[i + di, j + dj]
                    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= i + di < self.grid_n and 0 <= j + dj < self.grid_n and idx_map[i + di, j + dj] >= 0
                ]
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

    def predict(self) -> None:
        """Diffuse probability mass across neighboring arena cells with a small uniform floor."""
        p = 0.992 * (self._diff_mat @ self.prob) + 0.008 / self.n_active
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
        dx_a = xy[:, 0] - ax
        dy_a = xy[:, 1] - ay
        dist_a = np.hypot(dx_a, dy_a)

        if pv >= 0.5 and bx_meas is not None and by_meas is not None:
            d2 = (xy[:, 0] - bx_meas) ** 2 + (xy[:, 1] - by_meas) ** 2
            gauss = np.exp(-0.5 * d2 / (self.sigma_vis ** 2))
            lik = pv * gauss + (1.0 - pv) * 0.015 + 1e-4
        else:
            ca, sa = math.cos(yaw_a), math.sin(yaw_a)
            fwd = ca * dx_a + sa * dy_a
            lat = -sa * dx_a + ca * dy_a
            ang = np.abs(np.arctan2(lat, np.maximum(fwd, 1e-6)))
            in_ang = 1.0 / (1.0 + np.exp(np.clip(14.0 * (ang - self.fov_half_rad), -30.0, 30.0)))
            in_fwd = 1.0 / (1.0 + np.exp(np.clip(-20.0 * (fwd - 0.12), -30.0, 30.0)))
            lik = 1.0 - (1.0 - pv) * (1.0 - self.p_miss_fov) * (in_ang * in_fwd)
            self_clear = 1.0 / (1.0 + np.exp(np.clip(-30.0 * (dist_a - 0.12), -30.0, 30.0)))
            lik = lik * (0.25 + 0.75 * self_clear)

        p = self.prob * lik
        s = float(p.sum())
        if s > 1e-12:
            self.prob = p / s
        else:
            self.reset()

    def update_tactile(self, bx_tac: float, by_tac: float, strength: float = 0.85, sigma_tac: float = 0.12) -> None:
        """Bayesian tactile update from sustained free-space velocity deficit (localizes blind-spot pushes)."""
        xy = self.active_xy
        d2 = (xy[:, 0] - bx_tac) ** 2 + (xy[:, 1] - by_tac) ** 2
        lik = float(np.clip(strength, 0.0, 1.0)) * np.exp(-0.5 * d2 / (sigma_tac ** 2)) + 0.06
        p = self.prob * lik
        s = float(p.sum())
        if s > 1e-12:
            self.prob = p / s

    def entropy_norm(self) -> float:
        """Normalized Shannon entropy in ``[0, 1]`` (0 = point mass, 1 = uniform uncertainty)."""
        p = np.maximum(self.prob, 1e-12)
        h = -float(np.sum(p * np.log(p)))
        return float(np.clip(h / self.max_entropy, 0.0, 1.0))

    def certainty(self) -> float:
        """Confidence scalar in ``[0, 1]`` derived smoothly from belief entropy."""
        return float(np.clip(1.0 - self.entropy_norm() / 0.88, 0.0, 1.0))

    def mean_xy(self) -> np.ndarray:
        return self.prob @ self.active_xy

    def map_xy(self) -> np.ndarray:
        return self.active_xy[int(np.argmax(self.prob))].copy()


class SumoBeliefObserver:
    """Alpha-Beta 14D state observer + 2D belief grid + 5-scalar online residual estimator."""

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
        self._last_p_vis: float = 0.0
        self._a_pos_hist: deque[np.ndarray] = deque(maxlen=4)
        self._stalemate_steps: int = 0
        self._resist_streak: int = 0
        self._ab_pos_hist: deque[tuple[float, float, float, float]] = deque(maxlen=10)
        # Free-space 1-bot motor ODE velocity tracker [vx, vy, w] for tactile blind-spot push detection
        self._vf_ode = np.zeros(3, dtype=np.float64)
        self._tac_streak: int = 0
        self._pin_streak: int = 0
        self._pin_side: int = 0
        self._ta_same_streak: int = 0
        self._ta_last_sgn: int = 0
        self.f_ext = np.zeros(2, dtype=np.float64)
        self.blind_hit: bool = False

    def reset(self) -> None:
        self.state = np.zeros(STATE_DIM, dtype=np.float64)
        self.state[3] = 1.0
        self.state[10] = -1.0
        self.online = OnlineEstimate()
        self.grid.reset()
        self.u_hist = deque([np.zeros(2, dtype=np.float64)] * 3, maxlen=3)
        self._initialized = False
        self._steps_since_vis = 999
        self._prev_vis_b_xy = None
        self._prev_a_xy = None
        self._prev_yaw_a = 0.0
        self._prev_yaw_b = math.pi
        self._last_p_vis = 0.0
        self._a_pos_hist.clear()
        self._stalemate_steps = 0
        self._resist_streak = 0
        self._ab_pos_hist.clear()
        self._vf_ode.fill(0.0)
        self._tac_streak = 0
        self._pin_streak = 0
        self._pin_side = 0
        self._ta_same_streak = 0
        self._ta_last_sgn = 0
        self.f_ext.fill(0.0)
        self.blind_hit = False

    def record_action(self, u_a: np.ndarray) -> None:
        """Push commanded motor duty ``[u_l, u_r]`` into the latency history buffer."""
        self.u_hist.append(np.clip(np.asarray(u_a, dtype=np.float64).reshape(2), -1.0, 1.0))

    def latency_queue(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(u_{t-2}, u_{t-1})`` currently in flight to our motors."""
        return self.u_hist[-2].copy(), self.u_hist[-1].copy()

    def lagged_ego_xy(self) -> np.ndarray:
        """Ego XY from ~2 steps ago (opponent pursuit target inside WM rollouts)."""
        return self._a_pos_hist[0].copy() if self._a_pos_hist else self.state[:2].copy()

    def _predict_step(self) -> np.ndarray:
        u_eff = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], self.wm.latency_steps)
        s_in = self.state[None, :]
        u_b = predict_opp_action_batch(
            s_in,
            self.lagged_ego_xy()[None, :],
            opp_charge=self.online.opp_charge,
            opp_steer=self.online.opp_steer,
            ring_radius=self.ring_radius,
        )
        return wm_step_numpy_batch(
            s_in,
            u_eff[None, :],
            u_b,
            self.wm,
            own_drive=self.online.own_drive,
            own_grip=self.online.own_grip,
            opp_resistance=self.online.opp_resistance,
        )[0]

    def _update_tactile_push(
        self,
        s_curr: np.ndarray,
        trust_a: bool,
        opp_visible: bool,
        min_streak: int = 3,
    ) -> np.ndarray:
        """Detect sustained out-of-FOV pushes via a 1-bot free-space motor-ODE velocity residual.

        Unlike 1-step acceleration deltas (which decay once the observer tracks the shoved speed),
        comparing observed velocity against an independent free-space motor ODE stays large for
        the entire duration of a push while ignoring battery/grip speed scaling & turn reversals.
        """
        self.blind_hit = False
        p = self.wm
        dt_s = p.dt / p.n_sub
        u_eff = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], p.latency_steps)
        fa = 0.5 * (float(u_eff[0]) + float(u_eff[1]))
        ta = 0.5 * (float(u_eff[1]) - float(u_eff[0]))
        sa, ca = float(s_curr[2]), float(s_curr[3])
        own_drv, own_grip = self.online.own_drive, self.online.own_grip
        af_m = p.a_fwd_max * own_grip
        al_m = p.a_lat_max * own_grip
        wa_m = p.w_acc_max * own_grip

        vx_f, vy_f, w_f = float(self._vf_ode[0]), float(self._vf_ode[1]), float(self._vf_ode[2])
        for _ in range(p.n_sub):
            vf = ca * vx_f + sa * vy_f
            vl = -sa * vx_f + ca * vy_f
            af = af_m * math.tanh(p.k_fwd * (own_drv * p.v_max * fa - vf) / af_m)
            al = -al_m * math.tanh((p.k_lat * vl) / al_m)
            vx_f += dt_s * (ca * af - sa * al)
            vy_f += dt_s * (sa * af + ca * al)
            w_f += dt_s * wa_m * math.tanh(p.k_yaw * (own_drv * p.w_max * ta - w_f) / wa_m)
        self._vf_ode[:] = (vx_f, vy_f, w_f)

        ta_sgn = 1 if ta > 0.42 else (-1 if ta < -0.42 else 0)
        if ta_sgn != 0 and ta_sgn == self._ta_last_sgn:
            self._ta_same_streak += 1
        else:
            self._ta_last_sgn = ta_sgn
            self._ta_same_streak = 1 if ta_sgn != 0 else 0

        if not trust_a:
            self.f_ext *= 0.75
            self._tac_streak = 0
            self._pin_streak = 0
            return s_curr

        dvx = float(s_curr[4]) - vx_f
        dvy = float(s_curr[5]) - vy_f
        dv_fwd = ca * dvx + sa * dvy
        dv_lat = -sa * dvx + ca * dvy
        dv_mag = math.hypot(dvx, dvy)
        vf_obs = ca * float(s_curr[4]) + sa * float(s_curr[5])
        vf_free = ca * vx_f + sa * vy_f
        self.f_ext[0] = 0.55 * self.f_ext[0] + 0.45 * (dvx * 12.0)
        self.f_ext[1] = 0.55 * self.f_ext[1] + 0.45 * (dvy * 12.0)

        if opp_visible:
            self._tac_streak = 0
            self._pin_streak = 0
            return s_curr

        # Physical push signatures immune to battery/friction scaling, alpha-beta lag, and turn reversals
        lat_push = (abs(float(s_curr[6])) < 2.8) and (abs(dv_lat) > 0.32)
        stall_push = (abs(vf_free) > 0.52) and (vf_obs * (1.0 if vf_free > 0.0 else -1.0) < 0.22 * abs(vf_free)) and (abs(dv_fwd) > 0.50)
        idle_push = (abs(vf_free) < 0.25) and (abs(float(s_curr[6])) < 2.8) and (dv_mag > 0.35)
        if lat_push or stall_push or idle_push:
            self._tac_streak += 1
        else:
            self._tac_streak = max(0, self._tac_streak - 1)

        r_a = math.hypot(float(s_curr[0]), float(s_curr[1]))
        pin_cand = 0
        if (r_a > 0.16 or min_streak == 1) and self._ta_same_streak >= (4 if min_streak > 1 else 2) and abs(w_f) > 4.0 and abs(fa) < 0.60:
            sgn_w = 1 if w_f > 0.0 else -1
            if float(s_curr[6]) * sgn_w < 0.25 * abs(w_f):
                pin_cand = sgn_w
        if pin_cand != 0:
            if pin_cand == self._pin_side:
                self._pin_streak += 1
            else:
                self._pin_side = pin_cand
                self._pin_streak = 1
        else:
            self._pin_streak = max(0, self._pin_streak - 1)

        bx_tac = by_tac = push_yaw = None
        if self._tac_streak >= min_streak and dv_mag > 0.25:
            ux, uy = dvx / dv_mag, dvy / dv_mag
            bx_tac = float(s_curr[0]) - 0.21 * ux
            by_tac = float(s_curr[1]) - 0.21 * uy
            push_yaw = math.atan2(uy, ux)
        elif self._pin_streak >= min_streak and self._pin_side != 0:
            sgn = float(self._pin_side)
            fx_s, fy_s = -sgn * sa, sgn * ca
            bx_tac = float(s_curr[0]) + 0.21 * fx_s + 0.03 * ca
            by_tac = float(s_curr[1]) + 0.21 * fy_s + 0.03 * sa
            push_yaw = math.atan2(-fy_s, -fx_s)

        if bx_tac is not None and by_tac is not None and push_yaw is not None:
            self.blind_hit = True
            r_t = math.hypot(bx_tac, by_tac)
            if r_t > self.ring_radius + 0.05:
                sc = (self.ring_radius + 0.05) / r_t
                bx_tac *= sc
                by_tac *= sc
            self.grid.update_tactile(bx_tac, by_tac)
            s_curr = s_curr.copy()
            s_curr[7] = 0.30 * s_curr[7] + 0.70 * bx_tac
            s_curr[8] = 0.30 * s_curr[8] + 0.70 * by_tac
            s_curr[9] = math.sin(push_yaw)
            s_curr[10] = math.cos(push_yaw)
            s_curr[11] = 0.45 * s_curr[11] + 0.55 * s_curr[4]
            s_curr[12] = 0.45 * s_curr[12] + 0.55 * s_curr[5]
            self.online.opp_charge = float(min(0.95, 0.78 * self.online.opp_charge + 0.22 * 0.90))
        return s_curr

    def _update_online_estimators(
        self,
        s_prev: np.ndarray,
        s_pred: np.ndarray,
        s_meas: np.ndarray,
        trust_a: bool,
        trust_b: bool,
        vision_mode: bool = False,
    ) -> None:
        """Update the 5 online scalars ``(own_drive, own_grip, opp_resistance, opp_charge, opp_steer)``."""
        u_eff = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], self.wm.latency_steps)
        fa = 0.5 * (u_eff[0] + u_eff[1])
        ta = 0.5 * (u_eff[1] - u_eff[0])

        dx = s_meas[7] - s_meas[0]
        dy = s_meas[8] - s_meas[1]
        dist = math.hypot(dx, dy)
        in_free_space = dist > 0.30
        in_contact = dist < 0.285
        self._ab_pos_hist.append((float(s_meas[0]), float(s_meas[1]), float(s_meas[7]), float(s_meas[8])))

        # 1. Own drive (battery/speed) & own_grip (floor traction -> CBF braking lookahead) in free space
        if trust_a and in_free_space:
            sa_m, ca_m = s_meas[2], s_meas[3]
            vf_prev = float(s_prev[3] * s_prev[4] + s_prev[2] * s_prev[5])
            vf_obs = float(ca_m * s_meas[4] + sa_m * s_meas[5])
            vf_pred = float(ca_m * s_pred[4] + sa_m * s_pred[5])
            vl_obs = float(-sa_m * s_meas[4] + ca_m * s_meas[5])
            vl_pred = float(-sa_m * s_pred[4] + ca_m * s_pred[5])

            if abs(fa) > 0.35 and abs(vf_pred) > 0.24 and (vf_obs * vf_pred > 0.0):
                ratio_v = float(np.clip(self.online.own_drive * (vf_obs / vf_pred), 0.65, 1.45))
                self.online.own_drive = 0.92 * self.online.own_drive + 0.08 * ratio_v
            if abs(ta) > 0.30 and abs(s_pred[6]) > 1.8 and (s_meas[6] * s_pred[6] > 0.0):
                ratio_w = float(np.clip(self.online.own_drive * (s_meas[6] / s_pred[6]), 0.65, 1.45))
                self.online.own_drive = 0.94 * self.online.own_drive + 0.06 * ratio_w

            dt = self.wm.dt
            af_obs = (vf_obs - vf_prev) / dt
            af_pred = (vf_pred - vf_prev) / dt
            if abs(af_pred) > 2.2 and (af_obs * af_pred > 0.0):
                grip_obs = float(np.clip(self.online.own_grip * (af_obs / af_pred), 0.55, 1.55))
                self.online.own_grip = 0.92 * self.online.own_grip + 0.08 * grip_obs
            if abs(vl_obs) > 0.14 and abs(vf_obs) > 0.28 and abs(s_meas[6]) > 1.5:
                skid_ratio = (abs(vl_pred) + 0.12) / (abs(vl_obs) + 0.12)
                grip_lat = float(np.clip(self.online.own_grip * skid_ratio, 0.55, 1.55))
                self.online.own_grip = 0.94 * self.online.own_grip + 0.06 * grip_lat

        # 2. Opponent pursuit aggressiveness (opp_charge & opp_steer) during non-contact visibility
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

        # 3. Opponent push resistance (m_b/m_a) & nose-to-nose stalemate detection during contact
        wm_reach = self.wm.hx + self.wm.r_pad + 2.0 * self.wm.x_off + 0.005
        contact_reach = max(wm_reach, 0.295)
        if trust_a and trust_b and dist < contact_reach and dist > 1e-3:
            nx, ny = dx / dist, dy / dist
            va_pred_n = s_pred[4] * nx + s_pred[5] * ny
            vb_pred_n = s_pred[11] * nx + s_pred[12] * ny
            push_intent = fa * (s_meas[3] * nx + s_meas[2] * ny)

            # 4-step (0.20 s) displacement window in vision mode filters 1-frame occlusion noise
            if vision_mode and len(self._ab_pos_hist) >= 4:
                ax_w, ay_w, bx_w, by_w = self._ab_pos_hist[-4]
                t_w = 3.0 * self.wm.dt
                va_obs_n = ((float(s_meas[0]) - ax_w) * nx + (float(s_meas[1]) - ay_w) * ny) / t_w
                vb_obs_n = ((float(s_meas[7]) - bx_w) * nx + (float(s_meas[8]) - by_w) * ny) / t_w
            else:
                va_obs_n = s_meas[4] * nx + s_meas[5] * ny
                vb_obs_n = s_meas[11] * nx + s_meas[12] * ny

            # 0.50 s outward-progress stalemate check -> raises resistance so planner flanks/twists
            if push_intent > 0.40 and len(self._ab_pos_hist) >= 10:
                ax0, ay0, bx0, by0 = self._ab_pos_hist[0]
                disp_a = math.hypot(float(s_meas[0]) - ax0, float(s_meas[1]) - ay0)
                disp_b = math.hypot(float(s_meas[7]) - bx0, float(s_meas[8]) - by0)
                rb_gain = math.hypot(float(s_meas[7]), float(s_meas[8])) - math.hypot(bx0, by0)
                if (disp_a < 0.06 and disp_b < 0.06) or (rb_gain < 0.035 and disp_b < 0.09):
                    self._stalemate_steps += 1
                else:
                    self._stalemate_steps = max(0, self._stalemate_steps - 2)
            elif push_intent <= 0.40:
                self._stalemate_steps = max(0, self._stalemate_steps - 2)

            res_trigger = (push_intent > 0.25 and vb_obs_n < 0.14) or (va_obs_n < -0.10)
            self._resist_streak = (self._resist_streak + 1) if res_trigger else max(0, self._resist_streak - 2)
            min_res_streak = 4 if vision_mode else 1

            if self._stalemate_steps >= 8:
                self.online.opp_resistance = float(min(2.1, max(self.online.opp_resistance, 0.85 * self.online.opp_resistance + 0.15 * 2.05)))
            elif dist < wm_reach:
                if res_trigger and self._resist_streak >= min_res_streak:
                    res = (vb_pred_n - vb_obs_n) + 0.7 * (va_pred_n - va_obs_n)
                    step_scale = math.exp(float(np.clip(0.38 * res, -0.10, 0.14)))
                    self.online.opp_resistance = float(np.clip(self.online.opp_resistance * step_scale, 0.45, 2.5))
                elif push_intent > 0.25 and vb_obs_n > 0.18:
                    self.online.opp_resistance = float(np.clip(self.online.opp_resistance * 0.90, 0.45, 2.5))
            else:
                if va_obs_n < -0.10 and self._resist_streak >= min_res_streak:
                    res = -va_obs_n + max(0.0, 0.16 - vb_obs_n)
                    step_scale = math.exp(float(np.clip(0.40 * res, 0.0, 0.15)))
                    self.online.opp_resistance = float(np.clip(self.online.opp_resistance * step_scale, 0.45, 2.5))
                elif push_intent > 0.25 and vb_obs_n > 0.18:
                    self.online.opp_resistance = float(np.clip(self.online.opp_resistance * 0.92, 0.45, 2.5))

            if va_obs_n < -0.10 and self._resist_streak >= min_res_streak:
                self.online.opp_charge = float(min(1.0, 0.78 * self.online.opp_charge + 0.22 * 0.95))
        elif in_free_space:
            self._stalemate_steps = 0
            self._resist_streak = 0
            self.online.opp_resistance = 0.980 * self.online.opp_resistance + 0.020 * 1.0

    def update_from_ego(self, obs: EgoObservation) -> np.ndarray:
        """Fuse an Ego-Encoder prediction into the 14D state & 2D belief grid."""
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
            ca, sa = 1.0, 0.0

            self.grid.reset()
            if p_vis >= 0.5:
                bx = ax + obs.dx_b
                by = ay + obs.dy_b
                yaw_b = _wrap_angle(math.atan2(obs.sin_rel, obs.cos_rel))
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

        # 2. Update Bot A using rotation-invariant arena-center vector c_ego:
        #    - Spin vs straight split + 15-deg deadzone prevents circular-orbit hallucination at the edge
        #    - Close-contact ring_trust + 6 cm Huber gate damp occlusion spikes
        #    - p_ring <= 0.55 ignores corrupted ring collapse under front bumper and enforces safe edge floor
        u_eff_a = apply_latency_mix(self.u_hist[-2], self.u_hist[-1], self.wm.latency_steps)
        ta_a = 0.5 * (float(u_eff_a[1]) - float(u_eff_a[0]))
        w_spin = float(np.clip((abs(ta_a) - 0.18) / 0.35, 0.0, 1.0))

        ring_trust = 1.0
        if p_vis >= 0.5 and obs.dx_b < 0.34 and abs(obs.dy_b) < 0.18:
            ring_trust = float(np.clip((math.hypot(obs.dx_b, obs.dy_b) - 0.16) / 0.18, 0.45, 1.0))

        if p_ring > 0.55:
            r_pred = math.hypot(ax_p, ay_p)
            r_meas = min(math.hypot(obs.cx_ego, obs.cy_ego), self.ring_radius + 0.10)
            w_rad = float(np.clip((min(r_pred, r_meas) - 0.10) / 0.12, 0.0, 1.0))
            w_polar = w_rad * w_spin

            ang_pos = math.atan2(ay_p, ax_p) if r_pred > 1e-4 else 0.0
            if w_rad > 0.0:
                phi_ego = math.atan2(-obs.cy_ego, -obs.cx_ego)
                yaw_err_raw = _wrap_angle(_wrap_angle(ang_pos - phi_ego) - yaw_a)
                w_large = float(np.clip((abs(yaw_err_raw) - 0.26) / 0.24, 0.0, 1.0))
                w_yaw = max(w_spin, w_large)
                if w_yaw > 0.0:
                    max_ye = 0.45 + 0.55 * w_large
                    yaw_err = float(np.clip(yaw_err_raw, -max_ye, max_ye))
                    yaw_a = _wrap_angle(yaw_a + 0.78 * w_rad * w_yaw * p_ring * ring_trust * yaw_err)
                w_polar = w_rad * w_yaw

            ca, sa = math.cos(yaw_a), math.sin(yaw_a)
            ax_cart = -(ca * obs.cx_ego - sa * obs.cy_ego)
            ay_cart = -(sa * obs.cx_ego + ca * obs.cy_ego)
            r_c = math.hypot(ax_cart, ay_cart)
            if r_c > self.ring_radius + 0.10:
                sc = (self.ring_radius + 0.10) / r_c
                ax_cart *= sc
                ay_cart *= sc
            ax_m = (1.0 - w_polar) * ax_cart + w_polar * (r_meas * math.cos(ang_pos))
            ay_m = (1.0 - w_polar) * ay_cart + w_polar * (r_meas * math.sin(ang_pos))

            # 6 cm Huber innovation gate
            ix, iy = ax_m - ax_p, ay_m - ay_p
            inorm = math.hypot(ix, iy)
            if inorm > 0.060:
                sc_i = 0.060 / inorm
                ax_m = ax_p + ix * sc_i
                ay_m = ay_p + iy * sc_i

            alpha_a = 0.52 * p_ring * max(ring_trust, 0.65)
            ax = (1.0 - alpha_a) * ax_p + alpha_a * ax_m
            ay = (1.0 - alpha_a) * ay_p + alpha_a * ay_m

            if self._prev_a_xy is not None:
                vx_m = float(np.clip((ax_m - self._prev_a_xy[0]) / dt, -2.0, 2.0))
                vy_m = float(np.clip((ay_m - self._prev_a_xy[1]) / dt, -2.0, 2.0))
                beta_a = 0.34 * p_ring * (ring_trust * ring_trust)
                avx = (1.0 - beta_a) * avx + beta_a * vx_m
                avy = (1.0 - beta_a) * avy + beta_a * vy_m
            wa_m = float(np.clip(_wrap_angle(yaw_a - self._prev_yaw_a) / dt, -20.0, 20.0))
            beta_w = (0.22 + 0.45 * w_polar) * p_ring * ring_trust
            ava = (1.0 - beta_w) * ava + beta_w * wa_m
        else:
            ax, ay = ax_p, ay_p
            r_p = math.hypot(ax, ay)
            if r_p > self.ring_radius + 0.15:
                sc_cap = (self.ring_radius + 0.15) / r_p
                ax *= sc_cap
                ay *= sc_cap
                r_p = self.ring_radius + 0.15
            ca, sa = math.cos(yaw_a), math.sin(yaw_a)
            # Negative ring info: white line vanished under front bumper facing outward -> enforce edge floor!
            facing_out = (ax * ca + ay * sa) / max(r_p, 1e-4)
            if p_ring < 0.50 and r_p > 0.44 and facing_out > 0.25 and p_vis < 0.5:
                sc = max(r_p, 0.69) / max(r_p, 1e-4)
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
        self._update_online_estimators(s_prev, s_pred, s_new, trust_a=(p_ring > 0.45), trust_b=trust_b, vision_mode=True)
        s_new = self._update_tactile_push(s_new, trust_a=(p_ring > 0.55), opp_visible=(p_vis >= 0.5), min_streak=4)

        self.state = s_new
        self._prev_a_xy = np.array([ax, ay], dtype=np.float64)
        self._prev_yaw_a = yaw_a
        self._prev_yaw_b = yaw_b
        self._a_pos_hist.append(np.array([ax, ay], dtype=np.float64))
        return self.state.copy()

    def update_from_gt(self, wsp_state: np.ndarray, simulate_fov: bool = False) -> np.ndarray:
        """Update observer from exact 14D MuJoCo state (for GT / GT-FoV benchmarking)."""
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
            self._vf_ode[:] = s_gt[4:7]
            self._steps_since_vis = 0
            self._last_p_vis = 1.0
            self._initialized = True
            return self.state.copy()

        s_prev = self.state.copy()
        s_pred = self._predict_step()
        self.grid.predict()
        yaw_a = math.atan2(s_gt[2], s_gt[3])

        in_fov = True
        if simulate_fov:
            dx, dy = s_gt[7] - s_gt[0], s_gt[8] - s_gt[1]
            fwd = s_gt[3] * dx + s_gt[2] * dy
            lat = -s_gt[2] * dx + s_gt[3] * dy
            in_fov = fwd > 0.05 and abs(math.atan2(lat, fwd)) <= self.grid.fov_half_rad

        if in_fov:
            self.grid.update(s_gt[0], s_gt[1], yaw_a, 1.0, s_gt[7], s_gt[8])
            self._steps_since_vis = 0
            self._last_p_vis = 1.0
            self.state = s_gt.copy()
            self._update_online_estimators(s_prev, s_pred, s_gt, trust_a=True, trust_b=True)
            self._update_tactile_push(self.state, trust_a=True, opp_visible=True, min_streak=1)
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
            self.state = self._update_tactile_push(s_mix, trust_a=True, opp_visible=False, min_streak=1)

        self._prev_a_xy = self.state[:2].copy()
        self._prev_yaw_a = math.atan2(self.state[2], self.state[3])
        self._prev_yaw_b = math.atan2(self.state[9], self.state[10])
        self._a_pos_hist.append(self.state[:2].copy())
        return self.state.copy()

    def diagnostics(self) -> dict[str, Any]:
        """Snapshot of live belief & online parameters for telemetry/overlays."""
        return {
            "p_vis": self._last_p_vis,
            "steps_since_vis": self._steps_since_vis,
            "entropy_norm": self.grid.entropy_norm(),
            "certainty": self.grid.certainty(),
            "own_drive": self.online.own_drive,
            "own_grip": self.online.own_grip,
            "opp_resistance": self.online.opp_resistance,
            "opp_charge": self.online.opp_charge,
            "opp_steer": self.online.opp_steer,
            "stalemate_steps": self._stalemate_steps,
            "f_ext": self.f_ext.copy(),
            "f_ext_mag": float(math.hypot(self.f_ext[0], self.f_ext[1])),
            "blind_hit": self.blind_hit,
        }
