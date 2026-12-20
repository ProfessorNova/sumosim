"""Pure-NumPy Two-Stage WSP Gradient-Based Planner for JetBot Sumo.

Stage 1: Vectorized 4-knot Halton Action-Space CEM (explores curved/flanking/search homotopy classes)
Stage 2: Hand-derived Exact Reverse-Mode BPTT + Two-Loop L-BFGS (refines continuous trajectory at ~60 Hz CPU)

Unified Expected Free Energy (EFE) objective (zero state machines):
  - Self-safety barrier against driving over the white ring (wheel-rule margin)
  - Pragmatic Sumo objective (push opponent out + center-side attack / flanking when heavy) weighted by belief certainty
  - Epistemic Active-Inference objective (differentiable 125-deg camera-cone overlap over the 2D circular belief grid)
    weighted by belief uncertainty (emergent search & post-dodge re-acquisition)

Run ``python -m sumosim.wsp_planner --grad-check`` to verify exact analytic reverse-mode BPTT gradients
against central finite differences (< 1e-6 relative L2 error).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from sumosim.realism import ARENA_RADIUS
from sumosim.wsp_belief import OnlineEstimate, SumoBeliefObserver
from sumosim.wsp_wm import (
    DEFAULT_WM_PATH,
    STATE_DIM,
    WmParams,
    predict_opp_action_batch,
    wm_step_numpy_batch,
)


def _halton_sequence(n: int, dim: int) -> np.ndarray:
    """Deterministic low-discrepancy Halton sequence in ``(0, 1)^(n x dim)``."""
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    out = np.empty((n, dim), dtype=np.float64)
    for d in range(dim):
        base = primes[d]
        for i in range(n):
            f = 1.0
            r = 0.0
            k = i + 1
            while k > 0:
                f /= base
                r += f * (k % base)
                k //= base
            out[i, d] = r
    return out


def _softplus_s(x: float) -> float:
    if x > 25.0:
        return x
    if x < -40.0:
        return 0.0
    return math.log1p(math.exp(x))


def _sigmoid_s(x: float) -> float:
    if x >= 0.0:
        if x > 40.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -40.0:
        return 0.0
    e = math.exp(x)
    return e / (1.0 + e)


def _softplus_arr(x: np.ndarray) -> np.ndarray:
    return np.where(x > 25.0, x, np.log1p(np.exp(np.clip(x, -40.0, 25.0))))


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-x, -40.0, 40.0)))


@dataclass
class PlannerConfig:
    """Hyperparameters for Two-Stage Halton CEM + Pure-NumPy BPTT L-BFGS."""

    horizon: int = 16              # 16 steps @ 20 Hz = 0.80 s (sweet spot for WM accuracy & ~20 ms CPU)
    n_knots: int = 5               # 5 front-loaded spline knots [0, 2, 5, 9, 15] -> 10D decision space
    cem_samples: int = 96          # Stage 1 vectorized Halton + 12 structured tactical seeds
    cem_iters: int = 2
    cem_elites: int = 14
    lbfgs_iters: int = 8           # Stage 2 Two-Loop L-BFGS iterations
    lbfgs_mem: int = 6
    ring_radius: float = ARENA_RADIUS
    safe_margin: float = 0.135     # safe_r = 0.660 m (combined with grip-adaptive outward-velocity CBF!)
    tau_cbf_dead: float = 0.075    # motor latency dead-time lookahead [s]
    tau_cbf_brake: float = 0.065   # nominal braking lookahead [s] (scaled by 1 / online.own_grip!)
    # Unified EFE weights
    w_self_out: float = 340.0      # hard smooth CBF wall against self ring-out (always dominates j_unjam near edge!)
    w_self_edge: float = 2.0       # steady inner-arena pull beyond r > 0.48
    w_search_center: float = 18.0  # uncertainty-weighted center-seeking: return toward (0,0) when opponent is unknown!
    w_pin: float = 16.0            # anti-pinning penalty only when pinned near our edge (r_a > 0.44 & r_a > r_b)
    w_opp_out: float = 15.0        # primary Sumo objective: push opponent outward (r_b)
    w_opp_ring: float = 32.0       # steep bonus as opponent nears/crosses white ring
    w_approach: float = 3.2        # decisive approach to optimal center-side attack point
    w_face: float = 0.48           # nose-first alignment (keeps ram & 125-deg camera on opponent)
    w_epistemic: float = 9.5       # Active Inference: camera cone overlap over 2D belief grid
    w_du: float = 0.03             # action smoothness
    w_u: float = 0.006             # tiny effort tie-breaker
    epi_steps: tuple[int, ...] = (3, 7, 11, 15)


class WspSumoPlanner:
    """Real-time CPU World-Space Gradient-Based Planner for JetBot Sumo."""

    def __init__(self, wm_params: WmParams | None = None, cfg: PlannerConfig | None = None) -> None:
        self.wm = wm_params if wm_params is not None else WmParams()
        self.cfg = cfg if cfg is not None else PlannerConfig()
        H = self.cfg.horizon
        K = self.cfg.n_knots

        # Front-loaded spline knot positions (dense early for 2-step 70-deg Matador turns, wider late)
        if K == 5:
            knot_pos = np.array([0.0, 2.0, 5.0, min(10.0, 0.58 * (H - 1)), float(H - 1)], dtype=np.float64)
        else:
            knot_pos = np.linspace(0.0, float(H - 1), K, dtype=np.float64)
        W = np.zeros((H, K), dtype=np.float64)
        for t_i in range(H):
            t_f = float(t_i)
            m = int(np.searchsorted(knot_pos, t_f, side="right")) - 1
            m = max(0, min(m, K - 2))
            span = max(knot_pos[m + 1] - knot_pos[m], 1e-6)
            frac = (t_f - knot_pos[m]) / span
            W[t_i, m] = 1.0 - frac
            W[t_i, m + 1] = frac
        self._W = W  # (H, K)
        self._WT = W.T.copy()

        # Precompute deterministic Halton sequence mapped to standard normal-like range [-1.8, +1.8]
        halton = _halton_sequence(self.cfg.cem_samples, K * 2)
        self._halton_z = np.clip((halton - 0.5) * 3.4, -2.0, 2.0)

        # Structured tactical seed templates (5 knots: t=0, 0.1s, 0.25s, 0.5s, 0.85s)
        base_seeds = np.array(
            [
                [[1.6, 1.6], [1.6, 1.6], [1.6, 1.6], [1.6, 1.6], [1.6, 1.6]],          # straight full charge
                [[-1.3, 1.3], [1.0, 1.4], [1.6, 1.6], [1.6, 1.6], [1.6, 1.6]],         # quick pivot left -> charge
                [[1.3, -1.3], [1.4, 1.0], [1.6, 1.6], [1.6, 1.6], [1.6, 1.6]],         # quick pivot right -> charge
                [[-1.1, 1.5], [1.6, 1.6], [1.6, 1.5], [1.5, -0.7], [1.6, 1.6]],        # Matador 2-step snap left -> sprint -> hook right
                [[1.5, -1.1], [1.6, 1.6], [1.5, 1.6], [-0.7, 1.5], [1.6, 1.6]],        # Matador 2-step snap right -> sprint -> hook left
                [[-1.6, -0.1], [-1.1, 1.4], [1.6, 1.6], [1.6, -0.6], [1.6, 1.6]],      # J-turn peel left (escape nose-to-nose pin!)
                [[-0.1, -1.6], [1.4, -1.1], [1.6, 1.6], [-0.6, 1.6], [1.6, 1.6]],      # J-turn peel right
                [[-1.5, -0.6], [-1.2, 0.8], [1.2, 1.4], [1.5, 1.5], [1.5, 1.5]],       # edge reverse-escape left
                [[-0.6, -1.5], [0.8, -1.2], [1.4, 1.2], [1.5, 1.5], [1.5, 1.5]],       # edge reverse-escape right
                [[-0.7, 0.7], [-0.7, 0.7], [-0.7, 0.7], [-0.6, 0.6], [-0.5, 0.5]],     # steady CCW search sweep
                [[0.7, -0.7], [0.7, -0.7], [0.7, -0.7], [0.6, -0.6], [0.5, -0.5]],     # steady CW search sweep
                [[0.3, 1.4], [0.4, 1.4], [0.5, 1.5], [0.4, 1.4], [0.3, 1.4]],          # spiral-inward CCW center search
                [[1.4, 0.3], [1.4, 0.4], [1.5, 0.5], [1.4, 0.4], [1.4, 0.3]],          # spiral-inward CW center search
                [[-1.5, 1.5], [-1.5, 1.5], [-1.2, 1.2], [1.0, 1.5], [1.6, 1.6]],       # fast 180-deg snap-spin CCW -> charge
                [[1.5, -1.5], [1.5, -1.5], [1.2, -1.2], [1.5, 1.0], [1.6, 1.6]],       # fast 180-deg snap-spin CW -> charge
                [[1.6, 1.6], [1.6, 1.6], [-1.5, 1.5], [1.4, 1.6], [1.6, 1.6]],         # T-bone forward break-free -> whip left
                [[1.6, 1.6], [1.6, 1.6], [1.5, -1.5], [1.6, 1.4], [1.6, 1.6]],         # T-bone forward break-free -> whip right
                [[-1.6, -1.6], [-1.6, -1.6], [-1.5, 1.5], [1.4, 1.6], [1.6, 1.6]],     # T-bone reverse break-free -> whip left
                [[-1.6, -1.6], [-1.6, -1.6], [1.5, -1.5], [1.6, 1.4], [1.6, 1.6]],     # T-bone reverse break-free -> whip right
                [[1.6, 0.3], [1.6, 0.3], [0.4, 1.6], [1.6, 1.6], [1.6, 1.6]],          # asymmetric wedge-twist left (stalemate breaker)
                [[0.3, 1.6], [0.3, 1.6], [1.6, 0.4], [1.6, 1.6], [1.6, 1.6]],          # asymmetric wedge-twist right (stalemate breaker)
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],          # brake / hold
            ],
            dtype=np.float64,
        )
        if K == 5:
            self._seed_knots = base_seeds
        else:
            idx_s = np.round(np.linspace(0, 4, K)).astype(int)
            self._seed_knots = base_seeds[:, idx_s, :]

        # Step time weights: steady aggression across the 0.80 s horizon with terminal emphasis
        tw = np.linspace(0.60, 1.30, H, dtype=np.float64)
        tw[-1] *= 2.0
        self._tw = tw / tw.mean()
        frac_t = np.linspace(0.0, 1.0, H, dtype=np.float64)
        self._push_ramp = 0.45 + 0.55 * frac_t
        self._push_ramp /= self._push_ramp.mean()
        self._app_ramp = 0.55 + 0.45 * frac_t
        self._epi_set = set(int(i) for i in self.cfg.epi_steps if 0 <= i < H)
        self._epi_scale = float(H) / max(len(self._epi_set), 1)

        # Warm-start latent knots from previous tick
        self._z_warm = np.zeros((K, 2), dtype=np.float64)
        self.last_traj_a: np.ndarray = np.zeros((H + 1, 2), dtype=np.float64)
        self.last_traj_b: np.ndarray = np.zeros((H + 1, 2), dtype=np.float64)
        self.last_states: np.ndarray = np.zeros((H + 1, STATE_DIM), dtype=np.float64)
        self.last_u_plan: np.ndarray = np.zeros((H, 2), dtype=np.float64)
        self.last_cem_trajs_a: np.ndarray = np.zeros((0, H + 1, 2), dtype=np.float64)
        self.last_cost: float = 0.0

    def reset(self) -> None:
        self._z_warm.fill(0.0)
        self.last_traj_a.fill(0.0)
        self.last_traj_b.fill(0.0)
        self.last_states.fill(0.0)
        self.last_u_plan.fill(0.0)
        self.last_cem_trajs_a = np.zeros((0, self.cfg.horizon + 1, 2), dtype=np.float64)
        self.last_cost = 0.0

    # ------------------------------------------------------------------
    # Vectorized Batch Objective (Stage 1: Halton CEM)
    # ------------------------------------------------------------------
    def _eval_batch(
        self,
        s0: np.ndarray,
        z_batch: np.ndarray,
        u_prev2: np.ndarray,
        u_prev1: np.ndarray,
        a_hist2: np.ndarray,
        a_hist1: np.ndarray,
        online: OnlineEstimate,
        cert: float,
        grid_xy: np.ndarray,
        grid_p: np.ndarray,
    ) -> np.ndarray:
        """Evaluate exact EFE cost over a batch ``z_batch (B, K, 2)`` (identical to scalar BPTT)."""
        B = z_batch.shape[0]
        H = self.cfg.horizon
        cfg = self.cfg
        p = self.wm
        u_knots = np.tanh(z_batch)  # (B, K, 2)
        u_plan = np.einsum("hk,bkd->bhd", self._W, u_knots)  # (B, H, 2)

        alpha = float(np.clip(2.0 - p.latency_steps, 0.0, 1.0))
        one_m_a = 1.0 - alpha

        s = np.repeat(s0[None, :], B, axis=0)
        a_lag2 = np.repeat(a_hist2[None, :], B, axis=0)
        a_lag1 = np.repeat(a_hist1[None, :], B, axis=0)

        safe_r = cfg.ring_radius - cfg.safe_margin
        tau_cbf = float(np.clip(cfg.tau_cbf_dead + cfg.tau_cbf_brake / max(online.own_grip, 0.45), 0.10, 0.22))
        opp_ring_th = cfg.ring_radius - 0.12
        unc = 1.0 - cert
        trim = float(online.motor_trim)
        gx = grid_xy[:, 0][None, :]  # (1, M)
        gy = grid_xy[:, 1][None, :]
        gp = grid_p[None, :]

        total = np.zeros(B, dtype=np.float64)
        u_prev_cmd = np.repeat(u_prev1[None, :], B, axis=0)

        for k in range(H):
            if k == 0:
                u_eff = np.repeat((one_m_a * u_prev2 + alpha * u_prev1)[None, :], B, axis=0)
            elif k == 1:
                u_eff = one_m_a * u_prev1[None, :] + alpha * u_plan[:, 0, :]
            else:
                u_eff = one_m_a * u_plan[:, k - 2, :] + alpha * u_plan[:, k - 1, :]

            if abs(trim) > 1e-6:
                u_eff = np.stack([u_eff[:, 0] * (1.0 + trim), u_eff[:, 1] * (1.0 - trim)], axis=-1)

            # Contact-gated yaw-jam constraint (smoothly unlocks steering once Bot A breaks past d > 0.30 m!)
            yb = float(online.yaw_block)
            j_unjam = 0.0
            if abs(yb) > 1e-4:
                sgn_yb = 1.0 if yb > 0.0 else -1.0
                mag_yb = abs(yb)
                d_pin = np.sqrt((s[:, 0] - s[:, 7]) ** 2 + (s[:, 1] - s[:, 8]) ** 2 + 1e-4)
                pin_gate = _sigmoid_arr(35.0 * (0.30 - d_pin))
                fa_k = 0.5 * (u_eff[:, 0] + u_eff[:, 1])
                ta_k = 0.5 * (u_eff[:, 1] - u_eff[:, 0])
                sp_tb = _softplus_arr(8.0 * sgn_yb * ta_k) / 8.0
                ta_mod = ta_k * (1.0 - 0.78 * mag_yb * pin_gate) - sgn_yb * 0.20 * mag_yb * pin_gate * sp_tb
                u_eff = np.stack([fa_k - ta_mod, fa_k + ta_mod], axis=-1)
                j_unjam = 4.5 * mag_yb * pin_gate

            u_b = predict_opp_action_batch(s, a_lag2, online.opp_charge, online.opp_steer, cfg.ring_radius)
            a_curr = s[:, :2].copy()
            s = wm_step_numpy_batch(
                s,
                u_eff,
                u_b,
                p,
                own_drive=online.own_drive,
                own_grip=online.own_grip,
                motor_trim=0.0,
                opp_drive=online.opp_drive,
                opp_resistance=online.opp_resistance,
                opp_reach=online.opp_reach,
            )
            a_lag2 = a_lag1
            a_lag1 = a_curr

            tw = self._tw[k]
            ax, ay, sa, ca = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
            bx, by = s[:, 7], s[:, 8]

            # 1. Self safety Control Barrier Function (CBF): r_cbf = r_a + tau_cbf(grip) * softplus(v_out)
            # Brakes earlier on slippery floors (low own_grip) while allowing tight edge pushes on sticky floors!
            ra = np.sqrt(ax * ax + ay * ay + 1e-6)
            v_out = (ax * s[:, 4] + ay * s[:, 5]) / ra
            v_out_pos = _softplus_arr(10.0 * v_out) * 0.1
            r_cbf = ra + tau_cbf * v_out_pos
            pen_out = _softplus_arr(24.0 * (r_cbf - safe_r)) / 24.0
            pen_edge = _softplus_arr(12.0 * (ra - 0.48)) / 12.0
            j_safe = (
                cfg.w_self_out * (pen_out * pen_out + 0.15 * pen_out)
                + cfg.w_self_edge * (pen_edge * pen_edge)
                + cfg.w_search_center * unc * (ax * ax + ay * ay)
            )

            # 2. Pragmatic Sumo objective (soft center-dominance gated push + edge anti-pinning)
            rb = np.sqrt(bx * bx + by * by + 1e-6)
            opp_ring_pen = _softplus_arr(14.0 * (rb - opp_ring_th)) / 14.0
            dom_s = _sigmoid_arr(10.0 * (rb - ra + 0.08))
            dom = 0.25 + 0.75 * dom_s
            pr = self._push_ramp[k]
            j_push_raw = pr * (-cfg.w_opp_out * rb - cfg.w_opp_ring * opp_ring_pen)
            j_push = dom * j_push_raw

            pen_pin_out = _softplus_arr(12.0 * (ra - rb - 0.06)) / 12.0
            pen_pin_edge = _softplus_arr(10.0 * (ra - 0.44)) / 10.0
            j_pin = cfg.w_pin * pen_pin_out * pen_pin_edge

            # Optimal attack point slightly on the arena-center side of B (ramped toward 2nd half of horizon)
            rb_s = np.sqrt(bx * bx + by * by + 0.04)
            px_atk = bx - 0.15 * (bx / rb_s)
            py_atk = by - 0.15 * (by / rb_s)
            d_atk = np.sqrt((ax - px_atk) ** 2 + (ay - py_atk) ** 2 + 0.01)

            dab_x = bx - ax
            dab_y = by - ay
            d_ab = np.sqrt(dab_x * dab_x + dab_y * dab_y + 0.01)
            cos_face = (ca * dab_x + sa * dab_y) / d_ab
            ar = self._app_ramp[k]
            j_prag = cert * (j_push + j_pin + ar * (cfg.w_approach * d_atk + cfg.w_face * (1.0 - cos_face)))

            # 3. Epistemic Active-Inference camera-cone overlap (weighted by uncertainty)
            j_epi = 0.0
            if unc > 1e-4 and k in self._epi_set:
                dx_g = gx - ax[:, None]
                dy_g = gy - ay[:, None]
                d_g = np.sqrt(dx_g * dx_g + dy_g * dy_g + 1e-4)
                cos_g = (ca[:, None] * dx_g + sa[:, None] * dy_g) / d_g
                sig_g = _sigmoid_arr(8.0 * (cos_g - 0.55))
                s1 = 0.175 * (1.0 + cos_g) + 0.65 * sig_g
                vis = s1 * _sigmoid_arr(15.0 * (d_g - 0.14))
                ig = np.sum(gp * vis, axis=1)
                j_epi = -cfg.w_epistemic * unc * self._epi_scale * ig

            # 4. Action smoothness & tiny effort penalty
            uk = u_plan[:, k, :]
            du = uk - u_prev_cmd
            j_act = cfg.w_du * (du[:, 0] ** 2 + du[:, 1] ** 2) + cfg.w_u * (uk[:, 0] ** 2 + uk[:, 1] ** 2)
            u_prev_cmd = uk

            total += tw * (j_safe + j_prag + j_epi + j_unjam) + j_act

        return total

    # ------------------------------------------------------------------
    # Exact Scalar Forward + Reverse-Mode BPTT (Stage 2: Two-Loop L-BFGS)
    # ------------------------------------------------------------------
    @staticmethod
    def _l4_contact_fwd(
        dx: float,
        dy: float,
        sb: float,
        cb: float,
        vrx: float,
        vry: float,
        hx: float,
        hy: float,
        x_off: float,
        r_pad: float,
        c_sdf: float,
        k_pen: float,
        k_imp: float,
        mu_col: float,
        k_tau_box: float,
    ) -> tuple[float, float, float, tuple[float, ...]]:
        lx = cb * dx + sb * dy
        ly = -sb * dx + cb * dy
        if lx > hx:
            cx, mcx = hx, 0.0
        elif lx < -hx:
            cx, mcx = -hx, 0.0
        else:
            cx, mcx = lx, 1.0
        if ly > hy:
            cy, mcy = hy, 0.0
        elif ly < -hy:
            cy, mcy = -hy, 0.0
        else:
            cy, mcy = ly, 1.0

        ex = lx - cx
        ey = ly - cy
        ex2 = ex * ex
        ey2 = ey * ey
        q = ex2 * ex2 + ey2 * ey2 + 1e-10
        dist = q ** 0.25
        gx = ex * ex2
        gy = ey * ey2
        gn = math.sqrt(gx * gx + gy * gy + 1e-12)
        nxl = gx / gn
        nyl = gy / gn

        nxw = cb * nxl - sb * nyl
        nyw = sb * nxl + cb * nyl

        zp = c_sdf * (r_pad - dist)
        pen = _softplus_s(zp) / c_sdf
        sig = _sigmoid_s(zp)

        vn = vrx * nxw + vry * nyw
        vt = -vrx * nyw + vry * nxw
        z_vn = -10.0 * vn
        sp_vn = _softplus_s(z_vn) * 0.1
        sig_vn = _sigmoid_s(z_vn)

        fn = k_pen * pen + sig * k_imp * sp_vn
        th_vt = math.tanh(8.0 * vt)
        ft = -mu_col * fn * th_vt

        fx = fn * nxw - ft * nyw
        fy = fn * nyw + ft * nxw
        flx = -(cb * fx + sb * fy)
        fly = sb * fx - cb * fy
        tau_b = k_tau_box * ((cx + x_off) * fly - cy * flx)

        cache = (
            dx, dy, sb, cb, vrx, vry, cx, cy, mcx, mcy, ex2, ey2, q, dist, gx, gy, gn,
            nxl, nyl, nxw, nyw, sig, sp_vn, sig_vn, fn, th_vt, ft, fx, fy, flx, fly,
        )
        return fx, fy, tau_b, cache

    @staticmethod
    def _l4_contact_bwd(
        g_fx: float,
        g_fy: float,
        g_tau_b: float,
        cache: tuple[float, ...],
        x_off: float,
        c_sdf: float,
        k_pen: float,
        k_imp: float,
        mu_col: float,
        k_tau_box: float,
    ) -> tuple[float, float, float, float, float, float]:
        (
            dx, dy, sb, cb, vrx, vry, cx, cy, mcx, mcy, ex2, ey2, q, dist, gx, gy, gn,
            nxl, nyl, nxw, nyw, sig, sp_vn, sig_vn, fn, th_vt, ft, fx, fy, flx, fly,
        ) = cache

        g_cx = k_tau_box * fly * g_tau_b
        g_cy = -k_tau_box * flx * g_tau_b
        g_flx = -k_tau_box * cy * g_tau_b
        g_fly = k_tau_box * (cx + x_off) * g_tau_b

        g_fx += -cb * g_flx + sb * g_fly
        g_fy += -sb * g_flx - cb * g_fly
        g_cb = -fx * g_flx - fy * g_fly
        g_sb = -fy * g_flx + fx * g_fly

        g_fn = nxw * g_fx + nyw * g_fy
        g_ft = -nyw * g_fx + nxw * g_fy
        g_nxw = fn * g_fx + ft * g_fy
        g_nyw = -ft * g_fx + fn * g_fy

        g_fn += -mu_col * th_vt * g_ft
        g_vt = -mu_col * fn * (1.0 - th_vt * th_vt) * 8.0 * g_ft

        g_pen = k_pen * g_fn
        g_sig = k_imp * sp_vn * g_fn
        g_vn = -sig * k_imp * sig_vn * g_fn

        g_vrx = nxw * g_vn - nyw * g_vt
        g_vry = nyw * g_vn + nxw * g_vt
        g_nxw += vrx * g_vn + vry * g_vt
        g_nyw += vry * g_vn - vrx * g_vt

        g_zp = (sig / c_sdf) * g_pen + sig * (1.0 - sig) * g_sig
        g_dist = -c_sdf * g_zp

        g_nxl = cb * g_nxw + sb * g_nyw
        g_nyl = -sb * g_nxw + cb * g_nyw
        g_cb += nxl * g_nxw + nyl * g_nyw
        g_sb += -nyl * g_nxw + nxl * g_nyw

        dot_ng = nxl * g_nxl + nyl * g_nyl
        inv_gn = 1.0 / gn
        g_gx = (g_nxl - nxl * dot_ng) * inv_gn
        g_gy = (g_nyl - nyl * dot_ng) * inv_gn

        d_dist_dq = 0.25 * (dist / q)
        g_ex = 3.0 * ex2 * g_gx + 4.0 * gx * d_dist_dq * g_dist
        g_ey = 3.0 * ey2 * g_gy + 4.0 * gy * d_dist_dq * g_dist

        g_lx = (1.0 - mcx) * g_ex + mcx * g_cx
        g_ly = (1.0 - mcy) * g_ey + mcy * g_cy

        g_dx = cb * g_lx - sb * g_ly
        g_dy = sb * g_lx + cb * g_ly
        g_cb += dx * g_lx + dy * g_ly
        g_sb += dy * g_lx - dx * g_ly
        return g_dx, g_dy, g_sb, g_cb, g_vrx, g_vry

    def value_and_grad(
        self,
        z_flat: np.ndarray,
        s0: np.ndarray,
        u_prev2: np.ndarray,
        u_prev1: np.ndarray,
        a_hist2: np.ndarray,
        a_hist1: np.ndarray,
        online: OnlineEstimate,
        cert: float,
        grid_xy: np.ndarray,
        grid_p: np.ndarray,
        store_traj: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Exact forward cost and reverse-mode BPTT gradient wrt ``z_flat (2*K,)``."""
        H = self.cfg.horizon
        K = self.cfg.n_knots
        cfg = self.cfg
        p = self.wm
        nsub = p.n_sub
        dt_s = p.dt / nsub

        z_mat = z_flat.reshape(K, 2)
        u_knots = np.tanh(z_mat)
        u_plan = self._W @ u_knots  # (H, 2)

        alpha = float(np.clip(2.0 - p.latency_steps, 0.0, 1.0))
        one_m_a = 1.0 - alpha

        v_max, w_max = p.v_max, p.w_max
        k_fwd, k_lat, k_yaw, a_coul = p.k_fwd, p.k_lat, p.k_yaw, p.a_coul
        own_drv, own_grip, trim = online.own_drive, online.own_grip, float(online.motor_trim)
        opp_drv, opp_res = online.opp_drive, online.opp_resistance
        a_fwd_max, a_lat_max, w_acc_max = p.a_fwd_max, p.a_lat_max, p.w_acc_max
        a_fwd_a, a_lat_a, w_acc_a = a_fwd_max * own_grip, a_lat_max * own_grip, w_acc_max * own_grip
        inv_af_a, inv_al_a, inv_wa_a = 1.0 / a_fwd_a, 1.0 / a_lat_a, 1.0 / w_acc_a
        inv_af, inv_al, inv_wa = 1.0 / a_fwd_max, 1.0 / a_lat_max, 1.0 / w_acc_max
        hx, hy, x_off = p.hx, p.hy, p.x_off
        r_pad = float(np.clip(p.r_pad + online.opp_reach, 0.055, 0.115))
        c_sdf, k_pen, k_imp, mu_col = p.c_sdf, p.k_pen, p.k_imp, p.mu_col
        k_tau_a, k_tau_b = p.k_tau_a, p.k_tau_b
        opp_chg, opp_str = online.opp_charge, online.opp_steer
        w_a = (2.0 * opp_res) / (1.0 + opp_res)
        w_b = 2.0 / (1.0 + opp_res)

        safe_r = cfg.ring_radius - cfg.safe_margin
        tau_cbf = float(np.clip(cfg.tau_cbf_dead + cfg.tau_cbf_brake / max(own_grip, 0.45), 0.10, 0.22))
        opp_ring_th = cfg.ring_radius - 0.12
        opp_edge_r = cfg.ring_radius - 0.13
        unc = 1.0 - cert
        gx_arr = grid_xy[:, 0]
        gy_arr = grid_xy[:, 1]

        ax, ay, sa, ca, avx, avy, ava = (float(s0[i]) for i in range(7))
        bx, by, sb, cb, bvx, bvy, bva = (float(s0[i]) for i in range(7, 14))

        if store_traj:
            self.last_traj_a[0] = (ax, ay)
            self.last_traj_b[0] = (bx, by)
            self.last_states[0] = (ax, ay, sa, ca, avx, avy, ava, bx, by, sb, cb, bvx, bvy, bva)
            self.last_u_plan[:] = u_plan

        a_lag2_x, a_lag2_y = float(a_hist2[0]), float(a_hist2[1])
        a_lag1_x, a_lag1_y = float(a_hist1[0]), float(a_hist1[1])

        # Forward pass tape
        step_tape: list[Any] = []
        cost = 0.0
        u_prev_l, u_prev_r = float(u_prev1[0]), float(u_prev1[1])

        for k in range(H):
            if k == 0:
                ua_l = one_m_a * float(u_prev2[0]) + alpha * float(u_prev1[0])
                ua_r = one_m_a * float(u_prev2[1]) + alpha * float(u_prev1[1])
            elif k == 1:
                ua_l = one_m_a * float(u_prev1[0]) + alpha * float(u_plan[0, 0])
                ua_r = one_m_a * float(u_prev1[1]) + alpha * float(u_plan[0, 1])
            else:
                ua_l = one_m_a * float(u_plan[k - 2, 0]) + alpha * float(u_plan[k - 1, 0])
                ua_r = one_m_a * float(u_plan[k - 2, 1]) + alpha * float(u_plan[k - 1, 1])
            ua_l *= (1.0 + trim)
            ua_r *= (1.0 - trim)

            # Opponent smooth policy from lagged A position (a_lag2_x, a_lag2_y)
            odx = a_lag2_x - bx
            ody = a_lag2_y - by
            odist = math.sqrt(odx * odx + ody * ody + 1e-4)
            cos_e = (cb * odx + sb * ody) / odist
            sin_e = (-sb * odx + cb * ody) / odist
            arg_t = 1.6 * sin_e * (1.35 - 0.35 * cos_e)
            th_t = math.tanh(arg_t)
            turn_cmd = opp_str * th_t

            align_gate = _sigmoid_s(5.0 * (cos_e - 0.25))
            rb0 = math.sqrt(bx * bx + by * by + 1e-4)
            outw = (bx * cb + by * sb) / rb0
            edge_b = _sigmoid_s(18.0 * (opp_edge_r - rb0))
            in_gate = _sigmoid_s(-4.0 * outw)
            safe_gate = edge_b + (1.0 - edge_b) * in_gate
            fwd_cmd = opp_chg * align_gate * safe_gate

            raw_bl = fwd_cmd - turn_cmd
            raw_br = fwd_cmd + turn_cmd
            if raw_bl > 1.0:
                ub_l, m_bl = 1.0, 0.0
            elif raw_bl < -1.0:
                ub_l, m_bl = -1.0, 0.0
            else:
                ub_l, m_bl = raw_bl, 1.0
            if raw_br > 1.0:
                ub_r, m_br = 1.0, 0.0
            elif raw_br < -1.0:
                ub_r, m_br = -1.0, 0.0
            else:
                ub_r, m_br = raw_br, 1.0

            opp_cache = (
                bx, by, sb, cb, odx, ody, odist, cos_e, sin_e, th_t,
                align_gate, rb0, outw, edge_b, in_gate, safe_gate, m_bl, m_br,
            )

            fa = 0.5 * (ua_l + ua_r)
            ta_raw = 0.5 * (ua_r - ua_l)
            yb = float(online.yaw_block)
            j_unjam_k = 0.0
            if abs(yb) > 1e-4:
                sgn_yb = 1.0 if yb > 0.0 else -1.0
                mag_yb = abs(yb)
                dx_pin = ax - bx
                dy_pin = ay - by
                d_pin = math.sqrt(dx_pin * dx_pin + dy_pin * dy_pin + 1e-4)
                pin_gate = _sigmoid_s(35.0 * (0.30 - d_pin))
                z_tb = 8.0 * sgn_yb * ta_raw
                sp_tb = _softplus_s(z_tb) / 8.0
                sig_tb = _sigmoid_s(z_tb)
                ta = ta_raw * (1.0 - 0.78 * mag_yb * pin_gate) - sgn_yb * 0.20 * mag_yb * pin_gate * sp_tb
                j_unjam_k = 4.5 * mag_yb * pin_gate
                pin_cache = (sgn_yb, mag_yb, ta_raw, dx_pin, dy_pin, d_pin, pin_gate, sp_tb, sig_tb)
            else:
                ta = ta_raw
                pin_cache = None
            fb = 0.5 * (ub_l + ub_r)
            tb = 0.5 * (ub_r - ub_l)

            a_curr_x, a_curr_y = ax, ay
            sub_caches: list[Any] = []

            for _ in range(nsub):
                vf_a = ca * avx + sa * avy
                vl_a = -sa * avx + ca * avy
                th_fa = math.tanh(k_fwd * (own_drv * v_max * fa - vf_a) * inv_af_a)
                th_la = math.tanh((k_lat * vl_a) * inv_al_a)
                af_a = a_fwd_a * th_fa
                al_a = -a_lat_a * th_la
                spd_a = math.sqrt(avx * avx + avy * avy + 1e-4)
                dd_ax = ca * af_a - sa * al_a - a_coul * avx / spd_a
                dd_ay = sa * af_a + ca * al_a - a_coul * avy / spd_a
                th_wa = math.tanh(k_yaw * (own_drv * w_max * ta - ava) * inv_wa_a)
                dd_wa = w_acc_a * th_wa

                vf_b = cb * bvx + sb * bvy
                vl_b = -sb * bvx + cb * bvy
                th_fb = math.tanh(k_fwd * (opp_drv * v_max * fb - vf_b) * inv_af)
                th_lb = math.tanh((k_lat * vl_b) * inv_al)
                af_b = a_fwd_max * th_fb
                al_b = -a_lat_max * th_lb
                spd_b = math.sqrt(bvx * bvx + bvy * bvy + 1e-4)
                dd_bx = cb * af_b - sb * al_b - a_coul * bvx / spd_b
                dd_by = sb * af_b + cb * al_b - a_coul * bvy / spd_b
                th_wb = math.tanh(k_yaw * (opp_drv * w_max * tb - bva) * inv_wa)
                dd_wb = w_acc_max * th_wb

                dx = (ax + x_off * ca) - (bx + x_off * cb)
                dy = (ay + x_off * sa) - (by + x_off * sb)
                vrx = avx - bvx
                vry = avy - bvy

                fx1, fy1, tau_b, c1 = self._l4_contact_fwd(
                    dx, dy, sb, cb, vrx, vry, hx, hy, x_off, r_pad, c_sdf, k_pen, k_imp, mu_col, k_tau_b
                )
                fx2, fy2, tau_a, c2 = self._l4_contact_fwd(
                    -dx, -dy, sa, ca, -vrx, -vry, hx, hy, x_off, r_pad, c_sdf, k_pen, k_imp, mu_col, k_tau_a
                )
                fx = 0.5 * (fx1 - fx2)
                fy = 0.5 * (fy1 - fy2)

                avx_n = avx + dt_s * (dd_ax + w_a * fx)
                avy_n = avy + dt_s * (dd_ay + w_a * fy)
                ava_n = ava + dt_s * (dd_wa + w_a * tau_a)

                bvx_n = bvx + dt_s * (dd_bx - w_b * fx)
                bvy_n = bvy + dt_s * (dd_by - w_b * fy)
                bva_n = bva + dt_s * (dd_wb + w_b * tau_b)

                ax_n = ax + dt_s * avx_n
                ay_n = ay + dt_s * avy_n
                dth_a = dt_s * ava_n
                cd_a, sd_a = math.cos(dth_a), math.sin(dth_a)
                sa_u = sa * cd_a + ca * sd_a
                ca_u = ca * cd_a - sa * sd_a
                inv_a = 1.0 / math.sqrt(sa_u * sa_u + ca_u * ca_u + 1e-12)
                sa_n, ca_n = sa_u * inv_a, ca_u * inv_a

                bx_n = bx + dt_s * bvx_n
                by_n = by + dt_s * bvy_n
                dth_b = dt_s * bva_n
                cd_b, sd_b = math.cos(dth_b), math.sin(dth_b)
                sb_u = sb * cd_b + cb * sd_b
                cb_u = cb * cd_b - sb * sd_b
                inv_b = 1.0 / math.sqrt(sb_u * sb_u + cb_u * cb_u + 1e-12)
                sb_n, cb_n = sb_u * inv_b, cb_u * inv_b

                sub_caches.append((
                    sa, ca, avx, avy, af_a, al_a, spd_a, th_fa, th_la, th_wa,
                    sb, cb, bvx, bvy, af_b, al_b, spd_b, th_fb, th_lb, th_wb,
                    c1, c2,
                    cd_a, sd_a, sa_u, ca_u, inv_a,
                    cd_b, sd_b, sb_u, cb_u, inv_b,
                ))
                ax, ay, sa, ca, avx, avy, ava = ax_n, ay_n, sa_n, ca_n, avx_n, avy_n, ava_n
                bx, by, sb, cb, bvx, bvy, bva = bx_n, by_n, sb_n, cb_n, bvx_n, bvy_n, bva_n

            if store_traj:
                self.last_traj_a[k + 1] = (ax, ay)
                self.last_traj_b[k + 1] = (bx, by)
                self.last_states[k + 1] = (ax, ay, sa, ca, avx, avy, ava, bx, by, sb, cb, bvx, bvy, bva)

            a_lag2_x, a_lag2_y = a_lag1_x, a_lag1_y
            a_lag1_x, a_lag1_y = a_curr_x, a_curr_y

            # Step cost & cache (with outward-velocity Control Barrier Function)
            tw = float(self._tw[k])
            ra = math.sqrt(ax * ax + ay * ay + 1e-6)
            v_out = (ax * avx + ay * avy) / ra
            z_vo = 10.0 * v_out
            vo_pos = _softplus_s(z_vo) * 0.1
            sig_vo = _sigmoid_s(z_vo)
            r_cbf = ra + tau_cbf * vo_pos
            z_out = 24.0 * (r_cbf - safe_r)
            pen_out = _softplus_s(z_out) / 24.0
            sig_out = _sigmoid_s(z_out)
            z_ed = 12.0 * (ra - 0.48)
            pen_ed = _softplus_s(z_ed) / 12.0
            sig_ed = _sigmoid_s(z_ed)
            j_safe = (
                cfg.w_self_out * (pen_out * pen_out + 0.15 * pen_out)
                + cfg.w_self_edge * (pen_ed * pen_ed)
                + cfg.w_search_center * unc * (ax * ax + ay * ay)
            )

            rb = math.sqrt(bx * bx + by * by + 1e-6)
            z_br = 14.0 * (rb - opp_ring_th)
            pen_br = _softplus_s(z_br) / 14.0
            sig_br = _sigmoid_s(z_br)
            dom_s = _sigmoid_s(10.0 * (rb - ra + 0.08))
            dom = 0.25 + 0.75 * dom_s
            pr = float(self._push_ramp[k])
            j_push_raw = pr * (-cfg.w_opp_out * rb - cfg.w_opp_ring * pen_br)
            j_push = dom * j_push_raw

            z_po = 12.0 * (ra - rb - 0.06)
            pen_po = _softplus_s(z_po) / 12.0
            sig_po = _sigmoid_s(z_po)
            z_pe = 10.0 * (ra - 0.44)
            pen_pe = _softplus_s(z_pe) / 10.0
            sig_pe = _sigmoid_s(z_pe)
            j_pin = cfg.w_pin * pen_po * pen_pe

            rb_s = math.sqrt(bx * bx + by * by + 0.04)
            px_atk = bx - 0.15 * (bx / rb_s)
            py_atk = by - 0.15 * (by / rb_s)
            ex_atk = ax - px_atk
            ey_atk = ay - py_atk
            d_atk = math.sqrt(ex_atk * ex_atk + ey_atk * ey_atk + 0.01)

            dab_x = bx - ax
            dab_y = by - ay
            d_ab = math.sqrt(dab_x * dab_x + dab_y * dab_y + 0.01)
            cos_face = (ca * dab_x + sa * dab_y) / d_ab
            ar = float(self._app_ramp[k])
            j_prag = cert * (j_push + j_pin + ar * (cfg.w_approach * d_atk + cfg.w_face * (1.0 - cos_face)))

            epi_cache = None
            j_epi = 0.0
            if unc > 1e-4 and k in self._epi_set:
                dx_g = gx_arr - ax
                dy_g = gy_arr - ay
                d_g = np.sqrt(dx_g * dx_g + dy_g * dy_g + 1e-4)
                cos_g = (ca * dx_g + sa * dy_g) / d_g
                sig_g = _sigmoid_arr(8.0 * (cos_g - 0.55))
                s1 = 0.175 * (1.0 + cos_g) + 0.65 * sig_g
                s2 = _sigmoid_arr(15.0 * (d_g - 0.14))
                vis = s1 * s2
                j_epi = -cfg.w_epistemic * unc * self._epi_scale * float(np.dot(grid_p, vis))
                epi_cache = (dx_g, dy_g, d_g, cos_g, sig_g, s1, s2)

            uk_l, uk_r = float(u_plan[k, 0]), float(u_plan[k, 1])
            du_l = uk_l - u_prev_l
            du_r = uk_r - u_prev_r
            j_act = cfg.w_du * (du_l * du_l + du_r * du_r) + cfg.w_u * (uk_l * uk_l + uk_r * uk_r)
            cost += tw * (j_safe + j_prag + j_epi + j_unjam_k) + j_act
            u_prev_l, u_prev_r = uk_l, uk_r

            cost_cache = (
                ax, ay, sa, ca, avx, avy, bx, by, ra, v_out, sig_vo, pen_out, sig_out, pen_ed, sig_ed,
                rb, sig_br, dom_s, dom, j_push_raw, pen_po, sig_po, pen_pe, sig_pe,
                rb_s, ex_atk, ey_atk, d_atk, dab_x, dab_y, d_ab, cos_face,
                epi_cache, du_l, du_r, uk_l, uk_r,
            )
            step_tape.append((opp_cache, pin_cache, sub_caches, cost_cache))

        # --------------------------------------------------------------
        # Reverse-mode BPTT pass (k = H-1 down to 0)
        # --------------------------------------------------------------
        g_ax = g_ay = g_sa = g_ca = g_avx = g_avy = g_ava = 0.0
        g_bx = g_by = g_sb = g_cb = g_bvx = g_bvy = g_bva = 0.0
        g_u_plan = np.zeros((H, 2), dtype=np.float64)
        # Lagged gradient buffers for opponent aim_xy = a_{k-2}
        g_aim_prev1_x = g_aim_prev1_y = 0.0
        g_aim_prev2_x = g_aim_prev2_y = 0.0

        for k in range(H - 1, -1, -1):
            opp_cache, pin_cache, sub_caches, cost_cache = step_tape[k]
            (
                ax_e, ay_e, sa_e, ca_e, avx_e, avy_e, bx_e, by_e, ra, v_out, sig_vo, pen_out, sig_out, pen_ed, sig_ed,
                rb, sig_br, dom_s, dom, j_push_raw, pen_po, sig_po, pen_pe, sig_pe,
                rb_s, ex_atk, ey_atk, d_atk, dab_x, dab_y, d_ab, cos_face,
                epi_cache, du_l, du_r, uk_l, uk_r,
            ) = cost_cache
            tw = float(self._tw[k])
            ar = float(self._app_ramp[k])

            # Action smoothness & effort cost grads
            g_u_plan[k, 0] += 2.0 * cfg.w_du * du_l + 2.0 * cfg.w_u * uk_l
            g_u_plan[k, 1] += 2.0 * cfg.w_du * du_r + 2.0 * cfg.w_u * uk_r
            if k > 0:
                g_u_plan[k - 1, 0] -= 2.0 * cfg.w_du * du_l
                g_u_plan[k - 1, 1] -= 2.0 * cfg.w_du * du_r

            # 1. Self safety Control Barrier Function (CBF) + uncertainty center-seeking grads
            g_rcbf = cfg.w_self_out * (2.0 * pen_out + 0.15) * sig_out * tw
            g_ra_safe = g_rcbf + cfg.w_self_edge * (2.0 * pen_ed) * sig_ed * tw
            g_vout = g_rcbf * tau_cbf * sig_vo
            inv_ra = 1.0 / ra
            g_sc = 2.0 * cfg.w_search_center * unc * tw
            g_ax += g_ra_safe * (ax_e * inv_ra) + g_vout * ((avx_e - v_out * ax_e * inv_ra) * inv_ra) + g_sc * ax_e
            g_ay += g_ra_safe * (ay_e * inv_ra) + g_vout * ((avy_e - v_out * ay_e * inv_ra) * inv_ra) + g_sc * ay_e
            g_avx += g_vout * (ax_e * inv_ra)
            g_avy += g_vout * (ay_e * inv_ra)

            # 2. Pragmatic Sumo grads (soft center-dominance gated push + edge anti-pinning)
            if cert > 0.0:
                ctw = cert * tw
                pr = float(self._push_ramp[k])
                d_dom = 0.75 * 10.0 * dom_s * (1.0 - dom_s)
                d_jpush_raw_drb = pr * (-cfg.w_opp_out - cfg.w_opp_ring * sig_br)
                d_jpush_drb = (dom * d_jpush_raw_drb + d_dom * j_push_raw) * ctw
                d_jpush_dra = (-d_dom * j_push_raw) * ctw

                d_jpin_dra = cfg.w_pin * (sig_po * pen_pe + pen_po * sig_pe) * ctw
                d_jpin_drb = -cfg.w_pin * (sig_po * pen_pe) * ctw

                g_ra_tot = d_jpush_dra + d_jpin_dra
                g_rb_tot = d_jpush_drb + d_jpin_drb
                g_ax += g_ra_tot * (ax_e / ra)
                g_ay += g_ra_tot * (ay_e / ra)
                g_bx += g_rb_tot * (bx_e / rb)
                g_by += g_rb_tot * (by_e / rb)

                # Approach to px_atk = bx - 0.15 * bx / rb_s
                g_datk = cfg.w_approach * ar * ctw
                g_ex = g_datk * (ex_atk / d_atk)
                g_ey = g_datk * (ey_atk / d_atk)
                g_ax += g_ex
                g_ay += g_ey
                g_px = -g_ex
                g_py = -g_ey
                inv_rbs = 1.0 / rb_s
                inv_rbs3 = inv_rbs * inv_rbs * inv_rbs
                dpx_dbx = 1.0 - 0.15 * (inv_rbs - bx_e * bx_e * inv_rbs3)
                dpx_dby = 0.15 * (bx_e * by_e * inv_rbs3)
                dpy_dbx = 0.15 * (bx_e * by_e * inv_rbs3)
                dpy_dby = 1.0 - 0.15 * (inv_rbs - by_e * by_e * inv_rbs3)
                g_bx += dpx_dbx * g_px + dpy_dbx * g_py
                g_by += dpx_dby * g_px + dpy_dby * g_py

                # Facing opponent: -w_face * ar * cos_face
                g_cf = -cfg.w_face * ar * ctw
                inv_dab = 1.0 / d_ab
                g_ca += g_cf * (dab_x * inv_dab)
                g_sa += g_cf * (dab_y * inv_dab)
                g_dabx = g_cf * ((ca_e - cos_face * dab_x * inv_dab) * inv_dab)
                g_daby = g_cf * ((sa_e - cos_face * dab_y * inv_dab) * inv_dab)
                g_bx += g_dabx
                g_by += g_daby
                g_ax -= g_dabx
                g_ay -= g_daby

            # 3. Epistemic FoV Active-Inference grads
            if epi_cache is not None:
                dx_g, dy_g, d_g, cos_g, sig_g, s1, s2 = epi_cache
                w_e = -cfg.w_epistemic * unc * self._epi_scale * tw
                g_vis = w_e * grid_p
                g_cos = g_vis * s2 * (0.175 + 5.2 * sig_g * (1.0 - sig_g))
                g_dg = g_vis * s1 * 15.0 * s2 * (1.0 - s2)

                inv_dg = 1.0 / d_g
                g_ca += float(np.dot(g_cos, dx_g * inv_dg))
                g_sa += float(np.dot(g_cos, dy_g * inv_dg))
                g_dxg = g_cos * ((ca_e - cos_g * dx_g * inv_dg) * inv_dg) + g_dg * (dx_g * inv_dg)
                g_dyg = g_cos * ((sa_e - cos_g * dy_g * inv_dg) * inv_dg) + g_dg * (dy_g * inv_dg)
                g_ax -= float(np.sum(g_dxg))
                g_ay -= float(np.sum(g_dyg))

            # Reverse through nsub physics substeps
            g_fa = g_ta = g_fb = g_tb = 0.0
            for sub in range(nsub - 1, -1, -1):
                (
                    sa0, ca0, avx0, avy0, af_a, al_a, spd_a, th_fa, th_la, th_wa,
                    sb0, cb0, bvx0, bvy0, af_b, al_b, spd_b, th_fb, th_lb, th_wb,
                    c1, c2,
                    cd_a, sd_a, sa_u, ca_u, inv_a,
                    cd_b, sd_b, sb_u, cb_u, inv_b,
                ) = sub_caches[sub]

                # Normalization sa_n = sa_u * inv_a, ca_n = ca_u * inv_a
                inv_a2 = inv_a * inv_a
                dot_a = (sa_u * g_sa + ca_u * g_ca) * inv_a2
                g_sa_u = (g_sa - sa_u * dot_a) * inv_a
                g_ca_u = (g_ca - ca_u * dot_a) * inv_a
                # sa_u = sa0*cd_a + ca0*sd_a, ca_u = ca0*cd_a - sa0*sd_a
                g_sa0 = cd_a * g_sa_u - sd_a * g_ca_u
                g_ca0 = sd_a * g_sa_u + cd_a * g_ca_u
                g_dtha = (ca0 * cd_a - sa0 * sd_a) * g_sa_u + (-sa0 * cd_a - ca0 * sd_a) * g_ca_u

                inv_b2 = inv_b * inv_b
                dot_b = (sb_u * g_sb + cb_u * g_cb) * inv_b2
                g_sb_u = (g_sb - sb_u * dot_b) * inv_b
                g_cb_u = (g_cb - cb_u * dot_b) * inv_b
                g_sb0 = cd_b * g_sb_u - sd_b * g_cb_u
                g_cb0 = sd_b * g_sb_u + cd_b * g_cb_u
                g_dthb = (cb0 * cd_b - sb0 * sd_b) * g_sb_u + (-sb0 * cd_b - cb0 * sd_b) * g_cb_u

                # Position & angle integration: ax_n = ax + dt_s * avx_n
                g_avx_n = g_avx + dt_s * g_ax
                g_avy_n = g_avy + dt_s * g_ay
                g_ava_n = g_ava + dt_s * g_dtha
                g_bvx_n = g_bvx + dt_s * g_bx
                g_bvy_n = g_bvy + dt_s * g_by
                g_bva_n = g_bva + dt_s * g_dthb

                # Velocity updates: avx_n = avx0 + dt_s * (dd_ax + w_a * fx)
                g_dd_ax = dt_s * g_avx_n
                g_dd_ay = dt_s * g_avy_n
                g_dd_wa = dt_s * g_ava_n
                g_dd_bx = dt_s * g_bvx_n
                g_dd_by = dt_s * g_bvy_n
                g_dd_wb = dt_s * g_bva_n

                g_fx = dt_s * (w_a * g_avx_n - w_b * g_bvx_n)
                g_fy = dt_s * (w_a * g_avy_n - w_b * g_bvy_n)
                g_tau_a = dt_s * w_a * g_ava_n
                g_tau_b = dt_s * w_b * g_bva_n

                # Contact 1 (A vs B box): fx += 0.5*fx1, fy += 0.5*fy1, tau_b
                g_dx1, g_dy1, g_sb1, g_cb1, g_vrx1, g_vry1 = self._l4_contact_bwd(
                    0.5 * g_fx, 0.5 * g_fy, g_tau_b, c1, x_off, c_sdf, k_pen, k_imp, mu_col, k_tau_b
                )
                # Contact 2 (B vs A box): fx += -0.5*fx2, fy += -0.5*fy2, tau_a; inputs (-dx,-dy,sa0,ca0,-vrx,-vry)
                g_ndx2, g_ndy2, g_sa2, g_ca2, g_nvrx2, g_nvry2 = self._l4_contact_bwd(
                    -0.5 * g_fx, -0.5 * g_fy, g_tau_a, c2, x_off, c_sdf, k_pen, k_imp, mu_col, k_tau_a
                )
                g_dx_c = g_dx1 - g_ndx2
                g_dy_c = g_dy1 - g_ndy2
                g_vrx_c = g_vrx1 - g_nvrx2
                g_vry_c = g_vry1 - g_nvry2

                # dx = (ax + x_off*ca0) - (bx + x_off*cb0)
                g_ax += g_dx_c
                g_ay += g_dy_c
                g_bx -= g_dx_c
                g_by -= g_dy_c
                g_ca0 += x_off * g_dx_c + g_ca2
                g_sa0 += x_off * g_dy_c + g_sa2
                g_cb0 += -x_off * g_dx_c + g_cb1
                g_sb0 += -x_off * g_dy_c + g_sb1

                # Bot A traction-saturated drive & Coulomb friction
                inv_sa = 1.0 / spd_a
                inv_sa3 = inv_sa * inv_sa * inv_sa
                g_af_a = ca0 * g_dd_ax + sa0 * g_dd_ay
                g_al_a = -sa0 * g_dd_ax + ca0 * g_dd_ay
                g_ca0 += af_a * g_dd_ax + al_a * g_dd_ay
                g_sa0 += -al_a * g_dd_ax + af_a * g_dd_ay
                dot_ca = avx0 * g_dd_ax + avy0 * g_dd_ay
                g_avx0 = g_avx_n + g_vrx_c - a_coul * (g_dd_ax * inv_sa - avx0 * dot_ca * inv_sa3)
                g_avy0 = g_avy_n + g_vry_c - a_coul * (g_dd_ay * inv_sa - avy0 * dot_ca * inv_sa3)
                s_fa = 1.0 - th_fa * th_fa
                s_la = 1.0 - th_la * th_la
                s_wa = 1.0 - th_wa * th_wa
                g_fa += k_fwd * own_drv * v_max * s_fa * g_af_a
                g_vf_a = -k_fwd * s_fa * g_af_a
                g_vl_a = -k_lat * s_la * g_al_a
                g_ca0 += avx0 * g_vf_a + avy0 * g_vl_a
                g_sa0 += avy0 * g_vf_a - avx0 * g_vl_a
                g_avx0 += ca0 * g_vf_a - sa0 * g_vl_a
                g_avy0 += sa0 * g_vf_a + ca0 * g_vl_a
                g_ta += k_yaw * own_drv * w_max * s_wa * g_dd_wa
                g_ava0 = g_ava_n - k_yaw * s_wa * g_dd_wa

                # Bot B traction-saturated drive & Coulomb friction
                inv_sb = 1.0 / spd_b
                inv_sb3 = inv_sb * inv_sb * inv_sb
                g_af_b = cb0 * g_dd_bx + sb0 * g_dd_by
                g_al_b = -sb0 * g_dd_bx + cb0 * g_dd_by
                g_cb0 += af_b * g_dd_bx + al_b * g_dd_by
                g_sb0 += -al_b * g_dd_bx + af_b * g_dd_by
                dot_cb = bvx0 * g_dd_bx + bvy0 * g_dd_by
                g_bvx0 = g_bvx_n - g_vrx_c - a_coul * (g_dd_bx * inv_sb - bvx0 * dot_cb * inv_sb3)
                g_bvy0 = g_bvy_n - g_vry_c - a_coul * (g_dd_by * inv_sb - bvy0 * dot_cb * inv_sb3)
                s_fb = 1.0 - th_fb * th_fb
                s_lb = 1.0 - th_lb * th_lb
                s_wb = 1.0 - th_wb * th_wb
                g_fb += k_fwd * opp_drv * v_max * s_fb * g_af_b
                g_vf_b = -k_fwd * s_fb * g_af_b
                g_vl_b = -k_lat * s_lb * g_al_b
                g_cb0 += bvx0 * g_vf_b + bvy0 * g_vl_b
                g_sb0 += bvy0 * g_vf_b - bvx0 * g_vl_b
                g_bvx0 += cb0 * g_vf_b - sb0 * g_vl_b
                g_bvy0 += sb0 * g_vf_b + cb0 * g_vl_b
                g_tb += k_yaw * opp_drv * w_max * s_wb * g_dd_wb
                g_bva0 = g_bva_n - k_yaw * s_wb * g_dd_wb

                g_sa, g_ca, g_avx, g_avy, g_ava = g_sa0, g_ca0, g_avx0, g_avy0, g_ava0
                g_sb, g_cb, g_bvx, g_bvy, g_bva = g_sb0, g_cb0, g_bvx0, g_bvy0, g_bva0

            # Deliver lagged opponent-pursuit gradient into A's position at start of step k
            g_ax += g_aim_prev2_x
            g_ay += g_aim_prev2_y
            g_aim_prev2_x, g_aim_prev2_y = g_aim_prev1_x, g_aim_prev1_y

            # Reverse through smooth opponent pursuit policy -> (bx, by, sb, cb) and lagged aim_xy
            (
                bx_o, by_o, sb_o, cb_o, odx, ody, odist, cos_e, sin_e, th_t,
                align_gate, rb0, outw, edge_b, in_gate, safe_gate, m_bl, m_br,
            ) = opp_cache
            g_ubl = 0.5 * (g_fb - g_tb) * m_bl
            g_ubr = 0.5 * (g_fb + g_tb) * m_br
            g_fwd = g_ubl + g_ubr
            g_trn = g_ubr - g_ubl

            # turn_cmd = opp_str * tanh(1.6 * sin_e * (1.35 - 0.35 * cos_e))
            g_arg_t = opp_str * (1.0 - th_t * th_t) * g_trn
            g_sine = 1.6 * (1.35 - 0.35 * cos_e) * g_arg_t
            g_cose = -1.6 * 0.35 * sin_e * g_arg_t

            # fwd_cmd = opp_chg * align_gate * safe_gate
            g_align = opp_chg * safe_gate * g_fwd
            g_sgate = opp_chg * align_gate * g_fwd
            g_cose += 5.0 * align_gate * (1.0 - align_gate) * g_align

            # safe_gate = edge_b + (1 - edge_b) * in_gate
            g_edge = (1.0 - in_gate) * g_sgate
            g_ing = (1.0 - edge_b) * g_sgate
            g_rb0 = -18.0 * edge_b * (1.0 - edge_b) * g_edge
            g_outw = -4.0 * in_gate * (1.0 - in_gate) * g_ing

            # outw = (bx*cb + by*sb) / rb0
            inv_rb0 = 1.0 / rb0
            g_cb += (bx_o * inv_rb0) * g_outw
            g_sb += (by_o * inv_rb0) * g_outw
            g_bx += ((cb_o - outw * bx_o * inv_rb0) * inv_rb0) * g_outw + (bx_o * inv_rb0) * g_rb0
            g_by += ((sb_o - outw * by_o * inv_rb0) * inv_rb0) * g_outw + (by_o * inv_rb0) * g_rb0

            # cos_e = (cb*odx + sb*ody)/odist, sin_e = (-sb*odx + cb*ody)/odist
            inv_od = 1.0 / odist
            g_cb += (odx * inv_od) * g_cose + (ody * inv_od) * g_sine
            g_sb += (ody * inv_od) * g_cose - (odx * inv_od) * g_sine
            g_odx = ((cb_o - cos_e * odx * inv_od) * g_cose + (-sb_o - sin_e * odx * inv_od) * g_sine) * inv_od
            g_ody = ((sb_o - cos_e * ody * inv_od) * g_cose + (cb_o - sin_e * ody * inv_od) * g_sine) * inv_od
            g_bx -= g_odx
            g_by -= g_ody
            g_aim_prev1_x, g_aim_prev1_y = g_odx, g_ody

            # Reverse contact-gated yaw-jam & unjam-mobility cost -> ta_raw & (ax, ay, bx, by)
            if pin_cache is not None:
                sgn_yb, mag_yb, ta_raw_k, dx_pin, dy_pin, d_pin, pin_gate, sp_tb, sig_tb = pin_cache
                g_pin_gate = -(0.78 * ta_raw_k + sgn_yb * 0.20 * sp_tb) * mag_yb * g_ta + 4.5 * mag_yb * tw
                g_dpin = -35.0 * pin_gate * (1.0 - pin_gate) * g_pin_gate
                inv_dp = 1.0 / d_pin
                g_ax += g_dpin * (dx_pin * inv_dp)
                g_ay += g_dpin * (dy_pin * inv_dp)
                g_bx -= g_dpin * (dx_pin * inv_dp)
                g_by -= g_dpin * (dy_pin * inv_dp)
                g_ta = g_ta * (1.0 - mag_yb * pin_gate * (0.78 + 0.20 * sig_tb))

            # Reverse motor trim & motor latency: u_eff[k] -> u_plan[k-1], u_plan[k-2]
            g_ual = 0.5 * (g_fa - g_ta) * (1.0 + trim)
            g_uar = 0.5 * (g_fa + g_ta) * (1.0 - trim)
            if k >= 1:
                g_u_plan[k - 1, 0] += alpha * g_ual
                g_u_plan[k - 1, 1] += alpha * g_uar
            if k >= 2:
                g_u_plan[k - 2, 0] += one_m_a * g_ual
                g_u_plan[k - 2, 1] += one_m_a * g_uar

        g_uk = self._WT @ g_u_plan
        g_z = g_uk * (1.0 - u_knots * u_knots)
        return float(cost), g_z.reshape(-1)

    # ------------------------------------------------------------------
    # Full Two-Stage Plan Step (Halton CEM -> Two-Loop L-BFGS)
    # ------------------------------------------------------------------
    def plan(
        self,
        s0: np.ndarray,
        u_prev2: np.ndarray,
        u_prev1: np.ndarray,
        a_hist2: np.ndarray,
        a_hist1: np.ndarray,
        online: OnlineEstimate,
        cert: float,
        grid_xy: np.ndarray,
        grid_p: np.ndarray,
    ) -> np.ndarray:
        """Compute optimal motor duty ``[u_left, u_right]`` for the current 20 Hz tick."""
        K = self.cfg.n_knots
        D = K * 2
        n_halton = self.cfg.cem_samples

        # --- Stage 1: Vectorized 4-Knot Halton CEM ---
        mean = self._z_warm.reshape(-1).copy()
        std = np.full(D, 0.95, dtype=np.float64)

        best_z = mean.copy()
        best_c = float("inf")

        for it in range(self.cfg.cem_iters):
            z_rand = np.clip(mean[None, :] + std[None, :] * self._halton_z, -2.5, 2.5).reshape(n_halton, K, 2)
            if it == 0:
                cand = np.concatenate([self._seed_knots, self._z_warm[None, :, :], z_rand], axis=0)
            else:
                cand = np.concatenate([best_z.reshape(1, K, 2), z_rand], axis=0)
            costs = self._eval_batch(s0, cand, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, grid_xy, grid_p)
            order = np.argsort(costs)
            if float(costs[order[0]]) < best_c:
                best_c = float(costs[order[0]])
                best_z = cand[order[0]].reshape(-1).copy()
            elites = cand[order[: self.cfg.cem_elites]].reshape(self.cfg.cem_elites, D)
            if it == 0:
                # Roll out top-5 diverse CEM candidates once for world-model visualization
                top_z = cand[order[:5]]
                self.last_cem_trajs_a = self._rollout_xy_batch(
                    s0, top_z, u_prev2, u_prev1, a_hist2, a_hist1, online
                )
            # Unimodal elite clustering around best_z prevents symmetric L/R Matador modes
            # from averaging out into a straight head-on crash!
            dists_e = np.linalg.norm(elites - best_z[None, :], axis=1)
            k_near = max(4, self.cfg.cem_elites // 2)
            near_elites = elites[np.argsort(dists_e)[:k_near]]
            mean = near_elites.mean(axis=0)
            std = np.maximum(near_elites.std(axis=0), 0.14)

        # --- Stage 2: Exact Reverse-Mode BPTT Two-Loop L-BFGS ---
        z = best_z.copy()
        f_val, g = self.value_and_grad(z, s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, grid_xy, grid_p)
        s_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        rho_list: list[float] = []
        m_mem = self.cfg.lbfgs_mem

        for _ in range(self.cfg.lbfgs_iters):
            if float(np.linalg.norm(g)) < 1e-4:
                break
            q = g.copy()
            a_hist: list[float] = []
            for si, yi, ri in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
                ai = ri * float(np.dot(si, q))
                a_hist.append(ai)
                q = q - ai * yi
            if y_list:
                ys = float(np.dot(y_list[-1], s_list[-1]))
                yy = float(np.dot(y_list[-1], y_list[-1]))
                gamma = ys / max(yy, 1e-12)
            else:
                gamma = 0.25 / max(float(np.linalg.norm(g)), 1.0)
            r = gamma * q
            for si, yi, ri, ai in zip(s_list, y_list, rho_list, reversed(a_hist)):
                bi = ri * float(np.dot(yi, r))
                r = r + si * (ai - bi)
            d = -r
            dg = float(np.dot(d, g))
            if dg >= 0.0:
                d = -g
                dg = -float(np.dot(g, g))

            # Backtracking Armijo line search (fast, capped at 5 probes)
            step = 1.0
            accepted = False
            z_new = z
            f_new = f_val
            g_new = g
            for _ls in range(5):
                cand_z = np.clip(z + step * d, -2.8, 2.8)
                fc, gc = self.value_and_grad(
                    cand_z, s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, grid_xy, grid_p
                )
                if fc <= f_val + 1e-4 * step * dg:
                    z_new, f_new, g_new = cand_z, fc, gc
                    accepted = True
                    break
                step *= 0.4
            if not accepted:
                break

            sk = z_new - z
            yk = g_new - g
            sy = float(np.dot(sk, yk))
            if sy > 1e-9:
                if len(s_list) >= m_mem:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)
                s_list.append(sk)
                y_list.append(yk)
                rho_list.append(1.0 / sy)
            z, f_val, g = z_new, f_new, g_new

        # Store final rolled-out trajectory for overlay & shift warm start forward
        f_final, _ = self.value_and_grad(
            z, s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, grid_xy, grid_p, store_traj=True
        )
        self.last_cost = f_final
        z_mat = z.reshape(K, 2)
        u_knots = np.tanh(z_mat)
        u_plan = self._W @ u_knots

        # Shift warm start slightly forward along the spline
        self._z_warm[:-1] = 0.7 * z_mat[:-1] + 0.3 * z_mat[1:]
        self._z_warm[-1] = z_mat[-1]
        return np.clip(u_plan[0], -1.0, 1.0).astype(np.float32)

    def _rollout_xy_batch(
        self,
        s0: np.ndarray,
        z_batch: np.ndarray,
        u_prev2: np.ndarray,
        u_prev1: np.ndarray,
        a_hist2: np.ndarray,
        a_hist1: np.ndarray,
        online: OnlineEstimate,
    ) -> np.ndarray:
        """Roll out a small batch ``z_batch (B, K, 2)`` and return bot-A XY paths ``(B, H+1, 2)``."""
        B = z_batch.shape[0]
        H = self.cfg.horizon
        p = self.wm
        u_plan = np.einsum("hk,bkd->bhd", self._W, np.tanh(z_batch))
        alpha = float(np.clip(2.0 - p.latency_steps, 0.0, 1.0))
        one_m_a = 1.0 - alpha

        s = np.repeat(s0[None, :], B, axis=0)
        a_lag2 = np.repeat(a_hist2[None, :], B, axis=0)
        a_lag1 = np.repeat(a_hist1[None, :], B, axis=0)
        out = np.empty((B, H + 1, 2), dtype=np.float64)
        out[:, 0, :] = s[:, :2]
        trim = float(online.motor_trim)
        for k in range(H):
            if k == 0:
                u_eff = np.repeat((one_m_a * u_prev2 + alpha * u_prev1)[None, :], B, axis=0)
            elif k == 1:
                u_eff = one_m_a * u_prev1[None, :] + alpha * u_plan[:, 0, :]
            else:
                u_eff = one_m_a * u_plan[:, k - 2, :] + alpha * u_plan[:, k - 1, :]
            if abs(trim) > 1e-6:
                u_eff = np.stack([u_eff[:, 0] * (1.0 + trim), u_eff[:, 1] * (1.0 - trim)], axis=-1)
            yb = float(online.yaw_block)
            if abs(yb) > 1e-4:
                sgn_yb = 1.0 if yb > 0.0 else -1.0
                mag_yb = abs(yb)
                d_pin = np.sqrt((s[:, 0] - s[:, 7]) ** 2 + (s[:, 1] - s[:, 8]) ** 2 + 1e-4)
                pin_gate = _sigmoid_arr(35.0 * (0.30 - d_pin))
                fa_k = 0.5 * (u_eff[:, 0] + u_eff[:, 1])
                ta_k = 0.5 * (u_eff[:, 1] - u_eff[:, 0])
                sp_tb = _softplus_arr(8.0 * sgn_yb * ta_k) / 8.0
                ta_mod = ta_k * (1.0 - 0.78 * mag_yb * pin_gate) - sgn_yb * 0.20 * mag_yb * pin_gate * sp_tb
                u_eff = np.stack([fa_k - ta_mod, fa_k + ta_mod], axis=-1)
            u_b = predict_opp_action_batch(s, a_lag2, online.opp_charge, online.opp_steer, self.cfg.ring_radius)
            a_curr = s[:, :2].copy()
            s = wm_step_numpy_batch(
                s, u_eff, u_b, p,
                own_drive=online.own_drive, own_grip=online.own_grip, motor_trim=0.0,
                opp_drive=online.opp_drive, opp_resistance=online.opp_resistance, opp_reach=online.opp_reach,
            )
            a_lag2, a_lag1 = a_lag1, a_curr
            out[:, k + 1, :] = s[:, :2]
        return out

    def act_from_observer(self, observer: SumoBeliefObserver) -> np.ndarray:
        """Convenience entrypoint taking all state, belief & online estimates from ``SumoBeliefObserver``."""
        u_prev2, u_prev1 = observer.latency_queue()
        hist = list(observer._a_pos_hist)
        a_hist2 = hist[0] if len(hist) >= 2 else observer.state[:2]
        a_hist1 = hist[-2] if len(hist) >= 2 else observer.state[:2]
        return self.plan(
            s0=observer.state,
            u_prev2=u_prev2,
            u_prev1=u_prev1,
            a_hist2=a_hist2,
            a_hist1=a_hist1,
            online=observer.online,
            cert=observer.grid.certainty(),
            grid_xy=observer.grid.active_xy,
            grid_p=observer.grid.prob,
        )


def run_grad_check(wm_params: WmParams | None = None, eps: float = 1e-6, seed: int = 0) -> dict[str, float]:
    """Verify exact BPTT analytic gradient vs central finite differences & batch forward parity."""
    rng = np.random.default_rng(seed)
    p = wm_params if wm_params is not None else WmParams()
    planner = WspSumoPlanner(p)
    obs = SumoBeliefObserver(p)
    obs.reset()

    # Contact-rich + active-inference test state (tests L4 contact, torque, opponent lag, and EFE grid)
    s0 = np.array(
        [-0.14, 0.04, math.sin(0.25), math.cos(0.25), 0.55, 0.10, 0.8,
         0.10, -0.02, math.sin(2.9), math.cos(2.9), -0.45, 0.08, -0.6],
        dtype=np.float64,
    )
    u_prev2 = np.array([0.4, 0.6], dtype=np.float64)
    u_prev1 = np.array([0.7, 0.5], dtype=np.float64)
    a_hist2 = np.array([-0.19, 0.03], dtype=np.float64)
    a_hist1 = np.array([-0.16, 0.035], dtype=np.float64)
    online = OnlineEstimate(
        own_drive=1.08, own_grip=0.78, motor_trim=0.09, opp_drive=1.12,
        opp_resistance=1.65, opp_reach=0.014, opp_charge=0.75, opp_steer=0.70, yaw_block=0.85,
    )
    z = rng.uniform(-0.9, 0.9, size=planner.cfg.n_knots * 2)

    # Test with partial certainty so BOTH pragmatic and epistemic terms have active gradients!
    cert = 0.65
    val_s, grad_a = planner.value_and_grad(
        z, s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, obs.grid.active_xy, obs.grid.prob
    )
    val_b = float(
        planner._eval_batch(
            s0, z.reshape(1, -1, 2), u_prev2, u_prev1, a_hist2, a_hist1, online, cert, obs.grid.active_xy, obs.grid.prob
        )[0]
    )
    fwd_diff = abs(val_s - val_b)

    grad_fd = np.zeros_like(z)
    for i in range(len(z)):
        zp = z.copy()
        zm = z.copy()
        zp[i] += eps
        zm[i] -= eps
        fp, _ = planner.value_and_grad(
            zp, s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, obs.grid.active_xy, obs.grid.prob
        )
        fm, _ = planner.value_and_grad(
            zm, s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, obs.grid.active_xy, obs.grid.prob
        )
        grad_fd[i] = (fp - fm) / (2.0 * eps)

    rel_err = float(np.linalg.norm(grad_a - grad_fd) / max(np.linalg.norm(grad_fd), 1e-12))
    max_abs = float(np.max(np.abs(grad_a - grad_fd)))

    # Benchmark full plan() wall-clock speed
    t0 = time.perf_counter()
    n_runs = 20
    for _ in range(n_runs):
        planner.plan(s0, u_prev2, u_prev1, a_hist2, a_hist1, online, cert, obs.grid.active_xy, obs.grid.prob)
    ms_per_step = 1000.0 * (time.perf_counter() - t0) / n_runs

    return {
        "fwd_batch_diff": fwd_diff,
        "grad_rel_l2": rel_err,
        "grad_max_abs": max_abs,
        "ms_per_step": ms_per_step,
        "hz": 1000.0 / max(ms_per_step, 1e-6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="WSP Sumo Gradient-Based Planner verification & benchmark.")
    parser.add_argument("--wm", type=str, default=str(DEFAULT_WM_PATH), help="Path to fitted WmParams JSON")
    parser.add_argument("--grad-check", action="store_true", help="Verify exact reverse-mode BPTT gradients")
    args = parser.parse_args()

    wm_p = WmParams.load(args.wm) if DEFAULT_WM_PATH.exists() or args.wm != str(DEFAULT_WM_PATH) else WmParams()
    res = run_grad_check(wm_p)
    print(
        f"BPTT grad-check: rel_L2={res['grad_rel_l2']:.3e} | max_abs={res['grad_max_abs']:.3e} | "
        f"fwd_batch_diff={res['fwd_batch_diff']:.3e} | speed={res['ms_per_step']:.2f} ms/step ({res['hz']:.1f} Hz)"
    )
    if args.grad_check and (res["grad_rel_l2"] > 1e-5 or res["fwd_batch_diff"] > 1e-8):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
