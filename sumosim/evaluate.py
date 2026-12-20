"""Evaluation, PPO-v4 head-to-head benchmarking, and diagnostic video recording for WSP-Sumo.

Supports three control modes for our bot (``bot_a``):
  - ``--mode vision --encoder runs/wsp/wsp_encoder.pt`` : full camera-only WSP (Encoder -> Observer/Belief -> BPTT Planner)
  - ``--mode gt``                                       : privileged 14D state -> Online Estimators -> BPTT Planner
  - ``--mode gt-fov``                                   : 125-deg FoV-masked GT -> 2D Belief Grid -> EFE BPTT Planner

Opponents (``--opponent``):
  ``stationary``, ``random``, ``scripted``, ``mixed``, ``self`` (WSP vs WSP), or path to an archived
  PPO ``.zip`` checkpoint (e.g. ``runs/baselines/ppo_v4_final.zip``).
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from sumosim.env import JetBotSumoEnv
from sumosim.opponents import BotState, load_ppo_baseline
from sumosim.realism import ARENA_RADIUS
from sumosim.scene import DEFAULT_RAMP_STL_PATH, DEFAULT_STL_PATH
from sumosim.wsp_belief import EgoObservation, SumoBeliefObserver
from sumosim.wsp_encoder import DEFAULT_ENC_DIR, WspEgoEncoder, load_encoder
from sumosim.wsp_planner import PlannerConfig, WspSumoPlanner
from sumosim.wsp_wm import DEFAULT_WM_PATH, WmParams


class WspController:
    """Complete WSP controller bundling optional Ego-Encoder, Belief Observer & BPTT Planner."""

    def __init__(
        self,
        wm_params: WmParams,
        mode: str = "gt",
        encoder: WspEgoEncoder | None = None,
        planner_cfg: PlannerConfig | None = None,
        ring_radius: float = ARENA_RADIUS,
        device: str = "cpu",
    ) -> None:
        if mode not in ("vision", "gt", "gt-fov"):
            raise ValueError(f"Unknown mode '{mode}' (choose 'vision', 'gt', or 'gt-fov')")
        if mode == "vision" and encoder is None:
            raise ValueError("Vision mode requires a loaded WspEgoEncoder.")
        self.mode = mode
        self.encoder = encoder.to(device).eval() if encoder is not None else None
        self.device = device
        self.observer = SumoBeliefObserver(wm_params=wm_params, ring_radius=ring_radius)
        self.planner = WspSumoPlanner(wm_params=wm_params, cfg=planner_cfg)
        self.last_ego_obs: EgoObservation | None = None
        self._prev_obs_rgb: np.ndarray | None = None
        self.last_plan_ms: float = 0.0
        self.last_enc_ms: float = 0.0
        self.last_action: np.ndarray = np.zeros(2, dtype=np.float32)

    def reset(self) -> None:
        self.observer.reset()
        self.planner.reset()
        self.last_ego_obs = None
        self._prev_obs_rgb = None
        self.last_plan_ms = 0.0
        self.last_enc_ms = 0.0
        self.last_action = np.zeros(2, dtype=np.float32)

    def act(self, obs_rgb: np.ndarray, wsp_state_gt: np.ndarray | None = None) -> np.ndarray:
        if self.mode == "vision":
            assert self.encoder is not None
            t0 = time.perf_counter()
            ego = self.encoder.predict_frame(obs_rgb, device=self.device, prev_frame_hwc_u8=self._prev_obs_rgb)
            self._prev_obs_rgb = obs_rgb.copy()
            self.last_enc_ms = (time.perf_counter() - t0) * 1000.0
            self.last_ego_obs = ego
            self.observer.update_from_ego(ego)
        else:
            if wsp_state_gt is None:
                raise ValueError("GT mode requires wsp_state_gt from env info.")
            self.last_enc_ms = 0.0
            self.last_ego_obs = None
            self.observer.update_from_gt(wsp_state_gt, simulate_fov=(self.mode == "gt-fov"))

        t1 = time.perf_counter()
        action = self.planner.act_from_observer(self.observer)
        self.last_plan_ms = (time.perf_counter() - t1) * 1000.0
        self.observer.record_action(action)
        self.last_action = action
        return action


class WspOpponent:
    """Adapter allowing a ``WspController`` to drive ``bot_b`` (for WSP vs WSP self-play)."""

    uses_camera: bool = True

    def __init__(self, controller: WspController) -> None:
        self.ctrl = controller
        self.uses_camera = controller.mode == "vision"

    def reset(self, rng: np.random.Generator) -> None:
        self.ctrl.reset()

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        if self.ctrl.mode == "vision":
            if obs is None:
                raise ValueError("Vision WspOpponent requires opponent camera obs.")
            return self.ctrl.act(obs, None)
        s14 = np.array(
            [
                own_state.pos[0], own_state.pos[1], math.sin(own_state.yaw), math.cos(own_state.yaw),
                own_state.vel[0], own_state.vel[1], own_state.ang_vel,
                target_state.pos[0], target_state.pos[1], math.sin(target_state.yaw), math.cos(target_state.yaw),
                target_state.vel[0], target_state.vel[1], target_state.ang_vel,
            ],
            dtype=np.float64,
        )
        dummy = np.zeros((1, 1, 3), dtype=np.uint8)
        return self.ctrl.act(dummy, s14)


def _draw_bar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    frac: float,
    color: tuple[int, int, int],
    label: str,
) -> None:
    f = float(np.clip(frac, 0.0, 1.0))
    draw.rectangle([x, y, x + w, y + h], fill=(38, 42, 50), outline=(70, 76, 88))
    if f > 0.0:
        draw.rectangle([x + 1, y + 1, x + 1 + int(round((w - 2) * f)), y + h - 1], fill=color)
    draw.text((x + 4, y - 13), label, fill=(215, 220, 230))


def _bot_box_poly(
    x: float,
    y: float,
    sa: float,
    ca: float,
    hx: float,
    hy: float,
    x_off: float,
    to_px,
) -> list[tuple[int, int]]:
    """Oriented chassis+ram rectangle corners in pixel coordinates matching the WM's L4 box."""
    # Rear corners at -hx + x_off, front wedge corners at +hx + x_off
    local = [
        (x_off + hx, hy),
        (x_off + hx, -hy),
        (x_off - hx, -hy),
        (x_off - hx, hy),
    ]
    return [to_px(x + ca * lx - sa * ly, y + sa * lx + ca * ly) for lx, ly in local]


def compose_diagnostic_frame(
    broadcast_frame: np.ndarray,
    controller: WspController,
    caption: str,
    gt_state: np.ndarray | None = None,
    ring_radius: float = ARENA_RADIUS,
) -> np.ndarray:
    """Attach a live 320 px World-Model Mind panel (L4-boxes, ghost rollout, CEM paths, belief grid, motor spline)."""
    bh, bw, _ = broadcast_frame.shape
    panel_w = 320
    canvas = Image.new("RGB", (bw + panel_w, bh), (16, 18, 23))
    canvas.paste(Image.fromarray(broadcast_frame), (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Top-left caption bar on broadcast frame
    cap_w = min(bw - 8, 12 + 6 * len(caption))
    draw.rectangle([4, 4, 4 + cap_w, 22], fill=(0, 0, 0))
    draw.text((8, 8), caption, fill=(255, 255, 255))

    # --- Top-down World-Model Arena Canvas (296x270) ---
    map_w, map_h = 296, 266
    ox = bw + (panel_w - map_w) // 2
    oy = 8
    cx = ox + map_w // 2
    cy = oy + map_h // 2 + 6
    scale = (min(map_w, map_h - 14) * 0.44) / ring_radius

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(cx + wx * scale)), int(round(cy - wy * scale))

    draw.rectangle([ox, oy, ox + map_w, oy + map_h], fill=(22, 25, 31), outline=(58, 65, 78))
    draw.text((ox + 6, oy + 4), "WORLD MODEL (0.8s Plan + 2D Belief + L4 Boxes)", fill=(165, 220, 255))

    # 1. 2D Bayesian Belief Grid heatmap cells
    grid = controller.observer.grid
    p_max = max(float(grid.prob.max()), 1e-6)
    cell_r = max(4, int(round(0.52 * grid.cell_size * scale)))
    for (gx, gy), prob in zip(grid.active_xy, grid.prob):
        inten = float(prob / p_max)
        if inten < 0.04:
            continue
        px, py = to_px(float(gx), float(gy))
        r_c = int(round(36 + 210 * inten))
        g_c = int(round(24 + 110 * (inten ** 1.3)))
        b_c = int(round(28 + 18 * (1.0 - inten)))
        draw.rectangle([px - cell_r, py - cell_r, px + cell_r, py + cell_r], fill=(r_c, g_c, b_c))

    # 2. Safe inner margin (dashed-feel dark ring) & White Sumo Ring
    rr = int(round(ring_radius * scale))
    rs = int(round((ring_radius - controller.planner.cfg.safe_margin) * scale))
    draw.ellipse([cx - rs, cy - rs, cx + rs, cy + rs], outline=(55, 72, 82), width=1)
    draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(238, 240, 245), width=2)

    wm = controller.planner.wm
    hx, hy, x_off = wm.hx, wm.hy, wm.x_off

    # 3. Stage-1 Halton CEM alternative candidate paths (faint blue-slate threads)
    cem_trajs = controller.planner.last_cem_trajs_a
    for m_idx in range(len(cem_trajs)):
        pts = [to_px(float(p[0]), float(p[1])) for p in cem_trajs[m_idx]]
        if len(pts) > 1:
            draw.line(pts, fill=(65, 95, 130), width=1)

    # 4. World-Model Planned Horizon Ghost Footprints (t = 4, 8, 12, 16 -> 0.2s .. 0.8s ahead)
    st_plan = controller.planner.last_states
    H = len(st_plan) - 1
    if H >= 4:
        for idx, (col_a, col_b) in zip(
            (4, 8, 12, H),
            (
                ((40, 125, 135), (130, 105, 45)),
                ((45, 160, 175), (165, 130, 50)),
                ((50, 195, 215), (205, 160, 55)),
                ((70, 240, 255), (250, 200, 70)),
            ),
        ):
            sk = st_plan[idx]
            poly_a = _bot_box_poly(float(sk[0]), float(sk[1]), float(sk[2]), float(sk[3]), hx, hy, x_off, to_px)
            poly_b = _bot_box_poly(float(sk[7]), float(sk[8]), float(sk[9]), float(sk[10]), hx, hy, x_off, to_px)
            draw.polygon(poly_a, outline=col_a)
            draw.polygon(poly_b, outline=col_b)

        # Planned trajectories: Bot A (bright cyan), Predicted Bot B (bright yellow)
        pts_a = [to_px(float(p[0]), float(p[1])) for p in st_plan[:, 0:2]]
        pts_b = [to_px(float(p[0]), float(p[1])) for p in st_plan[:, 7:9]]
        draw.line(pts_a, fill=(65, 240, 255), width=2)
        draw.line(pts_b, fill=(250, 210, 70), width=2)
        # End-of-horizon dots
        draw.ellipse([pts_a[-1][0] - 3, pts_a[-1][1] - 3, pts_a[-1][0] + 3, pts_a[-1][1] + 3], fill=(90, 250, 255))
        draw.ellipse([pts_b[-1][0] - 3, pts_b[-1][1] - 3, pts_b[-1][0] + 3, pts_b[-1][1] + 3], fill=(255, 225, 80))

        # Highlight predicted WM contact point if bots collide along horizon
        dists = np.hypot(st_plan[:, 0] - st_plan[:, 7], st_plan[:, 1] - st_plan[:, 8])
        min_k = int(np.argmin(dists))
        if float(dists[min_k]) < (hx + wm.r_pad + 0.04):
            mx = 0.5 * (float(st_plan[min_k, 0]) + float(st_plan[min_k, 7]))
            my = 0.5 * (float(st_plan[min_k, 1]) + float(st_plan[min_k, 8]))
            cpx, cpy = to_px(mx, my)
            draw.ellipse([cpx - 6, cpy - 6, cpx + 6, cpy + 6], outline=(255, 110, 220), width=2)

    # 5. Current Estimated Bot A & Bot B (solid oriented L4-boxes + FOV cone + velocity vectors)
    s = controller.observer.state
    ax, ay, sa, ca = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    bx, by, sb, cb = float(s[7]), float(s[8]), float(s[9]), float(s[10])
    yaw_a = math.atan2(sa, ca)

    # 125-deg FoV cone for Bot A
    pax, pay = to_px(ax, ay)
    for sgn in (-1.0, 1.0):
        ang = yaw_a + sgn * grid.fov_half_rad
        fx, fy = to_px(ax + 0.72 * math.cos(ang), ay + 0.72 * math.sin(ang))
        draw.line([(pax, pay), (fx, fy)], fill=(75, 135, 95), width=1)

    # Bot A solid L4-box (green) + front ram highlight
    poly_a0 = _bot_box_poly(ax, ay, sa, ca, hx, hy, x_off, to_px)
    draw.polygon(poly_a0, fill=(45, 185, 85), outline=(220, 255, 225))
    draw.line([poly_a0[0], poly_a0[1]], fill=(160, 255, 175), width=3)  # front ram edge

    # Tactile inferred external push-force arrow F_ext (bright magenta!) on Bot A
    diag = controller.observer.diagnostics()
    f_mag = float(diag.get("f_ext_mag", 0.0))
    f_vis_thresh = 3.2 if controller.mode == "vision" else 1.5
    if f_mag > f_vis_thresh:
        fx_v, fy_v = float(diag["f_ext"][0]), float(diag["f_ext"][1])
        arrow_len = min(0.42, 0.045 * f_mag)
        ex, ey = to_px(ax + arrow_len * fx_v / f_mag, ay + arrow_len * fy_v / f_mag)
        draw.line([(pax, pay), (ex, ey)], fill=(255, 65, 220), width=3)
        draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=(255, 110, 240))

    # Bot B solid L4-box (red) + front ram highlight + velocity vector
    poly_b0 = _bot_box_poly(bx, by, sb, cb, hx, hy, x_off, to_px)
    draw.polygon(poly_b0, fill=(215, 60, 55), outline=(255, 220, 220))
    draw.line([poly_b0[0], poly_b0[1]], fill=(255, 210, 110), width=3)
    pbx, pby = to_px(bx, by)
    vbx, vby = to_px(bx + 0.25 * float(s[11]), by + 0.25 * float(s[12]))
    draw.line([(pbx, pby), (vbx, vby)], fill=(255, 150, 80), width=2)

    # Faint white GT ring when comparing in non-vision modes (same compass frame)
    if gt_state is not None and controller.mode != "vision":
        gbx, gby = to_px(float(gt_state[7]), float(gt_state[8]))
        draw.ellipse([gbx - 11, gby - 11, gbx + 11, gby + 11], outline=(240, 240, 240), width=1)

    # Legend strip at bottom of arena canvas
    draw.text((ox + 6, oy + map_h - 14), "Cyn:Plan  Yel:Opp  Mag:PushForce(F_ext)", fill=(175, 182, 195))

    # --- Bottom Telemetry: Inferred Opponent Intent + Online WM Bars + Planned Motor Spline ---
    ty = oy + map_h + 8
    tx = bw + 12
    bar_w = panel_w - 24

    intent_col = (255, 100, 220) if diag.get("blind_hit") else (255, 220, 110)
    draw.text((tx, ty), f"WM INTENT: {diag.get('opp_intent', '?')}", fill=intent_col)
    ty += 14
    draw.text(
        (tx, ty),
        f"{controller.mode.upper()} | enc={controller.last_enc_ms:.1f}ms plan={controller.last_plan_ms:.1f}ms | J={controller.planner.last_cost:+.1f}",
        fill=(180, 235, 255),
    )
    ty += 22
    _draw_bar(draw, tx, ty, bar_w, 8, diag["certainty"], (60, 200, 240), f"Certainty: {diag['certainty']:.2f} (p_vis={diag['p_vis']:.2f})")
    ty += 24
    _draw_bar(
        draw, tx, ty, bar_w, 8,
        (diag["own_drive"] - 0.65) / 0.80,
        (80, 220, 120),
        f"drv:{diag['own_drive']:.2f}x grip:{diag.get('own_grip', 1.0):.2f}x trim:{diag.get('motor_trim', 0.0):+.2f} | res:{diag['opp_resistance']:.2f}x",
    )
    ty += 24
    _draw_bar(
        draw, tx, ty, bar_w, 8,
        diag["opp_charge"],
        (245, 195, 65),
        f"opp chg:{diag['opp_charge']:.2f} str:{diag['opp_steer']:.2f} spd:{diag.get('opp_drive', 1.0):.2f}x rch:{100*diag.get('opp_reach', 0.0):+.1f}cm",
    )

    # Mini plot of planned motor duties u_L (green), u_R (cyan) over the next 0.80 s
    ul, ur = float(controller.last_action[0]), float(controller.last_action[1])
    draw.text((tx, ty + 13), f"Planned u(0..0.8s): L={ul:+.2f}(grn) R={ur:+.2f}(cyn)", fill=(210, 215, 225))
    plot_y = ty + 26
    plot_h = max(40, bh - plot_y - 6)
    draw.rectangle([tx, plot_y, tx + bar_w, plot_y + plot_h], fill=(24, 27, 34), outline=(58, 65, 78))
    mid_y = plot_y + plot_h // 2
    draw.line([(tx + 1, mid_y), (tx + bar_w - 1, mid_y)], fill=(55, 60, 72), width=1)
    u_plan = controller.planner.last_u_plan
    if len(u_plan) > 1:
        xs = np.linspace(tx + 4, tx + bar_w - 4, len(u_plan))
        amp = (plot_h - 10) * 0.5
        pts_l = [(int(round(xs[i])), int(round(mid_y - float(u_plan[i, 0]) * amp))) for i in range(len(u_plan))]
        pts_r = [(int(round(xs[i])), int(round(mid_y - float(u_plan[i, 1]) * amp))) for i in range(len(u_plan))]
        draw.line(pts_l, fill=(90, 235, 120), width=2)
        draw.line(pts_r, fill=(85, 215, 255), width=2)

    return np.asarray(canvas, dtype=np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate WSP-Sumo (GT or Camera-only Vision) & duel PPO v4.")
    parser.add_argument("--mode", choices=["vision", "gt", "gt-fov"], default="gt", help="WSP observation mode")
    parser.add_argument("--wm", type=str, default=str(DEFAULT_WM_PATH), help="Path to fitted WmParams JSON")
    parser.add_argument("--encoder", type=str, default=str(DEFAULT_ENC_DIR / "wsp_encoder.pt"), help="Trained encoder .pt path (vision mode)")
    parser.add_argument("--stl-path", type=str, default=str(DEFAULT_STL_PATH), help="Path to JetBot_Nano.stl")
    parser.add_argument("--ramp-stl-path", type=str, default=str(DEFAULT_RAMP_STL_PATH), help="Path to front sumo ramp STL")
    parser.add_argument("--no-ramp", action="store_true", help="Disable the front sumo ramp")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation bouts")
    parser.add_argument(
        "--opponent",
        type=str,
        default="mixed",
        help="Opponent: 'stationary', 'random', 'scripted', 'mixed', 'self' (WSP), or path to PPO .zip",
    )
    parser.add_argument("--opponent-strength", type=float, default=0.85, help="Scripted opponent strength")
    parser.add_argument("--img-width", type=int, default=128, help="Camera observation width")
    parser.add_argument("--img-height", type=int, default=96, help="Camera observation height")
    parser.add_argument("--cem-samples", type=int, default=96, help="Stage 1 Halton CEM sample count")
    parser.add_argument("--lbfgs-iters", type=int, default=8, help="Stage 2 BPTT L-BFGS iterations")
    parser.add_argument("--no-randomize", action="store_true", help="Nominal robot and scene instead of randomized")
    parser.add_argument("--out-rule", choices=["wheel", "center", "full"], default="wheel", help="Ring-out rule")
    parser.add_argument("--record-video", type=str, default=None, help="Output MP4 path with WSP diagnostic overlay")
    parser.add_argument("--human", action="store_true", help="Open live interactive MuJoCo viewer")
    parser.add_argument("--seed", type=int, default=100, help="Evaluation seed")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device for encoder / PPO opponent")
    parser.add_argument("--max-steps", type=int, default=300, help="Control steps per bout (20 Hz)")
    parser.add_argument("--label", type=str, default=None, help="Optional caption prefix")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wm_path = Path(args.wm)
    wm_params = WmParams.load(wm_path) if wm_path.exists() else WmParams()
    planner_cfg = PlannerConfig(cem_samples=args.cem_samples, lbfgs_iters=args.lbfgs_iters)

    encoder = load_encoder(args.encoder, device=args.device) if args.mode == "vision" else None
    controller = WspController(
        wm_params=wm_params,
        mode=args.mode,
        encoder=encoder,
        planner_cfg=planner_cfg,
        device=args.device,
    )

    opp_controller = None
    opp_mode = "mixed"
    if args.opponent == "self":
        opp_ctrl = WspController(
            wm_params=wm_params,
            mode=args.mode,
            encoder=encoder,
            planner_cfg=planner_cfg,
            device=args.device,
        )
        opp_controller = WspOpponent(opp_ctrl)
    elif Path(args.opponent).exists():
        opp_controller = load_ppo_baseline(args.opponent, deterministic=True, device=args.device)
    else:
        opp_mode = args.opponent

    render_mode = "human" if args.human else ("rgb_array" if args.record_video else None)
    env = JetBotSumoEnv(
        stl_path=args.stl_path,
        ramp_stl_path=None if args.no_ramp else args.ramp_stl_path,
        img_width=args.img_width,
        img_height=args.img_height,
        opponent_mode=opp_mode,
        opponent_strength=args.opponent_strength,
        opponent_controller=opp_controller,
        render_mode=render_mode,
        randomize=not args.no_randomize,
        out_rule=args.out_rule,
        max_steps=args.max_steps,
    )

    wins = losses = draws = timeouts = 0
    lengths: list[int] = []
    plan_ms: list[float] = []
    enc_ms: list[float] = []
    frames_out: list[np.ndarray] = []

    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed + ep)
            controller.reset()
            opp_label = Path(args.opponent).name if Path(args.opponent).exists() else args.opponent
            caption = (
                f"{args.label + ' | ' if args.label else ''}"
                f"WSP({args.mode}) ep {ep + 1}/{args.episodes} vs {opp_label} ({info.get('opponent_type')})"
            )

            steps = 0
            done = False
            while not done:
                act = controller.act(obs, info.get("wsp_state"))
                plan_ms.append(controller.last_plan_ms)
                enc_ms.append(controller.last_enc_ms)
                if args.record_video:
                    frame = env.render()
                    if frame is not None:
                        frames_out.append(compose_diagnostic_frame(frame, controller, caption, info.get("wsp_state"), env.ring_radius))

                obs, _, term, trunc, info = env.step(act)
                steps += 1
                done = term or trunc

            outcome = info.get("outcome", "unknown")
            if args.record_video:
                frame = env.render()
                if frame is not None:
                    final_f = compose_diagnostic_frame(frame, controller, f"{caption}: {outcome.upper()}", info.get("wsp_state"), env.ring_radius)
                    frames_out.extend([final_f] * 20)

            wins += outcome == "win"
            losses += outcome == "loss"
            draws += outcome == "draw"
            timeouts += outcome == "timeout"
            lengths.append(steps)
            diag = controller.observer.diagnostics()
            print(
                f"Episode {ep + 1:2d}/{args.episodes}: outcome={outcome:7s} steps={steps:3d} "
                f"opp={info.get('opponent_type'):10s} | res={diag['opp_resistance']:.2f}x "
                f"chg={diag['opp_charge']:.2f} drv={diag['own_drive']:.2f}x"
            )
    finally:
        env.close()

    n = max(1, args.episodes)
    print("\n--- WSP Evaluation Summary ---")
    print(f"Mode:     WSP ({args.mode}) vs {args.opponent}")
    print(f"Wins:     {wins}/{n} ({100.0 * wins / n:.1f}%)")
    print(f"Losses:   {losses}/{n} ({100.0 * losses / n:.1f}%)")
    print(f"Draws:    {draws}/{n} ({100.0 * draws / n:.1f}%)")
    print(f"Timeouts: {timeouts}/{n} ({100.0 * timeouts / n:.1f}%)")
    print(f"Mean length: {np.mean(lengths):.1f} steps")
    print(f"Runtime:  enc={np.mean(enc_ms):.2f} ms + plan={np.mean(plan_ms):.2f} ms = {np.mean(enc_ms) + np.mean(plan_ms):.2f} ms/step")

    if args.record_video and frames_out:
        out_path = Path(args.record_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out_path), frames_out, fps=20)
        print(f"Saved diagnostic video ({len(frames_out)} frames) to: {out_path}")


if __name__ == "__main__":
    main()
