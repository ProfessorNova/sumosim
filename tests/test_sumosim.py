"""Unit and integration tests for JetBotSumoEnv, the camera model and the WSP stack."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import sumosim  # noqa: F401
from sumosim.calibrate import first_order_shift
from sumosim.env import JetBotSumoEnv
from sumosim.fisheye import FisheyeCamera, preprocess_real_frame, theta_from_radius
from sumosim.opponents import MixedOpponent, PpoBaselineOpponent
from sumosim.realism import ARENA_RADIUS, Realism

# fixed start: our bot left of the centre facing +x, opponent right of it facing us
FACE_OFF = ((-0.20, 0.0, 0.0), (0.15, 0.0, np.pi))


def test_gymnasium_check_env() -> None:
    # check_env wants bit-identical observations for the same seed. The floor reflection is drawn
    # with blending that is not bit-reproducible on GPUs (re-rendering the same state differs by
    # +-1 in some pixels), so it is off here; physics and everything else stay as in training.
    env = JetBotSumoEnv(img_width=64, img_height=64, opponent_mode="scripted",
                        realism=Realism(floor_reflectance=(0.0, 0.0)))
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_registered_env_spaces_and_camera_obs() -> None:
    env = gym.make("JetBotSumo-v0", opponent_mode="stationary")
    try:
        obs, info = env.reset(seed=7)
        assert obs.shape == (96, 128, 3)
        assert obs.dtype == np.uint8
        assert obs.std() > 5.0, "Camera observation should not be blank"
        assert 60 < obs.mean() < 160, "auto exposure should give a normal brightness"
        assert env.action_space.shape == (2,)
        assert np.allclose(env.action_space.low, [-1.0, -1.0])
        assert np.allclose(env.action_space.high, [1.0, 1.0])
        assert info["outcome"] == "ongoing"
        assert info["wsp_state"].shape == (14,)
    finally:
        env.close()


def test_arena_matches_the_real_one() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        # 1.52 m to the inner edge of the 3.5 cm line; out is decided at the outer edge
        assert env.ring_radius == pytest.approx(0.795)
        assert (ARENA_RADIUS - 0.035) * 2 == pytest.approx(1.52)
        # flat arena: the floor is at z = 0 everywhere, nothing to fall off
        env.reset(seed=0)
        assert abs(env._get_bot_state(env._bot_a_body_id).pos[2]) < 0.01
    finally:
        env.close()


def test_differential_drive_forward_and_turn() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        env.reset(seed=1, options={"start": ((-0.5, 0.0, 0.0), (0.6, 0.5, 0.0))})
        s0 = env._get_bot_state(env._bot_a_body_id)
        heading0 = np.array([np.cos(s0.yaw), np.sin(s0.yaw)])

        for _ in range(8):
            env.step(np.array([1.0, 1.0], dtype=np.float32))
        s1 = env._get_bot_state(env._bot_a_body_id)
        forward_disp = float(np.dot(s1.pos[:2] - s0.pos[:2], heading0))
        assert forward_disp > 0.10, f"Expected forward displacement > 0.10m, got {forward_disp:.3f}m"

        # Differential turn: left backward, right forward -> CCW (+yaw). Takes longer than an ideal
        # robot: the command needs ~90 ms to arrive and the bot first has to stop.
        yaw_before = s1.yaw
        for _ in range(10):
            env.step(np.array([-0.8, 0.8], dtype=np.float32))
        s2 = env._get_bot_state(env._bot_a_body_id)
        dyaw = float((s2.yaw - yaw_before + np.pi) % (2 * np.pi) - np.pi)
        assert dyaw > 0.2, f"Expected positive CCW yaw change, got {dyaw:.3f} rad"
    finally:
        env.close()


def test_turn_rate_matches_the_recordings() -> None:
    """At 8.5 V the real bot turns ~12.6-14.1 rad/s per unit of (left - right) / 2."""
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False, frame_skip=1)
    try:
        env.reset(seed=0, options={"params": {"battery_a": 8.5, "latency_a": 0.0, "mismatch_a": 0.0},
                                   "start": ((0.0, 0.0, 0.0), (5.0, 5.0, 0.0))})
        rates = []
        for k in range(400):
            env.step_both(np.array([0.15, -0.15]), np.zeros(2))
            if k > 250:
                rates.append(-env.data.cvel[env._body["bot_a"], 2])
        per_unit = float(np.mean(rates)) / 0.15
        assert 11.5 < per_unit < 15.5, per_unit
    finally:
        env.close()


def test_latency_delays_the_motors() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        env.reset(seed=0, options={"params": {"latency_a": 0.120}})
        env.step(np.array([1.0, 1.0], dtype=np.float32))      # 50 ms: command still in flight
        assert np.allclose(env._duty["bot_a"], 0.0)
        env.step(np.array([1.0, 1.0], dtype=np.float32))      # 100 ms
        assert np.allclose(env._duty["bot_a"], 0.0)
        env.step(np.array([1.0, 1.0], dtype=np.float32))      # 150 ms: arrived
        assert np.allclose(env._duty["bot_a"], 1.0)
    finally:
        env.close()


def test_push_stationary_opponent_out_wins() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        env.reset(seed=42, options={"start": FACE_OFF})
        outcome = "ongoing"
        had_contact = False
        for _ in range(150):
            _, _, term, trunc, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
            had_contact = had_contact or info["in_contact"]
            if term or trunc:
                outcome = info["outcome"]
                break
        assert had_contact, "Expected physical contact between the two robots"
        assert outcome == "win", f"Expected ego win by ring-out, got {outcome}"
    finally:
        env.close()


def test_drive_self_out_loses() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        env.reset(seed=42, options={"start": FACE_OFF})
        outcome = "ongoing"
        edge_at_end = 0.0
        for _ in range(100):
            _, _, term, trunc, info = env.step(np.array([-1.0, -1.0], dtype=np.float32))
            edge_at_end = info["ego_edge_r"]
            if term or trunc:
                outcome = info["outcome"]
                break
        assert outcome == "loss", f"Expected loss when driving over the line, got {outcome}"
        # 'wheel' rule: out as soon as a drive wheel is past the outer edge, not much later
        assert ARENA_RADIUS < edge_at_end < ARENA_RADIUS + 0.08
    finally:
        env.close()


@pytest.mark.parametrize("rule", ["wheel", "center", "full"])
def test_out_rules_are_ordered(rule: str) -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False, out_rule=rule)
    try:
        env.reset(seed=0, options={"start": ((0.70, 0.0, 0.0), (-0.3, 0.0, 0.0))})
        r = env.out_radius("bot_a")
        expected = {"wheel": (0.70, 0.78), "center": (0.69, 0.71), "full": (0.60, 0.70)}[rule]
        assert expected[0] < r < expected[1], (rule, r)
    finally:
        env.close()


def test_randomisation_changes_robot_and_scene() -> None:
    env = JetBotSumoEnv(opponent_mode="mixed", randomize=True)
    try:
        seen_types, masses, gains = set(), set(), set()
        for seed in range(12):
            env.reset(seed=seed)
            seen_types.add(env.episode_params["opponent_type"])
            masses.add(round(float(env.model.body_mass[env._body["bot_a"]]), 4))
            gains.add(round(float(env.model.actuator_gainprm[env._act["bot_a"][0], 0]), 4))
        assert len(seen_types) >= 3
        assert len(masses) > 5 and len(gains) > 5
    finally:
        env.close()


def test_realism_nominal_is_deterministic() -> None:
    r = Realism()
    a = r.sample(np.random.default_rng(1), randomize=False)
    b = r.sample(np.random.default_rng(2), randomize=False)
    assert a == b
    assert a["opponent_type"] == "jetbot_ram"


def test_realism_heavy_tail() -> None:
    r = Realism()
    rng = np.random.default_rng(0)
    samples = [r.sample(rng, randomize=True) for _ in range(1000)]
    masses = [s["mass_b"] for s in samples]
    frics = [s["wheel_friction_b"] for s in samples]
    damps = [s["damping_b"] for s in samples]
    heavy_share = sum(m > r.opp_mass_normal_max for m in masses) / len(masses)
    assert 0.14 < heavy_share < 0.26, heavy_share
    assert min(masses) >= r.opp_mass[0] and max(masses) > 2.0 and max(masses) <= r.opp_mass[1]
    assert max(frics) > 1.6 and max(damps) > 0.04
    # narrow custom range below normal_max still samples inside bounds
    narrow = Realism(opp_mass=(0.5, 0.9), heavy_opponent_prob=0.5)
    nm = [narrow.sample(rng, randomize=True)["mass_b"] for _ in range(50)]
    assert all(0.5 <= m <= 0.9 for m in nm)


def test_fisheye_model_and_pipeline() -> None:
    # r = f * (theta + k1 theta^3) inverts correctly
    th = theta_from_radius(np.array([0.0, 100.0, 300.0]), 300.0, -0.03)
    assert np.allclose(300.0 * (th + -0.03 * th ** 3), [0.0, 100.0, 300.0], atol=1e-6)
    cam = FisheyeCamera(84, 84, 200, 150, 110.0)
    render = np.full((150, 200, 3), 128, np.uint8)
    img = cam.warp(render)
    assert img.shape == (84, 84, 3) and np.allclose(img, 128, atol=1)
    out = cam.process(render, yaw_rate=3.0, rng=np.random.default_rng(0))
    assert out.shape == (84, 84, 3) and out.dtype == np.uint8
    # colour shading: edges more magenta than the centre, like the real camera
    centre, corner = out[42, 42].astype(int), out[2, 2].astype(int)
    assert corner[0] - corner[1] > centre[0] - centre[1] + 10
    real = preprocess_real_frame(np.zeros((480, 640, 3), np.uint8), 84, 84)
    assert real.shape == (84, 84, 3)


def test_first_order_shift_integrates_a_step() -> None:
    t_cmd = np.array([0.0, 1.0])
    u = np.array([1.0, 1.0])
    frames = np.arange(0, 2.0001, 0.1)
    shift = first_order_shift(t_cmd, u, frames, dead=0.2, tau=0.0, deadband=0.0)
    assert np.allclose(shift[1:3], 0.0) and np.allclose(shift[4:], 0.1)


@pytest.mark.parametrize("mode", ["stationary", "random", "scripted", "mixed"])
def test_builtin_opponents_and_render(mode: str) -> None:
    env = JetBotSumoEnv(opponent_mode=mode, render_mode="rgb_array", render_width=320, render_height=240)
    try:
        env.reset(seed=3)
        for _ in range(10):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            assert obs.shape == (96, 128, 3)
            assert np.isfinite(r)
            if term or trunc:
                break
        frame = env.render()
        assert frame is not None
        assert frame.shape == (240, 320, 3)
        assert frame.dtype == np.uint8
        view = env.camera_view("bot_a", 160, 120)
        assert view.shape == (120, 160, 3)
    finally:
        env.close()


def test_mixed_opponent_varies_styles() -> None:
    opp = MixedOpponent(0.9)
    rng = np.random.default_rng(0)
    styles = set()
    for _ in range(60):
        opp.reset(rng)
        styles.add(getattr(opp.current, "style", type(opp.current).__name__))
    assert len(styles) >= 5


def test_wsp_world_model_parity_and_mini_sysid(tmp_path: Path) -> None:
    import torch

    from sumosim.wsp_wm import SumoWorldModel, WmParams, collect_sysid_rollouts, fit_sysid, wm_step_numpy_batch

    p = WmParams()
    wm = SumoWorldModel(p)
    rng = np.random.default_rng(1)
    s_np = np.zeros((8, 14), dtype=np.float64)
    s_np[:, [0, 1, 7, 8]] = rng.uniform(-0.20, 0.20, (8, 4))
    ya, yb = rng.uniform(-np.pi, np.pi, 8), rng.uniform(-np.pi, np.pi, 8)
    s_np[:, 2], s_np[:, 3] = np.sin(ya), np.cos(ya)
    s_np[:, 9], s_np[:, 10] = np.sin(yb), np.cos(yb)
    s_np[:, [4, 5, 11, 12]] = rng.uniform(-0.7, 0.7, (8, 4))
    ua = rng.uniform(-1, 1, (8, 2))
    ub = rng.uniform(-1, 1, (8, 2))

    s_t = wm.step(
        torch.tensor(s_np, dtype=torch.float64),
        torch.tensor(ua, dtype=torch.float64),
        torch.tensor(ub, dtype=torch.float64),
        own_drive=1.1,
        own_grip=0.75,
        motor_trim=0.08,
        opp_drive=1.12,
        opp_resistance=1.7,
        opp_reach=0.012,
    ).detach().numpy()
    s_n = wm_step_numpy_batch(
        s_np, ua, ub, p,
        own_drive=1.1, own_grip=0.75, motor_trim=0.08, opp_drive=1.12, opp_resistance=1.7, opp_reach=0.012,
    )
    assert float(np.max(np.abs(s_t - s_n))) < 1e-6

    data = collect_sysid_rollouts(n_episodes=6, steps_per_ep=18, seed=7)
    fitted, metrics = fit_sysid(data, iters=15, rollout_len=6, verbose=False)
    out_json = tmp_path / "wm.json"
    fitted.save(out_json)
    assert WmParams.load(out_json) == fitted
    assert metrics["pos_1step_mae_cm"] < 5.0


def test_wsp_planner_bptt_grad_check() -> None:
    from sumosim.wsp_planner import run_grad_check

    res = run_grad_check()
    assert res["fwd_batch_diff"] < 1e-10, res
    assert res["grad_rel_l2"] < 1e-6, res


def test_wsp_belief_grid_negative_info_and_lifting() -> None:
    from sumosim.wsp_belief import CircularBeliefGrid, EgoObservation, SumoBeliefObserver

    grid = CircularBeliefGrid(grid_n=13)
    grid.reset()
    # Look toward +X with opponent NOT visible -> probability mass must shift away from +X cone
    p_before = float(grid.prob[grid.active_xy[:, 0] > 0.25].sum())
    grid.update(ax=0.0, ay=0.0, yaw_a=0.0, p_vis=0.0)
    p_after = float(grid.prob[grid.active_xy[:, 0] > 0.25].sum())
    assert p_after < 0.65 * p_before
    assert abs(float(grid.prob.sum()) - 1.0) < 1e-9

    # Rotation-invariant ego lifting recovers exact arena center distance & opponent coords
    obs = SumoBeliefObserver()
    obs.reset()
    s = obs.update_from_ego(
        EgoObservation(cx_ego=0.30, cy_ego=-0.10, p_ring=0.95, p_vis=0.95, dx_b=0.45, dy_b=0.05, sin_rel=0.0, cos_rel=-1.0)
    )
    assert np.hypot(s[0], s[1]) == pytest.approx(np.hypot(0.30, 0.10), abs=1e-6)
    assert np.hypot(s[7] - s[0], s[8] - s[1]) == pytest.approx(np.hypot(0.45, 0.05), abs=1e-6)
    assert obs.grid.certainty() > 0.30

    # Tactile blind-spot push explanation: unexpected +X shove while opponent is NOT visible
    # localizes the opponent behind us (-X) in the 2D belief grid!
    obs2 = SumoBeliefObserver()
    obs2.reset()
    s_init = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,  -0.30, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    obs2.update_from_gt(s_init, simulate_fov=True)
    obs2.record_action(np.array([0.0, 0.0]))
    # Opponent invisible behind us shoves us forward (+X) at 0.45 m/s in 1 step!
    s_shoved = np.array([0.02, 0.0, 0.0, 1.0, 0.45, 0.0, 0.0,  -0.25, 0.0, 0.0, 1.0, 0.45, 0.0, 0.0], dtype=np.float64)
    s_out = obs2.update_from_gt(s_shoved, simulate_fov=True)
    diag = obs2.diagnostics()
    assert diag["blind_hit"] is True and diag["f_ext_mag"] > 3.0
    assert "BLIND-SIDE" in diag["opp_intent"]
    assert s_out[7] < 0.0  # inferred opponent behind us (-X)


def test_wsp_tbone_pin_and_no_orbit_hallucination() -> None:
    """Blocked turn against an out-of-FOV 90-deg T-bone pin must localize the flank without orbit drift."""
    from sumosim.wsp_belief import EgoObservation, SumoBeliefObserver

    obs = SumoBeliefObserver()
    obs.reset()
    # Bot pinned stationary at (0.35, 0.0) facing +X (c_ego = (-0.35, 0.0)) while trying hard to spin LEFT (+yaw)
    ego_pinned = EgoObservation(
        cx_ego=-0.35, cy_ego=0.0, p_ring=0.98, p_vis=0.0, dx_b=0.0, dy_b=0.0, sin_rel=0.0, cos_rel=1.0
    )
    obs.update_from_ego(ego_pinned)
    for _ in range(8):
        obs.record_action(np.array([-0.9, 0.9], dtype=np.float64))  # strong CCW left turn command
        s = obs.update_from_ego(ego_pinned)

    diag = obs.diagnostics()
    # Must NOT hallucinate high speed or high spin rate while physically frozen!
    assert abs(s[6]) < 2.5, f"Hallucinated spin while pinned: ava={s[6]:.2f}"
    assert np.hypot(s[4], s[5]) < 0.35, f"Hallucinated orbit velocity while pinned: v={s[4:6]}"
    # Must detect 90-deg LEFT T-bone pin and localize opponent on our +Y (left) flank!
    assert diag["tbone_pin"] is True and diag["blind_hit"] is True
    assert "T-BONE PIN (LEFT)" in diag["opp_intent"]
    assert s[8] - s[1] > 0.12, f"Expected inferred opponent on LEFT (+Y) flank, got dy={s[8] - s[1]:.3f}"

    # Straight stalled push parallel to ring edge (c_ego constant, fa=+1, ta=0) must NOT orbit around the ring!
    obs2 = SumoBeliefObserver()
    obs2.reset()
    # Bot at (0.0, -0.45) facing +X (tangent to ring -> center is at +Y, cy_ego = +0.45)
    ego_tan = EgoObservation(
        cx_ego=0.0, cy_ego=0.45, p_ring=0.98, p_vis=0.0, dx_b=0.0, dy_b=0.0, sin_rel=0.0, cos_rel=1.0
    )
    s0 = obs2.update_from_ego(ego_tan)
    ang0 = np.arctan2(s0[1], s0[0])
    for _ in range(12):
        obs2.record_action(np.array([1.0, 1.0], dtype=np.float64))
        s = obs2.update_from_ego(ego_tan)
    ang_drift_deg = abs(np.degrees((np.arctan2(s[1], s[0]) - ang0 + np.pi) % (2 * np.pi) - np.pi))
    assert ang_drift_deg < 10.0, f"Hallucinated circular orbit while stalled: ang_drift={ang_drift_deg:.1f} deg"

    # When white ring vanishes (p_ring=0.05) while facing outward at r > 0.50 m, r_obs must stay at edge (not drop to 0.30)!
    obs3 = SumoBeliefObserver()
    obs3.reset()
    ego_edge = EgoObservation(
        cx_ego=-0.58, cy_ego=0.0, p_ring=0.98, p_vis=0.0, dx_b=0.0, dy_b=0.0, sin_rel=0.0, cos_rel=1.0
    )
    obs3.update_from_ego(ego_edge)
    obs3.record_action(np.array([1.0, 1.0], dtype=np.float64))
    # Ring drops under bumper -> encoder outputs p_ring=0.10 and corrupted c_ego=(-0.28, 0.0)
    ego_lost = EgoObservation(
        cx_ego=-0.28, cy_ego=0.0, p_ring=0.10, p_vis=0.0, dx_b=0.0, dy_b=0.0, sin_rel=0.0, cos_rel=1.0
    )
    s_edge = obs3.update_from_ego(ego_lost)
    assert np.hypot(s_edge[0], s_edge[1]) >= 0.68, f"Expected conservative edge floor >= 0.68 m, got {np.hypot(s_edge[0], s_edge[1]):.3f}"


def test_wsp_encoder_architecture_and_export(tmp_path: Path) -> None:
    import torch

    from sumosim.wsp_encoder import WspEgoEncoder, _encoder_loss, count_parameters, export_encoder, load_encoder, save_encoder

    enc = WspEgoEncoder()
    assert enc.n_frames == 2
    assert count_parameters(enc) < 250_000
    x6 = torch.rand(4, 6, 96, 128)
    x3 = torch.rand(4, 3, 96, 128)
    y = torch.zeros(4, 10)
    y[:, 2] = 1.0
    y[:, 3] = 1.0
    y[:, 7] = 1.0
    out = enc(x6)
    assert out.shape == (4, 10)
    assert enc(x3).shape == (4, 10)
    loss, _ = _encoder_loss(out, y)
    assert torch.isfinite(loss)

    f0 = np.zeros((96, 128, 3), dtype=np.uint8)
    pred = enc.predict_frame(f0, prev_frame_hwc_u8=f0)
    assert 0.0 <= pred.p_vis <= 1.0 and 0.0 <= pred.p_ring <= 1.0

    ckpt = tmp_path / "enc.pt"
    enc.eval()
    save_encoder(enc, ckpt)
    reloaded = load_encoder(ckpt)
    assert reloaded.n_frames == 2
    assert torch.allclose(enc(x6), reloaded(x6), atol=1e-5)
    exported = export_encoder(reloaded, tmp_path / "export")
    assert Path(exported["torchscript"]).exists()


def test_wsp_uncertainty_center_seeking() -> None:
    """When opponent position is uncertain (low certainty), planner steers inward toward arena center."""
    from sumosim.wsp_belief import CircularBeliefGrid, OnlineEstimate
    from sumosim.wsp_planner import WspSumoPlanner
    from sumosim.wsp_wm import WmParams

    grid = CircularBeliefGrid()
    grid.reset()
    planner = WspSumoPlanner(WmParams())
    s0 = np.array([0.55, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,  -0.3, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u0 = np.zeros(2, dtype=np.float64)
    ah = np.array([0.55, 0.0], dtype=np.float64)
    planner.plan(s0, u0, u0, ah, ah, OnlineEstimate(), grid.certainty(), grid.active_xy, grid.prob)
    r_start = float(np.hypot(*planner.last_traj_a[0]))
    r_end = float(np.hypot(*planner.last_traj_a[-1]))
    assert r_end < r_start - 0.15, f"Expected center-seeking under uncertainty, got {r_start:.2f} -> {r_end:.2f}"


def test_wsp_end_to_end_overlay_and_ppo_v4_baseline() -> None:
    from sumosim.evaluate import WspController, compose_diagnostic_frame
    from sumosim.wsp_encoder import WspEgoEncoder
    from sumosim.wsp_planner import PlannerConfig
    from sumosim.wsp_wm import WmParams

    wm = WmParams()
    enc = WspEgoEncoder()
    ctrl_vis = WspController(wm, mode="vision", encoder=enc, planner_cfg=PlannerConfig(cem_samples=32, lbfgs_iters=3))
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False, render_mode="rgb_array", render_width=320, render_height=240)
    try:
        obs, info = env.reset(seed=0, options={"start": FACE_OFF})
        ctrl_vis.reset()
        for _ in range(4):
            act = ctrl_vis.act(obs, info["wsp_state"])
            assert act.shape == (2,) and np.all(np.isfinite(act))
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        frame = env.render()
        assert frame is not None
        diag = compose_diagnostic_frame(frame, ctrl_vis, "test", info["wsp_state"])
        assert diag.shape == (240, 320 + 320, 3)

        # Verify archived PPO v4 baseline loads in pure PyTorch and duels seamlessly at 128x96
        ppo_ckpt = Path(__file__).resolve().parent.parent / "runs" / "baselines" / "ppo_v4_final.zip"
        if ppo_ckpt.exists():
            env.load_opponent_model(ppo_ckpt, deterministic=True, device="cpu")
            assert isinstance(env._opponent, PpoBaselineOpponent)
            obs, info = env.reset(seed=2)
            for _ in range(5):
                obs, _, term, trunc, info = env.step(np.array([0.4, 0.4], dtype=np.float32))
                if term or trunc:
                    break
            assert env._opponent._state is not None
    finally:
        env.close()


def test_recordings_are_found_by_name(tmp_path, monkeypatch) -> None:
    from sumosim.calibrate import ARENA_RUNS, resolve_recordings

    for name in ARENA_RUNS:
        (tmp_path / name).mkdir()
        (tmp_path / name / "frames.csv").write_text("frame,t\n")
    monkeypatch.setenv("SUMOSIM_RECORDINGS", str(tmp_path))
    assert resolve_recordings([ARENA_RUNS[0]]) == [tmp_path / ARENA_RUNS[0]]
    assert resolve_recordings([str(tmp_path / ARENA_RUNS[1])]) == [tmp_path / ARENA_RUNS[1]]
    assert resolve_recordings(["arena"]) == [tmp_path / n for n in ARENA_RUNS]
    with pytest.raises(FileNotFoundError):
        resolve_recordings(["2026-01-01_00-00-00"])


def test_own_ram_can_be_hidden_from_our_camera_only() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False, camera_effects=False)
    try:
        seen = {}
        for visible in (True, False):
            env.reset(seed=0, options={"params": {"own_ram_visible": visible}, "start": FACE_OFF})
            seen[visible] = env._observe("bot_a").astype(float)
            # the ram is only hidden while our camera renders: physics and other views keep it
            assert np.all(env.model.geom_rgba[env._own_ram, 3] > 0)
            assert env.model.geom_contype[env._own_ram].all()
        bottom = seen[True][84:], seen[False][84:]
        assert bottom[0].mean() < bottom[1].mean() - 2.0, "the ram tips darken the bottom edge"
        assert np.abs(seen[True][:64] - seen[False][:64]).mean() < 0.5, "nothing else changes"
    finally:
        env.close()


def test_ceiling_is_bright_like_in_the_real_frames() -> None:
    """Real frames: top band ~1.7x brighter than the floor in front of the bot."""
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        ratios = []
        for seed in range(4):
            obs, _ = env.reset(seed=seed)
            lum = obs.astype(float) @ np.array([0.299, 0.587, 0.114])
            ratios.append(lum[:14].mean() / lum[70:88, 46:82].mean())
        assert 1.3 < float(np.median(ratios)) < 2.3, ratios
    finally:
        env.close()


def test_sun_shines_through_the_windows_unless_the_blinds_are_down() -> None:
    import mujoco

    from sumosim.room import default_layout

    layout = default_layout()
    layout.arena, layout.arena_jitter = (-3.0, -4.5), 0.0      # bots and people out of the sunlight
    env = JetBotSumoEnv(opponent_mode="stationary", room_layout=layout)
    renderer = mujoco.Renderer(env.model, 64, 64)
    try:
        # December noon: the sun is due south, 17 deg high; through the middle window it lights the
        # floor from 0.9 m / tan(17 deg) = 2.9 m inside the wall inwards
        w = layout.windows[len(layout.windows) // 2]
        x = layout.x_max - 0.5 * (w.z0 + w.z1) / np.tan(np.radians(17.0))
        brightness = {}
        for blinds in (0.0, 1.0):
            env.reset(seed=3, options={"params": {"outside": "sun", "sun_azimuth_deg": 0.0, "sun_elevation_deg": 17.0,
                                                  "sun_strength": 8.0, "blinds": blinds, "curtains": 0.0, "n_people": 0}})
            room_xy, yaw = env._room_pose
            c, s = np.cos(yaw), np.sin(yaw)
            point = room_xy + np.array([c * x - s * w.y, s * x + c * w.y])
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = (point[0], point[1], 0.0)
            cam.distance, cam.elevation = 0.6, -89.0
            renderer.update_scene(env.data, camera=cam)
            brightness[blinds] = renderer.render()[24:40, 24:40].mean()
        assert brightness[0.0] > 1.5 * brightness[1.0], brightness
    finally:
        renderer.close()
        env.close()


def test_arena_and_spectators_are_on_free_floor_in_the_room() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary")
    try:
        for seed in range(5):
            env.reset(seed=seed)
            assert env._free_floor(np.zeros(2), env.ring_radius), "arena in the furniture or outside the room"
            for mid in env._mocap_people:
                pos = env.data.mocap_pos[mid, :2]
                if np.linalg.norm(pos) < 50:          # shown (hidden ones are parked far away)
                    assert env._free_floor(pos, 0.4)
    finally:
        env.close()


def test_curtains_open_and_close() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False)
    try:
        lay = env.layout
        lo, hi = lay.window_span()
        for drawn in (0.0, 1.0):
            env.reset(seed=0, options={"params": {"curtains": drawn}})
            spans = sorted((env.model.geom_pos[g, 1] - env.model.geom_size[g, 1], env.model.geom_pos[g, 1] + env.model.geom_size[g, 1])
                           for g in env._curtains)
            if drawn:      # together they cover the whole band of windows, without gaps
                assert spans[0][0] <= lo and spans[-1][1] >= hi
                assert all(b0 <= a1 + 1e-6 for (_, b0), (a1, _) in zip(spans, spans[1:], strict=False))
            else:          # open: where they hang in the layout
                assert [v for sp in spans for v in sp] == pytest.approx(
                    [v for c in lay.curtains for v in (c.y - c.half_width, c.y + c.half_width)])
    finally:
        env.close()


def _stacked_windows_layout():
    from sumosim.room import Window, default_layout

    layout = default_layout()
    layout.height = 5.0
    layout.curtains = layout.default_curtains()
    # an upper row of wide windows over pairs of the lower ones, edges 1 cm off as when drawn by hand
    lower = layout.windows[:6]
    for a, b in zip(lower[0::2], lower[1::2], strict=True):
        y0, y1 = a.y - a.half_width + 0.01, b.y + b.half_width - 0.005
        layout.windows.append(Window(y=(y0 + y1) / 2, half_width=(y1 - y0) / 2, z0=2.9, z1=4.75))
    layout.windows.sort(key=lambda w: w.y)
    layout.check()
    return layout


def test_windows_may_be_stacked_but_not_overlap() -> None:
    from sumosim.room import Window

    layout = _stacked_windows_layout()
    layout.windows.append(Window(y=layout.windows[0].y + 0.3, half_width=0.5, z0=1.0, z1=2.0))
    with pytest.raises(ValueError, match="overlap"):
        layout.check()


@pytest.mark.parametrize("stacked", [False, True])
def test_south_wall_is_open_at_the_windows(stacked: bool) -> None:
    from sumosim.room import default_layout

    layout = _stacked_windows_layout() if stacked else default_layout()
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False, room_layout=layout)
    try:
        m = env.model
        walls = [g for g, n in enumerate(env._geom_names) if n.startswith("room_wall_px")]
        for w in layout.windows:
            for g in walls:
                y, z = m.geom_pos[g, 1], m.geom_pos[g, 2]
                sy, sz = m.geom_size[g, 1], m.geom_size[g, 2]
                overlap_y = min(y + sy, w.y + w.half_width) - max(y - sy, w.y - w.half_width)
                overlap_z = min(z + sz, w.z1) - max(z - sz, w.z0)
                assert overlap_y < 0.016 or overlap_z < 1e-3, f"{env._geom_names[g]} covers the window at y = {w.y}"
        # and closed everywhere else: wall area = wall minus the windows
        area = sum(4 * m.geom_size[g, 1] * m.geom_size[g, 2] for g in walls)
        expected = (layout.y_max - layout.y_min + 0.2) * layout.height - sum(2 * w.half_width * (w.z1 - w.z0) for w in layout.windows)
        assert abs(area - expected) < 0.02 * layout.height
    finally:
        env.close()


def test_room_layout_survives_json_and_blender(tmp_path: Path) -> None:
    import json
    import shutil

    from sumosim.room import Cross, RoomLayout, default_layout, export_blend, import_blend

    layout = default_layout()
    assert RoomLayout.from_dict(json.loads(layout.to_json())) == layout
    if shutil.which("blender") is None:
        pytest.skip("blender not installed")
    layout.arena = (1.0, -2.0)
    layout.crosses = [Cross(1.25, -2.1, 30.0), Cross(0.7, -1.8, 45.0, 0.06)]
    export_blend(tmp_path / "room.blend", layout, 0.795)
    back = import_blend(tmp_path / "room.blend")
    assert (back.x_min, back.x_max, back.y_min, back.y_max, back.height) == pytest.approx(
        (layout.x_min, layout.x_max, layout.y_min, layout.y_max, layout.height))
    assert back.arena == pytest.approx(layout.arena) and back.arena_jitter == pytest.approx(layout.arena_jitter)
    assert [v for w in back.windows for v in (w.y, w.half_width, w.z0, w.z1)] == pytest.approx(
        [v for w in layout.windows for v in (w.y, w.half_width, w.z0, w.z1)])
    ours = {b.name: b for b in layout.boxes}
    theirs = {b.name: b for b in back.boxes}
    assert ours.keys() == theirs.keys()
    for name, b in ours.items():
        t = theirs[name]
        assert t.kind == b.kind and t.pos == pytest.approx(b.pos, abs=1e-3) and t.size == pytest.approx(b.size, abs=1e-3)
        assert (t.yaw_deg - b.yaw_deg + 180) % 360 - 180 == pytest.approx(0.0, abs=0.01)
    assert [(c.x, c.y, c.yaw_deg, c.half) for c in back.crosses] == [
        pytest.approx((c.x, c.y, c.yaw_deg, c.half), abs=1e-3) for c in layout.crosses]


def test_crosses_stay_on_the_arena_floor() -> None:
    from sumosim.room import Cross, default_layout

    lay = default_layout()
    lay.arena = (-3.0, -4.5)
    lay.crosses = [Cross(-3.0, -4.15, 45.0), Cross(-2.6, -4.5, 10.0)]
    rel = np.array([(dx, dy) for dx, dy, _, _ in lay.crosses_in_arena()])

    # nominal: exact layout positions turned with the room
    nom = JetBotSumoEnv(randomize=False, room_layout=lay)
    try:
        nom.reset(seed=0)
        pos = np.array([nom.data.mocap_pos[m][:2] for m in nom._mocap_crosses])
        _, yaw = nom._room_pose
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        np.testing.assert_allclose(pos, rel @ R.T, atol=1e-9)
    finally:
        nom.close()

    # randomised: independent positions inside the ring (sometimes hidden), so they are not fixed landmarks
    env = JetBotSumoEnv(randomize=True, room_layout=lay)
    try:
        seen_rel = []
        hidden = 0
        for seed in range(20):
            env.reset(seed=seed)
            _, yaw = env._room_pose
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            for m, (_, _, _, half) in zip(env._mocap_crosses, lay.crosses_in_arena(), strict=True):
                p = env.data.mocap_pos[m][:2]
                if np.linalg.norm(p) > 3:
                    hidden += 1
                else:
                    assert np.linalg.norm(p) + half < ARENA_RADIUS
                    seen_rel.append(tuple(np.round(p @ R, 3)))
        assert len(seen_rel) >= 15 and hidden >= 3
        assert len(set(seen_rel)) > 10
    finally:
        env.close()



def test_floor_markings_stay_outside_the_arena_and_in_the_room() -> None:
    """No foreign marking, tape or cable in our ring."""
    import mujoco

    env = JetBotSumoEnv(randomize=True)
    m, d = env.model, env.data
    lay = env.layout
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    decor = [(g, 2 if names[g].startswith("cable") else 0) for g in range(m.ngeom)       # long axis: capsule z, box x
             if names[g].startswith(("cable", "tape"))]
    shown = 0
    for seed in range(12):
        env.reset(seed=seed)
        for g, axis in decor:
            R = d.geom_xmat[g].reshape(3, 3)
            half = m.geom_size[g, 1 if axis == 2 else 0]
            p0, p1 = (d.geom_xpos[g, :2] + k * R[:2, axis] * half for k in (-1, 1))
            t = np.clip(-(p0 @ (p1 - p0)) / max((p1 - p0) @ (p1 - p0), 1e-12), 0, 1)
            assert np.linalg.norm(p0 + t * (p1 - p0)) > ARENA_RADIUS + 0.1, names[g]
        room_xy, yaw = env._room_pose
        c, s = np.cos(yaw), np.sin(yaw)
        for mid, gids in zip(env._mocap_marks, env._mark_geoms, strict=True):
            vis = gids[m.geom_rgba[gids, 3] > 0]
            shown += len(vis) > 0
            body = m.body_mocapid.tolist().index(mid)
            for g in vis:
                want = np.zeros(9)
                mujoco.mju_quat2Mat(want, m.geom_quat[g])
                np.testing.assert_allclose(d.geom_xmat[g].reshape(3, 3), d.xmat[body].reshape(3, 3) @ want.reshape(3, 3),
                                           atol=1e-6)                       # each piece really has its own turn
                R = d.geom_xmat[g].reshape(3, 3)
                p0, p1 = (d.geom_xpos[g, :2] + k * R[:2, 0] * m.geom_size[g, 0] for k in (-1, 1))
                t = np.clip(-(p0 @ (p1 - p0)) / max((p1 - p0) @ (p1 - p0), 1e-12), 0, 1)
                assert np.linalg.norm(p0 + t * (p1 - p0)) > ARENA_RADIUS + 0.1
                for q in (p0, p1):
                    x, y = c * (q[0] - room_xy[0]) + s * (q[1] - room_xy[1]), -s * (q[0] - room_xy[0]) + c * (q[1] - room_xy[1])
                    assert lay.x_min < x < lay.x_max and lay.y_min < y < lay.y_max
    assert shown > 20
    env.close()

def test_jetbot_mesh_and_camera_are_inside_its_collision_boxes() -> None:
    """Nothing may reach into the visible JetBot or the lens (no clipping in the camera images)."""
    import mujoco

    from sumosim.realism import CAMERA_POS
    from sumosim.scene import WHEEL_X, WHEEL_Z

    env = JetBotSumoEnv(randomize=False)
    m = env.model
    gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"bot_a_{n}") for n in
           ("jetbot_mesh", "jetbot_top", "jetbot_body", "jetbot_upper", "jetbot_crown", "jetbot_camera")}
    boxes = [(m.geom_pos[gid[n]], m.geom_size[gid[n]]) for n in ("jetbot_body", "jetbot_upper", "jetbot_crown", "jetbot_camera")]

    def inside(p, margin):
        return any(np.all(np.abs(p - c) <= s + margin) for c, s in boxes)

    assert inside(np.array(CAMERA_POS), -0.005)          # the lens is at least 5 mm inside
    for name in ("jetbot_mesh", "jetbot_top"):
        g = gid[name]
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = v @ R.reshape(3, 3).T + m.geom_pos[g]        # in the chassis frame
        wheel = (np.abs(v[:, 1]) > 0.050) & (np.hypot(v[:, 0] - WHEEL_X, v[:, 2] - WHEEL_Z) < 0.036)
        # under the body box (caster mounts, below 13 mm) only the footprint counts: nothing gets under it
        low = v[:, 2] < 0.013
        body_c, body_s = boxes[0]
        out = [p for p in v[~wheel & ~low] if not inside(p, 0.004)]
        out += [p for p in v[~wheel & low] if np.any(np.abs(p[:2] - body_c[:2]) > body_s[:2] + 0.004)]
        assert len(out) == 0, f"{name}: {len(out)} vertices outside the collision boxes, e.g. {out[:3]}"
    env.close()


def test_desk_rows_have_four_legs_and_a_chair_per_monitor() -> None:
    from sumosim.room import CHAIR_ORANGE, desk_row

    row = desk_row("row", (0.0, 0.0), 90.0, n=3, double=True, monitors=(2, 0), chairs=(CHAIR_ORANGE, None), end_length=1.2)
    tops = [b for b in row if b.name.endswith("_top")]
    assert len(tops) == 2 * 3 + 2                       # both sides and the end tables
    for top in tops:
        desk = top.name[: -len("_top")]
        assert sum(b.name.startswith(desk + "_leg") for b in row) == 4
    screens = [b for b in row if "_screen" in b.name]
    seats = [b for b in row if b.name.endswith("_seat")]
    assert len(screens) == len(seats) == 3 * 2          # first side only
    assert all(b.group == "row" for b in row)
    # the row runs along +y (90 deg) from the origin: 3 desks of 1.6 m and the 1.2 m end table
    ys = [b.pos[1] + s * b.size[0] for b in tops for s in (-1, 1)]
    assert min(ys) == pytest.approx(0.0, abs=1e-3) and max(ys) == pytest.approx(3 * 1.6 + 1.2, abs=1e-3)


def test_desk_rows_survive_blender_as_groups(tmp_path: Path) -> None:
    import shutil

    from sumosim.room import default_layout, desk_row, export_blend, import_blend

    if shutil.which("blender") is None:
        pytest.skip("blender not installed")
    layout = default_layout()
    layout.boxes += desk_row("Reihe", (-2.0, 3.0), 180.0, n=2, double=True, rail=True)
    export_blend(tmp_path / "room.blend", layout, 0.795)
    back = import_blend(tmp_path / "room.blend")
    assert [(b.name, b.group, b.kind) for b in back.boxes] == [(b.name, b.group, b.kind) for b in layout.boxes]
    for a, b in zip(layout.boxes, back.boxes, strict=True):
        assert b.pos == pytest.approx(a.pos, abs=1e-3) and b.size == pytest.approx(a.size, abs=1e-3)
        assert (b.yaw_deg - a.yaw_deg + 180) % 360 - 180 == pytest.approx(0.0, abs=0.01)


def test_blender_errors_are_reported(tmp_path: Path) -> None:
    import shutil

    from sumosim.room import import_blend

    if shutil.which("blender") is None:
        pytest.skip("blender not installed")
    (tmp_path / "empty.blend").write_bytes(b"")
    with pytest.raises(RuntimeError, match="Blender failed"):
        import_blend(tmp_path / "empty.blend")
