"""Unit and integration tests for JetBotSumoEnv, the camera model and the training pipeline."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

import sumosim  # noqa: F401
from sumosim.calibrate import first_order_shift
from sumosim.env import JetBotSumoEnv
from sumosim.fisheye import FisheyeCamera, preprocess_real_frame, theta_from_radius
from sumosim.opponents import MixedOpponent, PolicyOpponent
from sumosim.realism import ARENA_RADIUS, Realism

# fixed start: our bot left of the centre facing +x, opponent right of it facing us
FACE_OFF = ((-0.20, 0.0, 0.0), (0.15, 0.0, np.pi))


def test_gymnasium_check_env() -> None:
    env = JetBotSumoEnv(img_width=64, img_height=64, opponent_mode="scripted")
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_registered_env_spaces_and_camera_obs() -> None:
    env = gym.make("JetBotSumo-v0", img_width=84, img_height=84, opponent_mode="stationary")
    try:
        obs, info = env.reset(seed=7)
        assert obs.shape == (84, 84, 3)
        assert obs.dtype == np.uint8
        assert obs.std() > 5.0, "Camera observation should not be blank"
        assert 60 < obs.mean() < 160, "auto exposure should give a normal brightness"
        assert env.action_space.shape == (2,)
        assert np.allclose(env.action_space.low, [-1.0, -1.0])
        assert np.allclose(env.action_space.high, [1.0, 1.0])
        assert info["outcome"] == "ongoing"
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
            assert obs.shape == (84, 84, 3)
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


def test_ppo_smoke_train_and_vision_self_play(tmp_path: Path) -> None:
    vec_env = DummyVecEnv([lambda: JetBotSumoEnv(img_width=64, img_height=64, opponent_mode="scripted")])
    vec_env = VecFrameStack(vec_env, n_stack=2)
    vec_env = VecTransposeImage(vec_env)

    model = PPO(
        "CnnPolicy",
        vec_env,
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=64), net_arch=dict(pi=[32], vf=[32])),
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=64)

    ckpt = tmp_path / "ppo_test.zip"
    model.save(str(ckpt))
    vec_env.close()

    eval_env = JetBotSumoEnv(img_width=64, img_height=64)
    try:
        eval_env.load_opponent_model(ckpt, n_stack=2, deterministic=True, device="cpu")
        assert isinstance(eval_env._opponent, PolicyOpponent)
        obs, _ = eval_env.reset(seed=11)
        assert obs.shape == (64, 64, 3)
        for _ in range(10):
            _, _, term, trunc, _ = eval_env.step(np.array([0.5, 0.5], dtype=np.float32))
            if term or trunc:
                break
    finally:
        eval_env.close()


def test_lstm_smoke_train_and_recurrent_self_play(tmp_path: Path) -> None:
    vec_env = VecTransposeImage(DummyVecEnv([lambda: JetBotSumoEnv(img_width=64, img_height=64, opponent_mode="mixed")]))
    model = RecurrentPPO(
        "CnnLstmPolicy",
        vec_env,
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        policy_kwargs=dict(features_extractor_kwargs=dict(features_dim=64), lstm_hidden_size=32,
                           net_arch=dict(pi=[32], vf=[32])),
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=64)
    ckpt = tmp_path / "lstm_test.zip"
    model.save(str(ckpt))
    vec_env.close()

    eval_env = JetBotSumoEnv(img_width=64, img_height=64)
    try:
        eval_env.load_opponent_model(ckpt, n_stack=1, deterministic=True, device="cpu")
        opp = eval_env._opponent
        assert isinstance(opp, PolicyOpponent) and opp.recurrent
        eval_env.reset(seed=5)
        for _ in range(6):
            _, _, term, trunc, _ = eval_env.step(np.array([0.3, 0.3], dtype=np.float32))
            if term or trunc:
                break
        assert opp._state is not None, "the opponent's LSTM state should be carried between steps"
    finally:
        eval_env.close()
