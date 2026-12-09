"""Unit and integration tests for JetBotSumoEnv and PPO pipeline."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

import sumosim  # noqa: F401
from sumosim.env import JetBotSumoEnv
from sumosim.opponents import PolicyOpponent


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
        assert env.action_space.shape == (2,)
        assert np.allclose(env.action_space.low, [-1.0, -1.0])
        assert np.allclose(env.action_space.high, [1.0, 1.0])
        assert info["outcome"] == "ongoing"
    finally:
        env.close()


def test_differential_drive_forward_and_turn() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", max_yaw_jitter_deg=0.0)
    try:
        env.reset(seed=1)
        s0 = env._get_bot_state(env._bot_a_body_id)
        heading0 = np.array([np.cos(s0.yaw), np.sin(s0.yaw)])

        # Full forward wheel speeds should advance along body +X heading
        for _ in range(8):
            env.step(np.array([1.0, 1.0], dtype=np.float32))
        s1 = env._get_bot_state(env._bot_a_body_id)
        forward_disp = float(np.dot(s1.pos[:2] - s0.pos[:2], heading0))
        assert forward_disp > 0.15, f"Expected forward displacement > 0.15m, got {forward_disp:.3f}m"

        # Differential turn: left backward, right forward -> CCW (+yaw)
        yaw_before = s1.yaw
        for _ in range(5):
            env.step(np.array([-0.8, 0.8], dtype=np.float32))
        s2 = env._get_bot_state(env._bot_a_body_id)
        dyaw = float((s2.yaw - yaw_before + np.pi) % (2 * np.pi) - np.pi)
        assert dyaw > 0.2, f"Expected positive CCW yaw change, got {dyaw:.3f} rad"
    finally:
        env.close()


def test_push_stationary_opponent_out_wins() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", max_yaw_jitter_deg=0.0)
    try:
        env.reset(seed=42)
        outcome = "ongoing"
        had_contact = False
        for _ in range(150):
            _, _, term, trunc, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
            had_contact = had_contact or info["in_contact"]
            if term or trunc:
                outcome = info["outcome"]
                break
        assert had_contact, "Expected physical contact between the two JetBots"
        assert outcome == "win", f"Expected ego win by ring-out, got {outcome}"
    finally:
        env.close()


def test_drive_self_out_loses() -> None:
    env = JetBotSumoEnv(opponent_mode="stationary", max_yaw_jitter_deg=0.0)
    try:
        env.reset(seed=42)
        outcome = "ongoing"
        # Drive backward straight off the rear edge of the ring
        for _ in range(100):
            _, _, term, trunc, info = env.step(np.array([-1.0, -1.0], dtype=np.float32))
            if term or trunc:
                outcome = info["outcome"]
                break
        assert outcome == "loss", f"Expected loss when driving off edge, got {outcome}"
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["stationary", "random", "scripted"])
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
    finally:
        env.close()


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

    # Load saved PPO model as vision-only opponent (PolicyOpponent)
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
