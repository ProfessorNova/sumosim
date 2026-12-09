"""PPO training script with optional curriculum and vision self-play for JetBot Sumo."""

from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path
from typing import Callable

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecFrameStack,
    VecTransposeImage,
)

import sumosim  # noqa: F401 - registers JetBotSumo-v0
from sumosim.env import JetBotSumoEnv
from sumosim.scene import DEFAULT_RAMP_STL_PATH, DEFAULT_STL_PATH


def make_sumo_env(
    rank: int,
    seed: int,
    stl_path: str,
    ramp_stl_path: str | None,
    img_size: int,
    opponent_mode: str,
    opponent_strength: float,
    max_steps: int,
    max_yaw_jitter_deg: float,
    dense_reward: bool,
    symmetric_appearance: bool,
) -> Callable[[], gym.Env]:
    """Factory function for vectorized JetBotSumoEnv instances."""

    def _init() -> gym.Env:
        env = JetBotSumoEnv(
            stl_path=stl_path,
            ramp_stl_path=ramp_stl_path,
            img_width=img_size,
            img_height=img_size,
            opponent_mode=opponent_mode,
            opponent_strength=opponent_strength,
            max_steps=max_steps,
            max_yaw_jitter_deg=max_yaw_jitter_deg,
            dense_reward=dense_reward,
            symmetric_appearance=symmetric_appearance,
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def build_vec_env(
    n_envs: int,
    seed: int,
    stl_path: str,
    ramp_stl_path: str | None,
    img_size: int,
    n_stack: int,
    opponent_mode: str,
    opponent_strength: float,
    max_steps: int,
    max_yaw_jitter_deg: float,
    dense_reward: bool,
    symmetric_appearance: bool,
) -> VecEnv:
    """Create vectorized, frame-stacked, channel-first image VecEnv."""
    env_fns = [
        make_sumo_env(
            rank=i,
            seed=seed,
            stl_path=stl_path,
            ramp_stl_path=ramp_stl_path,
            img_size=img_size,
            opponent_mode=opponent_mode,
            opponent_strength=opponent_strength,
            max_steps=max_steps,
            max_yaw_jitter_deg=max_yaw_jitter_deg,
            dense_reward=dense_reward,
            symmetric_appearance=symmetric_appearance,
        )
        for i in range(n_envs)
    ]

    if n_envs > 1:
        # 'spawn' guarantees each subprocess gets a clean EGL context
        vec_env: VecEnv = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)

    if n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)

    vec_env = VecTransposeImage(vec_env)
    return vec_env


class SumoMetricsCallback(BaseCallback):
    """Logs rolling sumo win/loss/timeout/contact rates to TensorBoard."""

    def __init__(self, window_size: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.outcomes: deque[str] = deque(maxlen=window_size)
        self.had_contact: deque[float] = deque(maxlen=window_size)
        self._env_contact: np.ndarray | None = None

    def _on_training_start(self) -> None:
        self._env_contact = np.zeros(self.training_env.num_envs, dtype=bool)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        assert self._env_contact is not None

        for idx, (done, info) in enumerate(zip(dones, infos)):
            if info.get("in_contact", False):
                self._env_contact[idx] = True
            if done:
                self.outcomes.append(str(info.get("outcome", "unknown")))
                self.had_contact.append(1.0 if self._env_contact[idx] else 0.0)
                self._env_contact[idx] = False

        return True

    def _on_rollout_end(self) -> None:
        if not self.outcomes:
            return
        n = len(self.outcomes)
        win_rate = sum(1 for o in self.outcomes if o == "win") / n
        loss_rate = sum(1 for o in self.outcomes if o == "loss") / n
        timeout_rate = sum(1 for o in self.outcomes if o == "timeout") / n
        contact_rate = float(np.mean(self.had_contact))

        self.logger.record("sumo/win_rate", win_rate)
        self.logger.record("sumo/loss_rate", loss_rate)
        self.logger.record("sumo/timeout_rate", timeout_rate)
        self.logger.record("sumo/contact_rate", contact_rate)


class SelfPlayCallback(BaseCallback):
    """Periodically snapshots the PPO policy and updates environment opponents.

    In ``self_play`` mode, saves snapshots to ``pool_dir`` every ``swap_freq``
    timesteps and assigns each worker env either a sampled historical snapshot
    or (with probability ``scripted_prob``) the scripted opponent to prevent
    forgetting / strategic cycling.

    In ``curriculum`` mode, uses **win-rate-gated progression** so the agent
    masters each stage before facing harder opponents:
      Stage 0 -> stationary opponent         (advance when win_rate >= 0.65)
      Stage 1 -> scripted (strength 0.45)    (advance when win_rate >= 0.60)
      Stage 2 -> scripted (strength 0.85)    (advance when win_rate >= 0.55)
      Stage 3 -> vision self-play pool       (snapshot every ``swap_freq``)
    """

    STAGE_THRESHOLDS: tuple[float, float, float] = (0.65, 0.60, 0.55)

    def __init__(
        self,
        mode: str,
        pool_dir: Path,
        n_stack: int,
        total_timesteps: int,
        swap_freq: int = 25_000,
        max_pool_size: int = 8,
        scripted_prob: float = 0.2,
        curriculum_window: int = 40,
        min_stage_episodes: int = 20,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.mode = mode
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.n_stack = n_stack
        self.total_timesteps = max(1, total_timesteps)
        self.swap_freq = max(1, swap_freq)
        self.max_pool_size = max_pool_size
        self.scripted_prob = scripted_prob
        self.min_stage_episodes = min_stage_episodes

        self._pool: list[Path] = []
        self._last_swap_step = 0
        self._curriculum_stage = -1
        self._stage_outcomes: deque[str] = deque(maxlen=curriculum_window)
        self._rng = np.random.default_rng(0)

    def _set_stage(self, stage: int) -> None:
        self._curriculum_stage = stage
        self._stage_outcomes.clear()
        if stage == 0:
            self.training_env.env_method("set_opponent_mode", "stationary")
            if self.verbose:
                print(f"[Curriculum] Step {self.num_timesteps:,} -> Stage 0: stationary opponent")
        elif stage == 1:
            self.training_env.env_method("set_opponent_mode", "scripted", 0.45)
            if self.verbose:
                print(f"[Curriculum] Step {self.num_timesteps:,} -> Stage 1: gentle scripted opponent (strength=0.45)")
        elif stage == 2:
            self.training_env.env_method("set_opponent_mode", "scripted", 0.85)
            if self.verbose:
                print(f"[Curriculum] Step {self.num_timesteps:,} -> Stage 2: strong scripted opponent (strength=0.85)")
        elif stage == 3:
            self._last_swap_step = self.num_timesteps
            if self.verbose:
                print(f"[Curriculum] Step {self.num_timesteps:,} -> Stage 3: vision self-play pool")
            self._snapshot_and_assign()

    def _snapshot_and_assign(self) -> None:
        snap_path = self.pool_dir / f"opponent_step_{self.num_timesteps}.zip"
        self.model.save(str(snap_path))
        self._pool.append(snap_path)
        if len(self._pool) > self.max_pool_size:
            old = self._pool.pop(0)
            if old.exists():
                old.unlink()

        n_envs = self.training_env.num_envs
        for idx in range(n_envs):
            if self._rng.random() < self.scripted_prob:
                self.training_env.env_method("set_opponent_mode", "scripted", 0.85, indices=[idx])
            else:
                # 50% latest snapshot, 50% uniform from pool
                if self._rng.random() < 0.5:
                    chosen = self._pool[-1]
                else:
                    chosen = self._pool[int(self._rng.integers(0, len(self._pool)))]
                self.training_env.env_method(
                    "load_opponent_model",
                    str(chosen),
                    self.n_stack,
                    False,
                    "cpu",
                    indices=[idx],
                )

        if self.verbose > 0:
            print(
                f"[SelfPlay] Step {self.num_timesteps:,}: saved snapshot '{snap_path.name}' "
                f"(pool size={len(self._pool)}) and updated {n_envs} opponent env(s)."
            )

    def _on_training_start(self) -> None:
        if self.mode == "curriculum":
            self._set_stage(0)

    def _on_step(self) -> bool:
        if self.mode == "curriculum":
            infos = self.locals.get("infos", [])
            dones = self.locals.get("dones", [])
            for done, info in zip(dones, infos):
                if done:
                    self._stage_outcomes.append(str(info.get("outcome", "unknown")))

            if self._curriculum_stage < 3:
                if len(self._stage_outcomes) >= self.min_stage_episodes:
                    stage_wr = sum(1 for o in self._stage_outcomes if o == "win") / len(self._stage_outcomes)
                    if stage_wr >= self.STAGE_THRESHOLDS[self._curriculum_stage]:
                        if self.verbose:
                            print(
                                f"[Curriculum] Stage {self._curriculum_stage} mastered! "
                                f"(win_rate={stage_wr:.1%} over {len(self._stage_outcomes)} eps)"
                            )
                        self._set_stage(self._curriculum_stage + 1)
            elif (self.num_timesteps - self._last_swap_step) >= self.swap_freq:
                self._last_swap_step = self.num_timesteps
                self._snapshot_and_assign()

        elif self.mode == "self_play":
            if (self.num_timesteps - self._last_swap_step) >= self.swap_freq:
                self._last_swap_step = self.num_timesteps
                self._snapshot_and_assign()

        return True

    def _on_rollout_end(self) -> None:
        if self.mode == "curriculum":
            self.logger.record("sumo/curriculum_stage", self._curriculum_stage)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a JetBot Sumo agent with PPO (CnnPolicy).")
    parser.add_argument("--stl-path", type=str, default=str(DEFAULT_STL_PATH), help="Path to JetBot_Nano.stl")
    parser.add_argument("--ramp-stl-path", type=str, default=str(DEFAULT_RAMP_STL_PATH), help="Path to front sumo ramp STL")
    parser.add_argument("--no-ramp", action="store_true", help="Disable the front sumo ramp attachment")
    parser.add_argument("--total-timesteps", type=int, default=300_000, help="Total PPO training timesteps")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--img-size", type=int, default=84, help="Square camera observation resolution (pixels)")
    parser.add_argument("--n-stack", type=int, default=4, help="Number of stacked camera frames for velocity cues")
    parser.add_argument("--max-steps", type=int, default=300, help="Maximum control steps per episode")
    parser.add_argument(
        "--mode",
        type=str,
        default="curriculum",
        choices=["stationary", "random", "scripted", "self_play", "curriculum"],
        help="Training opponent schedule",
    )
    parser.add_argument("--opponent-strength", type=float, default=0.85, help="Scripted opponent speed scale")
    parser.add_argument("--swap-freq", type=int, default=25_000, help="Self-play snapshot interval (timesteps)")
    parser.add_argument("--max-yaw-jitter", type=float, default=40.0, help="Initial yaw randomization (+/- deg)")
    parser.add_argument("--sparse-reward", action="store_true", help="Disable dense shaping rewards")
    parser.add_argument("--n-steps", type=int, default=512, help="PPO rollout steps per env")
    parser.add_argument("--batch-size", type=int, default=128, help="PPO minibatch size")
    parser.add_argument("--n-epochs", type=int, default=4, help="PPO optimization epochs per update")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--ent-coef", type=float, default=0.005, help="Entropy bonus coefficient")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cpu', 'cuda')")
    parser.add_argument("--save-dir", type=str, default="runs/ppo_sumo", help="Output directory for checkpoints & logs")
    parser.add_argument("--resume", type=str, default=None, help="Path to existing PPO .zip checkpoint to resume")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    ckpt_dir = save_dir / "checkpoints"
    pool_dir = save_dir / "self_play_pool"
    tb_dir = save_dir / "tensorboard"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    initial_opp_mode = "stationary" if args.mode == "curriculum" else (
        "scripted" if args.mode == "self_play" else args.mode
    )

    ramp_path = None if args.no_ramp else args.ramp_stl_path
    print(f"Building {args.n_envs}x JetBotSumoEnv ({args.img_size}x{args.img_size} RGB, n_stack={args.n_stack}, ramp={ramp_path is not None})...")
    vec_env = build_vec_env(
        n_envs=args.n_envs,
        seed=args.seed,
        stl_path=args.stl_path,
        ramp_stl_path=ramp_path,
        img_size=args.img_size,
        n_stack=args.n_stack,
        opponent_mode=initial_opp_mode,
        opponent_strength=args.opponent_strength,
        max_steps=args.max_steps,
        max_yaw_jitter_deg=args.max_yaw_jitter,
        dense_reward=not args.sparse_reward,
        symmetric_appearance=True,
    )

    policy_kwargs = dict(
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
    )

    if args.resume:
        print(f"Resuming PPO model from: {args.resume}")
        model = PPO.load(
            args.resume,
            env=vec_env,
            device=args.device,
            tensorboard_log=str(tb_dir),
        )
    else:
        model = PPO(
            policy="CnnPolicy",
            env=vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    print(f"PPO initialized on device={model.device} (torch {torch.__version__})")

    callbacks: list[BaseCallback] = [
        SumoMetricsCallback(window_size=100),
        CheckpointCallback(
            save_freq=max(1, 25_000 // max(1, args.n_envs)),
            save_path=str(ckpt_dir),
            name_prefix="jetbot_sumo_ppo",
        ),
    ]

    if args.mode in ("self_play", "curriculum"):
        callbacks.append(
            SelfPlayCallback(
                mode=args.mode,
                pool_dir=pool_dir,
                n_stack=args.n_stack,
                total_timesteps=args.total_timesteps,
                swap_freq=args.swap_freq,
                verbose=1,
            )
        )

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=CallbackList(callbacks),
            progress_bar=False,
        )
    finally:
        final_path = save_dir / "jetbot_sumo_ppo_final.zip"
        model.save(str(final_path))
        print(f"Saved final PPO model to: {final_path}")
        vec_env.close()


if __name__ == "__main__":
    main()
