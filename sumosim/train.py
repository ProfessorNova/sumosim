"""Training script: recurrent PPO (CNN + LSTM) with curriculum and vision self-play for JetBot Sumo.

The default policy is ``RecurrentPPO`` with ``CnnLstmPolicy`` (sb3-contrib): the CNN reads each
camera frame, the LSTM keeps a memory across frames, so the bot still knows roughly where the
opponent and the line are after they leave the field of view. ``--algo ppo`` trains the previous
feed-forward PPO with stacked frames instead.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Callable

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecFrameStack,
    VecNormalize,
    VecTransposeImage,
)

import sumosim  # noqa: F401 - registers JetBotSumo-v0
from sumosim.dagger import dagger_warmstart
from sumosim.env import JetBotSumoEnv
from sumosim.scene import DEFAULT_RAMP_STL_PATH, DEFAULT_STL_PATH


def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """Linearly anneal a scalar from ``initial_value`` (progress=1) to ``final_value`` (progress=0)."""

    def _schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return _schedule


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
    randomize: bool = True,
    out_rule: str = "wheel",
) -> Callable[[], gym.Env]:
    """Factory function for vectorized JetBotSumoEnv instances."""

    def _init() -> gym.Env:
        # one torch thread per worker: in self-play every worker runs the opponent policy on the
        # CPU, and 16 workers with a thread per core each would fight over the cores
        torch.set_num_threads(1)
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
            randomize=randomize,
            out_rule=out_rule,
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
    randomize: bool = True,
    out_rule: str = "wheel",
    norm_reward: bool = True,
) -> VecEnv:
    """Create vectorized, (optionally) frame-stacked, channel-first image VecEnv."""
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
            randomize=randomize,
            out_rule=out_rule,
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
    if norm_reward:
        # Normalise only returns (not RGB pixels) so value_loss stays O(1) across curriculum stages
        # and clip_grad_norm_ does not starve the actor/CNN; inference needs no VecNormalize wrapper.
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    return vec_env


class SumoMetricsCallback(BaseCallback):
    """Logs rolling sumo win/loss/timeout/contact rates to TensorBoard."""

    def __init__(self, window_size: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.outcomes: deque[str] = deque(maxlen=window_size)
        self.had_contact: deque[float] = deque(maxlen=window_size)
        self.stationary_outcomes: deque[str] = deque(maxlen=window_size)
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
                if info.get("opponent_stationary", False):
                    self.stationary_outcomes.append(str(info.get("outcome", "unknown")))

        return True

    def _on_rollout_end(self) -> None:
        if not self.outcomes:
            return
        n = len(self.outcomes)
        self.logger.record("sumo/win_rate", sum(1 for o in self.outcomes if o == "win") / n)
        self.logger.record("sumo/loss_rate", sum(1 for o in self.outcomes if o == "loss") / n)
        self.logger.record("sumo/timeout_rate", sum(1 for o in self.outcomes if o == "timeout") / n)
        self.logger.record("sumo/contact_rate", float(np.mean(self.had_contact)))
        if len(self.stationary_outcomes) >= 10:
            self.logger.record("sumo/win_rate_vs_stationary",
                               sum(1 for o in self.stationary_outcomes if o == "win") / len(self.stationary_outcomes))


class SelfPlayCallback(BaseCallback):
    """Periodically snapshots the policy and updates environment opponents.

    In ``self_play`` mode, saves snapshots to ``pool_dir`` every ``swap_freq`` timesteps and
    assigns each worker env either a sampled historical snapshot or (with probability
    ``scripted_prob``) the mixed scripted opponent to prevent forgetting / strategic cycling.

    In ``curriculum`` mode, uses **win-rate-gated progression** (``stage_thresholds``):
      Stage 0 -> stationary opponent
      Stage 1 -> mixed scripted opponents, strength 0.45 (+stationary replay)
      Stage 2 -> mixed scripted opponents, strength 0.85 (+stationary replay)
      Stage 3 -> vision self-play pool + mixed scripted    (snapshot every ``swap_freq``)
    A stage is left when the win rate over the last ``curriculum_window`` bouts reaches its
    threshold, or after ``stage_max_steps`` timesteps in it (so a run cannot get stuck in one stage).

    In self-play (stage 3 and ``self_play`` mode) ``stationary_prob`` of all bouts are against a
    standing opponent, whatever the env's opponent is, so the policy keeps beating passive
    opponents instead of relying on how its own copies react.
    """

    # A privileged straight-line charger wins ~53% clean (~45% with 0.4 action noise) vs the
    # heavy-tail randomised standing opponent, ~40% vs mixed 0.45, and ~35% vs mixed 0.85.
    STAGE_THRESHOLDS: tuple[float, float, float] = (0.45, 0.40, 0.38)

    def __init__(
        self,
        mode: str,
        pool_dir: Path,
        n_stack: int,
        total_timesteps: int,
        swap_freq: int = 25_000,
        max_pool_size: int = 8,
        scripted_prob: float = 0.3,
        curriculum_window: int = 40,
        min_stage_episodes: int = 20,
        stage_thresholds: tuple[float, float, float] | None = None,
        stage_max_steps: int = 0,
        stationary_prob: float = 0.10,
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
        self.stage_thresholds = tuple(stage_thresholds) if stage_thresholds is not None else self.STAGE_THRESHOLDS
        self.stage_max_steps = stage_max_steps
        self.stationary_prob = stationary_prob
        self._stage_start = 0

        self._pool: list[Path] = []
        self._last_swap_step = 0
        self._curriculum_stage = -1
        self._stage_outcomes: deque[str] = deque(maxlen=curriculum_window)
        self._rng = np.random.default_rng(0)

    def _set_stage(self, stage: int) -> None:
        self._curriculum_stage = stage
        self._stage_start = self.num_timesteps
        self._stage_outcomes.clear()
        if stage == 0:
            self.training_env.env_method("set_stationary_prob", 0.0)
            self.training_env.env_method("set_opponent_mode", "stationary")
            label = "stationary opponent"
        elif stage == 1:
            stat_p = max(0.25, self.stationary_prob)
            self.training_env.env_method("set_stationary_prob", stat_p)
            self.training_env.env_method("set_opponent_mode", "mixed", 0.45)
            label = f"mixed scripted opponents (strength 0.45, +{stat_p:.0%} stationary)"
        elif stage == 2:
            stat_p = max(0.15, self.stationary_prob)
            self.training_env.env_method("set_stationary_prob", stat_p)
            self.training_env.env_method("set_opponent_mode", "mixed", 0.85)
            label = f"mixed scripted opponents (strength 0.85, +{stat_p:.0%} stationary)"
        else:
            self._last_swap_step = self.num_timesteps
            self.training_env.env_method("set_stationary_prob", self.stationary_prob)
            label = f"vision self-play pool ({self.stationary_prob:.0%} of bouts against a standing opponent)"
        if self.verbose:
            print(f"[Curriculum] Step {self.num_timesteps:,} -> Stage {stage}: {label}")
        if stage == 3:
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
                self.training_env.env_method("set_opponent_mode", "mixed", 0.9, indices=[idx])
            else:
                # 50% latest snapshot, 50% uniform from pool
                if self._rng.random() < 0.5:
                    chosen = self._pool[-1]
                else:
                    chosen = self._pool[int(self._rng.integers(0, len(self._pool)))]
                self.training_env.env_method(
                    "load_opponent_model", str(chosen), self.n_stack, False, "cpu", indices=[idx]
                )

        if self.verbose > 0:
            print(
                f"[SelfPlay] Step {self.num_timesteps:,}: saved snapshot '{snap_path.name}' "
                f"(pool size={len(self._pool)}) and updated {n_envs} opponent env(s)."
            )

    def _on_training_start(self) -> None:
        if self.mode == "curriculum":
            self._set_stage(0)
        elif self.mode == "self_play":
            self.training_env.env_method("set_stationary_prob", self.stationary_prob)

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
                    if stage_wr >= self.stage_thresholds[self._curriculum_stage]:
                        if self.verbose:
                            print(
                                f"[Curriculum] Stage {self._curriculum_stage} mastered! "
                                f"(win_rate={stage_wr:.1%} over {len(self._stage_outcomes)} eps)"
                            )
                        self._set_stage(self._curriculum_stage + 1)
                    elif self.stage_max_steps and self.num_timesteps - self._stage_start >= self.stage_max_steps:
                        if self.verbose:
                            print(
                                f"[Curriculum] Stage {self._curriculum_stage}: {self.stage_max_steps:,} steps without "
                                f"reaching {self.stage_thresholds[self._curriculum_stage]:.0%} "
                                f"(win_rate={stage_wr:.1%}), moving on"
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
            if self._stage_outcomes:
                wr = sum(1 for o in self._stage_outcomes if o == "win") / len(self._stage_outcomes)
                self.logger.record("sumo/stage_win_rate", wr)


class VideoCallback(BaseCallback):
    """Qualitative videos while training: every ``freq`` timesteps (and at the start) the current
    policy plays a few bouts, recorded as MP4 (arena view plus both camera images) by
    ``sumosim.evaluate`` in a separate process, so training does not wait for the rendering.

    Every video uses the same seeds, so videos from different steps show the same situations.
    Files: ``video_dir/step_<steps>_vs_<opponent>.mp4`` with the bout results in a ``.txt`` next to it.
    """

    def __init__(self, video_dir: Path, freq: int, opponents: list[str], episodes: int = 2, seed: int = 100,
                 extra_args: list[str] | None = None, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.video_dir = Path(video_dir)
        self.freq = max(1, freq)
        self.opponents = opponents
        self.episodes = episodes
        self.seed = seed
        self.extra_args = extra_args or []
        self._last = 0
        self._queue: list[tuple[list[str], Path]] = []
        self._proc: subprocess.Popen | None = None
        self._log = None
        self._snapshots: list[Path] = []

    def _record(self) -> None:
        if self._queue or self._proc is not None:
            if self.verbose:
                print(f"[Video] step {self.num_timesteps:,}: previous videos still rendering, skipped")
            return
        self.video_dir.mkdir(parents=True, exist_ok=True)
        snap = self.video_dir / f"policy_step_{self.num_timesteps}.zip"
        self.model.save(str(snap))
        self._snapshots.append(snap)
        for opp in self.opponents:
            out = self.video_dir / f"step_{self.num_timesteps:08d}_vs_{Path(opp).stem}.mp4"
            cmd = [sys.executable, "-m", "sumosim.evaluate", str(snap), "--opponent", opp,
                   "--episodes", str(self.episodes), "--seed", str(self.seed), "--deterministic", "--device", "cpu",
                   "--record-video", str(out), "--label", f"step {self.num_timesteps:,}", *self.extra_args]
            self._queue.append((cmd, out.with_suffix(".txt")))
        self._poll()

    def _poll(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._proc is not None:
            self._proc = None
            if self._log is not None:
                self._log.close()
                self._log = None
        if self._queue:
            cmd, log_path = self._queue.pop(0)
            self._log = open(log_path, "w")
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            self._proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env)
        else:
            # all videos of the snapshot are done: it is no longer needed (checkpoints are kept)
            while self._snapshots:
                self._snapshots.pop(0).unlink(missing_ok=True)

    def _on_training_start(self) -> None:
        self._last = self.num_timesteps
        self._record()

    def _on_step(self) -> bool:
        self._poll()
        if self.num_timesteps - self._last >= self.freq:
            self._last = self.num_timesteps
            self._record()
        return True

    def _drain(self) -> None:
        while self._queue or self._proc is not None:
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._poll()
        self._poll()      # removes the last snapshot

    def _on_training_end(self) -> None:
        self._drain()
        if self.num_timesteps > self._last:
            self._record()
            self._drain()
        if self.verbose:
            print(f"[Video] videos in {self.video_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a JetBot Sumo agent (recurrent PPO by default).")
    parser.add_argument("--algo", choices=["lstm", "ppo"], default="lstm",
                        help="lstm: RecurrentPPO with CnnLstmPolicy (memory); ppo: feed-forward PPO with frame stack")
    parser.add_argument("--stl-path", type=str, default=str(DEFAULT_STL_PATH), help="Path to JetBot_Nano.stl")
    parser.add_argument("--ramp-stl-path", type=str, default=str(DEFAULT_RAMP_STL_PATH), help="Path to front sumo ramp STL")
    parser.add_argument("--no-ramp", action="store_true", help="Disable the front sumo ramp attachment")
    parser.add_argument("--total-timesteps", type=int, default=2_000_000, help="Total training timesteps")
    parser.add_argument("--n-envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--img-size", type=int, default=84, help="Square camera observation resolution (pixels)")
    parser.add_argument("--n-stack", type=int, default=None, help="Stacked frames (default: 1 for lstm, 4 for ppo)")
    parser.add_argument("--lstm-hidden", type=int, default=256, help="LSTM hidden units")
    parser.add_argument("--max-steps", type=int, default=300, help="Maximum control steps per episode (20 per second)")
    parser.add_argument(
        "--mode",
        type=str,
        default="curriculum",
        choices=["stationary", "random", "scripted", "mixed", "self_play", "curriculum"],
        help="Training opponent schedule",
    )
    parser.add_argument("--opponent-strength", type=float, default=0.85, help="Scripted opponent speed scale")
    parser.add_argument("--swap-freq", type=int, default=50_000, help="Self-play snapshot interval (timesteps)")
    parser.add_argument("--stage-thresholds", type=str, default="0.45,0.40,0.38",
                        help="Curriculum: win rates to leave stages 0, 1 and 2")
    parser.add_argument("--stage-max-steps", type=int, default=800_000,
                        help="Curriculum: leave a stage after this many timesteps even below its threshold (0 = never)")
    parser.add_argument("--stationary-prob", type=float, default=0.15,
                        help="Self-play: share of bouts against a standing opponent")
    parser.add_argument("--max-yaw-jitter", type=float, default=40.0, help="Initial yaw randomization (+/- deg)")
    parser.add_argument("--out-rule", choices=["wheel", "center", "full"], default="wheel",
                        help="When a bot is out: a drive wheel beyond the line (default), its centre, or all contacts")
    parser.add_argument("--no-randomize", action="store_true", help="Disable domain randomisation (nominal robot and scene)")
    parser.add_argument("--sparse-reward", action="store_true",
                        help="Minimalist terminal reward only (now the default; kept for compatibility)")
    parser.add_argument("--dense-reward", action="store_true",
                        help="Enable dense per-step shaping rewards instead of minimalist terminal reward")
    parser.add_argument("--dagger-steps", type=int, default=0,
                        help="Pretrain policy with N timesteps of DAgger from VisionSumoTeacher before RL (0 = off)")
    parser.add_argument("--dagger-iters", type=int, default=4, help="Number of DAgger collection/training iterations")
    parser.add_argument("--dagger-epochs", type=int, default=6, help="Actor BC epochs per DAgger iteration")
    parser.add_argument("--dagger-lr", type=float, default=3e-4, help="Learning rate for DAgger actor BC")
    parser.add_argument("--n-steps", type=int, default=128, help="Rollout steps per env")
    parser.add_argument("--batch-size", type=int, default=512, help="Minibatch size")
    parser.add_argument("--n-epochs", type=int, default=6, help="Optimization epochs per update")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Initial learning rate")
    parser.add_argument("--lr-end", type=float, default=4e-5,
                        help="Final learning rate for linear decay (equal to --lr for constant)")
    parser.add_argument("--target-kl", type=float, default=0.025,
                        help="Early-stop PPO epoch when approx_kl exceeds 1.5x this value (0 = off)")
    parser.add_argument("--ent-coef", type=float, default=0.003, help="Entropy bonus coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.25, help="Value function loss coefficient")
    parser.add_argument("--log-std-init", type=float, default=-0.3,
                        help="Initial log std for Gaussian actions (-0.3 -> std ~0.74)")
    parser.add_argument("--no-norm-reward", action="store_true",
                        help="Disable VecNormalize reward scaling during training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cpu', 'cuda')")
    parser.add_argument("--save-dir", type=str, default="runs/sumo_lstm", help="Output directory for checkpoints & logs")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint .zip to continue training from")
    parser.add_argument("--video-freq", type=int, default=100_000,
                        help="Record qualitative videos every N timesteps (0 = off)")
    parser.add_argument("--video-opponents", type=str, default="stationary,mixed,self",
                        help="Comma-separated opponents for the videos (as in sumosim-eval --opponent)")
    parser.add_argument("--video-episodes", type=int, default=2, help="Bouts per opponent and video")
    args = parser.parse_args()
    if args.n_stack is None:
        args.n_stack = 1 if args.algo == "lstm" else 4
    return args


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    ckpt_dir = save_dir / "checkpoints"
    pool_dir = save_dir / "self_play_pool"
    tb_dir = save_dir / "tensorboard"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    initial_opp_mode = "stationary" if args.mode == "curriculum" else (
        "mixed" if args.mode == "self_play" else args.mode
    )

    ramp_path = None if args.no_ramp else args.ramp_stl_path
    use_dense = bool(args.dense_reward and not args.sparse_reward)
    print(f"Building {args.n_envs}x JetBotSumoEnv ({args.img_size}x{args.img_size} RGB, n_stack={args.n_stack}, "
          f"algo={args.algo}, randomize={not args.no_randomize}, ramp={ramp_path is not None}, dense={use_dense})...")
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
        dense_reward=use_dense,
        randomize=not args.no_randomize,
        out_rule=args.out_rule,
        norm_reward=not args.no_norm_reward,
    )

    algo_cls = RecurrentPPO if args.algo == "lstm" else PPO
    if args.algo == "lstm":
        policy = "CnnLstmPolicy"
        policy_kwargs = dict(
            features_extractor_kwargs=dict(features_dim=256),
            lstm_hidden_size=args.lstm_hidden,
            n_lstm_layers=1,
            enable_critic_lstm=True,
            net_arch=dict(pi=[128], vf=[128]),
            log_std_init=args.log_std_init,
        )
    else:
        policy = "CnnPolicy"
        policy_kwargs = dict(
            features_extractor_kwargs=dict(features_dim=256),
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            log_std_init=args.log_std_init,
        )

    if args.resume:
        print(f"Resuming {algo_cls.__name__} model from: {args.resume}")
        model = algo_cls.load(args.resume, env=vec_env, device=args.device, tensorboard_log=str(tb_dir))
    else:
        lr_end = min(args.lr, args.lr_end) if args.lr_end >= 0 else args.lr
        learning_rate: float | Callable[[float], float] = (
            args.lr if lr_end == args.lr else linear_schedule(args.lr, lr_end)
        )
        target_kl = args.target_kl if args.target_kl > 0 else None
        model = algo_cls(
            policy=policy,
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=0.5,
            target_kl=target_kl,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    print(f"{algo_cls.__name__} initialized on device={model.device} (torch {torch.__version__})")

    if args.dagger_steps > 0 and not args.resume:
        dagger_warmstart(
            model=model,
            vec_env=vec_env,
            total_steps=args.dagger_steps,
            n_iters=args.dagger_iters,
            epochs_per_iter=args.dagger_epochs,
            lr=args.dagger_lr,
            seed=args.seed,
            save_path=save_dir / f"jetbot_sumo_{args.algo}_dagger.zip",
            verbose=1,
        )
        vec_env.env_method("set_stationary_prob", 0.0)
        vec_env.env_method("set_opponent_mode", initial_opp_mode, args.opponent_strength)

    callbacks: list[BaseCallback] = [
        SumoMetricsCallback(window_size=100),
        CheckpointCallback(
            save_freq=max(1, 50_000 // max(1, args.n_envs)),
            save_path=str(ckpt_dir),
            name_prefix=f"jetbot_sumo_{args.algo}",
        ),
    ]

    if args.video_freq > 0:
        extra = ["--stl-path", args.stl_path, "--img-size", str(args.img_size), "--out-rule", args.out_rule]
        extra += ["--no-ramp"] if args.no_ramp else ["--ramp-stl-path", args.ramp_stl_path]
        if args.no_randomize:
            extra.append("--no-randomize")
        callbacks.append(VideoCallback(save_dir / "videos", args.video_freq,
                                       [o.strip() for o in args.video_opponents.split(",") if o.strip()],
                                       episodes=args.video_episodes, extra_args=extra))

    if args.mode in ("self_play", "curriculum"):
        callbacks.append(
            SelfPlayCallback(
                mode=args.mode,
                pool_dir=pool_dir,
                n_stack=args.n_stack,
                total_timesteps=args.total_timesteps,
                swap_freq=args.swap_freq,
                stage_thresholds=tuple(float(v) for v in args.stage_thresholds.split(",")),
                stage_max_steps=args.stage_max_steps,
                stationary_prob=args.stationary_prob,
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
        final_path = save_dir / f"jetbot_sumo_{args.algo}_final.zip"
        model.save(str(final_path))
        print(f"Saved final model to: {final_path}")
        vec_env.close()


if __name__ == "__main__":
    main()
