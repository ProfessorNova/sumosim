"""Opponent policies for the JetBot Sumo environment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class BotState:
    """Kinematic state snapshot of a JetBot in the arena."""

    pos: np.ndarray  # (3,) xyz position in meters
    yaw: float       # heading angle in radians (+X = 0)
    vel: np.ndarray  # (3,) linear velocity in m/s
    up_z: float      # z-component of body +Z axis (1.0 = upright)


class OpponentController(Protocol):
    """Protocol for opponent controllers in JetBotSumoEnv."""

    uses_camera: bool

    def reset(self, rng: np.random.Generator) -> None:
        ...

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        ...


class StationaryOpponent:
    """Opponent that does not move (useful for early curriculum or sanity checks)."""

    uses_camera: bool = False

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        return np.zeros(2, dtype=np.float32)


class RandomOpponent:
    """Smooth random wheel-velocity opponent."""

    uses_camera: bool = False

    def __init__(self, smoothing: float = 0.85, scale: float = 0.8) -> None:
        self.smoothing = smoothing
        self.scale = scale
        self._action = np.zeros(2, dtype=np.float32)
        self._rng = np.random.default_rng()

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._action = np.zeros(2, dtype=np.float32)

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        noise = self._rng.uniform(-self.scale, self.scale, size=2).astype(np.float32)
        self._action = self.smoothing * self._action + (1.0 - self.smoothing) * noise
        return np.clip(self._action, -1.0, 1.0).astype(np.float32)


class ScriptedSumoOpponent:
    """Heuristic sumo bot that tracks, rams, and avoids ring-out.

    Uses proportional steering toward the target robot with ring-edge
    safety recovery. Optional ``strength`` scales max speed & aggression
    for curriculum learning.
    """

    uses_camera: bool = False

    def __init__(self, strength: float = 0.85, noise_std: float = 0.08) -> None:
        self.strength = float(np.clip(strength, 0.1, 1.0))
        self.noise_std = noise_std
        self._rng = np.random.default_rng()
        self._escape_steps = 0
        self._escape_turn = 1.0

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._escape_steps = 0
        self._escape_turn = 1.0

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        r_own = float(np.linalg.norm(own_state.pos[:2]))
        safe_radius = ring_radius - 0.11

        # Edge-avoidance reflex if close to the white tawara border
        if r_own > safe_radius:
            angle_to_center = float(np.arctan2(-own_state.pos[1], -own_state.pos[0]))
            err_center = self._wrap_angle(angle_to_center - own_state.yaw)
            if abs(err_center) > np.pi * 0.55:
                # Facing outward: back up & pivot toward center
                self._escape_steps = 6
                self._escape_turn = 1.0 if err_center >= 0.0 else -1.0

        if self._escape_steps > 0:
            self._escape_steps -= 1
            left = -0.8 * self.strength - 0.25 * self._escape_turn
            right = -0.8 * self.strength + 0.25 * self._escape_turn
            action = np.array([left, right], dtype=np.float32)
        else:
            delta = target_state.pos[:2] - own_state.pos[:2]
            desired_yaw = float(np.arctan2(delta[1], delta[0]))
            yaw_err = self._wrap_angle(desired_yaw - own_state.yaw)

            # Differential drive steering: positive yaw_err -> turn left (right > left)
            turn = float(np.clip(1.8 * yaw_err, -1.0, 1.0))
            if abs(yaw_err) < 0.45:
                forward = 1.0
            elif abs(yaw_err) < 1.1:
                forward = 0.45
            else:
                forward = 0.05

            left = (forward - turn) * self.strength
            right = (forward + turn) * self.strength
            action = np.array([left, right], dtype=np.float32)

        if self.noise_std > 0.0:
            action += self._rng.normal(0.0, self.noise_std, size=2).astype(np.float32)

        return np.clip(action, -1.0, 1.0).astype(np.float32)


class PolicyOpponent:
    """Vision-based opponent driven by a trained SB3 PPO model (for self-play).

    Receives ONLY its own on-board camera RGB image and outputs wheel speeds.
    Supports optional frame stacking matching ``VecFrameStack``.
    """

    uses_camera: bool = True

    def __init__(
        self,
        model: Any,
        n_stack: int = 1,
        deterministic: bool = False,
    ) -> None:
        self.model = model
        self.n_stack = max(1, int(n_stack))
        self.deterministic = deterministic
        self._frames: deque[np.ndarray] = deque(maxlen=self.n_stack)

    def reset(self, rng: np.random.Generator) -> None:
        self._frames.clear()

    def set_model(self, model: Any) -> None:
        self.model = model

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        if obs is None:
            raise ValueError("PolicyOpponent requires the opponent camera observation.")

        if self.n_stack > 1:
            if not self._frames:
                for _ in range(self.n_stack):
                    self._frames.append(obs)
            else:
                self._frames.append(obs)
            # Match SB3 VecFrameStack (channel-last concatenation along last axis)
            stacked = np.concatenate(list(self._frames), axis=-1)
        else:
            stacked = obs

        # SB3 CnnPolicy expects CHW when trained with VecTransposeImage,
        # or handles HWC automatically inside predict() if observation_space is HWC.
        # Check model observation space shape to transpose if needed.
        obs_shape = getattr(self.model.observation_space, "shape", None)
        model_input = stacked
        if obs_shape is not None and len(obs_shape) == 3:
            if obs_shape[0] == stacked.shape[2] and obs_shape[1] == stacked.shape[0]:
                model_input = np.transpose(stacked, (2, 0, 1))

        action, _ = self.model.predict(model_input, deterministic=self.deterministic)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
