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

    Uses proportional steering toward the target robot with ring-edge safety recovery.
    ``strength`` scales speed and aggression (curriculum). With ``vary_style`` every episode
    draws its own style and reflexes, so the policy meets many different opponents:

      charge  - drive straight at the target
      flank   - approach from an offset angle, then turn in
      wait    - hold position (turning to face) until the target is close, then charge
      wiggle  - charge with a weaving heading
      evade   - keep away from the target, circle, dodge charges
    """

    uses_camera: bool = False
    STYLES = ("charge", "flank", "wait", "wiggle", "evade")
    STYLE_WEIGHTS = (0.35, 0.2, 0.15, 0.2, 0.1)

    def __init__(self, strength: float = 0.85, noise_std: float = 0.08, vary_style: bool = False,
                 style: str = "charge") -> None:
        self.strength = float(np.clip(strength, 0.1, 1.0))
        self.noise_std = noise_std
        self.vary_style = vary_style
        self.style = style
        self._rng = np.random.default_rng()
        self._escape_steps = 0
        self._escape_turn = 1.0
        self._speed = self.strength
        self._gain = 1.8
        self._margin = 0.11
        self._delay = 0
        self._phase = 0.0
        self._wiggle = (0.0, 0.0)
        self._flank = 0.0
        self._wait_dist = 0.35
        self._history: deque[np.ndarray] = deque(maxlen=4)
        self._t = 0

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._escape_steps = 0
        self._escape_turn = 1.0
        self._history.clear()
        self._t = 0
        if self.vary_style:
            w = np.asarray(self.STYLE_WEIGHTS)
            self.style = str(rng.choice(self.STYLES, p=w / w.sum()))
            self._speed = self.strength * float(rng.uniform(0.55, 1.0))
            self._gain = float(rng.uniform(1.2, 2.6))
            self._margin = float(rng.uniform(0.07, 0.20))
            self._delay = int(rng.integers(0, 4))
            self.noise_std = float(rng.uniform(0.0, 0.15))
        else:
            self._speed = self.strength
        self._phase = float(rng.uniform(0, 2 * np.pi))
        self._wiggle = (float(rng.uniform(0.3, 0.8)), float(rng.uniform(0.15, 0.45)))   # amplitude, cycles/step
        self._flank = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0))
        self._wait_dist = float(rng.uniform(0.25, 0.5))

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _steer(self, own_state: BotState, desired_yaw: float, forward_scale: float = 1.0) -> np.ndarray:
        yaw_err = self._wrap_angle(desired_yaw - own_state.yaw)
        turn = float(np.clip(self._gain * yaw_err, -1.0, 1.0))
        if abs(yaw_err) < 0.45:
            forward = 1.0
        elif abs(yaw_err) < 1.1:
            forward = 0.45
        else:
            forward = 0.05
        forward *= forward_scale
        return np.array([(forward - turn) * self._speed, (forward + turn) * self._speed], dtype=np.float32)

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        self._t += 1
        # react to where the target was a few steps ago (reaction time)
        self._history.append(target_state.pos[:2].copy())
        target = self._history[max(0, len(self._history) - 1 - self._delay)]
        r_own = float(np.linalg.norm(own_state.pos[:2]))
        safe_radius = ring_radius - self._margin

        # Edge-avoidance reflex if close to the line
        if r_own > safe_radius:
            angle_to_center = float(np.arctan2(-own_state.pos[1], -own_state.pos[0]))
            err_center = self._wrap_angle(angle_to_center - own_state.yaw)
            if abs(err_center) > np.pi * 0.55:
                # Facing outward: back up & pivot toward center
                self._escape_steps = 6
                self._escape_turn = 1.0 if err_center >= 0.0 else -1.0

        if self._escape_steps > 0:
            self._escape_steps -= 1
            left = -0.8 * self._speed - 0.25 * self._escape_turn
            right = -0.8 * self._speed + 0.25 * self._escape_turn
            action = np.array([left, right], dtype=np.float32)
        else:
            delta = target - own_state.pos[:2]
            dist = float(np.linalg.norm(delta))
            to_target = float(np.arctan2(delta[1], delta[0]))
            style = self.style
            if style == "flank" and dist > 0.28:
                action = self._steer(own_state, to_target + self._flank * min(1.0, dist))
            elif style == "wait" and dist > self._wait_dist:
                action = self._steer(own_state, to_target, forward_scale=0.0)
            elif style == "wiggle":
                amp, freq = self._wiggle
                action = self._steer(own_state, to_target + amp * np.sin(self._phase + 2 * np.pi * freq * self._t))
            elif style == "evade":
                if dist < 0.45:
                    # sidestep: drive perpendicular to the line of attack, towards the centre side
                    side = to_target + np.pi / 2
                    if np.dot([np.cos(side), np.sin(side)], -own_state.pos[:2]) < 0:
                        side += np.pi
                    action = self._steer(own_state, side)
                else:
                    action = self._steer(own_state, to_target + np.pi / 2, forward_scale=0.5)
            else:
                action = self._steer(own_state, to_target)

        if self.noise_std > 0.0:
            action += self._rng.normal(0.0, self.noise_std, size=2).astype(np.float32)

        return np.clip(action, -1.0, 1.0).astype(np.float32)


class MixedOpponent:
    """Draws a different opponent every episode: mostly scripted styles, sometimes idle or random."""

    uses_camera: bool = False

    def __init__(self, strength: float = 0.85) -> None:
        self.choices = [
            (0.08, StationaryOpponent()),
            (0.12, RandomOpponent()),
            (0.80, ScriptedSumoOpponent(strength=strength, vary_style=True)),
        ]
        self.current: OpponentController = self.choices[-1][1]

    def reset(self, rng: np.random.Generator) -> None:
        w = np.array([c[0] for c in self.choices])
        self.current = self.choices[int(rng.choice(len(w), p=w / w.sum()))][1]
        self.current.reset(rng)

    def act(self, obs, own_state, target_state, ring_radius):
        return self.current.act(obs, own_state, target_state, ring_radius)


def make_mixed_opponent(strength: float = 0.85) -> MixedOpponent:
    return MixedOpponent(strength)


class VisionSumoTeacher:
    """Vision-consistent privileged teacher for DAgger warm-starting a camera-only LSTM policy.

    Unlike ``ScriptedSumoOpponent`` (which turns along the shortest path even when the opponent is
    directly behind it — an unobservable choice that averages to zero in imitation learning), this
    teacher only tracks the opponent once it enters the camera FOV (or was seen within the LSTM's
    short memory horizon). When unseen, it performs a deterministic CCW search pivot at moderate
    speed so the camera captures sharp frames. Edge recovery uses predictive braking for motor
    latency while still finishing active outward pushes.
    """

    def __init__(
        self,
        fov_half_deg: float = 58.0,
        memory_steps: int = 25,
        search_speed: float = 0.28,
        gain: float = 0.55,
        max_turn: float = 0.55,
        safe_margin: float = 0.10,
    ) -> None:
        self.fov_half_rad = float(np.deg2rad(fov_half_deg))
        self.memory_steps = int(memory_steps)
        self.search_speed = float(search_speed)
        self.gain = float(gain)
        self.max_turn = float(max_turn)
        self.safe_margin = float(safe_margin)
        self._seen_ago = 999
        self._last_side = 1.0
        self._escape_steps = 0
        self._escape_turn = 1.0

    def reset(self) -> None:
        self._seen_ago = 999
        self._last_side = 1.0
        self._escape_steps = 0
        self._escape_turn = 1.0

    @staticmethod
    def _wrap(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def act(
        self,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
        own_edge_r: float | None = None,
        in_contact: bool = False,
    ) -> np.ndarray:
        ego_pos = own_state.pos[:2]
        opp_pos = target_state.pos[:2]
        ego_r = float(np.linalg.norm(ego_pos))
        opp_r = float(np.linalg.norm(opp_pos))
        edge_r = float(own_edge_r) if own_edge_r is not None else ego_r + 0.06

        delta = opp_pos - ego_pos
        to_opp = float(np.arctan2(delta[1], delta[0]))
        yaw_err = self._wrap(to_opp - own_state.yaw)

        in_fov = abs(yaw_err) <= self.fov_half_rad
        if in_fov or in_contact:
            self._seen_ago = 0
            if abs(yaw_err) > 0.05:
                self._last_side = 1.0 if yaw_err >= 0.0 else -1.0
        else:
            self._seen_ago += 1

        # Outward radial velocity for latency-aware edge braking (~100 ms lookahead)
        radial = ego_pos / max(ego_r, 1e-6)
        v_out = float(np.dot(own_state.vel[:2], radial)) if ego_r > 1e-4 else 0.0
        pred_edge = edge_r + max(0.0, v_out) * 0.10
        finishing_push = in_contact and abs(yaw_err) < 0.45 and opp_r > ego_r

        # Edge safety: keep margin normally, allow closer finish while pushing opponent out
        safe_limit = ring_radius - (0.035 if finishing_push else self.safe_margin)
        if pred_edge > safe_limit:
            angle_to_center = float(np.arctan2(-ego_pos[1], -ego_pos[0]))
            err_center = self._wrap(angle_to_center - own_state.yaw)
            if abs(err_center) > np.pi * 0.50:
                self._escape_steps = 4
                self._escape_turn = 1.0 if err_center >= 0.0 else -1.0
            else:
                turn = float(np.clip(self.gain * err_center, -self.max_turn, self.max_turn))
                return np.clip(np.array([0.75 - turn, 0.75 + turn], dtype=np.float32), -1.0, 1.0)

        if self._escape_steps > 0:
            self._escape_steps -= 1
            left = -0.85 - 0.25 * self._escape_turn
            right = -0.85 + 0.25 * self._escape_turn
            return np.clip(np.array([left, right], dtype=np.float32), -1.0, 1.0)

        # Unseen opponent: consistent CCW search pivot (unambiguous for a camera-only student)
        if self._seen_ago > self.memory_steps:
            s = self.search_speed
            return np.array([-s, s], dtype=np.float32)

        # Recently seen but temporarily out of FOV: pivot back toward the last-seen side
        if not in_fov and not in_contact:
            s = 0.35 * self._last_side
            return np.array([-s, s], dtype=np.float32)

        # Opponent visible (or in contact): critically damped aim for ~80 ms motor latency
        turn = float(np.clip(self.gain * yaw_err, -self.max_turn, self.max_turn))
        if abs(yaw_err) < 0.30:
            forward = 1.0
        elif abs(yaw_err) < 0.70:
            forward = 0.60
        else:
            forward = 0.05
        return np.clip(np.array([forward - turn, forward + turn], dtype=np.float32), -1.0, 1.0)


def load_policy(path: str | Any, device: str = "cpu") -> Any:
    """Load a PPO or RecurrentPPO (LSTM) checkpoint, whichever the file holds."""
    import zipfile

    with zipfile.ZipFile(str(path)) as z:
        data = z.read("data").decode("utf-8", "replace")
    if "sb3_contrib" in data or "Recurrent" in data:
        from sb3_contrib import RecurrentPPO

        return RecurrentPPO.load(str(path), device=device)
    from stable_baselines3 import PPO

    return PPO.load(str(path), device=device)


class PolicyOpponent:
    """Vision-based opponent driven by a trained SB3 PPO or RecurrentPPO model (for self-play).

    Receives ONLY its own on-board camera RGB image and outputs motor duties.
    Supports frame stacking matching ``VecFrameStack`` and the LSTM state of recurrent policies.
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
        self._state: Any = None
        self._episode_start = True

    @property
    def recurrent(self) -> bool:
        return hasattr(getattr(self.model, "policy", None), "lstm_actor")

    def reset(self, rng: np.random.Generator) -> None:
        self._frames.clear()
        self._state = None
        self._episode_start = True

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

        if self.recurrent:
            action, self._state = self.model.predict(
                model_input, state=self._state, episode_start=np.array([self._episode_start]),
                deterministic=self.deterministic)
            self._episode_start = False
        else:
            action, _ = self.model.predict(model_input, deterministic=self.deterministic)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
