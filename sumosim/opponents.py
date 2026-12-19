"""Opponent policies for the JetBot Sumo environment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any, Protocol
import zipfile

import numpy as np
from PIL import Image


@dataclass
class BotState:
    """Kinematic state snapshot of a JetBot in the arena."""

    pos: np.ndarray       # (3,) xyz position in meters
    yaw: float            # heading angle in radians (+X = 0)
    vel: np.ndarray       # (3,) linear velocity in m/s
    up_z: float           # z-component of body +Z axis (1.0 = upright)
    ang_vel: float = 0.0  # yaw angular velocity around +Z in rad/s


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


class PpoBaselineOpponent:
    """Standalone pure-PyTorch runner for a saved SB3 RecurrentPPO (CnnLstmPolicy) checkpoint.

    Loads ``policy.pth`` directly from the saved ``.zip`` archive with zero ``stable-baselines3``
    or ``sb3-contrib`` runtime dependency so WSP policies (running at 128x96) can be benchmarked
    head-to-head against the best archived PPO v4 baseline (trained at 84x84).
    """

    uses_camera: bool = True

    def __init__(
        self,
        checkpoint_path: str | Path,
        deterministic: bool = True,
        device: str = "cpu",
        input_size: tuple[int, int] = (84, 84),
    ) -> None:
        import torch
        import torch.nn as nn

        self._torch = torch
        self.checkpoint_path = Path(checkpoint_path)
        self.deterministic = bool(deterministic)
        self.device = torch.device(device)
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self._rng = np.random.default_rng()
        self._state: tuple[Any, Any] | None = None

        with zipfile.ZipFile(self.checkpoint_path) as zf:
            sd = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=True)

        cnn_prefix = "pi_features_extractor." if "pi_features_extractor.cnn.0.weight" in sd else "features_extractor."
        flat_dim = int(sd[f"{cnn_prefix}linear.0.weight"].shape[1])
        feat_dim = int(sd[f"{cnn_prefix}linear.0.weight"].shape[0])
        lstm_hidden = int(sd["lstm_actor.weight_hh_l0"].shape[1])
        pi_hidden = int(sd["mlp_extractor.policy_net.0.weight"].shape[0])
        act_dim = int(sd["action_net.weight"].shape[0])

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.linear = nn.Sequential(nn.Linear(flat_dim, feat_dim), nn.ReLU())
        self.lstm = nn.LSTM(feat_dim, lstm_hidden, num_layers=1)
        self.policy_net = nn.Sequential(nn.Linear(lstm_hidden, pi_hidden), nn.Tanh())
        self.action_net = nn.Linear(pi_hidden, act_dim)

        def _strip(prefix: str) -> dict[str, Any]:
            return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        self.cnn.load_state_dict(_strip(f"{cnn_prefix}cnn."), strict=True)
        self.linear.load_state_dict(_strip(f"{cnn_prefix}linear."), strict=True)
        self.lstm.load_state_dict(_strip("lstm_actor."), strict=True)
        self.policy_net.load_state_dict(_strip("mlp_extractor.policy_net."), strict=True)
        self.action_net.load_state_dict(_strip("action_net."), strict=True)
        self._action_std = np.exp(sd["log_std"].cpu().numpy()).astype(np.float32) if "log_std" in sd else np.zeros(act_dim, np.float32)

        self._net = nn.ModuleDict({
            "cnn": self.cnn,
            "linear": self.linear,
            "lstm": self.lstm,
            "policy_net": self.policy_net,
            "action_net": self.action_net,
        }).to(self.device)
        self._net.eval()

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._state = None

    def act(
        self,
        obs: np.ndarray | None,
        own_state: BotState,
        target_state: BotState,
        ring_radius: float,
    ) -> np.ndarray:
        if obs is None:
            raise ValueError("PpoBaselineOpponent requires the camera observation.")
        frame = obs
        if frame.shape[0] != self.input_h or frame.shape[1] != self.input_w:
            frame = np.array(
                Image.fromarray(np.ascontiguousarray(frame)).resize((self.input_w, self.input_h), Image.Resampling.BOX),
                dtype=np.uint8,
                copy=True,
            )
        elif not frame.flags.writeable:
            frame = frame.copy()
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(frame).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            feat = self.linear(self.cnn(x)).unsqueeze(0)
            out, self._state = self.lstm(feat, self._state)
            mean = self.action_net(self.policy_net(out[0, 0])).cpu().numpy().astype(np.float32)
        if not self.deterministic and np.any(self._action_std > 0):
            mean = mean + self._rng.normal(0.0, self._action_std).astype(np.float32)
        return np.clip(mean, -1.0, 1.0).astype(np.float32)


def load_ppo_baseline(
    path: str | Path,
    deterministic: bool = True,
    device: str = "cpu",
) -> PpoBaselineOpponent:
    """Load an archived PPO v4 RecurrentPPO .zip checkpoint in pure PyTorch."""
    return PpoBaselineOpponent(path, deterministic=deterministic, device=device)
