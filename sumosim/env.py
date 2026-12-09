"""Gymnasium environment for 1v1 JetBot Sumo Wrestling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Enable hardware-accelerated headless EGL rendering by default on Linux
os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from sumosim.opponents import (
    BotState,
    OpponentController,
    PolicyOpponent,
    RandomOpponent,
    ScriptedSumoOpponent,
    StationaryOpponent,
)
from sumosim.scene import DEFAULT_RAMP_STL_PATH, DEFAULT_STL_PATH, RING_RADIUS, build_sumo_mjcf


class JetBotSumoEnv(gym.Env):
    """Two-JetBot Sumo Wrestling environment with on-board camera observations.

    Observation:
        RGB camera image from ``bot_a``'s front-mounted CSI camera,
        shape ``(img_height, img_width, 3)``, dtype ``uint8``.

    Action:
        Normalized wheel velocities ``[left_speed, right_speed]`` in ``[-1, 1]``,
        mapped linearly to ``[-max_wheel_speed, +max_wheel_speed]`` rad/s.
    """

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 20,
    }

    def __init__(
        self,
        stl_path: str | Path = DEFAULT_STL_PATH,
        ramp_stl_path: str | Path | None = DEFAULT_RAMP_STL_PATH,
        bot_a_ramp: bool = True,
        bot_b_ramp: bool = True,
        img_width: int = 84,
        img_height: int = 84,
        max_wheel_speed: float = 18.0,
        frame_skip: int = 25,
        max_steps: int = 300,
        ring_radius: float = RING_RADIUS,
        opponent_mode: str = "scripted",
        opponent_strength: float = 0.85,
        opponent_controller: OpponentController | None = None,
        dense_reward: bool = True,
        symmetric_appearance: bool = True,
        max_yaw_jitter_deg: float = 40.0,
        camera_fovy: float = 75.0,
        render_mode: str | None = None,
        render_width: int = 640,
        render_height: int = 480,
        show_camera_insets: bool = True,
    ) -> None:
        super().__init__()

        self.stl_path = Path(stl_path)
        if not self.stl_path.exists():
            raise FileNotFoundError(f"JetBot STL model not found at: {self.stl_path}")

        self.ramp_stl_path = Path(ramp_stl_path) if ramp_stl_path is not None else None
        if self.ramp_stl_path is not None and not self.ramp_stl_path.exists():
            raise FileNotFoundError(f"JetBot ramp STL model not found at: {self.ramp_stl_path}")

        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.max_wheel_speed = float(max_wheel_speed)
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.ring_radius = float(ring_radius)
        self.dense_reward = bool(dense_reward)
        self.symmetric_appearance = bool(symmetric_appearance)
        self.max_yaw_jitter_rad = float(np.deg2rad(max_yaw_jitter_deg))
        self.render_mode = render_mode
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.show_camera_insets = bool(show_camera_insets)

        # Build MuJoCo model & data
        xml = build_sumo_mjcf(
            stl_path=self.stl_path,
            ramp_stl_path=self.ramp_stl_path,
            bot_a_ramp=bot_a_ramp,
            bot_b_ramp=bot_b_ramp,
            ring_radius=self.ring_radius,
            symmetric_appearance=self.symmetric_appearance,
            cast_shadows=False,
            camera_fovy=camera_fovy,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo IDs
        self._bot_a_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bot_a_chassis")
        self._bot_b_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bot_b_chassis")
        self._bot_a_root_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bot_a_root")
        self._bot_b_root_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bot_b_root")
        self._bot_a_qpos_adr = int(self.model.jnt_qposadr[self._bot_a_root_jnt])
        self._bot_b_qpos_adr = int(self.model.jnt_qposadr[self._bot_b_root_jnt])

        self._act_a_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "bot_a_left_act")
        self._act_a_right = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "bot_a_right_act")
        self._act_b_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "bot_b_left_act")
        self._act_b_right = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "bot_b_right_act")

        # Geom ID sets for fast bot-to-bot contact detection
        self._bot_a_geoms = {
            gid
            for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("bot_a_")
        }
        self._bot_b_geoms = {
            gid
            for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("bot_b_")
        }

        # Renderers (created lazily or upfront for camera observations)
        self._obs_renderer = mujoco.Renderer(self.model, height=self.img_height, width=self.img_width)
        self._obs_scene_option = mujoco.MjvOption()
        # Hide spectator-only team markers (group 1) from robot cameras for pure symmetric self-play
        self._obs_scene_option.geomgroup[1] = 0
        self._rgb_renderer: mujoco.Renderer | None = None
        self._viewer: Any = None

        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.img_height, self.img_width, 3),
            dtype=np.uint8,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        # Opponent setup
        self._opponent: OpponentController
        if opponent_controller is not None:
            self._opponent = opponent_controller
        else:
            self._opponent = self._make_opponent(opponent_mode, opponent_strength)

        # Episode tracking state
        self._step_count = 0
        self._prev_dist = 0.0
        self._prev_opp_r = 0.0
        self._last_obs_a: np.ndarray | None = None
        self._last_obs_b: np.ndarray | None = None

    @staticmethod
    def _make_opponent(mode: str, strength: float) -> OpponentController:
        mode = mode.lower().strip()
        if mode == "stationary":
            return StationaryOpponent()
        if mode == "random":
            return RandomOpponent()
        if mode == "scripted":
            return ScriptedSumoOpponent(strength=strength)
        raise ValueError(
            f"Unknown opponent_mode '{mode}'. Choose from: 'stationary', 'random', 'scripted', "
            f"or pass a custom opponent_controller / call load_opponent_model()."
        )

    def set_opponent(self, controller: OpponentController) -> None:
        """Replace the opponent controller dynamically."""
        self._opponent = controller
        self._opponent.reset(self.np_random)

    def set_opponent_mode(self, mode: str, strength: float = 0.85) -> None:
        """Switch opponent to one of the built-in heuristic modes."""
        self.set_opponent(self._make_opponent(mode, strength))

    def load_opponent_model(
        self,
        model_path: str | Path,
        n_stack: int = 1,
        deterministic: bool = False,
        device: str = "cpu",
    ) -> None:
        """Load a Stable-Baselines3 PPO checkpoint as the vision-based opponent.

        Useful inside ``SubprocVecEnv.env_method`` for self-play updates.
        """
        from stable_baselines3 import PPO

        loaded = PPO.load(str(model_path), device=device)
        self.set_opponent(PolicyOpponent(loaded, n_stack=n_stack, deterministic=deterministic))

    # ------------------------------------------------------------------
    # State & Observation Helpers
    # ------------------------------------------------------------------
    def _get_bot_state(self, body_id: int) -> BotState:
        pos = self.data.xpos[body_id].copy()
        xmat = self.data.xmat[body_id].reshape(3, 3)
        # Body +X axis in world coordinates -> yaw
        yaw = float(np.arctan2(xmat[1, 0], xmat[0, 0]))
        up_z = float(xmat[2, 2])
        vel = self.data.cvel[body_id, 3:6].copy()
        return BotState(pos=pos, yaw=yaw, vel=vel, up_z=up_z)

    def _is_ring_out(self, state: BotState) -> bool:
        r_xy = float(np.linalg.norm(state.pos[:2]))
        fell_off = state.pos[2] < -0.02
        crossed_ring = r_xy > (self.ring_radius + 0.025)
        flipped = state.up_z < 0.30
        return bool(fell_off or crossed_ring or flipped)

    def _bots_in_contact(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._bot_a_geoms and g2 in self._bot_b_geoms) or (
                g2 in self._bot_a_geoms and g1 in self._bot_b_geoms
            ):
                return True
        return False

    def _render_camera(self, camera_name: str) -> np.ndarray:
        self._obs_renderer.update_scene(
            self.data, camera=camera_name, scene_option=self._obs_scene_option
        )
        return self._obs_renderer.render().copy()

    def get_opponent_obs(self) -> np.ndarray:
        """Render and return the current RGB camera image of ``bot_b``."""
        self._last_obs_b = self._render_camera("bot_b_cam")
        return self._last_obs_b

    @staticmethod
    def _yaw_to_quat(yaw: float) -> np.ndarray:
        half = 0.5 * yaw
        return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)

    def _set_bot_pose(self, qpos_adr: int, x: float, y: float, z: float, yaw: float) -> None:
        self.data.qpos[qpos_adr : qpos_adr + 3] = [x, y, z]
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = self._yaw_to_quat(yaw)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0

        # Sample randomized symmetric-ish starting positions inside the dohyo
        base_angle = float(self.np_random.uniform(0.0, 2.0 * np.pi))
        r_a = float(self.np_random.uniform(0.22, 0.32))
        r_b = float(self.np_random.uniform(0.22, 0.32))
        lat_a = float(self.np_random.uniform(-0.07, 0.07))
        lat_b = float(self.np_random.uniform(-0.07, 0.07))

        cos_b, sin_b = np.cos(base_angle), np.sin(base_angle)
        ax = -r_a * cos_b - lat_a * sin_b
        ay = -r_a * sin_b + lat_a * cos_b
        bx = r_b * cos_b - lat_b * sin_b
        by = r_b * sin_b + lat_b * cos_b

        yaw_a_ideal = float(np.arctan2(by - ay, bx - ax))
        yaw_b_ideal = float(np.arctan2(ay - by, ax - bx))
        yaw_a = yaw_a_ideal + float(self.np_random.uniform(-self.max_yaw_jitter_rad, self.max_yaw_jitter_rad))
        yaw_b = yaw_b_ideal + float(self.np_random.uniform(-self.max_yaw_jitter_rad, self.max_yaw_jitter_rad))

        self._set_bot_pose(self._bot_a_qpos_adr, ax, ay, 0.001, yaw_a)
        self._set_bot_pose(self._bot_b_qpos_adr, bx, by, 0.001, yaw_b)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        # Settle wheels cleanly onto the dohyo
        mujoco.mj_forward(self.model, self.data)
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        self._opponent.reset(self.np_random)

        state_a = self._get_bot_state(self._bot_a_body_id)
        state_b = self._get_bot_state(self._bot_b_body_id)
        self._prev_dist = float(np.linalg.norm(state_b.pos[:2] - state_a.pos[:2]))
        self._prev_opp_r = float(np.linalg.norm(state_b.pos[:2]))

        obs_a = self._render_camera("bot_a_cam")
        self._last_obs_a = obs_a
        self._last_obs_b = self._render_camera("bot_b_cam") if self._opponent.uses_camera else None

        info = {
            "ego_pos": state_a.pos.copy(),
            "opp_pos": state_b.pos.copy(),
            "distance": self._prev_dist,
            "outcome": "ongoing",
        }
        return obs_a, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        state_a_pre = self._get_bot_state(self._bot_a_body_id)
        state_b_pre = self._get_bot_state(self._bot_b_body_id)

        opp_obs = self._last_obs_b
        if self._opponent.uses_camera and opp_obs is None:
            opp_obs = self._render_camera("bot_b_cam")

        action_b = self._opponent.act(
            obs=opp_obs,
            own_state=state_b_pre,
            target_state=state_a_pre,
            ring_radius=self.ring_radius,
        )
        return self.step_both(action, action_b)

    def step_both(
        self,
        action_a: np.ndarray,
        action_b: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the simulation given wheel commands for BOTH JetBots.

        Args:
            action_a: ``[left, right]`` wheel speeds for ``bot_a`` in ``[-1, 1]``.
            action_b: ``[left, right]`` wheel speeds for ``bot_b`` in ``[-1, 1]``.
        """
        act_a = np.clip(np.asarray(action_a, dtype=np.float32).reshape(2), -1.0, 1.0)
        act_b = np.clip(np.asarray(action_b, dtype=np.float32).reshape(2), -1.0, 1.0)

        self.data.ctrl[self._act_a_left] = float(act_a[0]) * self.max_wheel_speed
        self.data.ctrl[self._act_a_right] = float(act_a[1]) * self.max_wheel_speed
        self.data.ctrl[self._act_b_left] = float(act_b[0]) * self.max_wheel_speed
        self.data.ctrl[self._act_b_right] = float(act_b[1]) * self.max_wheel_speed

        in_contact = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if not in_contact and self._bots_in_contact():
                in_contact = True

        self._step_count += 1

        state_a = self._get_bot_state(self._bot_a_body_id)
        state_b = self._get_bot_state(self._bot_b_body_id)

        ego_out = self._is_ring_out(state_a)
        opp_out = self._is_ring_out(state_b)

        terminated = bool(ego_out or opp_out)
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        # Compute reward
        reward = 0.0
        outcome = "ongoing"
        if opp_out and not ego_out:
            speed_bonus = 2.0 * max(0.0, 1.0 - self._step_count / max(1, self.max_steps))
            reward += 10.0 + speed_bonus
            outcome = "win"
        elif ego_out and not opp_out:
            reward -= 10.0
            outcome = "loss"
        elif ego_out and opp_out:
            outcome = "draw"
        elif truncated:
            # Penalize passive timeouts while keeping a small ring-dominance tie-breaker
            ego_r_end = float(np.linalg.norm(state_a.pos[:2]))
            opp_r_end = float(np.linalg.norm(state_b.pos[:2]))
            reward += -2.0 + float(np.clip((opp_r_end - ego_r_end) * 1.5, -0.5, 0.5))
            outcome = "timeout"

        curr_dist = float(np.linalg.norm(state_b.pos[:2] - state_a.pos[:2]))
        curr_ego_r = float(np.linalg.norm(state_a.pos[:2]))
        curr_opp_r = float(np.linalg.norm(state_b.pos[:2]))

        if self.dense_reward:
            # 1. Facing alignment (strictly smaller than step penalty so staring passively is net-negative)
            to_opp = state_b.pos[:2] - state_a.pos[:2]
            dist_safe = max(curr_dist, 1e-6)
            heading_vec = np.array([np.cos(state_a.yaw), np.sin(state_a.yaw)])
            cos_align = float(np.dot(heading_vec, to_opp / dist_safe))
            forward_cmd = 0.5 * float(act_a[0] + act_a[1])

            reward += 0.008 * max(0.0, cos_align)

            # 2. Forward charge incentive when opponent is in front
            if cos_align > 0.25 and forward_cmd > 0.0:
                reward += 0.014 * cos_align * forward_cmd

            # 3. Potential-based approach shaping
            reward += float(np.clip(1.2 * (self._prev_dist - curr_dist), -0.08, 0.10))

            # 4. Potential-based push-out shaping (opponent pushed closer to ring edge)
            opp_r_delta = curr_opp_r - self._prev_opp_r
            reward += float(np.clip(4.0 * opp_r_delta, -0.20, 0.40))

            # 5. Active forward ramming contact bonus
            if in_contact and cos_align > 0.3 and forward_cmd > 0.25:
                reward += 0.06

            # 6. Edge danger penalty (teaches staying inside the white tawara border)
            if curr_ego_r > (self.ring_radius - 0.10):
                edge_excess = (curr_ego_r - (self.ring_radius - 0.10)) / 0.10
                reward -= 0.04 * min(edge_excess, 1.5)

            # 7. Time penalty exceeding passive facing reward to discourage stalling
            reward -= 0.015

        self._prev_dist = curr_dist
        self._prev_opp_r = curr_opp_r

        obs_a = self._render_camera("bot_a_cam")
        self._last_obs_a = obs_a
        self._last_obs_b = self._render_camera("bot_b_cam") if self._opponent.uses_camera else None

        info = {
            "ego_pos": state_a.pos.copy(),
            "opp_pos": state_b.pos.copy(),
            "ego_r": curr_ego_r,
            "opp_r": curr_opp_r,
            "distance": curr_dist,
            "in_contact": in_contact,
            "outcome": outcome,
            "is_win": outcome == "win",
            "is_loss": outcome == "loss",
            "action_a": act_a,
            "action_b": act_b,
        }

        if self.render_mode == "human":
            self.render()

        return obs_a, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer

                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self._rgb_renderer is None:
                self._rgb_renderer = mujoco.Renderer(
                    self.model, height=self.render_height, width=self.render_width
                )
            self._rgb_renderer.update_scene(self.data, camera="broadcast")
            frame = self._rgb_renderer.render().copy()

            if self.show_camera_insets:
                frame = self._compose_camera_insets(frame)
            return frame

        return None

    def _compose_camera_insets(self, frame: np.ndarray) -> np.ndarray:
        """Overlay Bot A (red) and Bot B (blue) on-board camera feeds onto broadcast view."""
        cam_a = self._last_obs_a if self._last_obs_a is not None else self._render_camera("bot_a_cam")
        cam_b = self._last_obs_b if self._last_obs_b is not None else self._render_camera("bot_b_cam")

        inset_size = min(self.render_height // 3, 144)
        margin = 12
        border = 3

        canvas = Image.fromarray(frame)
        draw = ImageDraw.Draw(canvas)

        im_a = Image.fromarray(cam_a).resize((inset_size, inset_size), Image.Resampling.NEAREST)
        im_b = Image.fromarray(cam_b).resize((inset_size, inset_size), Image.Resampling.NEAREST)

        # Bottom-left: Bot A (Ego / Red)
        ax0 = margin
        ay0 = self.render_height - inset_size - margin
        draw.rectangle(
            [ax0 - border, ay0 - border - 18, ax0 + inset_size + border, ay0 + inset_size + border],
            fill=(200, 35, 35),
        )
        draw.text((ax0 + 4, ay0 - 16), "Bot A Cam (PPO)", fill=(255, 255, 255))
        canvas.paste(im_a, (ax0, ay0))

        # Bottom-right: Bot B (Opponent / Blue)
        bx0 = self.render_width - inset_size - margin
        by0 = self.render_height - inset_size - margin
        draw.rectangle(
            [bx0 - border, by0 - border - 18, bx0 + inset_size + border, by0 + inset_size + border],
            fill=(35, 110, 225),
        )
        draw.text((bx0 + 4, by0 - 16), "Bot B Cam (Opp)", fill=(255, 255, 255))
        canvas.paste(im_b, (bx0, by0))

        return np.asarray(canvas, dtype=np.uint8)

    def close(self) -> None:
        if self._obs_renderer is not None:
            self._obs_renderer.close()
            self._obs_renderer = None
        if self._rgb_renderer is not None:
            self._rgb_renderer.close()
            self._rgb_renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
