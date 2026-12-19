"""Gymnasium environment for 1v1 JetBot Sumo in the real lab arena.

What makes it realistic (values and sources in ``sumosim.realism``):
  * arena: white line (inner diameter 1.52 m, 3.5 cm wide) on a flat glossy floor in a lab room
    with ceiling lights, windows, benches and spectators; a bot is out as soon as a drive wheel
    is over the line, i.e. beyond its outer edge (``out_rule``)
  * camera: the measured fisheye, pitch and colour shading of the real JetBot camera, auto
    exposure, motion blur and noise (``sumosim.fisheye``)
  * drive: actions are motor duties in [-1, 1] exactly like on the real bot; DC motor model with
    battery voltage, motor spread, and the measured command -> image latency
  * domain randomisation per episode: battery, motor speed and torque, masses, centre of mass,
    wheel and body friction, latency, camera intrinsics and pose, image look, room, people,
    floor markings, opponent body type and colours
"""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path
from typing import Any

# Enable hardware-accelerated headless EGL rendering by default on Linux
os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from sumosim.fisheye import FisheyeCamera, THETA_LIMIT, pinhole_layout
from sumosim.opponents import (
    BotState,
    OpponentController,
    PpoBaselineOpponent,
    RandomOpponent,
    ScriptedSumoOpponent,
    StationaryOpponent,
    load_ppo_baseline,
    make_mixed_opponent,
)
from sumosim.realism import CAMERA_POS, CAMERA_SIZE, MOTOR_REF_VOLTAGE, Realism
from sumosim.room import RoomLayout, geom_name, load_layout
from sumosim.scene import (
    DEFAULT_RAMP_STL_PATH,
    DEFAULT_STL_PATH,
    HIDDEN_POS,
    N_CABLES,
    N_SEATED,
    N_SLATS,
    N_STANDING,
    N_TAPES,
    CABLE_POINTS,
    TAPE_HALF_LENGTH,
    MARK_SEGMENTS,
    N_MARKS,
    OPPONENT_LOOKS,
    RING_LINE_WIDTH,
    RING_RADIUS,
    build_sumo_mjcf,
)

WHEEL_MASS = 0.03
BASE_INERTIA = np.array([0.0022, 0.0026, 0.0032])   # chassis inertia for 0.79 kg
LOOK_GROUPS = ("jetbot", "ram", "shell", "lowbot")
COM = {"jetbot_ram": (0.024, 0.040), "jetbot": (0.008, 0.040), "shell": (0.0, 0.055), "lowbot": (0.0, 0.035)}

# colour palettes for the randomised look (RGB 0..1)
# the JetBot chassis green as it looks in the recordings: a muted yellow-green, not lime
GREENS = [(0.50, 0.64, 0.42), (0.45, 0.60, 0.38), (0.55, 0.68, 0.46), (0.42, 0.56, 0.36)]
RAM_COLOURS = [(0.12, 0.12, 0.13), (0.25, 0.25, 0.27), (0.85, 0.85, 0.85), (0.80, 0.20, 0.15),
               (0.15, 0.30, 0.75), (0.90, 0.55, 0.10), (0.30, 0.65, 0.25), (0.90, 0.85, 0.20)]
SHIRTS = [(0.10, 0.10, 0.11), (0.20, 0.20, 0.22), (0.14, 0.17, 0.26), (0.26, 0.27, 0.22), (0.34, 0.16, 0.17),
          (0.42, 0.42, 0.43), (0.58, 0.56, 0.52), (0.18, 0.24, 0.34), (0.34, 0.30, 0.26)]
PANTS = [(0.16, 0.22, 0.34), (0.24, 0.30, 0.42), (0.09, 0.09, 0.10), (0.22, 0.22, 0.24), (0.36, 0.32, 0.28)]
SHOES = [(0.92, 0.92, 0.92)] * 7 + [(0.10, 0.10, 0.10)] * 2 + [(0.55, 0.55, 0.58)]
SKIN = [(0.90, 0.72, 0.60), (0.80, 0.60, 0.46), (0.62, 0.45, 0.33), (0.42, 0.30, 0.22)]
CHAIRS = [(0.08, 0.08, 0.09), (0.20, 0.20, 0.22), (0.15, 0.20, 0.35)]


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def camera_quat(pitch: float, roll: float) -> np.ndarray:
    """Quaternion of a MuJoCo camera (looks along -Z, +Y up) on a body with +X forward, +Z up."""
    fwd = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    up = np.array([math.sin(pitch), 0.0, math.cos(pitch)])
    right = np.array([0.0, -1.0, 0.0])
    right, up = right * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - right * math.sin(roll)
    mat = np.stack([right, up, -fwd], axis=1)      # columns = camera x, y, z axes in the body frame
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.flatten())
    return q


MARK_PROB = 0.6           # chance per marking and episode
MARK_CLEARANCE = 0.12     # m between the arena line and the nearest other marking


def _dir(yaw: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(yaw), np.sin(yaw)], -1)


def _clear_of_arena(segs: np.ndarray, pos: np.ndarray, yaw: float, min_r: float) -> bool:
    """Whether straight pieces (x0, y0, x1, y1 in a body frame at pos, yaw) all stay min_r or more
    from the arena centre."""
    if len(segs) == 0:
        return True
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    a, b = segs[:, :2] @ rot + pos, segs[:, 2:] @ rot + pos
    ab = b - a
    t = np.clip(-(a * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    return bool(np.min(np.linalg.norm(a + t[:, None] * ab, axis=1)) >= min_r)


def random_marking(rng: np.random.Generator, n_max: int) -> np.ndarray:
    """A white floor marking as straight pieces (x, y, half length, yaw, half width), centred on 0:
    a tape strip, a dashed line, parallel lines, an arc, a circle, a rectangle or a zigzag."""
    kind = rng.choice(["line", "dashed", "parallel", "arc", "circle", "rect", "zigzag"])
    w = rng.uniform(0.008, 0.022)
    segs = []                                     # (x0, y0, x1, y1)
    if kind == "line":
        L = rng.uniform(0.3, 3.0)
        segs = [(-L / 2, 0, L / 2, 0)]
    elif kind == "dashed":
        n, dash, gap = int(rng.integers(4, 11)), rng.uniform(0.08, 0.3), rng.uniform(0.05, 0.25)
        segs = [(i * (dash + gap), 0, i * (dash + gap) + dash, 0) for i in range(n)]
    elif kind == "parallel":
        n, L, sp = int(rng.integers(2, 4)), rng.uniform(0.5, 2.5), rng.uniform(0.06, 0.4)
        segs = [(0, i * sp, L, i * sp) for i in range(n)]
    elif kind in ("arc", "circle"):
        r = rng.uniform(0.25, 2.0) if kind == "arc" else rng.uniform(0.3, 1.2)
        span = rng.uniform(np.radians(40), np.radians(300)) if kind == "arc" else 2 * np.pi
        n = int(np.clip(np.ceil(span * r / 0.08), 3, n_max))
        th = rng.uniform(0, 2 * np.pi) + np.linspace(0, span, n + 1)
        segs = [(r * np.cos(a), r * np.sin(a), r * np.cos(b), r * np.sin(b)) for a, b in zip(th[:-1], th[1:], strict=True)]
    elif kind == "rect":
        a, b = rng.uniform(0.3, 2.0, 2) / 2
        segs = [(-a, -b, a, -b), (a, -b, a, b), (a, b, -a, b), (-a, b, -a, -b)]
    else:                                         # zigzag, like the letters and tracks on the lab floor
        n, x, y = int(rng.integers(3, 7)), 0.0, 0.0
        for i in range(n):
            L, ang = rng.uniform(0.15, 0.6), (1 if i % 2 else -1) * rng.uniform(np.radians(30), np.radians(80))
            segs.append((x, y, x + L * np.cos(ang), y + L * np.sin(ang)))
            x, y = segs[-1][2], segs[-1][3]
    s = np.array(segs[:n_max], float)
    s[:, [0, 2]] -= (s[:, [0, 2]].min() + s[:, [0, 2]].max()) / 2
    s[:, [1, 3]] -= (s[:, [1, 3]].min() + s[:, [1, 3]].max()) / 2
    mid = (s[:, :2] + s[:, 2:]) / 2
    half = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) / 2 + (0.6 * w if kind in ("arc", "circle", "rect", "zigzag") else 0.0)
    yaw = np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0])
    return np.column_stack([mid, half, yaw, np.full(len(s), w)])


class JetBotSumoEnv(gym.Env):
    """Two-robot sumo with on-board fisheye camera observations of our bot (``bot_a``).

    Observation:
        RGB image of bot_a's camera, ``(img_height, img_width, 3)`` uint8: the real 640x480
        frame resized to that size (see ``sumosim.fisheye.preprocess_real_frame``).

    Action:
        ``[left, right]`` motor duties in ``[-1, 1]``, positive = forward, the same values the
        real robot server takes. They reach the motors after the episode's latency.
    """

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 20,
    }

    def __init__(
        self,
        stl_path: str | Path = DEFAULT_STL_PATH,
        ramp_stl_path: str | Path | None = DEFAULT_RAMP_STL_PATH,
        img_width: int = 128,
        img_height: int = 96,
        frame_skip: int = 25,
        max_steps: int = 300,
        ring_radius: float = RING_RADIUS,
        opponent_mode: str = "scripted",
        opponent_strength: float = 0.85,
        opponent_controller: OpponentController | None = None,
        randomize: bool = True,
        realism: Realism | None = None,
        out_rule: str = "wheel",
        max_yaw_jitter_deg: float = 40.0,
        random_heading_prob: float = 0.25,
        camera_effects: bool = True,
        render_mode: str | None = None,
        render_width: int = 640,
        render_height: int = 480,
        show_camera_insets: bool = True,
        cast_shadows: bool = False,
        stationary_prob: float = 0.0,
        room_layout: RoomLayout | str | Path | None = None,
    ) -> None:
        super().__init__()

        self.stl_path = Path(stl_path)
        if not self.stl_path.exists():
            raise FileNotFoundError(f"JetBot STL model not found at: {self.stl_path}")
        self.ramp_stl_path = Path(ramp_stl_path) if ramp_stl_path is not None else None
        if self.ramp_stl_path is not None and not self.ramp_stl_path.exists():
            raise FileNotFoundError(f"JetBot ramp STL model not found at: {self.ramp_stl_path}")
        if out_rule not in ("wheel", "center", "full"):
            raise ValueError("out_rule must be 'wheel', 'center' or 'full'")

        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.ring_radius = float(ring_radius)
        self.randomize = bool(randomize)
        self.realism = realism if realism is not None else Realism()
        self.out_rule = out_rule
        self.max_yaw_jitter_rad = float(np.deg2rad(max_yaw_jitter_deg))
        self.random_heading_prob = float(random_heading_prob)
        self.camera_effects = bool(camera_effects)
        self.render_mode = render_mode
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.show_camera_insets = bool(show_camera_insets)
        self.layout = room_layout if isinstance(room_layout, RoomLayout) else load_layout(room_layout)

        # pinhole render that covers every fisheye lens the randomisation can produce
        r = self.realism
        cam_w, cam_h, cam_fovy, _ = pinhole_layout(
            self.img_width, self.img_height, 2, focal_max=r.focal_640[1], focal_min=r.focal_640[0],
            k1_min=min(r.k1), principal_max=r.principal_offset_px)
        xml = build_sumo_mjcf(
            stl_path=self.stl_path,
            ramp_stl_path=self.ramp_stl_path,
            ring_radius=self.ring_radius,
            camera_fovy=cam_fovy,
            offscreen=(max(cam_w, self.render_width, 800), max(cam_h, self.render_height, 600)),
            cast_shadows=cast_shadows,
            room_layout=self.layout,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._cache_ids()

        self._cam_renderer = mujoco.Renderer(self.model, height=cam_h, width=cam_w)
        self._scene_option = mujoco.MjvOption()
        self._fish = {
            "bot_a": FisheyeCamera(self.img_width, self.img_height, cam_w, cam_h, cam_fovy),
            "bot_b": FisheyeCamera(self.img_width, self.img_height, cam_w, cam_h, cam_fovy),
        }
        self._view_fish: FisheyeCamera | None = None
        self._cam_geometry = (cam_w, cam_h, cam_fovy)
        self._rgb_renderer: mujoco.Renderer | None = None
        self._viewer: Any = None

        self.observation_space = spaces.Box(low=0, high=255, shape=(self.img_height, self.img_width, 3), dtype=np.uint8)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self._opponent: OpponentController
        if opponent_controller is not None:
            self._opponent = opponent_controller
        else:
            self._opponent = self._make_opponent(opponent_mode, opponent_strength)
        # share of episodes in which the opponent just stands, whatever the controller is (self-play:
        # the policy must still win against a passive opponent instead of relying on its reactions)
        self.stationary_prob = float(stationary_prob)
        self._stationary = StationaryOpponent()
        self._episode_opponent: OpponentController = self._opponent
        self._last_in_contact = False
        self._ring_pts = self._build_ring_sample_points()

        self.episode_params: dict[str, Any] = {}
        self._step_count = 0
        self._last_obs_a: np.ndarray | None = None
        self._last_obs_b: np.ndarray | None = None
        self._queues: dict[str, deque] = {"bot_a": deque(), "bot_b": deque()}
        self._duty = {"bot_a": np.zeros(2), "bot_b": np.zeros(2)}
        self._latency = {"bot_a": 0.09, "bot_b": 0.09}
        self._volt = {"bot_a": 1.0, "bot_b": 1.0}
        self._mismatch = {"bot_a": 0.0, "bot_b": 0.0}

    # ------------------------------------------------------------------
    # Model bookkeeping
    # ------------------------------------------------------------------
    def _id(self, obj: mujoco.mjtObj, name: str) -> int:
        i = mujoco.mj_name2id(self.model, obj, name)
        if i < 0:
            raise KeyError(name)
        return i

    def _cache_ids(self) -> None:
        m = self.model
        G, B = mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_BODY
        self._geom_names = [mujoco.mj_id2name(m, G, g) or "" for g in range(m.ngeom)]
        self._body = {p: self._id(B, f"{p}_chassis") for p in ("bot_a", "bot_b")}
        self._bot_a_body_id, self._bot_b_body_id = self._body["bot_a"], self._body["bot_b"]
        self._wheel_body = {p: (self._id(B, f"{p}_left_wheel"), self._id(B, f"{p}_right_wheel")) for p in ("bot_a", "bot_b")}
        self._caster = {p: (self._id(G, f"{p}_front_caster"), self._id(G, f"{p}_rear_caster")) for p in ("bot_a", "bot_b")}
        self._wheel_geom = {p: (self._id(G, f"{p}_left_wheel_col"), self._id(G, f"{p}_right_wheel_col")) for p in ("bot_a", "bot_b")}
        root = {p: self._id(mujoco.mjtObj.mjOBJ_JOINT, f"{p}_root") for p in ("bot_a", "bot_b")}
        self._qpos_adr = {p: int(m.jnt_qposadr[j]) for p, j in root.items()}
        self._qvel_adr = {p: int(m.jnt_dofadr[j]) for p, j in root.items()}
        self._body_to_prefix = {self._body[p]: p for p in ("bot_a", "bot_b")}
        A = mujoco.mjtObj.mjOBJ_ACTUATOR
        self._act = {p: (self._id(A, f"{p}_left_act"), self._id(A, f"{p}_right_act")) for p in ("bot_a", "bot_b")}
        self._cam = {p: self._id(mujoco.mjtObj.mjOBJ_CAMERA, f"{p}_cam") for p in ("bot_a", "bot_b")}
        self._broadcast_cam = self._id(mujoco.mjtObj.mjOBJ_CAMERA, "broadcast")

        self._bot_geoms = {p: {g for g, n in enumerate(self._geom_names) if n.startswith(p + "_")} for p in ("bot_a", "bot_b")}
        self._bot_a_geoms, self._bot_b_geoms = self._bot_geoms["bot_a"], self._bot_geoms["bot_b"]
        self._look_geoms = {
            p: {grp: [g for g, n in enumerate(self._geom_names) if n.startswith(f"{p}_{grp}_")] for grp in LOOK_GROUPS}
            for p in ("bot_a", "bot_b")
        }
        self._body_col = {p: [g for g in self._bot_geoms[p] if m.geom_contype[g] and "wheel" not in self._geom_names[g]
                              and "caster" not in self._geom_names[g]] for p in ("bot_a", "bot_b")}
        self._def_rgba = m.geom_rgba.copy()
        self._def_contype = m.geom_contype.copy()
        self._def_conaff = m.geom_conaffinity.copy()
        self._def_light = m.light_diffuse.copy()
        self._def_spec = m.light_specular.copy()

        # the floor's friction must not dominate (MuJoCo takes the larger of the two geoms)
        self._floor = self._id(G, "floor")
        m.geom_friction[self._floor, 0] = 0.05
        self._floor_mat = self._id(mujoco.mjtObj.mjOBJ_MATERIAL, "floor_mat")
        self._ceiling_mat = self._id(mujoco.mjtObj.mjOBJ_MATERIAL, "ceiling_mat")
        self._own_ram = self._look_geoms["bot_a"]["ram"]   # hidden in our camera in some episodes

        def mocap(name: str) -> int:
            return int(m.body_mocapid[self._id(B, name)])

        self._mocap_room = mocap("room")
        self._mocap_people = [mocap(f"person{i}") for i in range(N_SEATED + N_STANDING)]
        self._mocap_cables = [mocap(f"cable{i}") for i in range(N_CABLES)]
        self._mocap_tapes = [mocap(f"tape{i}") for i in range(N_TAPES)]
        self._mocap_ring2 = mocap("ring2")
        self._mocap_marks = [mocap(f"mark{i}") for i in range(N_MARKS)]
        self._mark_geoms = [np.array([self._id(G, f"mark{i}_{j}") for j in range(MARK_SEGMENTS)]) for i in range(N_MARKS)]
        self._mocap_crosses = [mocap(f"cross{i}") for i in range(len(self.layout.crosses))]

        def geoms_like(prefix: str, part: str) -> list[int]:
            return [g for g, n in enumerate(self._geom_names) if n.startswith(prefix) and f"_{part}" in n]

        self._person_parts = [{part: geoms_like(f"person{i}_", part) for part in ("shirt", "pants", "shoes", "skin", "chair")}
                              for i in range(N_SEATED + N_STANDING)]
        self._room_walls = [g for g, n in enumerate(self._geom_names)
                            if n.startswith("room_wall_") and "_frame" not in n]
        self._room_boxes = {kind: [(self._id(G, geom_name(i, b)), np.array(b.rgba[:3])) for i, b in enumerate(self.layout.boxes)
                                   if b.kind == kind] for kind in ("furniture", "cabinet", "device")}
        self._lines = [g for g, n in enumerate(self._geom_names)
                       if n in ("arena_line", "ring2_line") or n.startswith(("tape", "mark"))]
        # light from outside: window panes (the sky), blinds, sun and daylight
        self._windows = [g for g, n in enumerate(self._geom_names) if n.startswith("room_window")]
        self._window_mat = self._id(mujoco.mjtObj.mjOBJ_MATERIAL, "window_mat")
        self._slats = [[self._id(G, f"room_slat{j}_{k}") for k in range(N_SLATS)] for j in range(len(self._windows))]
        self._curtains = [self._id(G, f"room_curtain{k}") for k in range(len(self.layout.curtains))]
        self._room_pose = (np.zeros(2), 0.0)
        # footprints of everything standing on the floor (x, y, cos yaw, sin yaw, half x, half y)
        self._floor_boxes = np.array([(b.pos[0], b.pos[1], math.cos(math.radians(b.yaw_deg)), math.sin(math.radians(b.yaw_deg)),
                                       b.size[0], b.size[1]) for b in self.layout.floor_boxes()], float).reshape(-1, 6)
        self._sun = self._id(mujoco.mjtObj.mjOBJ_LIGHT, "sun")
        self._daylight = self._id(mujoco.mjtObj.mjOBJ_LIGHT, "daylight")

    @staticmethod
    def _make_opponent(mode: str, strength: float) -> OpponentController:
        mode = mode.lower().strip()
        if mode == "stationary":
            return StationaryOpponent()
        if mode == "random":
            return RandomOpponent()
        if mode == "scripted":
            return ScriptedSumoOpponent(strength=strength)
        if mode == "mixed":
            return make_mixed_opponent(strength)
        raise ValueError(
            f"Unknown opponent_mode '{mode}'. Choose from: 'stationary', 'random', 'scripted', 'mixed', "
            f"or pass a custom opponent_controller / call load_opponent_model()."
        )

    def set_opponent(self, controller: OpponentController) -> None:
        """Replace the opponent controller dynamically."""
        self._opponent = controller
        self._episode_opponent = controller
        self._opponent.reset(self.np_random)

    def set_stationary_prob(self, prob: float) -> None:
        """Share of the following episodes with a standing opponent instead of the controller."""
        self.stationary_prob = float(prob)

    def _opponent_is_stationary(self) -> bool:
        """Whether this episode's opponent just stands (also the idle pick of a mixed opponent)."""
        opp = self._episode_opponent
        opp = getattr(opp, "current", opp)
        return isinstance(opp, StationaryOpponent)

    def set_opponent_mode(self, mode: str, strength: float = 0.85) -> None:
        """Switch opponent to one of the built-in heuristic modes."""
        self.set_opponent(self._make_opponent(mode, strength))

    def load_opponent_model(
        self,
        model_path: str | Path,
        deterministic: bool = True,
        device: str = "cpu",
    ) -> None:
        """Load an archived PPO v4 checkpoint as a standalone pure-PyTorch vision opponent."""
        self.set_opponent(load_ppo_baseline(model_path, deterministic=deterministic, device=device))

    # ------------------------------------------------------------------
    # Per-episode randomisation
    # ------------------------------------------------------------------
    def _apply_physics(self, p: dict, rng: np.random.Generator) -> None:
        m = self.model
        opp_look = OPPONENT_LOOKS[p["opponent_type"]]
        if self.ramp_stl_path is None:
            opp_look = tuple(look for look in opp_look if look != "ram")
        looks = {"bot_a": ("jetbot", "ram"), "bot_b": opp_look}
        for prefix, s in (("bot_a", "a"), ("bot_b", "b")):
            # DC motor: torque = T * ctrl - c * speed with ctrl = duty * V / 12 V
            c = p[f"damping_{s}"]
            torque = p[f"speed_per_volt_{s}"] * MOTOR_REF_VOLTAGE * c
            for aid in self._act[prefix]:
                m.actuator_gainprm[aid, 0] = torque
                m.actuator_biasprm[aid, :3] = (0.0, 0.0, -c)
            self._volt[prefix] = p[f"battery_{s}"] / MOTOR_REF_VOLTAGE
            self._mismatch[prefix] = p[f"mismatch_{s}"]
            self._latency[prefix] = p[f"latency_{s}"]
            # mass, centre of mass, inertia
            look_key = "jetbot_ram" if prefix == "bot_a" else p["opponent_type"]
            mass = max(0.2, p[f"mass_{s}"] - 2 * WHEEL_MASS)
            bid = self._body[prefix]
            cx, cz = COM[look_key]
            jx, jy = p[f"com_{s}"]
            m.body_mass[bid] = mass
            m.body_inertia[bid] = BASE_INERTIA * mass / 0.79
            m.body_ipos[bid] = (cx + jx, jy, cz)
            # friction
            for g in self._wheel_geom[prefix]:
                m.geom_friction[g, 0] = p[f"wheel_friction_{s}"]
            for g in self._body_col[prefix]:
                m.geom_friction[g, 0] = p["body_friction"]
            # body type
            for grp, gids in self._look_geoms[prefix].items():
                on = grp in looks[prefix]
                for g in gids:
                    m.geom_rgba[g] = self._def_rgba[g] if on else (0, 0, 0, 0)
                    m.geom_contype[g] = self._def_contype[g] if on else 0
                    m.geom_conaffinity[g] = self._def_conaff[g] if on else 0
        if self.randomize:
            self._recolour_bots(rng)

    def _set_rgb(self, gids: list[int], rgb, rng: np.random.Generator | None = None, jitter: float = 0.0) -> None:
        c = np.asarray(rgb, float)
        if rng is not None and jitter > 0:
            c = c * rng.uniform(1 - jitter, 1 + jitter, 3)
        for g in gids:
            if self.model.geom_rgba[g, 3] > 0:
                self.model.geom_rgba[g, :3] = np.clip(c, 0, 1)

    def _recolour_bots(self, rng: np.random.Generator) -> None:
        names = self._geom_names
        for prefix in ("bot_a", "bot_b"):
            look = self._look_geoms[prefix]
            green = GREENS[rng.integers(len(GREENS))]
            self._set_rgb([g for g in look["jetbot"] if names[g].endswith("_mesh")], green, rng, 0.08)
            v = rng.uniform(0.06, 0.16)     # board, heat sink, cables, camera plate
            self._set_rgb([g for g in look["jetbot"] if names[g].endswith("_top")], (v, v, v * 1.05), rng, 0.05)
            if prefix == "bot_a":   # our ram is black
                v = rng.uniform(0.05, 0.16)
                self._set_rgb(look["ram"], (v, v, v * 1.04), rng, 0.04)
            else:
                self._set_rgb(look["ram"], RAM_COLOURS[rng.integers(len(RAM_COLOURS))], rng, 0.08)
            if prefix == "bot_b":
                dark = rng.random() < 0.8
                v = rng.uniform(0.05, 0.22)
                shell_rgb = (v, v, v * 1.05) if dark else RAM_COLOURS[rng.integers(len(RAM_COLOURS))]
                self._set_rgb(look["shell"], shell_rgb, rng, 0.06)
                v = rng.uniform(0.04, 0.18)
                self._set_rgb(look["lowbot"], (v, v, v), rng, 0.06)

    def _apply_cameras(self, p: dict) -> None:
        pitch, roll = math.radians(p["pitch_deg"]), math.radians(p["roll_deg"])
        for prefix, fish in self._fish.items():
            cid = self._cam[prefix]
            self.model.cam_quat[cid] = camera_quat(pitch, roll)
            self.model.cam_pos[cid] = (CAMERA_POS[0], CAMERA_POS[1], CAMERA_POS[2] + p["camera_dz"])
            fish.set_lens(p["focal_640"], p["k1"], p["principal_dx"], p["principal_dy"])
            fish.set_look(p)
        if self._view_fish is not None:
            self._view_fish.set_lens(p["focal_640"], p["k1"], p["principal_dx"], p["principal_dy"])
            self._view_fish.set_look(p)

    def _apply_scene(self, p: dict, rng: np.random.Generator) -> None:
        """Room pose, spectators, cables and floor markings (data.mocap_*), scene colours (model)."""
        m, d = self.model, self.data
        R = self.ring_radius
        hidden = np.array(HIDDEN_POS)
        # the room around the arena: the arena where the layout has it (+- its jitter), the room
        # turned about it at random
        lay = self.layout
        yaw = float(rng.uniform(0, 2 * np.pi))
        ax, ay = np.asarray(lay.arena) + rng.uniform(-lay.arena_jitter, lay.arena_jitter, 2)
        c, s_ = math.cos(yaw), math.sin(yaw)
        room_xy = -np.array([c * ax - s_ * ay, s_ * ax + c * ay])
        self._room_pose = (room_xy, yaw)
        d.mocap_pos[self._mocap_room] = (room_xy[0], room_xy[1], 0.0)
        d.mocap_quat[self._mocap_room] = _yaw_quat(yaw)
        m.mat_reflectance[self._floor_mat] = p["floor_reflectance"]
        m.mat_specular[self._floor_mat] = p["floor_specular"]
        m.mat_shininess[self._floor_mat] = p["floor_shininess"]
        m.mat_emission[self._ceiling_mat] = p["ceiling_glow"]
        if self.randomize:
            lscale = rng.uniform(0.75, 1.25)
            m.light_diffuse[:] = self._def_light * lscale
            m.light_specular[:] = self._def_spec * lscale * rng.uniform(0.8, 1.2)
            m.geom_rgba[self._floor, :3] = np.clip(np.array([0.60, 0.60, 0.60]) * rng.uniform(0.84, 1.16) * rng.uniform(0.95, 1.05, 3), 0, 1)
            fr = float(rng.uniform(0.36, 0.68))
            m.mat_texrepeat[self._floor_mat] = (fr, fr)
            wall = np.array(lay.wall_rgba[:3]) * rng.uniform(0.85, 1.1) * rng.uniform(0.95, 1.05, 3)
            self._set_rgb(self._room_walls, wall)
            for g, rgb in self._room_boxes["furniture"]:
                self._set_rgb([g], rgb * rng.uniform(0.85, 1.1))
            for g, rgb in self._room_boxes["cabinet"]:
                self._set_rgb([g], rgb * rng.uniform(0.6, 1.15))
            for g, _ in self._room_boxes["device"]:
                self._set_rgb([g], np.array(SHIRTS[rng.integers(len(SHIRTS))]))
            line = rng.uniform(0.88, 0.98)
            for g in self._lines:
                m.geom_rgba[g, :3] = (line, line, line)
        self._apply_outside(p)

        # spectators: seated ones with their feet 10..60 cm outside the line, standing ones further out
        n = p["n_people"]
        order = rng.permutation(N_SEATED + N_STANDING)
        placed: list[np.ndarray] = []
        shown = 0
        for i in order:
            mid = self._mocap_people[i]
            seated = i < N_SEATED
            ok = False
            if shown < n:
                for _ in range(25):
                    ang = rng.uniform(0, 2 * np.pi)
                    rad = rng.uniform(R + 1.0, R + 2.6) if seated else rng.uniform(R + 0.45, R + 2.8)
                    pos = np.array([rad * math.cos(ang), rad * math.sin(ang)])
                    # Keep the default broadcast sightline (south side y < -0.55, |x| < 0.70) clear when possible
                    in_bcast = pos[1] < -0.55 and abs(pos[0]) < 0.70 and pos[1] > -2.65
                    if (not in_bcast) and self._free_floor(pos, 0.45) and all(np.linalg.norm(pos - q) > 0.8 for q in placed):
                        ok = True
                        break
            if ok:
                placed.append(pos)
                shown += 1
                d.mocap_pos[mid] = (pos[0], pos[1], 0.0)
                d.mocap_quat[mid] = _yaw_quat(math.atan2(-pos[1], -pos[0]) + rng.normal(0, 0.35))
                parts = self._person_parts[i]
                self._set_rgb(parts["shirt"], SHIRTS[rng.integers(len(SHIRTS))], rng, 0.1)
                self._set_rgb(parts["pants"], PANTS[rng.integers(len(PANTS))], rng, 0.1)
                self._set_rgb(parts["shoes"], SHOES[rng.integers(len(SHOES))], rng, 0.04)
                self._set_rgb(parts["skin"], SKIN[rng.integers(len(SKIN))], rng, 0.05)
                self._set_rgb(parts["chair"], CHAIRS[rng.integers(len(CHAIRS))], rng, 0.1)
            else:
                d.mocap_pos[mid] = hidden + (i, 0, 0)

        self._aim_clear_broadcast_camera(placed)

        cable = np.array([(*a, *b) for a, b in zip(CABLE_POINTS[:-1], CABLE_POINTS[1:], strict=True)])
        tape = np.array([(-TAPE_HALF_LENGTH, 0.0, TAPE_HALF_LENGTH, 0.0)])

        def place(mid: int, show: bool, r_lo: float, r_hi: float, k: int, margin: float, segs: np.ndarray) -> None:
            """Somewhere on free floor around the arena; no piece of it (segs, body frame) inside our line."""
            for _ in range(30 if show else 0):
                ang = rng.uniform(0, 2 * np.pi)
                rad = rng.uniform(r_lo, r_hi)
                yaw = rng.uniform(0, 2 * np.pi)
                pos = np.array([rad * math.cos(ang), rad * math.sin(ang)])
                if self._free_floor(pos, margin) and _clear_of_arena(segs, pos, yaw, R + MARK_CLEARANCE):
                    d.mocap_pos[mid] = (pos[0], pos[1], 0.0)
                    d.mocap_quat[mid] = _yaw_quat(yaw)
                    return
            d.mocap_pos[mid] = hidden + (0, 20 + k, 0)

        for k, mid in enumerate(self._mocap_cables):
            place(mid, rng.random() < 0.45, R + 0.2, R + 1.6, k, 0.3, cable)
        for k, mid in enumerate(self._mocap_tapes):
            place(mid, rng.random() < 0.4, R + 0.6, R + 3.0, 10 + k, 0.5, tape)
        # the second arena: its nearest point is |pos| - R from our centre
        place(self._mocap_ring2, rng.random() < 0.5, 2 * R + 0.4, 2 * R + 2.2, 30, R + 0.1, np.zeros((0, 4)))
        self._place_markings(rng)
        # the red crosses: nominal layout positions when randomize=False; otherwise randomised in
        # position, yaw and visibility inside the arena so the policy cannot use them as landmarks
        _, room_yaw = self._room_pose
        c, s_ = math.cos(room_yaw), math.sin(room_yaw)
        placed_crosses: list[np.ndarray] = []
        for k, (mid, (dx, dy, cyaw, half)) in enumerate(zip(self._mocap_crosses, self.layout.crosses_in_arena(), strict=True)):
            if not self.randomize:
                d.mocap_pos[mid] = (c * dx - s_ * dy, s_ * dx + c * dy, 0.0)
                d.mocap_quat[mid] = _yaw_quat(room_yaw + cyaw)
            elif rng.random() < 0.70:
                max_r = max(0.0, R - RING_LINE_WIDTH - half - 0.03)
                pos = None
                for _ in range(25):
                    ang = rng.uniform(0.0, 2.0 * np.pi)
                    rad = math.sqrt(rng.uniform(0.0, 1.0)) * max_r
                    cand = np.array([rad * math.cos(ang), rad * math.sin(ang)])
                    if all(np.linalg.norm(cand - q) >= 2.0 * half + 0.06 for q in placed_crosses):
                        pos = cand
                        break
                if pos is not None:
                    placed_crosses.append(pos)
                    d.mocap_pos[mid] = (pos[0], pos[1], 0.0)
                    d.mocap_quat[mid] = _yaw_quat(rng.uniform(0.0, 2.0 * np.pi))
                else:
                    d.mocap_pos[mid] = hidden + (0, 40 + k, 0)
            else:
                d.mocap_pos[mid] = hidden + (0, 40 + k, 0)

    def _place_markings(self, rng: np.random.Generator) -> None:
        """Other white floor markings around the arena (the lab floor has line-following tracks, a
        second arena, tape ...), new shapes every episode, so the policy learns to go by its own ring
        only. They never reach into the arena: every piece stays MARK_CLEARANCE outside the line."""
        m, d = self.model, self.data
        R = self.ring_radius
        room_xy, room_yaw = self._room_pose
        rc, rs = math.cos(room_yaw), math.sin(room_yaw)
        lay = self.layout
        for k, (mid, gids) in enumerate(zip(self._mocap_marks, self._mark_geoms, strict=True)):
            m.geom_rgba[gids, 3] = 0.0
            d.mocap_pos[mid] = np.array(HIDDEN_POS) + (0, 50 + k, 0)
            if rng.random() >= MARK_PROB:
                continue
            segs = random_marking(rng, len(gids))
            for _ in range(25):
                ang, rad, yaw = rng.uniform(0, 2 * np.pi), rng.uniform(R + 0.3, R + 3.5), rng.uniform(0, 2 * np.pi)
                centre = np.array([rad * math.cos(ang), rad * math.sin(ang)])
                ends_local = np.concatenate([segs[:, :2] - _dir(segs[:, 3]) * segs[:, 2:3],
                                             segs[:, :2] + _dir(segs[:, 3]) * segs[:, 2:3]], 1)
                if not _clear_of_arena(ends_local, centre, yaw, R + MARK_CLEARANCE + float(segs[0, 4])):
                    continue
                c, s_ = math.cos(yaw), math.sin(yaw)
                ends = ends_local.reshape(-1, 2) @ np.array([[c, s_], [-s_, c]]) + centre - room_xy   # room frame
                x, y = rc * ends[:, 0] + rs * ends[:, 1], -rs * ends[:, 0] + rc * ends[:, 1]
                if not np.all((lay.x_min + 0.05 < x) & (x < lay.x_max - 0.05) & (lay.y_min + 0.05 < y) & (y < lay.y_max - 0.05)):
                    continue
                n = len(segs)
                m.geom_pos[gids[:n], 0], m.geom_pos[gids[:n], 1] = segs[:, 0], segs[:, 1]
                m.geom_size[gids[:n], 0], m.geom_size[gids[:n], 1] = segs[:, 2], segs[:, 4]
                for g, sy in zip(gids[:n], segs[:, 3], strict=True):
                    m.geom_quat[g] = _yaw_quat(sy)
                # mj_setConst (in reset) marks pieces "in the body's frame" while their quat is the unit one;
                # that shortcut would ignore the new geom_pos/geom_quat
                m.geom_sameframe[gids] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
                m.geom_rgba[gids[:n], 3] = 1.0
                d.mocap_pos[mid] = (centre[0], centre[1], 0.0)
                d.mocap_quat[mid] = _yaw_quat(yaw)
                break

    def _aim_clear_broadcast_camera(self, spectators: list[np.ndarray]) -> None:
        """Place the spectator ``broadcast`` camera on an unobstructed azimuth (no heads/cabinets blocking videos)."""
        best_pos = np.array([0.0, -2.0, 1.48], dtype=np.float64)
        best_score = -1e9
        angles_deg = (-90.0, -60.0, -120.0, 0.0, 180.0, 90.0, 60.0, 120.0, -30.0, -150.0, 30.0, 150.0)
        for deg in angles_deg:
            rad = math.radians(deg)
            cxy = np.array([2.0 * math.cos(rad), 2.0 * math.sin(rad)], dtype=np.float64)
            # Check room walls & furniture along the sightline from camera to arena center
            clear_cam = self._free_floor(cxy, 0.38)
            clear_mid = self._free_floor(0.55 * cxy, 0.30)
            clear_near = self._free_floor(0.80 * cxy, 0.32)
            min_spec = 9.0
            seg_len2 = float(np.dot(cxy, cxy))
            for q in spectators:
                # Distance from spectator q to segment [0 -> cxy]
                t = float(np.clip(np.dot(q, cxy) / max(seg_len2, 1e-6), 0.0, 1.15))
                d_seg = float(np.linalg.norm(q - t * cxy))
                min_spec = min(min_spec, d_seg)
            score = (4.0 if clear_cam else 0.0) + (3.0 if clear_mid else 0.0) + (3.0 if clear_near else 0.0) + min(min_spec, 1.5)
            # Small preference for the canonical -90 deg view when equally unobstructed
            if deg == -90.0:
                score += 0.25
            if score > best_score:
                best_score = score
                best_pos = np.array([cxy[0], cxy[1], 1.48], dtype=np.float64)
            if clear_cam and clear_mid and clear_near and min_spec > 0.72:
                break

        target = np.array([0.0, 0.0, 0.04], dtype=np.float64)
        fwd = target - best_pos
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= max(float(np.linalg.norm(right)), 1e-9)
        up = np.cross(right, fwd)
        mat = np.stack([right, up, -fwd], axis=1)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, mat.flatten())
        self.model.cam_pos[self._broadcast_cam] = best_pos
        self.model.cam_quat[self._broadcast_cam] = quat

    def _free_floor(self, pos: np.ndarray, margin: float) -> bool:
        """Whether a floor point (world xy) is inside the room and ``margin`` clear of its furniture."""
        room_xy, yaw = self._room_pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = pos[0] - room_xy[0], pos[1] - room_xy[1]
        x, y = c * dx + s * dy, -s * dx + c * dy           # room frame
        lay = self.layout
        if not (lay.x_min + margin < x < lay.x_max - margin and lay.y_min + margin < y < lay.y_max - margin):
            return False
        bx, by, bc, bs, hx, hy = self._floor_boxes.T
        ex, ey = x - bx, y - by
        return not np.any((np.abs(bc * ex + bs * ey) < hx + margin) & (np.abs(-bs * ex + bc * ey) < hy + margin))

    def _apply_outside(self, p: dict) -> None:
        """Night, overcast or sun outside the south windows, and how far each blind is down."""
        m = self.model
        n_win = len(self.layout.windows)
        # per window (a single value for all of them is fine, as are lists that are too short)
        blinds = np.clip(np.resize(np.asarray(p["blinds"], float), n_win), 0.0, 1.0)
        for j, slats in enumerate(self._slats):
            n_down = int(round(blinds[j] * N_SLATS))
            for k, g in enumerate(slats):          # slat 0 is the top one
                m.geom_rgba[g, 3] = 1.0 if k < n_down else 0.0
                m.geom_castshadow[g] = k < n_down
        outside, glow = p["outside"], p["sky_glow"]
        if outside == "night":
            sky, emission, slat_rgb = (0.05, 0.06, 0.09), 0.0, (0.34, 0.37, 0.42)
        elif outside == "overcast":
            sky, emission, slat_rgb = (0.80, 0.84, 0.90), glow, (0.58, 0.60, 0.62)
        else:
            sky, emission, slat_rgb = (0.84, 0.88, 0.96), min(1.0, glow + 0.2), (0.74, 0.74, 0.72)
        for slats in self._slats:
            for g in slats:
                m.geom_rgba[g, :3] = slat_rgb
        for g in self._windows:
            m.geom_rgba[g, :3] = sky
        m.mat_emission[self._window_mat] = emission
        # curtains: from where they hang when open to their share of the window band when drawn
        lay = self.layout
        curtains = np.clip(np.resize(np.asarray(p.get("curtains", 0.0), float), len(lay.curtains)), 0.0, 1.0)
        for g, c, (a, b), drawn in zip(self._curtains, lay.curtains, lay.curtain_spans(), curtains, strict=True):
            lo = c.y - c.half_width + (a - (c.y - c.half_width)) * drawn
            hi = c.y + c.half_width + (b - (c.y + c.half_width)) * drawn
            m.geom_size[g, 1] = (hi - lo) / 2
            m.geom_pos[g, 1] = (hi + lo) / 2

        open_share = float(1.0 - blinds.mean()) if n_win else 0.0
        sun_on = outside == "sun" and open_share > 0
        m.light_active[self._sun] = sun_on
        m.light_castshadow[self._sun] = sun_on      # the shadow pass only costs time with the sun on
        if sun_on:
            az, el = math.radians(p["sun_azimuth_deg"]), math.radians(p["sun_elevation_deg"])
            to_sun = np.array([math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)])  # room frame
            m.light_dir[self._sun] = -to_sun
            m.light_pos[self._sun] = 15.0 * to_sun
            low = float(np.clip(1.0 - p["sun_elevation_deg"] / 30.0, 0.0, 1.0))   # low sun is warmer
            m.light_diffuse[self._sun] = p["sun_strength"] * np.array([1.0, 0.93 - 0.13 * low, 0.84 - 0.28 * low])
        day_on = outside != "night" and open_share > 0
        m.light_active[self._daylight] = day_on
        if day_on:
            m.light_diffuse[self._daylight] = 0.25 * open_share * glow * np.array([0.92, 0.97, 1.0])

    # ------------------------------------------------------------------
    # State & observation helpers
    # ------------------------------------------------------------------
    def _build_ring_sample_points(self, n: int = 48) -> np.ndarray:
        ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        r = self.ring_radius - 0.5 * RING_LINE_WIDTH
        return np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, 0.002)], axis=1)

    def _get_bot_state(self, body_id: int) -> BotState:
        pos = self.data.xpos[body_id].copy()
        xmat = self.data.xmat[body_id].reshape(3, 3)
        yaw = float(np.arctan2(xmat[1, 0], xmat[0, 0]))
        up_z = float(xmat[2, 2])
        prefix = self._body_to_prefix[body_id]
        dof = self._qvel_adr[prefix]
        # Freejoint qvel[0:3] is exact world linear velocity of body origin xpos (unlike cvel which is CoM)
        vel = self.data.qvel[dof : dof + 3].copy()
        ang_vel = float(self.data.cvel[body_id, 2])
        return BotState(pos=pos, yaw=yaw, vel=vel, up_z=up_z, ang_vel=ang_vel)

    def get_wsp_state(self) -> np.ndarray:
        """Exact 14D world-space state ``[ax, ay, sin_a, cos_a, avx, avy, ava, bx, by, sin_b, cos_b, bvx, bvy, bva]``."""
        sa = self._get_bot_state(self._bot_a_body_id)
        sb = self._get_bot_state(self._bot_b_body_id)
        return np.array(
            [
                sa.pos[0], sa.pos[1], math.sin(sa.yaw), math.cos(sa.yaw),
                sa.vel[0], sa.vel[1], sa.ang_vel,
                sb.pos[0], sb.pos[1], math.sin(sb.yaw), math.cos(sb.yaw),
                sb.vel[0], sb.vel[1], sb.ang_vel,
            ],
            dtype=np.float64,
        )

    def _project_points_fisheye(self, pts_world: np.ndarray, prefix: str = "bot_a") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ``(N, 3)`` world points into ``prefix``'s fisheye image.

        Returns ``(u_norm, v_norm, in_bounds)`` where ``u_norm, v_norm`` are in ``[0, 1]`` when visible.
        """
        cam_id = self._cam[prefix]
        cam_pos = self.data.cam_xpos[cam_id]
        cam_xmat = self.data.cam_xmat[cam_id].reshape(3, 3)
        rel = (pts_world - cam_pos) @ cam_xmat  # columns: right (+x), up (+y), -forward (+z)
        x_r = rel[:, 0]
        y_d = -rel[:, 1]
        z_f = -rel[:, 2]
        rho = np.hypot(x_r, y_d)
        theta = np.arctan2(rho, np.maximum(z_f, 1e-6))

        p = self.episode_params
        focal = float(p.get("focal_640", 300.0))
        k1 = float(p.get("k1", -0.03))
        pdx = float(p.get("principal_dx", 0.0))
        pdy = float(p.get("principal_dy", 0.0))

        r_px = focal * (theta + k1 * (theta ** 3))
        scale = np.where(rho > 1e-8, r_px / np.maximum(rho, 1e-8), 0.0)
        rw, rh = CAMERA_SIZE
        u = (rw * 0.5 + pdx + x_r * scale) / rw
        v = (rh * 0.5 + pdy + y_d * scale) / rh
        in_bounds = (z_f > 0.025) & (theta < THETA_LIMIT) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        return u, v, in_bounds

    def get_ego_labels(self, prefix: str = "bot_a") -> dict[str, Any]:
        """Ground-truth rotation-invariant ego-frame supervision labels for the WSP encoder."""
        if prefix == "bot_a":
            sa = self._get_bot_state(self._bot_a_body_id)
            sb = self._get_bot_state(self._bot_b_body_id)
        else:
            sa = self._get_bot_state(self._bot_b_body_id)
            sb = self._get_bot_state(self._bot_a_body_id)

        ca, sa_sin = math.cos(sa.yaw), math.sin(sa.yaw)
        # Arena center (0, 0) in ego frame (+x forward, +y left)
        cx_ego = -sa.pos[0] * ca - sa.pos[1] * sa_sin
        cy_ego = sa.pos[0] * sa_sin - sa.pos[1] * ca

        # Opponent position & relative yaw in ego frame
        dx_w = sb.pos[0] - sa.pos[0]
        dy_w = sb.pos[1] - sa.pos[1]
        dx_b = dx_w * ca + dy_w * sa_sin
        dy_b = -dx_w * sa_sin + dy_w * ca
        rel_yaw = sb.yaw - sa.yaw
        sin_rel = math.sin(rel_yaw)
        cos_rel = math.cos(rel_yaw)

        # Project 5 opponent body points (center + front/rear/left/right) into camera
        cb, sb_sin = math.cos(sb.yaw), math.sin(sb.yaw)
        local_offsets = np.array([
            [0.0, 0.0, 0.055],
            [0.075, 0.0, 0.045],
            [-0.075, 0.0, 0.045],
            [0.0, 0.058, 0.045],
            [0.0, -0.058, 0.045],
            [0.0, 0.0, 0.090],
        ], dtype=np.float64)
        rot_b = np.array([[cb, -sb_sin, 0.0], [sb_sin, cb, 0.0], [0.0, 0.0, 1.0]])
        opp_pts = sb.pos[None, :] + local_offsets @ rot_b.T
        u_opp, v_opp, vis_pts = self._project_points_fisheye(opp_pts, prefix=prefix)
        opp_visible = bool(vis_pts.sum() >= 2 or vis_pts[0])
        if vis_pts.any():
            u_b = float(np.clip(u_opp[vis_pts].mean(), 0.0, 1.0))
            v_b = float(np.clip(v_opp[vis_pts].mean(), 0.0, 1.0))
        else:
            u_b = float(np.clip(u_opp[0], 0.0, 1.0))
            v_b = float(np.clip(v_opp[0], 0.0, 1.0))

        # White ring visibility (excluding points directly occluded behind a close opponent)
        u_ring, v_ring, vis_ring = self._project_points_fisheye(self._ring_pts, prefix=prefix)
        if opp_visible and vis_ring.any():
            opp_dist = max(math.hypot(dx_b, dy_b), 0.12)
            # Angular occlusion shadow cone of opponent body (~0.09 m half-width)
            opp_ang = math.atan2(dy_b, dx_b)
            occ_half = math.atan2(0.095, opp_dist)
            ring_rel = self._ring_pts[:, :2] - sa.pos[None, :2]
            ring_dist = np.linalg.norm(ring_rel, axis=1)
            ring_dx = ring_rel[:, 0] * ca + ring_rel[:, 1] * sa_sin
            ring_dy = -ring_rel[:, 0] * sa_sin + ring_rel[:, 1] * ca
            ring_ang = np.arctan2(ring_dy, ring_dx)
            ang_diff = np.abs((ring_ang - opp_ang + np.pi) % (2.0 * np.pi) - np.pi)
            occluded = (ring_dist > opp_dist) & (ang_diff < occ_half)
            vis_ring = vis_ring & (~occluded)
        ring_visible = bool(vis_ring.sum() >= 2)

        return {
            "cx_ego": float(cx_ego),
            "cy_ego": float(cy_ego),
            "ring_visible": ring_visible,
            "opp_visible": opp_visible,
            "dx_b": float(dx_b),
            "dy_b": float(dy_b),
            "sin_rel": float(sin_rel),
            "cos_rel": float(cos_rel),
            "u_b": u_b,
            "v_b": v_b,
        }

    def render_pose(
        self,
        pose_a: tuple[float, float, float],
        pose_b: tuple[float, float, float],
        yaw_rate_a: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Teleport both bots inside the current episode scene and return ``(obs_a, ego_labels)``."""
        self._set_bot_pose(self._qpos_adr["bot_a"], pose_a[0], pose_a[1], 0.001, pose_a[2])
        self._set_bot_pose(self._qpos_adr["bot_b"], pose_b[0], pose_b[1], 0.001, pose_b[2])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        raw = self._render_pinhole("bot_a")
        obs = self._fish["bot_a"].process(raw, yaw_rate_a, self.np_random, effects=self.camera_effects)
        labels = self.get_ego_labels("bot_a")
        return obs, labels

    def out_radius(self, prefix: str) -> float:
        """Distance from the arena centre that decides ring-out under ``out_rule``."""
        d = self.data
        wheels = [float(np.linalg.norm(d.xpos[b, :2])) for b in self._wheel_body[prefix]]
        if self.out_rule == "wheel":
            return max(wheels)
        if self.out_rule == "center":
            return float(np.linalg.norm(d.xpos[self._body[prefix], :2]))
        casters = [float(np.linalg.norm(d.geom_xpos[g, :2])) for g in self._caster[prefix]]
        return min(wheels + casters)

    def _is_out(self, prefix: str, state: BotState) -> bool:
        return bool(self.out_radius(prefix) > self.ring_radius or state.up_z < 0.30)

    # kept for callers of the previous version
    def _is_ring_out(self, state: BotState) -> bool:
        prefix = "bot_a" if np.allclose(state.pos, self.data.xpos[self._body["bot_a"]]) else "bot_b"
        return self._is_out(prefix, state)

    def _bots_in_contact(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._bot_a_geoms and g2 in self._bot_b_geoms) or (
                g2 in self._bot_a_geoms and g1 in self._bot_b_geoms
            ):
                return True
        return False

    def _render_pinhole(self, prefix: str) -> np.ndarray:
        # our ram is visible to our own camera only in some episodes (see Realism.own_ram_visible);
        # it stays in the physics, the opponent's camera and the broadcast view
        hide = prefix == "bot_a" and not self.episode_params.get("own_ram_visible", True) and len(self._own_ram) > 0
        if hide:
            alpha = self.model.geom_rgba[self._own_ram, 3].copy()
            self.model.geom_rgba[self._own_ram, 3] = 0.0
        try:
            self._cam_renderer.update_scene(self.data, camera=f"{prefix}_cam", scene_option=self._scene_option)
            return self._cam_renderer.render()
        finally:
            if hide:
                self.model.geom_rgba[self._own_ram, 3] = alpha

    def _observe(self, prefix: str) -> np.ndarray:
        raw = self._render_pinhole(prefix)
        yaw_rate = float(self.data.cvel[self._body[prefix], 2])
        return self._fish[prefix].process(raw, yaw_rate, self.np_random, effects=self.camera_effects)

    def _render_camera(self, camera_name: str) -> np.ndarray:
        return self._observe(camera_name.replace("_cam", ""))

    def get_opponent_obs(self) -> np.ndarray:
        """Render and return the current camera observation of ``bot_b``."""
        self._last_obs_b = self._observe("bot_b")
        return self._last_obs_b

    def camera_view(self, prefix: str = "bot_a", width: int = 320, height: int = 240, effects: bool = True) -> np.ndarray:
        """Larger fisheye image of a bot camera, for looking at (not used for observations)."""
        cw, ch, fovy = self._cam_geometry
        if self._view_fish is None or (self._view_fish.out_w, self._view_fish.out_h) != (width, height):
            self._view_fish = FisheyeCamera(width, height, cw, ch, fovy, supersample=1)
            if self.episode_params:
                p = self.episode_params
                self._view_fish.set_lens(p["focal_640"], p["k1"], p["principal_dx"], p["principal_dy"])
                self._view_fish.set_look(p)
        raw = self._render_pinhole(prefix)
        yaw_rate = float(self.data.cvel[self._body[prefix], 2])
        return self._view_fish.process(raw, yaw_rate, self.np_random, effects=effects)

    def _set_bot_pose(self, qpos_adr: int, x: float, y: float, z: float, yaw: float) -> None:
        self.data.qpos[qpos_adr : qpos_adr + 3] = [x, y, z]
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = _yaw_quat(yaw)

    def _write_ctrl(self) -> None:
        for prefix in ("bot_a", "bot_b"):
            duty = self._duty[prefix]
            v, mm = self._volt[prefix], self._mismatch[prefix]
            left, right = self._act[prefix]
            self.data.ctrl[left] = float(duty[0]) * v * (1.0 + mm)
            self.data.ctrl[right] = float(duty[1]) * v * (1.0 - mm)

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
        rng = self.np_random
        options = options or {}

        p = self.realism.sample(rng, self.randomize)
        p.update(options.get("params", {}))
        self.episode_params = p

        mujoco.mj_resetData(self.model, self.data)
        self._apply_physics(p, rng)
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        self._apply_cameras(p)
        # without randomisation the room still gets people, but always the same layout
        self._apply_scene(p, rng if self.randomize else np.random.default_rng(1234))
        self._step_count = 0

        # start: varied radii across the whole arena (including near the center) so blind circling
        # at a fixed radius cannot reliably sweep up the opponent
        for _ in range(30):
            base_angle = float(rng.uniform(0.0, 2.0 * np.pi))
            r_a = float(rng.uniform(0.15, 0.52))
            r_b = float(rng.uniform(0.0, 0.52))
            lat_a = float(rng.uniform(-0.14, 0.14))
            lat_b = float(rng.uniform(-0.14, 0.14))
            cos_b, sin_b = np.cos(base_angle), np.sin(base_angle)
            ax = -r_a * cos_b - lat_a * sin_b
            ay = -r_a * sin_b + lat_a * cos_b
            bx = r_b * cos_b - lat_b * sin_b
            by = r_b * sin_b + lat_b * cos_b
            if math.hypot(ax, ay) <= 0.58 and math.hypot(bx, by) <= 0.58 and math.hypot(bx - ax, by - ay) >= 0.30:
                break
        yaws = []
        for (sx, sy), (tx, ty) in (((ax, ay), (bx, by)), ((bx, by), (ax, ay))):
            if rng.random() < self.random_heading_prob:
                yaws.append(float(rng.uniform(-np.pi, np.pi)))
            else:
                yaws.append(float(np.arctan2(ty - sy, tx - sx) + rng.uniform(-self.max_yaw_jitter_rad, self.max_yaw_jitter_rad)))
        if "start" in options:  # ((ax, ay, yaw_a), (bx, by, yaw_b))
            (ax, ay, ya), (bx, by, yb) = options["start"]
            yaws = [ya, yb]
        self._set_bot_pose(self._qpos_adr["bot_a"], ax, ay, 0.001, yaws[0])
        self._set_bot_pose(self._qpos_adr["bot_b"], bx, by, 0.001, yaws[1])
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        for prefix in ("bot_a", "bot_b"):
            self._queues[prefix].clear()
            self._duty[prefix] = np.zeros(2)
            self._fish[prefix].reset()

        mujoco.mj_forward(self.model, self.data)
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        stationary = self.stationary_prob > 0 and rng.random() < self.stationary_prob
        self._episode_opponent = self._stationary if stationary else self._opponent
        self._episode_opponent.reset(self.np_random)
        self._last_in_contact = False

        state_a = self._get_bot_state(self._bot_a_body_id)
        state_b = self._get_bot_state(self._bot_b_body_id)
        dist = float(np.linalg.norm(state_b.pos[:2] - state_a.pos[:2]))

        obs_a = self._observe("bot_a")
        self._last_obs_a = obs_a
        self._last_obs_b = self._observe("bot_b") if self._episode_opponent.uses_camera else None

        info = {
            "ego_pos": state_a.pos.copy(),
            "opp_pos": state_b.pos.copy(),
            "distance": dist,
            "outcome": "ongoing",
            "opponent_type": p["opponent_type"],
            "opponent_stationary": self._opponent_is_stationary(),
            "wsp_state": self.get_wsp_state(),
        }
        return obs_a, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        state_a_pre = self._get_bot_state(self._bot_a_body_id)
        state_b_pre = self._get_bot_state(self._bot_b_body_id)

        opp_obs = self._last_obs_b
        if self._episode_opponent.uses_camera and opp_obs is None:
            opp_obs = self._observe("bot_b")

        action_b = self._episode_opponent.act(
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
        """Advance the simulation given motor duties for BOTH robots.

        Args:
            action_a: ``[left, right]`` motor duties for ``bot_a`` in ``[-1, 1]``.
            action_b: ``[left, right]`` motor duties for ``bot_b`` in ``[-1, 1]``.
        """
        act_a = np.clip(np.asarray(action_a, dtype=np.float32).reshape(2), -1.0, 1.0)
        act_b = np.clip(np.asarray(action_b, dtype=np.float32).reshape(2), -1.0, 1.0)

        now = self.data.time
        self._queues["bot_a"].append((now + self._latency["bot_a"], act_a.astype(np.float64)))
        self._queues["bot_b"].append((now + self._latency["bot_b"], act_b.astype(np.float64)))

        in_contact = False
        for _ in range(self.frame_skip):
            t = self.data.time + 1e-9
            for prefix, q in self._queues.items():
                while q and q[0][0] <= t:
                    self._duty[prefix] = q.popleft()[1]
            self._write_ctrl()
            mujoco.mj_step(self.model, self.data)
            if not in_contact and self._bots_in_contact():
                in_contact = True

        self._step_count += 1
        self._last_in_contact = in_contact

        state_a = self._get_bot_state(self._bot_a_body_id)
        state_b = self._get_bot_state(self._bot_b_body_id)

        ego_out = self._is_out("bot_a", state_a)
        opp_out = self._is_out("bot_b", state_b)

        terminated = bool(ego_out or opp_out)
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        reward = 0.0
        outcome = "ongoing"
        if opp_out and not ego_out:
            reward = 1.0
            outcome = "win"
        elif ego_out and not opp_out:
            reward = -1.0
            outcome = "loss"
        elif ego_out and opp_out:
            outcome = "draw"
        elif truncated:
            outcome = "timeout"

        curr_dist = float(np.linalg.norm(state_b.pos[:2] - state_a.pos[:2]))
        curr_ego_r = float(np.linalg.norm(state_a.pos[:2]))
        curr_opp_r = float(np.linalg.norm(state_b.pos[:2]))
        ego_edge = self.out_radius("bot_a")

        obs_a = self._observe("bot_a")
        self._last_obs_a = obs_a
        self._last_obs_b = self._observe("bot_b") if self._episode_opponent.uses_camera else None

        info = {
            "ego_pos": state_a.pos.copy(),
            "opp_pos": state_b.pos.copy(),
            "ego_r": curr_ego_r,
            "opp_r": curr_opp_r,
            "ego_edge_r": ego_edge,
            "distance": curr_dist,
            "in_contact": in_contact,
            "outcome": outcome,
            "is_win": outcome == "win",
            "is_loss": outcome == "loss",
            "action_a": act_a,
            "action_b": act_b,
            "opponent_type": self.episode_params.get("opponent_type"),
            "opponent_stationary": self._opponent_is_stationary(),
            "wsp_state": self.get_wsp_state(),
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
                self._rgb_renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
            self._rgb_renderer.update_scene(self.data, camera="broadcast")
            frame = self._rgb_renderer.render().copy()
            if self.show_camera_insets:
                frame = self._compose_camera_insets(frame)
            return frame

        return None

    def _compose_camera_insets(self, frame: np.ndarray) -> np.ndarray:
        """Overlay the bot camera images (what the policies see) onto the broadcast view."""
        cam_a = self._last_obs_a if self._last_obs_a is not None else self._observe("bot_a")
        cam_b = self._last_obs_b if self._last_obs_b is not None else self._observe("bot_b")

        inset_w = min(self.render_width // 3, 192)
        inset_h = inset_w * 3 // 4
        margin, border = 12, 3
        canvas = Image.fromarray(frame)
        draw = ImageDraw.Draw(canvas)
        im_a = Image.fromarray(cam_a).resize((inset_w, inset_h), Image.Resampling.BILINEAR)
        im_b = Image.fromarray(cam_b).resize((inset_w, inset_h), Image.Resampling.BILINEAR)

        ax0, ay0 = margin, self.render_height - inset_h - margin
        draw.rectangle([ax0 - border, ay0 - border - 18, ax0 + inset_w + border, ay0 + inset_h + border], fill=(40, 140, 40))
        draw.text((ax0 + 4, ay0 - 16), "our bot (policy)", fill=(255, 255, 255))
        canvas.paste(im_a, (ax0, ay0))

        bx0, by0 = self.render_width - inset_w - margin, self.render_height - inset_h - margin
        draw.rectangle([bx0 - border, by0 - border - 18, bx0 + inset_w + border, by0 + inset_h + border], fill=(35, 35, 40))
        draw.text((bx0 + 4, by0 - 16), f"opponent ({self.episode_params.get('opponent_type', '?')})", fill=(255, 255, 255))
        canvas.paste(im_b, (bx0, by0))
        return np.asarray(canvas, dtype=np.uint8)

    def close(self) -> None:
        if getattr(self, "_cam_renderer", None) is not None:
            self._cam_renderer.close()
            self._cam_renderer = None
        if self._rgb_renderer is not None:
            self._rgb_renderer.close()
            self._rgb_renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
