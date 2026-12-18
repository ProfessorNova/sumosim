"""MuJoCo MJCF scene builder: the real arena (white line on a flat, glossy lab floor) in a lab room.

Everything that is randomised per episode (room pose, people, cables, floor markings, opponent
body type, colours, masses, motors, camera pose) is built once here and changed at reset time by
``sumosim.env`` through mocap poses and model parameters, so no recompilation is needed.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from sumosim.realism import ARENA_RADIUS, CAMERA_POS, LINE_WIDTH
from sumosim.room import RoomLayout, geom_name, load_layout

DEFAULT_STL_PATH = Path(__file__).resolve().parent.parent / "assets" / "JetBot_Nano.stl"
DEFAULT_RAMP_STL_PATH = Path(__file__).resolve().parent.parent / "assets" / "jetbot_gruppe_c-Body.stl"

# The JetBot STL is one piece; the real bot is green only below the electronics (chassis, battery
# box). Above JETBOT_TOP_Z it is black: the Jetson board, heat sink, cables and the camera plate with
# the camera in front. STL coordinates (mm): -x is forward.
JETBOT_TOP_Z = 72.0
CROSS_RGBA = "0.42 0.25 0.26 1"     # red tape: in the recordings R x1.8, G and B x1.2 of the floor next to it
MESH_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sumosim"

# Physical constants derived from assets/JetBot_Nano.stl (original units: mm)
# After rotating the STL by 180 deg around Z:
#   +X = forward (camera faces +X), +Y = left, +Z = up
WHEEL_X = 0.01225       # m forward of STL origin
WHEEL_Y = 0.0595        # m lateral half-track
WHEEL_Z = 0.0338        # m wheel center height
WHEEL_RADIUS = 0.0338   # m wheel radius
WHEEL_HALF_WIDTH = 0.0078  # m half thickness

RING_RADIUS = ARENA_RADIUS          # m, outer edge of the white line (inner edge: 0.76 m)
RING_LINE_WIDTH = LINE_WIDTH

# Decor counts (fixed at build time; the env shows a random subset)
N_SEATED = 9
N_STANDING = 3
N_CABLES = 2
N_TAPES = 3
TAPE_HALF_LENGTH = 0.5
CABLE_POINTS = ((-0.9, 0.0), (-0.3, 0.06), (0.3, -0.04), (0.9, 0.05))   # a cable on the floor (body frame)
N_MARKS = 6           # other white floor markings outside the arena (lines, arcs, circles, ...)
MARK_SEGMENTS = 24    # straight pieces per marking

# Opponent body types and the geom groups each one shows
OPPONENT_LOOKS = {
    "jetbot_ram": ("jetbot", "ram"),
    "jetbot": ("jetbot",),
    "shell": ("shell",),
    "lowbot": ("lowbot",),
}

HIDDEN_POS = (80.0, 80.0, 0.0)      # where unused decor is parked (beyond the far clip plane)

N_SLATS = 14                        # slats of the exterior blinds per window (lowered by the env)


def annulus_mesh(r_in: float, r_out: float, thickness: float = 0.0004, n: int = 256) -> tuple[str, str]:
    """Closed flat ring (top at z = 0) as MJCF ``vertex`` and ``face`` strings."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    verts = []
    for z in (0.0, -thickness):
        for r in (r_out, r_in):
            verts.append(np.stack([r * c, r * s, np.full(n, z)], 1))
    v = np.concatenate(verts)            # blocks: top-outer, top-inner, bottom-outer, bottom-inner
    to, ti, bo, bi = 0, n, 2 * n, 3 * n
    faces = []
    for k in range(n):
        k2 = (k + 1) % n
        faces += [(to + k, to + k2, ti + k2), (to + k, ti + k2, ti + k)]        # top (+z)
        faces += [(bo + k, bi + k2, bo + k2), (bo + k, bi + k, bi + k2)]        # bottom (-z)
        faces += [(bo + k, bo + k2, to + k2), (bo + k, to + k2, to + k)]        # outer wall
        faces += [(bi + k, ti + k2, bi + k2), (bi + k, ti + k, ti + k2)]        # inner wall
    vs = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in v)
    fs = " ".join(f"{i} {j} {k}" for i, j, k in faces)
    return vs, fs


def _visual(name: str, gtype: str, size: str, pos: str = "0 0 0", rgba: str = "0.5 0.5 0.5 1",
            extra: str = "") -> str:
    return (f'<geom name="{name}" type="{gtype}" size="{size}" pos="{pos}" rgba="{rgba}" '
            f'contype="0" conaffinity="0" {extra}/>')


TEXTURE_VERSION = "v6"


def _periodic_fbm(size: int, octaves: tuple[tuple[int, float], ...], rng: np.random.Generator) -> np.ndarray:
    """C2-smooth, seamlessly tileable multi-scale value noise (fBm)."""
    c = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    y, x = np.meshgrid(c, c, indexing="ij")
    acc = np.zeros((size, size), dtype=np.float32)
    for freq, amp in octaves:
        g = rng.standard_normal((freq, freq)).astype(np.float32)
        u, v = x * freq, y * freq
        x0 = np.floor(u).astype(np.int32)
        y0 = np.floor(v).astype(np.int32)
        fx, fy = u - x0, v - y0
        fx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        fy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        x0 %= freq
        y0 %= freq
        x1 = (x0 + 1) % freq
        y1 = (y0 + 1) % freq
        acc += amp * (
            (g[y0, x0] * (1.0 - fx) + g[y0, x1] * fx) * (1.0 - fy)
            + (g[y1, x0] * (1.0 - fx) + g[y1, x1] * fx) * fy
        )
    return acc


def _save_png_atomic(path: Path, arr: np.ndarray) -> None:
    from PIL import Image

    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _rgb_noise_tile(
    size: int,
    mean_rgb: tuple[float, float, float],
    amp: float,
    octaves: tuple[tuple[int, float], ...],
    seed: int,
    chroma_amp: float = 0.008,
    extra_fn=None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = _periodic_fbm(size, octaves, rng)
    n = n / max(float(n.std()), 1e-6)
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:] = np.asarray(mean_rgb, dtype=np.float32) + amp * n[..., None]
    if chroma_amp > 0:
        for ch in range(3):
            cn = _periodic_fbm(size, ((2, 0.6), (5, 0.4)), rng)
            base[..., ch] += chroma_amp * (cn / max(float(cn.std()), 1e-6))
    if extra_fn is not None:
        extra_fn(base, rng)
    # Re-center each channel to keep calibrated albedo exact
    for ch, target in enumerate(mean_rgb):
        base[..., ch] += target - float(base[..., ch].mean())
    return np.clip(base * 255.0 + 0.5, 0, 255).astype(np.uint8)


def ensure_textures() -> dict[str, str]:
    """Build and cache seamless procedural textures in ``MESH_CACHE`` (multi-process safe)."""
    names = ("floor", "wall", "wall_nx", "wall_py", "wall_ny", "ceiling", "surface", "fabric")
    paths = {k: MESH_CACHE / f"tex_{k}_{TEXTURE_VERSION}.png" for k in names}
    if all(p.exists() for p in paths.values()):
        return {k: str(p) for k, p in paths.items()}

    def floor_details(base: np.ndarray, rng: np.random.Generator) -> None:
        from PIL import Image, ImageDraw

        sz = base.shape[0]
        # Subtle square floor-tile variation (~0.6 m tiles at texrepeat=0.4)
        n_tiles = 4
        step = sz // n_tiles
        tile_map = np.zeros((sz, sz), dtype=np.float32)
        for r in range(n_tiles):
            for c in range(n_tiles):
                tile_map[r * step : (r + 1) * step, c * step : (c + 1) * step] = rng.uniform(-0.014, 0.014)
        for k in range(n_tiles):
            idx = k * step
            tile_map[idx : idx + 2, :] -= 0.022
            tile_map[:, idx : idx + 2] -= 0.022
        base += tile_map[..., None]

        # Faint wear / scuff streaks wrapped periodically across tile edges
        scuff = Image.new("L", (sz, sz), 128)
        draw = ImageDraw.Draw(scuff)
        for _ in range(95):
            x0, y0 = float(rng.uniform(0, sz)), float(rng.uniform(0, sz))
            ang = float(rng.uniform(0, 2 * np.pi))
            length = float(rng.uniform(16, 110))
            x1, y1 = x0 + length * np.cos(ang), y0 + length * np.sin(ang)
            val = int(128 + rng.choice([-1, 1]) * rng.uniform(14, 38))
            w = int(rng.choice([1, 1, 2]))
            for ox in (-sz, 0, sz):
                for oy in (-sz, 0, sz):
                    draw.line([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)], fill=val, width=w)
        base += ((np.asarray(scuff, dtype=np.float32) - 128.0) / 128.0 * 0.028)[..., None]

    def ceiling_details(base: np.ndarray, _rng: np.random.Generator) -> None:
        sz = base.shape[0]
        # Faint acoustic ceiling panel grid
        for k in range(4):
            idx = k * (sz // 4)
            base[idx : idx + 2, :] -= 0.038
            base[:, idx : idx + 2] -= 0.038

    def fabric_details(base: np.ndarray, _rng: np.random.Generator) -> None:
        # Subtle vertical curtain/cloth ribbing mixed with soft fBm
        sz = base.shape[0]
        x = np.linspace(0.0, 2.0 * np.pi * 12.0, sz, endpoint=False, dtype=np.float32)
        base += (0.032 * np.sin(x))[None, :, None]

    def wall_with_washes(
        w_px: int,
        h_px: int,
        seed: int,
        washes: tuple[tuple[float, float, float, float, float], ...],
        transpose_nx: bool = False,
    ) -> np.ndarray:
        """Multi-scale painted-wall noise with silky-smooth Gaussian spotlight washes (no banding).

        Each wash is ``(u_frac, z_frac, sigma_u, sigma_z, strength)`` with ``z_frac = 0`` at the
        floor and ``1`` at the ceiling.
        """
        rng = np.random.default_rng(seed)
        c_u = np.linspace(0.0, 1.0, w_px, endpoint=False, dtype=np.float32)
        c_z = np.linspace(1.0, 0.0, h_px, endpoint=False, dtype=np.float32)  # row 0 = ceiling
        U, Z = np.meshgrid(c_u, c_z)
        # Aspect-matched periodic fBm noise (tiled isotropically in wall coordinates)
        noise = np.zeros((h_px, w_px), dtype=np.float32)
        for fy, amp in ((2, 0.30), (4, 0.28), (8, 0.24), (16, 0.18), (32, 0.12)):
            fx = max(2, int(round(fy * w_px / h_px)))
            g = rng.standard_normal((fy, fx)).astype(np.float32)
            uu, vv = U * fx, (1.0 - Z) * fy
            x0, y0 = np.floor(uu).astype(np.int32), np.floor(vv).astype(np.int32)
            tx, ty = uu - x0, vv - y0
            tx = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
            ty = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
            x0 %= fx; y0 %= fy
            x1 = (x0 + 1) % fx; y1 = (y0 + 1) % fy
            noise += amp * ((g[y0, x0] * (1 - tx) + g[y0, x1] * tx) * (1 - ty)
                            + (g[y1, x0] * (1 - tx) + g[y1, x1] * tx) * ty)
        noise = noise / max(float(noise.std()), 1e-6)
        # Subtle vertical falloff (brighter near ceiling, slightly darker near floor)
        base = np.full((h_px, w_px, 3), 0.85, dtype=np.float32)
        base += 0.024 * noise[..., None] + 0.045 * (Z - 0.5)[..., None]
        # Warm-white continuous Gaussian Scheinwerfer / ceiling-wash cones
        tint = np.array([1.0, 0.96, 0.90], dtype=np.float32)
        for u0, z0, su, sz, strength in washes:
            glow = strength * np.exp(-0.5 * (((U - u0) / su) ** 2 + ((Z - z0) / sz) ** 2))
            base += glow[..., None] * tint
        # Room wall_nx is rotated euler="0 90 0": local +x = -Z (floor), local +y = +Y (east)
        if transpose_nx:
            base = np.transpose(base, (1, 0, 2))[::-1, ::-1].copy()
        return np.clip(base * 255.0 + 0.5, 0, 255).astype(np.uint8)

    specs = {
        "floor": lambda: _rgb_noise_tile(
            512, (0.34, 0.34, 0.34), 0.048,
            ((2, 0.32), (4, 0.28), (8, 0.24), (16, 0.18), (32, 0.13), (64, 0.09), (128, 0.06)),
            seed=101, chroma_amp=0.008, extra_fn=floor_details,
        ),
        "wall": lambda: _rgb_noise_tile(
            256, (0.90, 0.90, 0.90), 0.026,
            ((3, 0.26), (6, 0.28), (12, 0.25), (24, 0.19), (48, 0.13)),
            seed=202, chroma_amp=0.004,
        ),
        "wall_py": lambda: wall_with_washes(
            640, 320, 211,
            # East wall (u=0 north .. u=1 south): bright Scheinwerfer wash left behind whiteboard + 2 lamp rows
            ((0.15, 0.62, 0.11, 0.30, 0.24), (0.50, 0.72, 0.12, 0.28, 0.11), (0.80, 0.70, 0.11, 0.28, 0.10)),
        ),
        "wall_nx": lambda: wall_with_washes(
            768, 288, 223,
            # North wall (u=0 west .. u=1 east): bright wash above blue cabinet, softer washes further east
            ((0.17, 0.68, 0.09, 0.30, 0.22), (0.38, 0.72, 0.08, 0.26, 0.09),
             (0.62, 0.72, 0.09, 0.26, 0.09), (0.85, 0.70, 0.09, 0.28, 0.12)),
            transpose_nx=True,
        ),
        "wall_ny": lambda: wall_with_washes(
            640, 320, 239,
            # West wall (u=0 north .. u=1 south): subtle washes above server rack & benches
            ((0.22, 0.72, 0.11, 0.26, 0.09), (0.56, 0.72, 0.12, 0.26, 0.09)),
        ),
        "ceiling": lambda: _rgb_noise_tile(
            256, (0.92, 0.92, 0.92), 0.028,
            ((2, 0.36), (4, 0.30), (8, 0.22), (16, 0.14), (32, 0.08)),
            seed=303, chroma_amp=0.004, extra_fn=ceiling_details,
        ),
        "surface": lambda: _rgb_noise_tile(
            256, (0.94, 0.94, 0.94), 0.040,
            ((3, 0.30), (6, 0.28), (12, 0.22), (24, 0.16), (48, 0.10)),
            seed=404, chroma_amp=0.005,
        ),
        "fabric": lambda: _rgb_noise_tile(
            128, (0.93, 0.93, 0.93), 0.055,
            ((2, 0.35), (6, 0.30), (14, 0.22), (28, 0.13)),
            seed=505, chroma_amp=0.006, extra_fn=fabric_details,
        ),
    }
    for k, p in paths.items():
        if not p.exists():
            _save_png_atomic(p, specs[k]())
    return {k: str(p) for k, p in paths.items()}


def split_jetbot_stl(stl_path: str | Path) -> tuple[str, str]:
    """Split the binary JetBot STL into the green chassis and the black parts on top (see
    ``JETBOT_TOP_Z``). The parts are cached in ``MESH_CACHE`` (keyed by the file's content)."""
    raw = Path(stl_path).read_bytes()
    n = int.from_bytes(raw[80:84], "little")
    if 84 + 50 * n != len(raw):
        raise ValueError(f"{stl_path}: not a binary STL")
    key = hashlib.sha1(raw + repr(JETBOT_TOP_Z).encode()).hexdigest()[:12]
    out = (MESH_CACHE / f"jetbot_chassis_{key}.stl", MESH_CACHE / f"jetbot_top_{key}.stl")
    if not all(p.exists() for p in out):
        faces = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                              count=n, offset=84)
        top = faces["v"].mean(axis=1)[:, 2] > JETBOT_TOP_Z
        MESH_CACHE.mkdir(parents=True, exist_ok=True)
        for path, part in zip(out, (faces[~top], faces[top]), strict=True):
            tmp = path.with_suffix(f".{os.getpid()}.tmp")     # several envs may build at once
            tmp.write_bytes(raw[:80] + len(part).to_bytes(4, "little") + part.tobytes())
            os.replace(tmp, path)
    return str(out[0]), str(out[1])


def _bot_xml(prefix: str, x: float, y: float, yaw_deg: float, looks: tuple[str, ...], ramp: bool,
             camera_fovy: float) -> str:
    """One JetBot-sized robot. ``looks`` are the body types built into it (the env hides all but one)."""
    parts = []
    if "jetbot" in looks:
        parts.append(f"""
      <!-- JetBot: real STL as the visual, boxes for collision -->
      <geom name="{prefix}_jetbot_mesh" type="mesh" mesh="jetbot_chassis" euler="0 0 180"
            contype="0" conaffinity="0" material="bot_mat" rgba="0.50 0.64 0.42 1"/>
      <geom name="{prefix}_jetbot_top" type="mesh" mesh="jetbot_top" euler="0 0 180"
            contype="0" conaffinity="0" material="bot_mat" rgba="0.10 0.10 0.11 1"/>
      <geom name="{prefix}_jetbot_board" type="box" pos="-0.010 0 0.112" size="0.045 0.040 0.010"
            contype="0" conaffinity="0" material="bot_mat" rgba="0.08 0.08 0.09 1"/>
      <!-- collision boxes around the visible mesh (no clipping): chassis, electronics, the top
           and the camera mount with the camera, which sticks out in front above the ram -->
      <geom name="{prefix}_jetbot_body" type="box" pos="-0.0095 0 0.042" size="0.0675 0.050 0.030"
            rgba="0 0 0 0" friction="0.4 0.01 0.005" solref="0.012 1.0"/>
      <geom name="{prefix}_jetbot_upper" type="box" pos="-0.008 0 0.0885" size="0.066 0.046 0.0165"
            rgba="0 0 0 0" friction="0.4 0.01 0.005" solref="0.015 1.0"/>
      <geom name="{prefix}_jetbot_crown" type="box" pos="0.0195 -0.013 0.1165" size="0.0495 0.026 0.0115"
            rgba="0 0 0 0" friction="0.4 0.01 0.005" solref="0.015 1.0"/>
      <geom name="{prefix}_jetbot_camera" type="box" pos="0.074 0 0.0975" size="0.016 0.016 0.0275"
            rgba="0 0 0 0" friction="0.4 0.01 0.005" solref="0.015 1.0"/>""")
    if ramp and "ram" in looks:
        parts.append(f"""
      <!-- front ram (assets/jetbot_gruppe_c-Body.stl), 150 g; its mass is folded into the body -->
      <geom name="{prefix}_ram_mesh" type="mesh" mesh="ram_mesh" euler="0 0 180"
            material="ram_mat" rgba="0.10 0.10 0.11 1" friction="0.4 0.005 0.002" solref="0.010 1.0"/>""")
    if "shell" in looks:
        parts.append(f"""
      <!-- black 3D-printed shell with a low front wedge (seen in the arena videos) -->
      <geom name="{prefix}_shell_box" type="box" pos="-0.005 0 0.078" size="0.085 0.072 0.064"
            material="bot_mat" rgba="0.10 0.10 0.11 1" friction="0.4 0.01 0.005" solref="0.012 1.0"/>
      <geom name="{prefix}_shell_top" type="box" pos="-0.02 0 0.150" size="0.06 0.06 0.008"
            contype="0" conaffinity="0" material="bot_mat" rgba="0.14 0.14 0.15 1"/>
      <geom name="{prefix}_shell_wedge" type="box" pos="0.108 0 0.036" euler="0 33 0" size="0.046 0.072 0.003"
            material="bot_mat" rgba="0.18 0.18 0.19 1" friction="0.3 0.005 0.002" solref="0.010 1.0"/>
      <geom name="{prefix}_shell_ant_l" type="cylinder" pos="-0.03 0.040 0.195" size="0.004 0.045"
            contype="0" conaffinity="0" material="tyre_mat" rgba="0.08 0.08 0.09 1"/>
      <geom name="{prefix}_shell_ant_r" type="cylinder" pos="-0.03 -0.040 0.195" size="0.004 0.045"
            contype="0" conaffinity="0" material="tyre_mat" rgba="0.08 0.08 0.09 1"/>""")
    if "lowbot" in looks:
        parts.append(f"""
      <!-- small, low black robot -->
      <geom name="{prefix}_lowbot_box" type="box" pos="0.0 0 0.052" size="0.075 0.050 0.032"
            material="bot_mat" rgba="0.07 0.07 0.08 1" friction="0.4 0.01 0.005" solref="0.012 1.0"/>
      <geom name="{prefix}_lowbot_plate" type="box" pos="0.090 0 0.028" euler="0 25 0" size="0.022 0.062 0.003"
            material="bot_mat" rgba="0.12 0.12 0.13 1" friction="0.3 0.005 0.002" solref="0.010 1.0"/>""")

    cx, cy, cz = CAMERA_POS

    def wheel(side: str, y_off: float) -> str:
        return f"""
      <body name="{prefix}_{side}_wheel" pos="{WHEEL_X:.5f} {y_off:.5f} {WHEEL_Z:.5f}">
        <joint name="{prefix}_{side}_wheel_joint" type="hinge" axis="0 1 0" damping="0.0005"/>
        <inertial pos="0 0 0" mass="0.03" diaginertia="1.2e-5 2.0e-5 1.2e-5"/>
        <geom name="{prefix}_{side}_wheel_col" type="ellipsoid"
              size="{WHEEL_RADIUS:.5f} {WHEEL_HALF_WIDTH:.5f} {WHEEL_RADIUS:.5f}"
              rgba="0 0 0 0" friction="0.8 0.005 0.001" solref="0.008 1.0"/>
        <!-- as on the real bots: dark grey treaded rubber tyre around a white rim -->
        <geom name="{prefix}_{side}_wheelvis" type="cylinder" euler="90 0 0"
              size="{WHEEL_RADIUS + 0.0007:.4f} {WHEEL_HALF_WIDTH + 0.0006:.4f}"
              contype="0" conaffinity="0" material="tyre_mat" rgba="0.24 0.24 0.25 1"/>
        <geom name="{prefix}_{side}_wheelrim" type="cylinder" euler="90 0 0"
              size="{0.70 * WHEEL_RADIUS:.4f} {WHEEL_HALF_WIDTH + 0.0012:.4f}"
              contype="0" conaffinity="0" material="bot_mat" rgba="0.90 0.90 0.88 1"/>
        <geom name="{prefix}_{side}_wheelhub" type="cylinder" euler="90 0 0"
              size="{0.22 * WHEEL_RADIUS:.4f} {WHEEL_HALF_WIDTH + 0.0018:.4f}"
              contype="0" conaffinity="0" material="bot_mat" rgba="0.78 0.78 0.76 1"/>
      </body>"""

    return f"""
    <body name="{prefix}_chassis" pos="{x:.4f} {y:.4f} 0.0005" euler="0 0 {yaw_deg:.2f}">
      <freejoint name="{prefix}_root"/>
      <!-- mass, centre of mass and inertia are set per episode by the env -->
      <inertial pos="0.01 0 0.040" mass="0.85" diaginertia="0.0022 0.0026 0.0032"/>
      {''.join(parts)}
      <!-- ball casters (slight clearance so the drive wheels carry the load) -->
      <!-- soft layered contact shadow beneath the chassis (below the white line at z=0.0004) -->
      <geom name="{prefix}_contact_shadow_outer" type="cylinder" pos="0.0 0 0.00015" size="0.105 0.00015"
            contype="0" conaffinity="0" rgba="0 0 0 0.18" castshadow="false"/>
      <geom name="{prefix}_contact_shadow_inner" type="cylinder" pos="0.0 0 0.00025" size="0.072 0.00015"
            contype="0" conaffinity="0" rgba="0 0 0 0.24" castshadow="false"/>
      <geom name="{prefix}_front_caster" type="sphere" pos="0.050 0 0.0088" size="0.008"
            rgba="0 0 0 0" friction="0.01 0.001 0.001" solref="0.01 1.0"/>
      <geom name="{prefix}_rear_caster" type="sphere" pos="-0.070 0 0.0088" size="0.008"
            rgba="0 0 0 0" friction="0.01 0.001 0.001" solref="0.01 1.0"/>
      <!-- wide pinhole camera; the env warps its image into the real fisheye. Pose set per episode. -->
      <camera name="{prefix}_cam" pos="{cx} {cy} {cz}" fovy="{camera_fovy:.3f}" xyaxes="0 -1 0 0.122 0 0.993"/>
      {wheel("left", WHEEL_Y)}
      {wheel("right", -WHEEL_Y)}
    </body>"""


def _shoe_xml(p: str, s: int, x_pos: float) -> str:
    """Rounded sneaker (ellipsoid upper + thin rounded sole) instead of a flat box."""
    y = 0.1 * s
    return (
        _visual(f"{p}_shoes_{s}", "ellipsoid", "0.135 0.052 0.036", pos=f"{x_pos:.3f} {y:.2f} 0.042",
                extra='material="fabric_mat"')
        + _visual(f"{p}_shoes_sole_{s}", "ellipsoid", "0.142 0.055 0.014", pos=f"{x_pos:.3f} {y:.2f} 0.014",
                  extra='material="furniture_mat"')
    )


def _person_xml(i: int, standing: bool) -> str:
    """A spectator facing +X (towards the arena when placed). Geom names encode the colour group."""
    p = f"person{i}"
    g = []
    if standing:
        for s in (1, -1):
            g.append(_visual(f"{p}_pants_leg{s}", "capsule", "0.065", extra=f'fromto="0 {0.1 * s} 0.12 0 {0.1 * s} 0.86" material="fabric_mat"'))
            g.append(_shoe_xml(p, s, 0.05))
            g.append(_visual(f"{p}_shirt_arm{s}", "capsule", "0.045", extra=f'fromto="0 {0.25 * s} 1.42 0.04 {0.27 * s} 0.88" material="fabric_mat"'))
        g.append(_visual(f"{p}_shirt_torso", "box", "0.12 0.19 0.30", pos="0 0 1.18", extra='material="fabric_mat"'))
        g.append(_visual(f"{p}_skin_head", "sphere", "0.10", pos="0.01 0 1.62"))
    else:
        g.append(_visual(f"{p}_chair_seat", "box", "0.23 0.23 0.035", pos="-0.02 0 0.46", extra='material="furniture_mat"'))
        g.append(_visual(f"{p}_chair_back", "box", "0.03 0.21 0.24", pos="-0.25 0 0.78", extra='material="furniture_mat"'))
        g.append(_visual(f"{p}_chair_post", "cylinder", "0.025 0.20", pos="-0.02 0 0.22", extra='material="furniture_mat"'))
        g.append(_visual(f"{p}_chair_base", "box", "0.28 0.03 0.015", pos="-0.02 0 0.04", extra='material="furniture_mat"'))
        for s in (1, -1):
            g.append(_visual(f"{p}_pants_thigh{s}", "capsule", "0.075", extra=f'fromto="-0.05 {0.1 * s} 0.56 0.36 {0.1 * s} 0.56" material="fabric_mat"'))
            g.append(_visual(f"{p}_pants_shin{s}", "capsule", "0.06", extra=f'fromto="0.40 {0.1 * s} 0.52 0.46 {0.1 * s} 0.12" material="fabric_mat"'))
            g.append(_shoe_xml(p, s, 0.52))
            g.append(_visual(f"{p}_shirt_arm{s}", "capsule", "0.045", extra=f'fromto="-0.08 {0.23 * s} 0.98 0.22 {0.17 * s} 0.66" material="fabric_mat"'))
        g.append(_visual(f"{p}_shirt_torso", "box", "0.12 0.18 0.28", pos="-0.10 0 0.86", extra='euler="0 -8 0" material="fabric_mat"'))
        g.append(_visual(f"{p}_skin_head", "sphere", "0.10", pos="-0.10 0 1.26"))
    return f"""
    <body name="{p}" mocap="true" pos="{HIDDEN_POS[0] + i} {HIDDEN_POS[1]} 0">
      {''.join(g)}
    </body>"""


def _room_xml(layout: RoomLayout) -> str:
    """Lab room around the arena (``sumosim.room``), in its own mocap frame so the env can turn and
    shift it: walls, ceiling, the south wall with its windows, exterior blinds and curtains, the
    boxes of the layout, and the sun and daylight that come in through the windows."""
    g = []
    x0, x1, y0, y1, h = layout.x_min, layout.x_max, layout.y_min, layout.y_max, layout.height
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    wall = " ".join(f"{v:.3f}" for v in layout.wall_rgba)
    t = 0.05                                           # half thickness; the inner faces are the room's edges
    # rotate the three solid walls so local +Z faces inward (maps the baked noise + spotlight-wash PNGs cleanly)
    g.append(_visual("room_wall_nx", "box", f"{h / 2} {hy + 2 * t} {t}", pos=f"{x0 - t} {cy} {h / 2}", rgba=wall, extra='euler="0 90 0" material="wall_nx_mat"'))
    g.append(_visual("room_wall_py", "box", f"{hx} {h / 2} {t}", pos=f"{cx} {y1 + t} {h / 2}", rgba=wall, extra='euler="90 0 0" material="wall_py_mat"'))
    g.append(_visual("room_wall_ny", "box", f"{hx} {h / 2} {t}", pos=f"{cx} {y0 - t} {h / 2}", rgba=wall, extra='euler="90 0 0" material="wall_ny_mat"'))
    # south wall (+X) around the window openings (keep axis-aligned box sizes for window-area tests);
    # narrow interior mullions/transoms are dark navy-blue frames, and the radiator apron strip
    # directly beneath the windows is dark charcoal (not white) as in the real lab
    wlo, whi = layout.window_span()
    wz_min = min((w.z0 for w in layout.windows), default=0.0)
    wz_max = max((w.z1 for w in layout.windows), default=h)
    frame_rgba = "0.09 0.14 0.24 1"
    apron_rgba = "0.09 0.09 0.10 1"
    for k, (wy0, wy1, wz0, wz1) in enumerate(layout.south_wall(overhang=2 * t)):
        in_band = wy0 >= wlo - 0.02 and wy1 <= whi + 0.02
        is_mullion = (wy1 - wy0) <= 0.10 and in_band and wz0 >= wz_min - 0.02 and wz1 <= wz_max + 0.02
        is_transom = (wz1 - wz0) <= 0.10 and in_band and wz0 > wz_min + 0.05 and wz1 < wz_max - 0.05
        is_apron = in_band and wz1 <= wz_min + 0.02 and any(
            min(wy1, w.y + w.half_width) - max(wy0, w.y - w.half_width) > 0.01 for w in layout.windows
        )
        # Split full-height thin mullions inside the window band into dark apron / dark-blue frame / white top
        if (wy1 - wy0) <= 0.10 and in_band and (wz0 < wz_min - 0.02 or wz1 > wz_max + 0.02):
            segs = []
            if wz0 < wz_min:
                segs.append((wz0, min(wz1, wz_min), "apron"))
            a_f, b_f = max(wz0, wz_min), min(wz1, wz_max)
            if b_f - a_f > 1e-4:
                segs.append((a_f, b_f, "frame"))
            if wz1 > wz_max:
                segs.append((max(wz0, wz_max), wz1, "wall"))
            for si, (za, zb, kind_s) in enumerate(segs):
                gname = f"room_wall_px{k}_{si}" if kind_s == "wall" else f"room_wall_px_frame{k}_{si}"
                col = frame_rgba if kind_s == "frame" else (apron_rgba if kind_s == "apron" else wall)
                mat = "wall_cube_mat" if kind_s == "wall" else "furniture_mat"
                g.append(_visual(gname, "box", f"{t} {(wy1 - wy0) / 2:.4f} {(zb - za) / 2:.4f}",
                                 pos=f"{x1 + t} {(wy0 + wy1) / 2:.4f} {(za + zb) / 2:.4f}", rgba=col, extra=f'material="{mat}"'))
        elif is_mullion or is_transom:
            g.append(_visual(f"room_wall_px_frame{k}", "box", f"{t} {(wy1 - wy0) / 2:.4f} {(wz1 - wz0) / 2:.4f}",
                             pos=f"{x1 + t} {(wy0 + wy1) / 2:.4f} {(wz0 + wz1) / 2:.4f}", rgba=frame_rgba, extra='material="furniture_mat"'))
        elif is_apron:
            g.append(_visual(f"room_wall_px_frame_apron{k}", "box", f"{t} {(wy1 - wy0) / 2:.4f} {(wz1 - wz0) / 2:.4f}",
                             pos=f"{x1 + t} {(wy0 + wy1) / 2:.4f} {(wz0 + wz1) / 2:.4f}", rgba=apron_rgba, extra='material="furniture_mat"'))
        else:
            g.append(_visual(f"room_wall_px{k}", "box", f"{t} {(wy1 - wy0) / 2:.4f} {(wz1 - wz0) / 2:.4f}",
                             pos=f"{x1 + t} {(wy0 + wy1) / 2:.4f} {(wz0 + wz1) / 2:.4f}", rgba=wall, extra='material="wall_cube_mat"'))
    # dark baseboard and horizontal white power/cable duct (Brüstungskanal) along the solid walls
    for tag, sx, sy, px, py in (
        ("nx", 0.012, hy, x0 + 0.012, cy),
        ("py", hx, 0.012, cx, y1 - 0.012),
        ("ny", hx, 0.012, cx, y0 + 0.012),
    ):
        g.append(_visual(f"room_base_{tag}", "box", f"{sx:.4f} {sy:.4f} 0.04", pos=f"{px:.4f} {py:.4f} 0.04",
                         rgba="0.16 0.16 0.17 1", extra='material="furniture_mat"'))
        if h > 1.2:
            g.append(_visual(f"room_duct_{tag}", "box", f"{sx + 0.018 if sx < 0.05 else sx:.4f} {sy + 0.018 if sy < 0.05 else sy:.4f} 0.065",
                             pos=f"{px:.4f} {py:.4f} 0.96", rgba="0.86 0.86 0.84 1", extra='material="furniture_mat"'))
            g.append(_visual(f"room_duct_sh_{tag}", "box", f"{sx + 0.015 if sx < 0.05 else sx:.4f} {sy + 0.015 if sy < 0.05 else sy:.4f} 0.008",
                             pos=f"{px:.4f} {py:.4f} 0.888", rgba="0.28 0.29 0.31 1"))
    # ceiling over exactly the room: it keeps the sun out where the rays would pass above the walls
    g.append(f'<geom name="room_ceiling" type="box" size="{hx + 2 * t} {hy + 2 * t} 0.02" pos="{cx} {cy} {h + 0.02}" '
             f'material="ceiling_mat" contype="0" conaffinity="0"/>')
    # windows: the view outside (sky by day, dark at night) is a glowing pane behind the opening that
    # casts no shadow, so the sun shines through; in front of it the slats of the exterior blinds
    # (lowered per window by the env); inside, the curtains (the env sets how far each is drawn)
    for j, w in enumerate(layout.windows):
        zc, zh = (w.z0 + w.z1) / 2, (w.z1 - w.z0) / 2
        slat_h = (w.z1 - w.z0) / N_SLATS
        # thin dark navy-blue outer perimeter sash/frame overlapping outside the opening (keeps mullions at 6 cm)
        fb = 0.018
        g.append(_visual(f"room_wframe{j}_bot", "box", f"0.012 {w.half_width + 2 * fb:.4f} {fb:.4f}",
                         pos=f"{x1 - 0.002} {w.y} {w.z0 - fb:.4f}", rgba=frame_rgba, extra='material="furniture_mat"'))
        g.append(_visual(f"room_wframe{j}_top", "box", f"0.012 {w.half_width + 2 * fb:.4f} {fb:.4f}",
                         pos=f"{x1 - 0.002} {w.y} {w.z1 + fb:.4f}", rgba=frame_rgba, extra='material="furniture_mat"'))
        g.append(_visual(f"room_wframe{j}_l", "box", f"0.012 {fb:.4f} {zh + 2 * fb:.4f}",
                         pos=f"{x1 - 0.002} {w.y - w.half_width - fb:.4f} {zc:.4f}", rgba=frame_rgba, extra='material="furniture_mat"'))
        g.append(_visual(f"room_wframe{j}_r", "box", f"0.012 {fb:.4f} {zh + 2 * fb:.4f}",
                         pos=f"{x1 - 0.002} {w.y + w.half_width + fb:.4f} {zc:.4f}", rgba=frame_rgba, extra='material="furniture_mat"'))
        g.append(f'<geom name="room_window{j}" type="box" size="0.01 {w.half_width + 0.05} {zh + 0.05}" '
                 f'pos="{x1 + 2 * t + 0.1} {w.y} {zc}" material="window_mat" rgba="0.05 0.06 0.09 1" '
                 f'contype="0" conaffinity="0" castshadow="false"/>')
        for n in range(N_SLATS):
            g.append(_visual(f"room_slat{j}_{n}", "box", f"0.012 {w.half_width} {0.42 * slat_h:.4f}",
                             pos=f"{x1 + 2 * t + 0.04} {w.y} {w.z1 - (n + 0.5) * slat_h:.4f}", rgba="0.34 0.37 0.42 1",
                             extra='material="furniture_mat"'))
    for k, c in enumerate(layout.curtains):
        g.append(_visual(f"room_curtain{k}", "box", f"0.05 {c.half_width} {(c.top - 0.02) / 2:.3f}",
                         pos=f"{x1 - 0.3} {c.y} {(c.top + 0.02) / 2:.3f}", rgba="0.12 0.17 0.40 1",
                         extra='material="fabric_mat"'))
    # everything else in the room
    for i, b in enumerate(layout.boxes):
        name = geom_name(i, b)
        size = " ".join(f"{v:.4f}" for v in b.size)
        pos = " ".join(f"{v:.4f}" for v in b.pos)
        if b.kind == "lamp":
            g.append(f'<geom name="{name}" type="box" size="{size}" pos="{pos}" euler="0 0 {b.yaw_deg}" '
                     f'material="lamp_mat" rgba="1 1 1 1" contype="0" conaffinity="0" castshadow="false"/>')
        else:
            g.append(_visual(name, "box", size, pos=pos, rgba=" ".join(f"{v:.3f}" for v in b.rgba),
                             extra=f'euler="0 0 {b.yaw_deg}" material="furniture_mat"'))
            if b.name.startswith("radiator") and b.size[1] > 0.3:
                n_ribs = max(6, int(round(b.size[1] / 0.08)))
                rx = b.pos[0] - b.size[0] - 0.004
                for ri in range(n_ribs):
                    ry = b.pos[1] - b.size[1] + 0.06 + (2 * b.size[1] - 0.12) * ri / max(1, n_ribs - 1)
                    g.append(_visual(f"{name}_rib{ri}", "box", f"0.004 0.009 {b.size[2] - 0.025:.4f}",
                                     pos=f"{rx:.4f} {ry:.4f} {b.pos[2]:.4f}", rgba="0.24 0.25 0.27 1"))
    # broad overhead positional ceiling lights: light all four walls evenly with natural vertical
    # falloff and cast broad, soft satin-floor specular reflections beneath the lamp rows (no shadows)
    lz = h - 0.25
    ax, ay = layout.arena
    for idx, (lx, ly) in enumerate((
        (max(x0 + 1.0, ax - 0.6), ay + 0.6),
        (min(x1 - 1.2, ax + 2.4), min(y1 - 1.5, ay + 4.0)),
        (min(x1 - 1.2, ax + 2.6), max(y0 + 1.2, ay - 1.4)),
        (max(x0 + 1.2, ax + 0.8), min(y1 - 1.2, ay + 7.4)),
    )):
        g.append(f'<light name="room_lamp_light{idx}" type="spot" pos="{lx:.2f} {ly:.2f} {lz:.2f}" dir="0 0 -1" '
                 f'cutoff="105" exponent="1.0" attenuation="1 0.015 0.002" '
                 f'diffuse="0.12 0.12 0.12" specular="0.52 0.52 0.50" castshadow="false"/>')
    # sunlight through the windows (casts shadows) and diffuse daylight from the window side; both
    # off at night, directions and colours set per episode by the env
    g.append('<light name="sun" type="directional" pos="15 0 6" dir="-0.9 0 -0.4" diffuse="1 0.93 0.82" '
             'specular="0.3 0.3 0.3" castshadow="true" active="false"/>')
    g.append('<light name="daylight" type="directional" pos="0 0 3" dir="-0.85 0 -0.5" diffuse="0.15 0.16 0.18" '
             'specular="0 0 0" castshadow="false" active="false"/>')
    return f"""
    <body name="room" mocap="true" pos="0 0 0">
      {''.join(g)}
    </body>"""


def build_sumo_mjcf(
    stl_path: str | Path = DEFAULT_STL_PATH,
    ramp_stl_path: str | Path | None = DEFAULT_RAMP_STL_PATH,
    ring_radius: float = RING_RADIUS,
    line_width: float = RING_LINE_WIDTH,
    camera_fovy: float = 120.0,
    offscreen: tuple[int, int] = (800, 600),
    cast_shadows: bool = False,
    opponent_looks: tuple[str, ...] = ("jetbot", "ram", "shell", "lowbot"),
    room_layout: RoomLayout | None = None,
) -> str:
    """Build the MuJoCo XML string for our JetBot (with ram) against one opponent in the lab arena.

    Args:
        stl_path: JetBot_Nano.stl (visual of the JetBot).
        ramp_stl_path: front ram STL, or None to build the bots without it.
        ring_radius: outer radius of the white line in meters.
        line_width: width of the white line in meters.
        camera_fovy: vertical field of view of the bots' pinhole cameras (wide enough for the
            fisheye warp, see ``sumosim.fisheye``).
        offscreen: maximum offscreen render size (width, height).
        cast_shadows: let the main ceiling light cast shadows (slower).
        opponent_looks: geom groups built into the opponent (see ``OPPONENT_LOOKS``).
        room_layout: the lab room (``sumosim.room``); default ``load_layout()``.
    """
    chassis_stl, top_stl = split_jetbot_stl(stl_path)
    tex = ensure_textures()
    ramp_abs = str(Path(ramp_stl_path).resolve()) if ramp_stl_path is not None else None
    if ramp_abs is None:
        opponent_looks = tuple(look for look in opponent_looks if look != "ram")
    ring_v, ring_f = annulus_mesh(ring_radius - line_width, ring_radius)
    shadow = "true" if cast_shadows else "false"

    layout = room_layout if room_layout is not None else load_layout()
    decor = [_room_xml(layout)]
    # red tape crosses on the arena floor (placed by the env relative to the arena, see RoomLayout.crosses)
    for i, (_, _, _, half) in enumerate(layout.crosses_in_arena()):
        decor.append(f'<body name="cross{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 10 + 0.3 * i} 0">'
                     + _visual(f"cross{i}_a", "box", f"{half} 0.009 0.0003", pos="0 0 0.0004", rgba=CROSS_RGBA)
                     + _visual(f"cross{i}_b", "box", f"0.009 {half} 0.0003", pos="0 0 0.0004", rgba=CROSS_RGBA)
                     + "</body>")
    for i in range(N_SEATED):
        decor.append(_person_xml(i, standing=False))
    for i in range(N_STANDING):
        decor.append(_person_xml(N_SEATED + i, standing=True))
    for i in range(N_CABLES):
        segs = []
        pts = CABLE_POINTS
        for j in range(3):
            (x0, y0), (x1, y1) = pts[j], pts[j + 1]
            segs.append(_visual(f"cable{i}_{j}", "capsule", "0.004", rgba="0.92 0.92 0.92 1",
                                extra=f'fromto="{x0} {y0} 0.004 {x1} {y1} 0.004"'))
        decor.append(f'<body name="cable{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 3 + i} 0">{"".join(segs)}</body>')
    for i in range(N_TAPES):
        decor.append(f'<body name="tape{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 6 + i} 0">'
                     + _visual(f"tape{i}_strip", "box", f"{TAPE_HALF_LENGTH} 0.012 0.0003", pos="0 0 0.0003", rgba="0.93 0.93 0.93 1",
                               extra='material="line_mat"') + "</body>")
    for i in range(N_MARKS):     # shape, size and place are set per episode by the env
        segs = "".join(_visual(f"mark{i}_{j}", "box", "0.05 0.01 0.0003", pos=f"0 {0.05 * j:.2f} 0.0004",
                               rgba="0.93 0.93 0.93 0", extra='material="line_mat"') for j in range(MARK_SEGMENTS))
        decor.append(f'<body name="mark{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 16 + i} 0">{segs}</body>')
    decor.append(f'<body name="ring2" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 14} 0">'
                 '<geom name="ring2_line" type="mesh" mesh="arena_line" pos="0 0 0.0004" material="line_mat" '
                 'rgba="0.93 0.93 0.93 1" contype="0" conaffinity="0"/></body>')

    ox, oy = offscreen
    return f"""<mujoco model="jetbot_sumo_lab">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal" iterations="40"/>
  <statistic extent="2" center="0 0 0.3"/>

  <visual>
    <global offwidth="{ox}" offheight="{oy}"/>
    <map znear="0.004" zfar="25" shadowclip="4.5"/>
    <quality shadowsize="2048"/>
    <headlight diffuse="0.20 0.20 0.20" ambient="0.27 0.27 0.27" specular="0.05 0.05 0.05"/>
  </visual>

  <asset>
    <mesh name="jetbot_chassis" file="{chassis_stl}" scale="0.001 0.001 0.001"/>
    <mesh name="jetbot_top" file="{top_stl}" scale="0.001 0.001 0.001"/>
    {f'<mesh name="ram_mesh" file="{ramp_abs}" scale="0.001 0.001 0.001"/>' if ramp_abs else ''}
    <mesh name="arena_line" vertex="{ring_v}" face="{ring_f}"/>
    <!-- seamless procedural multi-scale noise textures (cached in MESH_CACHE);
         2d + texuniform="true" tiles isotropically on Z-facing quads/planes;
         cube + texuniform="false" maps cleanly onto all 6 faces of arbitrary boxes without starburst -->
    <texture name="floor_tex" type="2d" file="{tex['floor']}"/>
    <texture name="wall_nx_tex" type="2d" file="{tex['wall_nx']}"/>
    <texture name="wall_py_tex" type="2d" file="{tex['wall_py']}"/>
    <texture name="wall_ny_tex" type="2d" file="{tex['wall_ny']}"/>
    <texture name="wall_tex_cube" type="cube" file="{tex['wall']}"/>
    <texture name="ceiling_tex" type="2d" file="{tex['ceiling']}"/>
    <texture name="surface_tex" type="cube" file="{tex['surface']}"/>
    <texture name="fabric_tex" type="cube" file="{tex['fabric']}"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="0.55 0.55" texuniform="true"
              reflectance="0.0" specular="0.45" shininess="0.10"/>
    <material name="wall_nx_mat" texture="wall_nx_tex" texrepeat="1 1" texuniform="false"
              specular="0.04" shininess="0.08"/>
    <material name="wall_py_mat" texture="wall_py_tex" texrepeat="1 1" texuniform="false"
              specular="0.04" shininess="0.08"/>
    <material name="wall_ny_mat" texture="wall_ny_tex" texrepeat="1 1" texuniform="false"
              specular="0.04" shininess="0.08"/>
    <material name="wall_cube_mat" texture="wall_tex_cube" texrepeat="1 1" texuniform="false"
              specular="0.04" shininess="0.08"/>
    <material name="ceiling_mat" texture="ceiling_tex" texrepeat="0.45 0.45" texuniform="true"
              rgba="0.80 0.82 0.78 1" specular="0" emission="0.29"/>
    <material name="furniture_mat" texture="surface_tex" texrepeat="1 1" texuniform="false"
              specular="0.08" shininess="0.12"/>
    <material name="fabric_mat" texture="fabric_tex" texrepeat="1 1" texuniform="false"
              specular="0.03" shininess="0.04"/>
    <material name="line_mat" rgba="0.95 0.95 0.95 1" specular="0.3" shininess="0.5" emission="0.6"/>
    <material name="lamp_mat" rgba="1 1 1 1" emission="1"/>
    <material name="window_mat" rgba="1 1 1 1" emission="0"/>
    <material name="bot_mat" specular="0.35" shininess="0.4"/>
    <material name="tyre_mat" specular="0.05" shininess="0.1"/>
    <material name="ram_mat" specular="0.25" shininess="0.3"/>
  </asset>

  <worldbody>
    <light name="ceiling_main" type="directional" pos="0 0 3" dir="0 0 -1"
           diffuse="0.34 0.34 0.34" specular="0.18 0.18 0.18" castshadow="{shadow}"/>

    <!-- satin-glossy lab floor; the only reflective geom (MuJoCo renders one) -->
    <geom name="floor" type="plane" size="12 12 0.1" material="floor_mat" rgba="0.60 0.60 0.60 1"
          friction="0.8 0.01 0.005"/>

    <!-- the arena: white line, outer edge at ring_radius -->
    <geom name="arena_line" type="mesh" mesh="arena_line" pos="0 0 0.0004" material="line_mat"
          rgba="0.93 0.93 0.93 1" contype="0" conaffinity="0"/>
    {''.join(decor)}

    <!-- spectator cameras -->
    <camera name="broadcast" pos="0.0 -2.0 1.45" xyaxes="1 0 0 0 0.6 0.8" fovy="45"/>
    <camera name="top_down" pos="0.0 0.0 2.4" xyaxes="1 0 0 0 1 0" fovy="45"/>
    {_bot_xml("bot_a", -0.30, 0.0, 0.0, ("jetbot", "ram"), ramp_abs is not None, camera_fovy)}
    {_bot_xml("bot_b", 0.30, 0.0, 180.0, opponent_looks, ramp_abs is not None, camera_fovy)}
  </worldbody>

  <actuator>
    <!-- DC motor at the wheel: torque = gain * ctrl - damping * speed, ctrl = duty * battery / 12 V.
         Gains and damping are set per episode by the env from sumosim.realism. -->
    <general name="bot_a_left_act"  joint="bot_a_left_wheel_joint"  gainprm="0.5" biastype="affine" biasprm="0 0 -0.016" ctrlrange="-1.2 1.2" ctrllimited="true"/>
    <general name="bot_a_right_act" joint="bot_a_right_wheel_joint" gainprm="0.5" biastype="affine" biasprm="0 0 -0.016" ctrlrange="-1.2 1.2" ctrllimited="true"/>
    <general name="bot_b_left_act"  joint="bot_b_left_wheel_joint"  gainprm="0.5" biastype="affine" biasprm="0 0 -0.016" ctrlrange="-1.2 1.2" ctrllimited="true"/>
    <general name="bot_b_right_act" joint="bot_b_right_wheel_joint" gainprm="0.5" biastype="affine" biasprm="0 0 -0.016" ctrlrange="-1.2 1.2" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
