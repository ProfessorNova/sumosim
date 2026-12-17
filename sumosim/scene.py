"""MuJoCo MJCF scene builder: the real arena (white line on a flat, glossy lab floor) in a lab room.

Everything that is randomised per episode (room pose, people, cables, floor markings, opponent
body type, colours, masses, motors, camera pose) is built once here and changed at reset time by
``sumosim.env`` through mocap poses and model parameters, so no recompilation is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sumosim.realism import ARENA_RADIUS, CAMERA_POS, LINE_WIDTH

DEFAULT_STL_PATH = Path(__file__).resolve().parent.parent / "assets" / "JetBot_Nano.stl"
DEFAULT_RAMP_STL_PATH = Path(__file__).resolve().parent.parent / "assets" / "jetbot_gruppe_c-Body.stl"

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
N_CROSSES = 2

# Opponent body types and the geom groups each one shows
OPPONENT_LOOKS = {
    "jetbot_ram": ("jetbot", "ram"),
    "jetbot": ("jetbot",),
    "shell": ("shell",),
    "lowbot": ("lowbot",),
}

HIDDEN_POS = (80.0, 80.0, 0.0)      # where unused decor is parked (beyond the far clip plane)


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


def _bot_xml(prefix: str, x: float, y: float, yaw_deg: float, looks: tuple[str, ...], ramp: bool,
             camera_fovy: float) -> str:
    """One JetBot-sized robot. ``looks`` are the body types built into it (the env hides all but one)."""
    parts = []
    if "jetbot" in looks:
        parts.append(f"""
      <!-- JetBot: real STL as the visual, boxes for collision -->
      <geom name="{prefix}_jetbot_mesh" type="mesh" mesh="jetbot_mesh" euler="0 0 180"
            contype="0" conaffinity="0" material="bot_mat" rgba="0.36 0.72 0.24 1"/>
      <geom name="{prefix}_jetbot_board" type="box" pos="-0.010 0 0.112" size="0.045 0.040 0.010"
            contype="0" conaffinity="0" material="bot_mat" rgba="0.08 0.08 0.09 1"/>
      <geom name="{prefix}_jetbot_body" type="box" pos="-0.008 0 0.046" size="0.064 0.048 0.033"
            rgba="0 0 0 0" friction="0.4 0.01 0.005" solref="0.012 1.0"/>
      <geom name="{prefix}_jetbot_upper" type="box" pos="-0.008 0 0.095" size="0.054 0.040 0.022"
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
            material="bot_mat" rgba="0.18 0.18 0.19 1" friction="0.3 0.005 0.002" solref="0.010 1.0"/>""")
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
        <geom name="{prefix}_{side}_wheelvis" type="cylinder" euler="90 0 0"
              size="{WHEEL_RADIUS + 0.0007:.4f} {WHEEL_HALF_WIDTH + 0.0006:.4f}"
              contype="0" conaffinity="0" material="bot_mat" rgba="0.92 0.92 0.92 1"/>
      </body>"""

    return f"""
    <body name="{prefix}_chassis" pos="{x:.4f} {y:.4f} 0.0005" euler="0 0 {yaw_deg:.2f}">
      <freejoint name="{prefix}_root"/>
      <!-- mass, centre of mass and inertia are set per episode by the env -->
      <inertial pos="0.01 0 0.040" mass="0.85" diaginertia="0.0022 0.0026 0.0032"/>
      {''.join(parts)}
      <!-- ball casters (slight clearance so the drive wheels carry the load) -->
      <geom name="{prefix}_front_caster" type="sphere" pos="0.050 0 0.0088" size="0.008"
            rgba="0 0 0 0" friction="0.01 0.001 0.001" solref="0.01 1.0"/>
      <geom name="{prefix}_rear_caster" type="sphere" pos="-0.070 0 0.0088" size="0.008"
            rgba="0 0 0 0" friction="0.01 0.001 0.001" solref="0.01 1.0"/>
      <!-- wide pinhole camera; the env warps its image into the real fisheye. Pose set per episode. -->
      <camera name="{prefix}_cam" pos="{cx} {cy} {cz}" fovy="{camera_fovy:.3f}" xyaxes="0 -1 0 0.122 0 0.993"/>
      {wheel("left", WHEEL_Y)}
      {wheel("right", -WHEEL_Y)}
    </body>"""


def _person_xml(i: int, standing: bool) -> str:
    """A spectator facing +X (towards the arena when placed). Geom names encode the colour group."""
    p = f"person{i}"
    g = []
    if standing:
        for s in (1, -1):
            g.append(_visual(f"{p}_pants_leg{s}", "capsule", "0.065", extra=f'fromto="0 {0.1 * s} 0.12 0 {0.1 * s} 0.86"'))
            g.append(_visual(f"{p}_shoes_{s}", "box", "0.14 0.055 0.045", pos=f"0.05 {0.1 * s} 0.045"))
            g.append(_visual(f"{p}_shirt_arm{s}", "capsule", "0.045", extra=f'fromto="0 {0.25 * s} 1.42 0.04 {0.27 * s} 0.88"'))
        g.append(_visual(f"{p}_shirt_torso", "box", "0.12 0.19 0.30", pos="0 0 1.18"))
        g.append(_visual(f"{p}_skin_head", "sphere", "0.10", pos="0.01 0 1.62"))
    else:
        g.append(_visual(f"{p}_chair_seat", "box", "0.23 0.23 0.035", pos="-0.02 0 0.46"))
        g.append(_visual(f"{p}_chair_back", "box", "0.03 0.21 0.24", pos="-0.25 0 0.78"))
        g.append(_visual(f"{p}_chair_post", "cylinder", "0.025 0.20", pos="-0.02 0 0.22"))
        g.append(_visual(f"{p}_chair_base", "box", "0.28 0.03 0.015", pos="-0.02 0 0.04"))
        for s in (1, -1):
            g.append(_visual(f"{p}_pants_thigh{s}", "capsule", "0.075", extra=f'fromto="-0.05 {0.1 * s} 0.56 0.36 {0.1 * s} 0.56"'))
            g.append(_visual(f"{p}_pants_shin{s}", "capsule", "0.06", extra=f'fromto="0.40 {0.1 * s} 0.52 0.46 {0.1 * s} 0.12"'))
            g.append(_visual(f"{p}_shoes_{s}", "box", "0.14 0.055 0.045", pos=f"0.52 {0.1 * s} 0.045"))
            g.append(_visual(f"{p}_shirt_arm{s}", "capsule", "0.045", extra=f'fromto="-0.08 {0.23 * s} 0.98 0.22 {0.17 * s} 0.66"'))
        g.append(_visual(f"{p}_shirt_torso", "box", "0.12 0.18 0.28", pos="-0.10 0 0.86", extra='euler="0 -8 0"'))
        g.append(_visual(f"{p}_skin_head", "sphere", "0.10", pos="-0.10 0 1.26"))
    return f"""
    <body name="{p}" mocap="true" pos="{HIDDEN_POS[0] + i} {HIDDEN_POS[1]} 0">
      {''.join(g)}
    </body>"""


def _room_xml() -> str:
    """Lab room around the arena, in its own mocap frame so the env can turn and shift it."""
    g = []
    lx, ly, h = 5.0, 7.0, 3.0
    wall = "0.62 0.60 0.59 1"
    g.append(_visual("room_wall_px", "box", f"0.05 {ly} {h / 2}", pos=f"{lx} 0 {h / 2}", rgba=wall))
    g.append(_visual("room_wall_nx", "box", f"0.05 {ly} {h / 2}", pos=f"{-lx} 0 {h / 2}", rgba=wall))
    g.append(_visual("room_wall_py", "box", f"{lx} 0.05 {h / 2}", pos=f"0 {ly} {h / 2}", rgba=wall))
    g.append(_visual("room_wall_ny", "box", f"{lx} 0.05 {h / 2}", pos=f"0 {-ly} {h / 2}", rgba=wall))
    # rows of fluorescent light strips
    k = 0
    for x in np.arange(-3.6, 3.61, 1.8):
        for y in np.arange(-6.0, 6.01, 2.0):
            g.append(f'<geom name="room_lamp{k}" type="box" size="0.07 0.62 0.015" pos="{x:.2f} {y:.2f} {h - 0.03}" '
                     f'material="lamp_mat" rgba="1 1 1 1" contype="0" conaffinity="0"/>')
            k += 1
    # windows with blue curtains on the +X wall
    for j, y in enumerate((-4.5, -1.5, 1.5, 4.5)):
        g.append(f'<geom name="room_window{j}" type="box" size="0.02 0.75 0.85" pos="{lx - 0.06} {y} 1.65" '
                 f'material="window_mat" rgba="0.85 0.85 0.88 1" contype="0" conaffinity="0"/>')
        for s in (-1, 1):
            g.append(_visual(f"room_curtain{j}_{s}", "box", "0.04 0.18 1.15", pos=f"{lx - 0.12} {y + s * 0.85} 1.45",
                             rgba="0.14 0.20 0.42 1"))
    # cabinets / racks along the walls
    for j, (x, y, sx, sy) in enumerate([(-4.65, -3.0, 0.3, 0.45), (-4.65, -1.9, 0.3, 0.45), (-4.65, 2.5, 0.3, 0.6),
                                         (-1.5, -6.65, 0.45, 0.3), (2.2, -6.65, 0.6, 0.3), (3.4, 6.65, 0.5, 0.3)]):
        g.append(_visual(f"room_cabinet{j}", "box", f"{sx} {sy} 0.95", pos=f"{x} {y} 0.95", rgba="0.82 0.82 0.80 1"))
    # workbenches with equipment (geoms placed directly in the room frame)
    for j, (x, y, yaw) in enumerate([(-4.2, 0.6, 90), (4.2, -2.8, 90), (0.5, 6.3, 0), (-2.5, 6.3, 0), (0.8, -6.2, 0)]):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))

        def at(px: float, py: float, pz: float) -> str:
            return f"{x + c * px - s * py:.3f} {y + s * px + c * py:.3f} {pz:.3f}"

        e = f'euler="0 0 {yaw}"'
        g.append(_visual(f"room_bench{j}_top", "box", "0.80 0.40 0.02", pos=at(0, 0, 0.75), rgba="0.30 0.30 0.32 1", extra=e))
        for n, lxx in enumerate((-0.74, 0.74)):
            g.append(_visual(f"room_bench{j}_leg{n}", "box", "0.02 0.36 0.37", pos=at(lxx, 0, 0.37), rgba="0.75 0.75 0.75 1", extra=e))
        g.append(_visual(f"room_bench{j}_dev0", "box", "0.18 0.15 0.10", pos=at(-0.4, 0.1, 0.87), rgba="0.20 0.20 0.22 1", extra=e))
        g.append(_visual(f"room_bench{j}_dev1", "box", "0.25 0.02 0.17", pos=at(0.25, 0.25, 0.94), rgba="0.10 0.10 0.12 1", extra=e))
        g.append(_visual(f"room_bench{j}_dev2", "box", "0.12 0.12 0.08", pos=at(0.45, -0.15, 0.85), rgba="0.75 0.75 0.78 1", extra=e))
    g.append(_visual("room_board", "box", "0.02 1.1 0.6", pos=f"{-lx + 0.07} 4.6 1.5", rgba="0.95 0.95 0.95 1"))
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
    """
    stl_abs = str(Path(stl_path).resolve())
    ramp_abs = str(Path(ramp_stl_path).resolve()) if ramp_stl_path is not None else None
    if ramp_abs is None:
        opponent_looks = tuple(look for look in opponent_looks if look != "ram")
    ring_v, ring_f = annulus_mesh(ring_radius - line_width, ring_radius)
    shadow = "true" if cast_shadows else "false"

    decor = [_room_xml()]
    for i in range(N_SEATED):
        decor.append(_person_xml(i, standing=False))
    for i in range(N_STANDING):
        decor.append(_person_xml(N_SEATED + i, standing=True))
    for i in range(N_CABLES):
        segs = []
        pts = [(-0.9, 0.0), (-0.3, 0.06), (0.3, -0.04), (0.9, 0.05)]
        for j in range(3):
            (x0, y0), (x1, y1) = pts[j], pts[j + 1]
            segs.append(_visual(f"cable{i}_{j}", "capsule", "0.004", rgba="0.92 0.92 0.92 1",
                                extra=f'fromto="{x0} {y0} 0.004 {x1} {y1} 0.004"'))
        decor.append(f'<body name="cable{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 3 + i} 0">{"".join(segs)}</body>')
    for i in range(N_TAPES):
        decor.append(f'<body name="tape{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 6 + i} 0">'
                     + _visual(f"tape{i}_strip", "box", "0.5 0.012 0.0003", pos="0 0 0.0003", rgba="0.93 0.93 0.93 1",
                               extra='material="line_mat"') + "</body>")
    for i in range(N_CROSSES):
        decor.append(f'<body name="cross{i}" mocap="true" pos="{HIDDEN_POS[0]} {HIDDEN_POS[1] + 10 + i} 0">'
                     + _visual(f"cross{i}_a", "box", "0.045 0.009 0.0003", pos="0 0 0.0004", rgba="0.85 0.12 0.22 1")
                     + _visual(f"cross{i}_b", "box", "0.009 0.045 0.0003", pos="0 0 0.0004", rgba="0.85 0.12 0.22 1")
                     + "</body>")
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
    <map znear="0.004" zfar="25"/>
    <quality shadowsize="1024"/>
    <headlight diffuse="0.20 0.20 0.20" ambient="0.27 0.27 0.27" specular="0.05 0.05 0.05"/>
  </visual>

  <asset>
    <mesh name="jetbot_mesh" file="{stl_abs}" scale="0.001 0.001 0.001"/>
    {f'<mesh name="ram_mesh" file="{ramp_abs}" scale="0.001 0.001 0.001"/>' if ramp_abs else ''}
    <mesh name="arena_line" vertex="{ring_v}" face="{ring_f}"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.31 0.31 0.32" rgb2="0.29 0.29 0.30"
             mark="random" random="0.03" markrgb="0.36 0.36 0.37" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="1.5 1.5" texuniform="true"
              reflectance="0.10" specular="0.5" shininess="0.8"/>
    <material name="line_mat" rgba="0.95 0.95 0.95 1" specular="0.3" shininess="0.5" emission="1.0"/>
    <material name="lamp_mat" rgba="1 1 1 1" emission="1"/>
    <material name="window_mat" rgba="0.85 0.85 0.88 1" emission="0.25"/>
    <material name="ceiling_mat" rgba="0.70 0.69 0.68 1" specular="0"/>
    <material name="bot_mat" specular="0.35" shininess="0.4"/>
    <material name="ram_mat" specular="0.25" shininess="0.3"/>
  </asset>

  <worldbody>
    <light name="ceiling_main" type="directional" pos="0 0 3" dir="0 0 -1"
           diffuse="0.42 0.42 0.42" specular="0.25 0.25 0.25" castshadow="{shadow}"/>
    <light name="ceiling_side" type="directional" pos="0 0 3" dir="0.35 0.25 -1"
           diffuse="0.18 0.18 0.18" specular="0.15 0.15 0.15" castshadow="false"/>

    <!-- glossy lab floor; the only reflective geom (MuJoCo renders one) -->
    <geom name="floor" type="plane" size="12 12 0.1" material="floor_mat" rgba="0.66 0.69 0.67 1"
          friction="0.8 0.01 0.005"/>
    <geom name="ceiling" type="plane" size="12 12 0.1" pos="0 0 3.0" euler="180 0 0" material="ceiling_mat"
          contype="0" conaffinity="0"/>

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
