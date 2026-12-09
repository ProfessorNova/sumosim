"""MuJoCo MJCF scene builder for the JetBot Sumo arena."""

from __future__ import annotations

from pathlib import Path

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

RING_RADIUS = 0.55      # m outer dohyo radius (1.10 m diameter)
RING_BORDER_WIDTH = 0.04  # m white tawara border width
RING_HEIGHT = 0.06      # m platform elevation above surrounding floor


def build_sumo_mjcf(
    stl_path: str | Path = DEFAULT_STL_PATH,
    ramp_stl_path: str | Path | None = DEFAULT_RAMP_STL_PATH,
    bot_a_ramp: bool = True,
    bot_b_ramp: bool = True,
    ring_radius: float = RING_RADIUS,
    ring_border_width: float = RING_BORDER_WIDTH,
    ring_height: float = RING_HEIGHT,
    symmetric_appearance: bool = True,
    cast_shadows: bool = False,
    camera_fovy: float = 75.0,
) -> str:
    """Build the MuJoCo XML string for two JetBots on a Sumo Dohyo.

    Args:
        stl_path: Path to the JetBot_Nano.stl file.
        ramp_stl_path: Optional path to the front sumo ramp STL attachment
            (e.g. ``jetbot_gruppe_c-Body.stl``). Pass ``None`` to disable the ramp.
        ring_radius: Outer radius of the circular Sumo ring in meters.
        ring_border_width: Width of the white boundary ring (tawara) in meters.
        ring_height: Elevation of the Sumo ring above the surrounding dojo floor.
        symmetric_appearance: If True, both JetBots share the same high-contrast
            chassis color (for unbiased vision self-play) and are distinguished
            by small roof team rings (red vs blue) visible from the overhead view.
            If False, Bot A is crimson-orange and Bot B is electric blue.
        cast_shadows: Whether lights cast shadows (False is ~30x faster for EGL).
        camera_fovy: Vertical field-of-view (degrees) of each JetBot's camera.

    Returns:
        MJCF XML string ready for ``mujoco.MjModel.from_xml_string``.
    """
    stl_abs = str(Path(stl_path).resolve())
    any_ramp = (ramp_stl_path is not None) and (bot_a_ramp or bot_b_ramp)
    ramp_abs = str(Path(ramp_stl_path).resolve()) if any_ramp else None
    inner_radius = ring_radius - ring_border_width
    shadow_str = "true" if cast_shadows else "false"

    if symmetric_appearance:
        # Vivid NVIDIA-style lime/yellow-orange pops clearly against dark charcoal ring
        bot_a_rgba = "0.92 0.42 0.08 1"
        bot_b_rgba = "0.92 0.42 0.08 1"
    else:
        bot_a_rgba = "0.90 0.24 0.14 1"
        bot_b_rgba = "0.14 0.50 0.92 1"

    # Team beacon rings on top of heatsink (visible in spectator camera;
    # slightly above camera height so minimally affects self-play symmetry)
    bot_a_marker_rgba = "0.95 0.15 0.15 1"
    bot_b_marker_rgba = "0.15 0.45 0.98 1"

    # On-board camera tilted downward by ~18 degrees:
    # X_cam (right) = (0, -1, 0)
    # Y_cam (up)    = (sin 18°, 0, cos 18°) = (0.309, 0, 0.951)
    # -Z_cam (look) = (cos 18°, 0, -sin 18°) = (0.951, 0, -0.309)
    cam_xyaxes = "0 -1 0 0.309 0 0.951"

    def _bot_xml(
        prefix: str,
        init_x: float,
        init_y: float,
        init_yaw_deg: float,
        chassis_rgba: str,
        marker_rgba: str,
        has_ramp: bool,
    ) -> str:
        ramp_xml = (
            f"""<geom name="{prefix}_ramp_col" type="mesh" mesh="jetbot_ramp_mesh"
            euler="0 0 180" mass="0"
            material="ramp_mat" friction="0.25 0.005 0.002" solref="0.010 1.0"/>"""
            if (ramp_abs and has_ramp)
            else f"""<geom name="{prefix}_bumper_vis" type="box" pos="0.058 0 0.026" size="0.003 0.044 0.012"
            contype="0" conaffinity="0" rgba="0.95 0.95 0.15 1"/>"""
        )
        return f"""
    <body name="{prefix}_chassis" pos="{init_x:.4f} {init_y:.4f} 0.0005" euler="0 0 {init_yaw_deg:.2f}">
      <freejoint name="{prefix}_root"/>
      <!-- Center-of-mass balanced over the drive axle for maximum sumo wheel traction -->
      <inertial pos="0.008 0 0.040" mass="0.85" diaginertia="0.0022 0.0026 0.0032"/>

      <!-- Authentic JetBot Nano STL visual mesh (rotated 180 deg so +X is front) -->
      <geom name="{prefix}_mesh_vis" type="mesh" mesh="jetbot_mesh"
            euler="0 0 180" contype="0" conaffinity="0"
            material="{prefix}_mat"/>

      <!-- Front sumo ramp attachment (visual + real wedge collision) -->
      {ramp_xml}

      <!-- Team ID badge on top of heatsink (group=1: visible in spectator view, hidden from robot cams) -->
      <geom name="{prefix}_team_marker" type="cylinder" group="1" pos="-0.008 0 0.129" size="0.024 0.004"
            contype="0" conaffinity="0" rgba="{marker_rgba}"/>

      <!-- Collision primitives (fast, stable sumo pushing & bumper contact) -->
      <geom name="{prefix}_body_col" type="box" pos="-0.008 0 0.046" size="0.064 0.048 0.033"
            mass="0" rgba="0 0 0 0" friction="0.45 0.01 0.005" solref="0.012 1.0"/>
      <geom name="{prefix}_upper_col" type="box" pos="-0.008 0 0.095" size="0.054 0.040 0.022"
            mass="0" rgba="0 0 0 0" friction="0.35 0.01 0.005" solref="0.015 1.0"/>

      <!-- Front and rear low-friction ball casters (slight 0.8mm clearance so drive wheels carry load) -->
      <geom name="{prefix}_front_caster" type="sphere" pos="0.050 0 0.0088" size="0.008"
            mass="0" rgba="0 0 0 0" friction="0.01 0.001 0.001" solref="0.01 1.0"/>
      <geom name="{prefix}_rear_caster" type="sphere" pos="-0.070 0 0.0088" size="0.008"
            mass="0" rgba="0 0 0 0" friction="0.01 0.001 0.001" solref="0.01 1.0"/>

      <!-- On-board CSI camera positioned just in front of the JetBot lens -->
      <camera name="{prefix}_cam" pos="0.082 0 0.092" fovy="{camera_fovy:.1f}" xyaxes="{cam_xyaxes}"/>

      <!-- Left drive wheel (ellipsoid collision for smooth, jitter-free rolling on cylindrical dohyo) -->
      <body name="{prefix}_left_wheel" pos="{WHEEL_X:.5f} {WHEEL_Y:.5f} {WHEEL_Z:.5f}">
        <joint name="{prefix}_left_wheel_joint" type="hinge" axis="0 1 0" damping="0.002"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="2.8e-5 5.0e-5 2.8e-5"/>
        <geom name="{prefix}_left_wheel_col" type="ellipsoid"
              size="{WHEEL_RADIUS:.5f} {WHEEL_HALF_WIDTH:.5f} {WHEEL_RADIUS:.5f}"
              rgba="0 0 0 0" friction="1.6 0.005 0.001" solref="0.008 1.0"/>
      </body>

      <!-- Right drive wheel -->
      <body name="{prefix}_right_wheel" pos="{WHEEL_X:.5f} {-WHEEL_Y:.5f} {WHEEL_Z:.5f}">
        <joint name="{prefix}_right_wheel_joint" type="hinge" axis="0 1 0" damping="0.002"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="2.8e-5 5.0e-5 2.8e-5"/>
        <geom name="{prefix}_right_wheel_col" type="ellipsoid"
              size="{WHEEL_RADIUS:.5f} {WHEEL_HALF_WIDTH:.5f} {WHEEL_RADIUS:.5f}"
              rgba="0 0 0 0" friction="1.6 0.005 0.001" solref="0.008 1.0"/>
      </body>
    </body>"""

    xml = f"""<mujoco model="jetbot_sumo">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal" iterations="40"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
    <rgba haze="0.12 0.14 0.18 1"/>
  </visual>

  <asset>
    <mesh name="jetbot_mesh" file="{stl_abs}" scale="0.001 0.001 0.001"/>
    {f'<mesh name="jetbot_ramp_mesh" file="{ramp_abs}" scale="0.001 0.001 0.001"/>' if ramp_abs else ''}
    <texture name="skybox_tex" type="skybox" builtin="gradient"
             rgb1="0.22 0.26 0.34" rgb2="0.08 0.10 0.14" width="256" height="256"/>
    <texture name="dojo_floor_tex" type="2d" builtin="checker"
             rgb1="0.46 0.37 0.27" rgb2="0.41 0.33 0.24" width="256" height="256"/>
    <material name="dojo_floor_mat" texture="dojo_floor_tex" texrepeat="12 12"
              reflectance="0.05" specular="0.1"/>
    <material name="bot_a_mat" rgba="{bot_a_rgba}" specular="0.35" shininess="0.3"/>
    <material name="bot_b_mat" rgba="{bot_b_rgba}" specular="0.35" shininess="0.3"/>
    <material name="ramp_mat" rgba="0.96 0.84 0.12 1" specular="0.45" shininess="0.4"/>
  </asset>

  <worldbody>
    <light name="top_light" pos="0 0 2.5" dir="0 0 -1"
           diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2" castshadow="{shadow_str}"/>
    <light name="side_light" pos="1.5 -1.2 1.8" dir="-0.6 0.5 -0.8"
           diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1" castshadow="false"/>

    <!-- Surrounding Dojo floor below the elevated Sumo ring -->
    <geom name="dojo_floor" type="plane" pos="0 0 {-ring_height:.4f}" size="4 4 0.1"
          material="dojo_floor_mat" friction="0.8 0.01 0.005"/>

    <!-- Elevated Sumo Dohyo outer cylinder (white Tawara border) -->
    <geom name="dohyo_border" type="cylinder"
          pos="0 0 {-ring_height / 2.0:.4f}"
          size="{ring_radius:.4f} {ring_height / 2.0:.4f}"
          rgba="0.96 0.96 0.96 1" friction="1.1 0.01 0.005"/>

    <!-- Inner matte-black Dohyo surface (0.3mm visual overlay so white border ring is crisp) -->
    <geom name="dohyo_surface" type="cylinder"
          pos="0 0 -0.0004"
          size="{inner_radius:.4f} 0.0007"
          contype="0" conaffinity="0"
          rgba="0.10 0.10 0.12 1"/>

    <!-- Traditional Shikiri-sen starting lines -->
    <geom name="shikiri_a" type="box" pos="-0.10 0 0.00035" size="0.008 0.10 0.0001"
          contype="0" conaffinity="0" rgba="0.62 0.44 0.24 1"/>
    <geom name="shikiri_b" type="box" pos="0.10 0 0.00035" size="0.008 0.10 0.0001"
          contype="0" conaffinity="0" rgba="0.62 0.44 0.24 1"/>

    <!-- Spectator cameras -->
    <camera name="broadcast" pos="0.0 -1.25 0.95" xyaxes="1 0 0 0 0.60 0.80" fovy="45"/>
    <camera name="top_down" pos="0.0 0.0 1.65" xyaxes="1 0 0 0 1 0" fovy="45"/>
    {_bot_xml("bot_a", -0.22, 0.0, 0.0, bot_a_rgba, bot_a_marker_rgba, bot_a_ramp)}
    {_bot_xml("bot_b", 0.22, 0.0, 180.0, bot_b_rgba, bot_b_marker_rgba, bot_b_ramp)}
  </worldbody>

  <actuator>
    <velocity name="bot_a_left_act"  joint="bot_a_left_wheel_joint"  kv="0.12" forcerange="-1.8 1.8"/>
    <velocity name="bot_a_right_act" joint="bot_a_right_wheel_joint" kv="0.12" forcerange="-1.8 1.8"/>
    <velocity name="bot_b_left_act"  joint="bot_b_left_wheel_joint"  kv="0.12" forcerange="-1.8 1.8"/>
    <velocity name="bot_b_right_act" joint="bot_b_right_wheel_joint" kv="0.12" forcerange="-1.8 1.8"/>
  </actuator>
</mujoco>
"""
    return xml
