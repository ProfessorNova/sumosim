"""Real-world parameters of the arena, the JetBot and its camera, plus domain-randomisation ranges.

Everything the simulation takes from reality lives here, with where each value came from.
Sources:
  [user]  told by the team (2026-12-16/17)
  [rec]   measured from the teleop recordings in ~/workspace/jetbot/recordings (2026-12-16,
          arena runs 16-50-35, 16-51-35, 16-53-04, 640x480 MJPEG at 30 fps, motor limit 0.5)
  [stl]   measured from the STL files in assets/
  [guess] estimate, to be replaced by a measurement (see the open points at the bottom)

Ranges are (low, high) for uniform sampling per episode. ``nominal`` values are used when
randomisation is switched off (tests, replays, side-by-side comparisons).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- arena
ARENA_INNER_DIAMETER = 1.52   # m, [user]: measured to the inner edge of the white line
LINE_WIDTH = 0.035            # m, [user]
ARENA_RADIUS = ARENA_INNER_DIAMETER / 2.0 + LINE_WIDTH   # outer edge of the line: 0.795 m
ARENA_DIAMETER = 2.0 * ARENA_RADIUS
# Rules [user]: a bot is out as soon as a wheel is over the line (env out_rule="wheel").
# The policy runs on the Jetson, so there is no WiFi hop in the control loop.

# ----------------------------------------------------------------------------- camera
# Camera mount on the JetBot body frame (+X forward, +Z up), from the existing model [stl].
CAMERA_POS = (0.082, 0.0, 0.092)

# Lens: IMX219-160 class fisheye. Self-calibrated from in-place turns [rec]: the image flow of a
# pure rotation does not depend on depth, so per-tile flow fields fix focal length, distortion and
# pitch. One full turn = 836 px of image shift at 320 px width (frames 328->400 of 16-51-35 show
# the same view again; 833 px in 16-50-35). Fit (upper image half, principal point at centre):
# f = 143..156 px at 320 width, k1 = 0..-0.05, pitch 5..8 deg down. Driving straight ahead
# (focus of expansion) gave pitch 8.8 deg down. Model: r = f * (theta + k1 * theta^3).
CAMERA_FOCAL_640 = 300.0       # px at 640x480, about 125 deg horizontal / 160 deg diagonal
CAMERA_K1 = -0.03
CAMERA_PITCH_DEG = 7.0         # downwards
CAMERA_SIZE = (640, 480)       # what the real camera streams

# Colour shading of the real camera [rec]: averaged over 3643 frames the centre is neutral to
# slightly green and the edge strongly magenta (missing lens-shading correction for the wide lens).
# Ratios R/G and B/G versus radius (1.0 = image corner).
SHADING_RADIUS = (0.00, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.00)
SHADING_RG = (0.927, 0.927, 0.953, 1.008, 1.085, 1.170, 1.251, 1.323, 1.369, 1.351, 1.303, 1.29)
SHADING_BG = (1.027, 1.027, 1.046, 1.080, 1.118, 1.155, 1.184, 1.210, 1.220, 1.198, 1.160, 1.15)

# Target colours in the real images [rec] (RGB, lower centre of the image, r ~ 0.3..0.5):
REAL_FLOOR_RGB = (86, 75, 87)        # median; p10 (60, 55, 64), p90 (108, 94, 107)
REAL_LINE_RGB = (229, 204, 228)
REAL_MEAN_LUMINANCE = 102           # median frame mean; p5 91, p95 136 (auto exposure)

# ----------------------------------------------------------------------------- drive
# Turn dynamics fitted to 3106 frames [rec] (R^2 = 0.88): image rotation follows the turn command
# after a dead time of 55-60 ms (command at the motor driver -> frame in OpenCV on the bot), with a
# first-order lag of ~30 ms and no measurable dead band. Yaw rate = 12.6..14.1 rad/s per unit of
# turn command ((left - right) / 2) at a battery of ~8.5 V. With the half track of 0.0595 m and
# the wheel radius of 0.0338 m that is ~23.8 rad/s wheel speed per unit duty at 8.5 V, i.e.
# about 2.8 rad/s per volt of (duty * battery voltage).
# Replay check (python -m sumosim.calibrate replay ...): driving the simulated bot with the recorded
# commands gives yaw rates that correlate 0.87-0.94 with the video; at 2.8 rad/s/V the real bot
# turned 1.06x faster than the sim, hence 2.95.
WHEEL_SPEED_PER_VOLT = 2.95    # rad/s per V at the wheel, no load
MOTOR_TIME_CONSTANT = 0.030    # s, mechanical time constant of the whole bot while turning [rec]
DEAD_TIME_MEASURED = 0.058     # s, motor driver -> frame on the bot [rec]
# 3S Li-ion pack: 12.6 V full. The recordings ran at 8.3-8.7 V, nearly empty; a fresh pack makes
# the bot ~45 % faster than in the recordings.
BATTERY_FULL = 12.6
MOTOR_REF_VOLTAGE = 12.0

# ----------------------------------------------------------------------------- bodies
RAM_MASS = 0.150               # kg [user]
BOT_MASS_NO_RAM = 0.70         # kg [user]: use 0.85 kg in total with the ram (not weighed yet)


@dataclass
class Realism:
    """Nominal values and randomisation ranges used by the environment."""

    # timing: command -> visible effect. The 58 ms measured on the bot (motor driver -> frame in
    # OpenCV) plus inference on the Jetson and the wait for the next control tick.
    latency: tuple[float, float] = (0.060, 0.110)
    latency_nominal: float = 0.080

    # battery voltage of each bot (ours and the opponent)
    battery: tuple[float, float] = (9.6, 12.6)
    battery_nominal: float = 11.8

    # motors (per wheel): no-load speed per volt, motor-to-motor spread, and the back-EMF damping
    # that sets the time constant
    wheel_speed_per_volt: tuple[float, float] = (2.2, 3.6)   # with the battery: 0.7..1.5 m/s top speed
    wheel_speed_per_volt_nominal: float = WHEEL_SPEED_PER_VOLT
    motor_mismatch: float = 0.08            # +- relative difference between left and right
    motor_damping: tuple[float, float] = (0.010, 0.026)   # N m s / rad at the wheel: sets torque and response time
    motor_damping_nominal: float = 0.016

    # masses
    our_mass: tuple[float, float] = (0.65, 1.10)          # incl. the 150 g ram
    com_jitter: float = 0.012                             # m, centre of mass +- in x and y
    our_mass_nominal: float = BOT_MASS_NO_RAM + RAM_MASS
    opp_mass: tuple[float, float] = (0.45, 1.40)

    # friction of the wheels on the glossy floor, and between the bots
    wheel_friction: tuple[float, float] = (0.45, 1.10)
    wheel_friction_nominal: float = 0.80
    body_friction: tuple[float, float] = (0.25, 0.60)

    # camera
    focal_640: tuple[float, float] = (285.0, 320.0)
    focal_640_nominal: float = CAMERA_FOCAL_640
    k1: tuple[float, float] = (-0.05, 0.0)
    k1_nominal: float = CAMERA_K1
    pitch_deg: tuple[float, float] = (3.0, 11.0)
    pitch_deg_nominal: float = CAMERA_PITCH_DEG
    roll_deg: float = 1.5
    principal_offset_px: float = 8.0           # +- at 640x480
    camera_height_jitter: float = 0.005        # m

    # image
    exposure: tuple[float, float] = (0.80, 1.25)   # per episode, on top of the auto exposure
    shading_strength: tuple[float, float] = (0.75, 1.20)
    white_balance: float = 0.05                    # +- per channel
    noise_std: tuple[float, float] = (1.5, 5.0)    # in 0..255 units at the observation size
    blur_sigma: tuple[float, float] = (0.3, 0.9)   # px at the observation size (soft lens / focus)
    exposure_time: tuple[float, float] = (0.006, 0.020)  # s, sets the motion blur while turning

    # scene
    n_people: tuple[int, int] = (2, 10)
    floor_reflectance: tuple[float, float] = (0.0, 0.02)

    # opponent look: which body types and how often
    opponent_types: tuple[str, ...] = ("jetbot_ram", "jetbot", "shell", "lowbot")
    opponent_weights: tuple[float, ...] = (0.30, 0.20, 0.35, 0.15)

    def sample(self, rng: np.random.Generator, randomize: bool) -> dict:
        """Draw one episode's parameters (nominal values when ``randomize`` is False)."""

        def u(rng_range, nominal=None):
            if not randomize:
                return float(nominal if nominal is not None else 0.5 * (rng_range[0] + rng_range[1]))
            return float(rng.uniform(*rng_range))

        def pm(width):
            return float(rng.uniform(-width, width)) if randomize else 0.0

        p = {
            "latency_a": u(self.latency, self.latency_nominal),
            "latency_b": u(self.latency, self.latency_nominal),
            "battery_a": u(self.battery, self.battery_nominal),
            "battery_b": u(self.battery, self.battery_nominal),
            "speed_per_volt_a": u(self.wheel_speed_per_volt, self.wheel_speed_per_volt_nominal),
            "speed_per_volt_b": u(self.wheel_speed_per_volt, self.wheel_speed_per_volt_nominal),
            "mismatch_a": pm(self.motor_mismatch),
            "mismatch_b": pm(self.motor_mismatch),
            "damping_a": u(self.motor_damping, self.motor_damping_nominal),
            "damping_b": u(self.motor_damping, self.motor_damping_nominal),
            "mass_a": u(self.our_mass, self.our_mass_nominal),
            "mass_b": u(self.opp_mass, 0.85),
            "com_a": (pm(self.com_jitter), pm(self.com_jitter)),
            "com_b": (pm(self.com_jitter), pm(self.com_jitter)),
            "wheel_friction_a": u(self.wheel_friction, self.wheel_friction_nominal),
            "wheel_friction_b": u(self.wheel_friction, self.wheel_friction_nominal),
            "body_friction": u(self.body_friction, 0.4),
            "focal_640": u(self.focal_640, self.focal_640_nominal),
            "k1": u(self.k1, self.k1_nominal),
            "pitch_deg": u(self.pitch_deg, self.pitch_deg_nominal),
            "roll_deg": pm(self.roll_deg),
            "principal_dx": pm(self.principal_offset_px),
            "principal_dy": pm(self.principal_offset_px),
            "camera_dz": pm(self.camera_height_jitter),
            "exposure": u(self.exposure, 1.0),
            "shading_strength": u(self.shading_strength, 1.0),
            "white_balance": [1.0 + pm(self.white_balance) for _ in range(3)],
            "noise_std": u(self.noise_std, 2.5),
            "blur_sigma": u(self.blur_sigma, 0.5),
            "exposure_time": u(self.exposure_time, 0.012),
            "floor_reflectance": u(self.floor_reflectance, 0.01),
        }
        if randomize:
            w = np.asarray(self.opponent_weights, float)
            p["opponent_type"] = str(rng.choice(self.opponent_types, p=w / w.sum()))
            p["n_people"] = int(rng.integers(self.n_people[0], self.n_people[1] + 1))
        else:
            p["opponent_type"] = "jetbot_ram"
            p["n_people"] = 6
        return p


# Open points, to be measured (see README "Realism"):
#  - camera: calibration drive (slow in-place turns at the arena centre, then straight to the line)
#  - mass of our bot with ram (kitchen scale; 0.85 kg assumed)
#  - rules: round length, start positions (the red crosses?)
