"""Real-world parameters of the arena, the JetBot and its camera, plus domain-randomisation ranges.

Everything the simulation takes from reality lives here, with where each value came from.
Sources:
  [user]  told by the team (2026-12-16/17)
  [rec]   measured from the teleop recordings in ~/workspace/jetbot/recordings (2026-12-16,
          arena runs 16-50-35, 16-51-35, 16-53-04 = calibrate.ARENA_RUNS, 640x480 MJPEG at 30 fps, motor limit 0.5)
  [stl]   measured from the STL files in assets/
  [guess] estimate, to be replaced by a measurement (see the open points at the bottom)

Ranges are (low, high) for uniform sampling per episode. ``nominal`` values are used when
randomisation is switched off (tests, replays, side-by-side comparisons).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- arena
ARENA_INNER_DIAMETER = 1.52   # m, [user]: measured to the inner edge of the white line
LINE_WIDTH = 0.035            # m, [user]
ARENA_RADIUS = ARENA_INNER_DIAMETER / 2.0 + LINE_WIDTH   # outer edge of the line: 0.795 m
ARENA_DIAMETER = 2.0 * ARENA_RADIUS
# Rules [user]: a bot is out as soon as a wheel is over the line (env out_rule="wheel").
# The policy runs on the Jetson, so there is no WiFi hop in the control loop.

# ----------------------------------------------------------------------------- room
# The lab windows face south [user]: seen from inside the sun moves from left (east) to right
# (west) over the day. The recordings (2026-12-16, about 16:50, dusk) show the exterior blinds down.
N_WINDOWS = 12                 # blinds and curtains are drawn for this many windows (the env uses the room's)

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

# Colour response beyond the shading [rec, 84x84 frames, 2026-12-18]:
# - stray light: towards the edge the dark floor is more magenta than the shading alone makes it
#   (R/G 1.41 against 1.33 at r 0.7-0.9), bright walls at the same radius are not, so it is
#   additive. Output units (0..255) at the image corner, grows from r = FLARE_RADIUS[0] to [1].
# - black level: dark pixels are blue and lack red (p10 of the darkest pixels (3, 12, 31)).
FLARE_RGB = (6.5, 0.0, 3.5)
FLARE_RADIUS = (0.35, 0.80)
BLACK_OFFSET_RGB = (-12.0, -1.5, 9.0)   # at black; red fades out by luminance 55, blue by 30
# white balance: the real frames are magenta everywhere, also in the middle rows (R/G >= 1.16)
WHITE_BALANCE_MEAN = (1.03, 1.0, 1.02)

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
    # higher upper bounds for the opponent so the policy also learns to handle very heavy, grippy
    # or hard-to-push robots (e.g. rubber treads, strong gearing, extra ballast). Sampled with a
    # right-skewed heavy tail so most bouts stay against realistic peer-sized bots while
    # ``heavy_opponent_prob`` of bouts draw from the upper tail.
    heavy_opponent_prob: float = 0.20
    opp_motor_damping: tuple[float, float] = (0.010, 0.045)
    opp_motor_damping_normal_max: float = 0.026

    # masses
    our_mass: tuple[float, float] = (0.65, 1.10)          # incl. the 150 g ram
    com_jitter: float = 0.012                             # m, centre of mass +- in x and y
    our_mass_nominal: float = BOT_MASS_NO_RAM + RAM_MASS
    opp_mass: tuple[float, float] = (0.45, 2.20)
    opp_mass_normal_max: float = 1.35

    # friction of the wheels on the glossy floor, and between the bots
    wheel_friction: tuple[float, float] = (0.45, 1.10)
    wheel_friction_nominal: float = 0.80
    opp_wheel_friction: tuple[float, float] = (0.45, 1.80)
    opp_wheel_friction_normal_max: float = 1.10
    body_friction: tuple[float, float] = (0.25, 0.60)

    # camera
    focal_640: tuple[float, float] = (285.0, 320.0)
    focal_640_nominal: float = CAMERA_FOCAL_640
    k1: tuple[float, float] = (-0.05, 0.0)
    k1_nominal: float = CAMERA_K1
    pitch_deg: tuple[float, float] = (1.0, 14.0)
    pitch_deg_nominal: float = CAMERA_PITCH_DEG
    roll_deg: float = 2.5
    principal_offset_px: float = 8.0           # +- at 640x480
    camera_height_jitter: float = 0.008        # m

    # image
    exposure: tuple[float, float] = (0.80, 1.25)   # per episode, on top of the auto exposure
    shading_strength: tuple[float, float] = (0.75, 1.20)
    white_balance: float = 0.05                    # +- per channel
    flare_strength: tuple[float, float] = (0.6, 1.4)
    black_level_strength: tuple[float, float] = (0.5, 1.3)
    # sensor noise in 0..255 units at the observation size. The real 84x84 frames are smooth (the
    # 640x480 frame is area-averaged): median |pixel - 3x3 mean| on the floor is 0.72 (p5 0.49);
    # the sim gives 0.38 without noise and ~0.8 with 1.0 [rec, sumosim.domain_gap, 2026-12-17]
    noise_std: tuple[float, float] = (0.4, 1.5)    # 2026-12-18: the floor was a bit too smooth (0.65 vs 0.72)
    blur_sigma: tuple[float, float] = (0.3, 0.9)   # px at the observation size (soft lens / focus)
    exposure_time: tuple[float, float] = (0.006, 0.020)  # s, sets the motion blur while turning

    # scene
    n_people: tuple[int, int] = (2, 10)
    # Broad matte-to-glossy floor reflection variation per episode so the policy does not overfit.
    # MuJoCo planar reflections stay mirror-sharp even at tiny values, so keep them off most of the
    # time (and when nominal) and vary broad Blinn-Phong specular/shininess across every episode.
    floor_reflectance: tuple[float, float] = (0.0, 0.008)
    floor_mirror_prob: float = 0.25
    floor_specular: tuple[float, float] = (0.05, 0.95)
    floor_specular_nominal: float = 0.45
    floor_shininess: tuple[float, float] = (0.04, 0.35)
    floor_shininess_nominal: float = 0.10
    # glow of the white ceiling (MuJoCo material emission). The real top band of the image is
    # bright, median RGB (170, 122, 142); ~0.29 matches it together with the textured ceiling
    # and the brightness per image row [rec, sumosim.domain_gap]
    ceiling_glow: tuple[float, float] = (0.20, 0.38)
    ceiling_glow_nominal: float = 0.29

    # our own ram in our camera image: the sim shows its tips at the bottom edge, the teleop
    # recordings (probably without the ram mounted) do not. Until a recording with the ram
    # settles it, our camera sees it in this share of the episodes (render only, physics keep it)
    own_ram_visible: float = 0.5

    # light from outside, per episode: dark, overcast or sunny; exterior blinds all down, all up or
    # each window its own height. The sun's path: at ~48.5 deg N it stands 18 deg high at noon in
    # December and 65 deg in June, and rises/sets ~55 deg (December) to ~125 deg (June) from south.
    outside: tuple[str, ...] = ("night", "overcast", "sun")
    outside_weights: tuple[float, ...] = (0.35, 0.30, 0.35)
    sun_noon_elevation_deg: tuple[float, float] = (15.0, 62.0)
    sun_strength: tuple[float, float] = (4.0, 12.0)    # sun against the lamps: patches 2-4x brighter at low sun, else blown out
    sky_glow: tuple[float, float] = (0.45, 1.0)        # brightness of the sky seen through the windows
    blinds: tuple[str, ...] = ("down", "up", "mixed")
    blinds_weights: tuple[float, ...] = (0.3, 0.3, 0.4)
    # the blue curtains inside: open in the recordings [user]; sometimes drawn, per window
    curtains_open_prob: float = 0.6

    def sample_outside(self, rng: np.random.Generator) -> dict:
        """Weather, time of day, blinds and curtains: keys outside, sun_azimuth_deg (from south,
        + = west = right seen from inside), sun_elevation_deg, sun_strength, sky_glow, blinds (per
        window, 0 = up .. 1 = down), curtains (per curtain, 0 = open .. 1 = drawn)."""
        w = np.asarray(self.outside_weights, float)
        outside = str(rng.choice(self.outside, p=w / w.sum()))
        lo, hi = self.sun_noon_elevation_deg
        noon = float(rng.uniform(lo, hi))
        half_day = 55.0 + (noon - lo) / (hi - lo) * 70.0       # sunrise/sunset azimuth from south
        for _ in range(100):
            t = float(rng.uniform(0.0, 1.0))                  # 0 = sunrise .. 1 = sunset
            azimuth = (2.0 * t - 1.0) * half_day
            elevation = noon * math.sin(math.pi * t)
            if elevation >= 4.0 and abs(azimuth) <= 80.0:     # in front of the south wall, above the horizon
                break
        else:
            azimuth, elevation = 0.0, noon
        w = np.asarray(self.blinds_weights, float)
        mode = str(rng.choice(self.blinds, p=w / w.sum()))
        if mode == "down":
            blinds = [1.0] * N_WINDOWS
        elif mode == "up":
            blinds = [0.0] * N_WINDOWS
        else:
            blinds = [float(rng.choice([0.0, 1.0, rng.uniform(0.15, 0.85)])) for _ in range(N_WINDOWS)]
        if rng.random() < self.curtains_open_prob:
            curtains = [0.0] * N_WINDOWS
        else:
            curtains = [float(rng.choice([0.0, 1.0, rng.uniform(0.2, 0.8)])) for _ in range(N_WINDOWS)]
        return {"outside": outside, "sun_azimuth_deg": azimuth, "sun_elevation_deg": elevation,
                "sun_strength": float(rng.uniform(*self.sun_strength)), "sky_glow": float(rng.uniform(*self.sky_glow)),
                "blinds": blinds, "curtains": curtains}

    # opponent look: which body types and how often
    opponent_types: tuple[str, ...] = ("jetbot_ram", "jetbot", "shell", "lowbot")
    opponent_weights: tuple[float, ...] = (0.30, 0.20, 0.35, 0.15)

    def sample(self, rng: np.random.Generator, randomize: bool) -> dict:
        """Draw one episode's parameters (nominal values when ``randomize`` is False)."""

        def u(rng_range, nominal=None):
            if not randomize:
                return float(nominal if nominal is not None else 0.5 * (rng_range[0] + rng_range[1]))
            return float(rng.uniform(*rng_range))

        heavy_opp = randomize and rng.random() < self.heavy_opponent_prob

        def u_opp(rng_range, normal_max, nominal):
            if not randomize:
                return float(nominal)
            lo, hi = rng_range
            split = float(np.clip(normal_max, lo, hi))
            if heavy_opp and hi > split:
                return float(rng.uniform(split, hi))
            return float(rng.uniform(lo, split))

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
            "damping_b": u_opp(self.opp_motor_damping, self.opp_motor_damping_normal_max, self.motor_damping_nominal),
            "mass_a": u(self.our_mass, self.our_mass_nominal),
            "mass_b": u_opp(self.opp_mass, self.opp_mass_normal_max, 0.85),
            "com_a": (pm(self.com_jitter), pm(self.com_jitter)),
            "com_b": (pm(self.com_jitter), pm(self.com_jitter)),
            "wheel_friction_a": u(self.wheel_friction, self.wheel_friction_nominal),
            "wheel_friction_b": u_opp(self.opp_wheel_friction, self.opp_wheel_friction_normal_max, self.wheel_friction_nominal),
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
            "white_balance": [m * (1.0 + pm(self.white_balance)) for m in WHITE_BALANCE_MEAN],
            "flare_strength": u(self.flare_strength, 1.0),
            "black_level_strength": u(self.black_level_strength, 1.0),
            "noise_std": u(self.noise_std, 0.8),
            "blur_sigma": u(self.blur_sigma, 0.5),
            "exposure_time": u(self.exposure_time, 0.012),
            "floor_reflectance": (
                float(rng.uniform(max(self.floor_reflectance[0], 0.0008), self.floor_reflectance[1]))
                if randomize and self.floor_reflectance[1] > 0.0 and rng.random() < self.floor_mirror_prob
                else 0.0
            ),
            "floor_specular": u(self.floor_specular, self.floor_specular_nominal),
            "floor_shininess": u(self.floor_shininess, self.floor_shininess_nominal),
            "ceiling_glow": u(self.ceiling_glow, self.ceiling_glow_nominal),
        }
        if randomize:
            w = np.asarray(self.opponent_weights, float)
            p["opponent_type"] = str(rng.choice(self.opponent_types, p=w / w.sum()))
            p["n_people"] = int(rng.integers(self.n_people[0], self.n_people[1] + 1))
            p["own_ram_visible"] = bool(rng.random() < self.own_ram_visible)
            p.update(self.sample_outside(rng))
        else:
            p["opponent_type"] = "jetbot_ram"
            p["n_people"] = 6
            p["own_ram_visible"] = True
            # as in the recordings: dusk, blinds down
            p.update({"outside": "night", "sun_azimuth_deg": 0.0, "sun_elevation_deg": 18.0, "sun_strength": 3.5,
                      "sky_glow": 0.7, "blinds": [1.0] * N_WINDOWS, "curtains": [0.0] * N_WINDOWS})
        return p


# Open points, to be measured (see README "Realism"):
#  - camera: calibration drive (slow in-place turns at the arena centre, then straight to the line)
#  - mass of our bot with ram (kitchen scale; 0.85 kg assumed)
#  - rules: round length, start positions
