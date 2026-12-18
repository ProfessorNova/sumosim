"""The real JetBot camera as an image pipeline: wide pinhole render -> fisheye -> camera look.

MuJoCo's OpenGL renderer only knows pinhole cameras, so the bot camera renders a wide pinhole image
and this module resamples it into the measured fisheye (r = f * (theta + k1 * theta^3), see
``sumosim.realism``). The output is the real 640x480 frame resized to the observation size, so
the same resize applied to real frames (``preprocess_real_frame``) gives matching observations.

After the warp it adds what the real camera does to the picture: soft focus, motion blur while
turning, the magenta colour shading towards the edges, auto exposure, white balance and noise.
"""

from __future__ import annotations

import math

import numpy as np

from sumosim.realism import (BLACK_OFFSET_RGB, CAMERA_SIZE, FLARE_RADIUS, FLARE_RGB, SHADING_BG, SHADING_RADIUS,
                              SHADING_RG)

THETA_LIMIT = math.radians(70.0)   # beyond this the pinhole render is not sampled (image corners)
AE_STRENGTH = 0.7         # 1 = full auto exposure, 0 = fixed gain
AE_TARGET = 116.0         # calibrated with sumosim.domain_gap (2026-12-17): floor colour and the brightness
                          # per image row match the real frames (median frame mean: real 97)


def theta_from_radius(r_px: np.ndarray, focal: float, k1: float) -> np.ndarray:
    """Invert r = f * (theta + k1 * theta^3) with Newton steps."""
    t = np.asarray(r_px, dtype=np.float64) / focal
    th = t.copy()
    for _ in range(10):
        th -= (th + k1 * th ** 3 - t) / (1.0 + 3.0 * k1 * th ** 2)
    return th


def pinhole_layout(out_w: int, out_h: int, supersample: int, focal_max: float, focal_min: float,
                   k1_min: float, principal_max: float) -> tuple[int, int, float, float]:
    """Size and field of view of the pinhole render that covers every lens the env may sample.

    Returns (render_w, render_h, fovy_deg, f_render_px).
    """
    rw, rh = CAMERA_SIZE
    # enough pixels at the image centre for the densest (longest focal length) lens
    f_r = max(focal_max * out_w * supersample / rw, focal_max * out_h * supersample / rh)
    tan_lim = math.tan(THETA_LIMIT)
    th_h = float(theta_from_radius(np.array(rw / 2 + principal_max), focal_min, k1_min))
    th_v = float(theta_from_radius(np.array(rh / 2 + principal_max), focal_min, k1_min))
    diag = math.hypot(rw, rh)
    half_w = f_r * max(min(math.tan(th_h), tan_lim), tan_lim * rw / diag)
    half_h = f_r * max(min(math.tan(th_v), tan_lim), tan_lim * rh / diag)
    w = 2 * int(math.ceil(half_w)) + 2
    h = 2 * int(math.ceil(half_h)) + 2
    fovy = 2.0 * math.degrees(math.atan((h / 2) / f_r))
    return w, h, fovy, f_r


class FisheyeCamera:
    """Resamples a pinhole render into the fisheye and applies the camera's look."""

    def __init__(self, out_w: int, out_h: int, render_w: int, render_h: int, render_fovy_deg: float,
                 supersample: int = 2) -> None:
        self.out_w, self.out_h = int(out_w), int(out_h)
        self.render_w, self.render_h = int(render_w), int(render_h)
        self.ss = int(supersample)
        self.f_render = (render_h / 2.0) / math.tan(math.radians(render_fovy_deg) / 2.0)
        self.focal_640 = 300.0
        self._ae_gain = None
        self.set_lens(300.0, -0.03)
        self.set_look({})

    # ------------------------------------------------------------------ lens
    def set_lens(self, focal_640: float, k1: float, principal_dx: float = 0.0, principal_dy: float = 0.0) -> None:
        rw, rh = CAMERA_SIZE
        ow, oh, ss = self.out_w, self.out_h, self.ss
        self.focal_640 = float(focal_640)
        xs = (np.arange(ow * ss) + 0.5) * rw / (ow * ss)
        ys = (np.arange(oh * ss) + 0.5) * rh / (oh * ss)
        X, Y = np.meshgrid(xs, ys)
        dx = X - (rw / 2 + principal_dx)
        dy = Y - (rh / 2 + principal_dy)
        r = np.hypot(dx, dy) + 1e-9
        th = np.minimum(theta_from_radius(r, focal_640, k1), THETA_LIMIT)
        tn = np.tan(th)
        u = self.render_w / 2 + self.f_render * tn * dx / r
        v = self.render_h / 2 + self.f_render * tn * dy / r
        u = np.clip(u - 0.5, 0, self.render_w - 1.001)
        v = np.clip(v - 0.5, 0, self.render_h - 1.001)
        u0 = np.floor(u).astype(np.int64)
        v0 = np.floor(v).astype(np.int64)
        fu = (u - u0).ravel().astype(np.float32)[:, None]
        fv = (v - v0).ravel().astype(np.float32)[:, None]
        i00 = (v0 * self.render_w + u0).ravel()
        self._idx = (i00, i00 + 1, i00 + self.render_w, i00 + self.render_w + 1)
        self._w = ((1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv)
        # radius of each output pixel in the real frame, 1.0 = corner (for the colour shading)
        xo = (np.arange(ow) + 0.5) * rw / ow - rw / 2
        yo = (np.arange(oh) + 0.5) * rh / oh - rh / 2
        Xo, Yo = np.meshgrid(xo, yo)
        self._radius = np.hypot(Xo, Yo) / math.hypot(rw / 2, rh / 2)
        self._update_shading()

    # ------------------------------------------------------------------ look
    def set_look(self, p: dict) -> None:
        """Per-episode camera look (keys as produced by ``Realism.sample``)."""
        self.shading_strength = float(p.get("shading_strength", 1.0))
        self.flare_strength = float(p.get("flare_strength", 1.0))
        self.black_level_strength = float(p.get("black_level_strength", 1.0))
        self.white_balance = np.asarray(p.get("white_balance", (1.0, 1.0, 1.0)), np.float32)
        self.exposure = float(p.get("exposure", 1.0))
        self.noise_std = float(p.get("noise_std", 0.0))
        self.blur_sigma = float(p.get("blur_sigma", 0.0))
        self.exposure_time = float(p.get("exposure_time", 0.012))
        self._ae_gain = None
        if hasattr(self, "_radius"):
            self._update_shading()

    def _update_shading(self) -> None:
        s = getattr(self, "shading_strength", 1.0)
        rg = np.interp(self._radius, SHADING_RADIUS, SHADING_RG)
        bg = np.interp(self._radius, SHADING_RADIUS, SHADING_BG)
        gain = np.stack([1.0 + s * (rg - 1.0), np.ones_like(rg), 1.0 + s * (bg - 1.0)], -1)
        wb = getattr(self, "white_balance", np.ones(3, np.float32))
        self._gain = (gain * wb).astype(np.float32)
        a, b = FLARE_RADIUS
        ramp = np.clip((self._radius - a) / (b - a), 0.0, 1.0) ** 1.5
        self._flare = (getattr(self, "flare_strength", 1.0) * ramp[..., None]
                       * np.asarray(FLARE_RGB, np.float32)).astype(np.float32)

    def reset(self) -> None:
        self._ae_gain = None

    # ------------------------------------------------------------------ pipeline
    def warp(self, render: np.ndarray) -> np.ndarray:
        """Fisheye resample only (float32, 0..255), no camera effects."""
        flat = render.reshape(-1, 3).astype(np.float32, copy=False)
        acc = flat[self._idx[0]] * self._w[0]
        for k in range(1, 4):
            acc += flat[self._idx[k]] * self._w[k]
        ss = self.ss
        img = acc.reshape(self.out_h, ss, self.out_w, ss, 3).mean(axis=(1, 3))
        return img

    def process(self, render: np.ndarray, yaw_rate: float = 0.0, rng: np.random.Generator | None = None,
                effects: bool = True) -> np.ndarray:
        img = self.warp(render)
        if not effects:
            return np.clip(img + 0.5, 0, 255).astype(np.uint8)
        # motion blur along x while turning: blur length = angle turned during the exposure
        f_out = self.focal_640 * self.out_w / CAMERA_SIZE[0]
        blur_len = abs(yaw_rate) * self.exposure_time * f_out
        if blur_len > 0.35:
            img = _box_blur_x(img, blur_len)
        if self.blur_sigma > 0.15:
            img = _gauss_blur(img, self.blur_sigma)
        img = img * self._gain
        # auto exposure towards the measured mean brightness of the real frames. Like the real
        # camera it only partly compensates: bright views stay brighter, dark views darker.
        lum = float(img.mean()) + 1e-3
        target = AE_TARGET * self.exposure
        want = (target / lum) ** AE_STRENGTH
        if self._ae_gain is None:
            self._ae_gain = want
        else:
            self._ae_gain *= (want / self._ae_gain) ** 0.5
        self._ae_gain = float(np.clip(self._ae_gain, 0.35, 3.5))
        img = img * self._ae_gain
        img = img + self._flare
        img = self._black_level(img)
        if self.noise_std > 0 and rng is not None:
            img = img + rng.normal(0.0, self.noise_std * math.sqrt(max(self._ae_gain, 0.5)), img.shape).astype(np.float32)
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)


    def _black_level(self, img: np.ndarray) -> np.ndarray:
        """The real sensor's black is navy blue: red drops and blue rises in the darkest pixels."""
        s = getattr(self, "black_level_strength", 1.0)
        if s <= 0:
            return img
        lum = img @ np.array([0.299, 0.587, 0.114], np.float32)
        r, g, b = (s * v for v in BLACK_OFFSET_RGB)
        img = img.copy()
        img[..., 0] += r * np.clip(1.0 - lum / 55.0, 0.0, 1.0)
        img[..., 1] += g * np.clip(1.0 - lum / 40.0, 0.0, 1.0)
        img[..., 2] += b * np.clip(1.0 - lum / 30.0, 0.0, 1.0)
        return img


def _box_blur_x(img: np.ndarray, length: float) -> np.ndarray:
    n = int(math.floor(length))
    frac = length - n
    half = (n + 1) // 2 + 1
    pad = np.pad(img, ((0, 0), (half, half), (0, 0)), mode="edge")
    w = img.shape[1]
    taps = [1.0] * n + ([frac] if frac > 0 else [])
    start = half - len(taps) // 2
    out = np.zeros_like(img)
    for k, t in enumerate(taps):
        out += t * pad[:, start + k:start + k + w]
    return out / sum(taps)


def _gauss_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(2.5 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
    h, w = img.shape[:2]
    tmp = np.zeros((h + 2 * r, w, img.shape[2]), np.float32)
    for i, kv in enumerate(k):
        tmp += kv * pad[:, i:i + w]
    out = np.zeros_like(img)
    for i, kv in enumerate(k):
        out += kv * tmp[i:i + h]
    return out


def preprocess_real_frame(frame_rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Real 640x480 RGB camera frame -> observation, exactly like the simulated camera output
    (area average down to ``out_w`` x ``out_h``). Uses PIL so it runs on the JetBot as well."""
    from PIL import Image

    im = Image.fromarray(np.ascontiguousarray(frame_rgb))
    return np.asarray(im.resize((out_w, out_h), Image.Resampling.BOX), dtype=np.uint8)
