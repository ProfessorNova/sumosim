"""Compact 128x96 CoordConv + Spatial-Softmax Ego-Encoder, Mix-Dataset Collector, Trainer & ONNX Export.

Designed for 20 Hz real-time execution on Jetson Nano (~135k parameters, standard Conv2d/BN/ReLU ops):
  - Input:  2-frame stacked RGB ``(B, 6, 96, 128)`` in ``[0, 1]`` (5x 4:3 downsample of 640x480 camera)
  - Output: rotation- and pitch-invariant ego-frame geometry:
      ``cx_ego, cy_ego``   arena center in our bot frame (+x forward, +y left) [m]
      ``ring_logit``       ring visibility confidence logit
      ``vis_logit``        opponent visibility logit
      ``dx_b, dy_b``       opponent relative position in our bot frame [m]
      ``sin_rel, cos_rel`` opponent heading relative to our bot
      ``u_b, v_b``         auxiliary opponent 2D keypoint in [0, 1]^2 (Spatial Softmax attention head)

CLI ``sumosim-train`` supports:
  1. Parallel Mix-Dataset generation (50% randomized poses + 50% combat rollouts with motion blur)
  2. Supervised training with Sim2Real augmentations + exact horizontal-flip symmetry
  3. Export to PyTorch ``.pt``, TorchScript ``.ts`` and ONNX ``.onnx`` (when ``onnx`` is installed)
  4. Automatic Sim2Real overlay diagnostic video on ``assets/jetbot-recordings/``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sumosim.fisheye import preprocess_real_frame
from sumosim.realism import ARENA_RADIUS
from sumosim.wsp_belief import EgoObservation

ENC_W = 128
ENC_H = 96
LABEL_DIM = 10  # [cx, cy, ring_vis, opp_vis, dx, dy, sin_rel, cos_rel, u_b, v_b]
DEFAULT_ENC_DIR = Path(__file__).resolve().parent.parent / "runs" / "wsp"


class SpatialSoftmax2d(nn.Module):
    """Differentiable 2D Spatial Softmax mapping ``(B, C, H, W)`` -> expected ``(B, 2*C)`` coords in ``[-1, 1]``."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        xs = torch.linspace(-1.0, 1.0, width)
        ys = torch.linspace(-1.0, 1.0, height)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 1, height * width))
        self.register_buffer("grid_y", gy.reshape(1, 1, height * width))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        probs = F.softmax(feat.reshape(b, c, h * w), dim=-1)
        ex = (probs * self.grid_x).sum(dim=-1)
        ey = (probs * self.grid_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)


class WspEgoEncoder(nn.Module):
    """~135k-parameter 2-Frame Temporal CoordConv + Spatial-Softmax Ego-Encoder for 128x96 JetBot fisheye frames.

    Supports ``n_frames=2`` (default: stacked ``[prev_rgb, curr_rgb]`` -> 6 channels + 2 CoordConv = 8 ch)
    as well as legacy ``n_frames=1`` checkpoints seamlessly.
    """

    def __init__(self, img_h: int = ENC_H, img_w: int = ENC_W, n_frames: int = 2) -> None:
        super().__init__()
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.n_frames = int(n_frames)

        xs = torch.linspace(-1.0, 1.0, self.img_w)
        ys = torch.linspace(-1.0, 1.0, self.img_h)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0))  # (1, 2, H, W)

        in_ch = 3 * self.n_frames + 2
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, 24, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.conv5 = nn.Sequential(nn.Conv2d(64, 48, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))

        fh = self.img_h // 16
        fw = self.img_w // 16
        self.spatial_softmax = SpatialSoftmax2d(fh, fw)
        # Dedicated 12x16 opponent attention heatmap for sharp 2D keypoint localization
        self.opp_attn = nn.Conv2d(64, 1, kernel_size=1)
        self.opp_softmax = SpatialSoftmax2d(self.img_h // 8, self.img_w // 8)

        in_dim = 48 * 2 + 48 + 2  # 96 spatial coords + 48 GAP semantic + 2 opp keypoint
        self.head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 8),  # [cx, cy, ring_logit, vis_logit, dx_b, dy_b, sin_rel, cos_rel]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``x (B, 3*n_frames, 96, 128)`` in ``[0, 1]`` -> ``(B, 10)`` raw predictions.

        Output columns: ``[cx_ego, cy_ego, ring_logit, vis_logit, dx_b, dy_b, sin_rel, cos_rel, u_b, v_b]``.
        """
        if self.n_frames == 2 and x.shape[1] == 3:
            x = torch.cat([x, x], dim=1)
        b = x.shape[0]
        coords = self.coord_grid.expand(b, -1, -1, -1)
        h1 = self.conv1(torch.cat([x, coords], dim=1))
        h2 = self.conv2(h1)
        h3 = self.conv3(h2)  # (B, 64, 12, 16)
        opp_uv_m11 = self.opp_softmax(self.opp_attn(h3))  # (B, 2) in [-1, 1]
        opp_uv = 0.5 * (opp_uv_m11 + 1.0)  # [0, 1]

        h4 = self.conv4(h3)
        h5 = self.conv5(h4)  # (B, 48, 6, 8)
        sp = self.spatial_softmax(h5)  # (B, 96)
        gap = h5.mean(dim=(2, 3))      # (B, 48)
        out8 = self.head(torch.cat([sp, gap, opp_uv_m11], dim=-1))
        return torch.cat([out8, opp_uv], dim=-1)

    @torch.no_grad()
    def predict_frame(
        self,
        frame_hwc_u8: np.ndarray,
        device: torch.device | str = "cpu",
        prev_frame_hwc_u8: np.ndarray | None = None,
    ) -> EgoObservation:
        """Run inference on uint8 RGB ``(H, W, 3)`` (and optional ``prev_frame`` for 2-frame encoders)."""
        img = frame_hwc_u8
        if img.shape[0] != self.img_h or img.shape[1] != self.img_w:
            img = preprocess_real_frame(img, self.img_w, self.img_h)
        if not img.flags.writeable:
            img = img.copy()
        x_curr = torch.from_numpy(img).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if self.n_frames == 2:
            if prev_frame_hwc_u8 is None:
                x = torch.cat([x_curr, x_curr], dim=1)
            else:
                pimg = prev_frame_hwc_u8
                if pimg.shape[0] != self.img_h or pimg.shape[1] != self.img_w:
                    pimg = preprocess_real_frame(pimg, self.img_w, self.img_h)
                if not pimg.flags.writeable:
                    pimg = pimg.copy()
                x_prev = torch.from_numpy(pimg).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                x = torch.cat([x_prev, x_curr], dim=1)
        else:
            x = x_curr
        raw = self.forward(x)[0].cpu().numpy()
        p_ring = float(1.0 / (1.0 + math.exp(-float(np.clip(raw[2], -30.0, 30.0)))))
        p_vis = float(1.0 / (1.0 + math.exp(-float(np.clip(raw[3], -30.0, 30.0)))))
        sr, cr = float(raw[6]), float(raw[7])
        nrm = math.hypot(sr, cr)
        if nrm > 1e-6:
            sr /= nrm
            cr /= nrm
        else:
            sr, cr = 0.0, 1.0
        return EgoObservation(
            cx_ego=float(raw[0]),
            cy_ego=float(raw[1]),
            p_ring=p_ring,
            p_vis=p_vis,
            dx_b=float(raw[4]),
            dy_b=float(raw[5]),
            sin_rel=sr,
            cos_rel=cr,
            u_b=float(np.clip(raw[8], 0.0, 1.0)),
            v_b=float(np.clip(raw[9], 0.0, 1.0)),
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_encoder(model: WspEgoEncoder, path: str | Path, meta: dict[str, Any] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "img_h": model.img_h,
        "img_w": model.img_w,
        "n_frames": model.n_frames,
        "meta": meta or {},
    }
    torch.save(payload, p)


def load_encoder(path: str | Path, device: str | torch.device = "cpu") -> WspEgoEncoder:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    sd = payload["state_dict"]
    in_ch = int(sd["conv1.0.weight"].shape[1])
    n_frames = int(payload.get("n_frames", max(1, (in_ch - 2) // 3)))
    model = WspEgoEncoder(img_h=int(payload.get("img_h", ENC_H)), img_w=int(payload.get("img_w", ENC_W)), n_frames=n_frames)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model


def export_encoder(model: WspEgoEncoder, out_dir: str | Path) -> dict[str, str]:
    """Export trained encoder to TorchScript (always) and ONNX (when ``onnx`` is installed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_cpu = WspEgoEncoder(model.img_h, model.img_w, n_frames=model.n_frames)
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model_cpu.eval()
    dummy = torch.zeros(1, 3 * model.n_frames, model.img_h, model.img_w, dtype=torch.float32)

    exported: dict[str, str] = {}
    ts_path = out / "wsp_encoder.ts"
    traced = torch.jit.trace(model_cpu, dummy)
    traced.save(str(ts_path))
    exported["torchscript"] = str(ts_path)

    onnx_path = out / "wsp_encoder.onnx"
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["rgb_01"],
            output_names=["ego_pred"],
            opset_version=17,
            dynamo=False,
        )
        exported["onnx"] = str(onnx_path)
    except Exception as exc:
        exported["onnx_skipped"] = f"{type(exc).__name__}: {exc}"
    return exported


# ======================================================================
# Parallel Mix-Dataset Generation (50% Random Poses + 50% Combat Rollouts)
# ======================================================================

def _pack_label(lbl: dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            lbl["cx_ego"],
            lbl["cy_ego"],
            1.0 if lbl["ring_visible"] else 0.0,
            1.0 if lbl["opp_visible"] else 0.0,
            lbl["dx_b"],
            lbl["dy_b"],
            lbl["sin_rel"],
            lbl["cos_rel"],
            lbl["u_b"],
            lbl["v_b"],
        ],
        dtype=np.float32,
    )


def _sample_random_pose_pair(rng: np.random.Generator, ring_r: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Sample diverse in-arena 2-bot poses covering close-up, mid, far, near-edge & out-of-FOV."""
    # Bot A anywhere in arena (slightly biased to include near-ring views)
    u_r = float(rng.random())
    ra = (ring_r - 0.05) * (u_r ** 0.45)
    ang_a = float(rng.uniform(0.0, 2.0 * math.pi))
    ax, ay = ra * math.cos(ang_a), ra * math.sin(ang_a)
    ya = float(rng.uniform(-math.pi, math.pi))

    mode = float(rng.random())
    for _ in range(25):
        if mode < 0.65:
            # Opponent inside camera FOV (16 cm close-up .. 145 cm far)
            dist = float(rng.uniform(0.17, 1.38))
            bearing = float(rng.uniform(-math.radians(60.0), math.radians(60.0)))
            ang = ya + bearing
            bx = ax + dist * math.cos(ang)
            by = ay + dist * math.sin(ang)
        elif mode < 0.85:
            # Opponent outside camera FOV (teaches negative detection p_vis = 0)
            dist = float(rng.uniform(0.24, 1.30))
            bearing = float(rng.choice([-1.0, 1.0]) * rng.uniform(math.radians(68.0), math.pi))
            ang = ya + bearing
            bx = ax + dist * math.cos(ang)
            by = ay + dist * math.sin(ang)
        else:
            # Close-up clash / edge-of-FOV stress poses
            dist = float(rng.uniform(0.17, 0.34))
            bearing = float(rng.uniform(-math.radians(78.0), math.radians(78.0)))
            ang = ya + bearing
            bx = ax + dist * math.cos(ang)
            by = ay + dist * math.sin(ang)

        if math.hypot(bx, by) <= ring_r + 0.04 and math.hypot(bx - ax, by - ay) >= 0.165:
            yb = float(rng.uniform(-math.pi, math.pi))
            return (ax, ay, ya), (bx, by, yb)

    # Fallback safe opposite placement
    return (ax, ay, ya), (-0.5 * ax, -0.5 * ay, float(rng.uniform(-math.pi, math.pi)))


def _sample_close_occlusion_pair(rng: np.random.Generator, ring_r: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Sample close-contact & near-edge occlusion poses (17-34 cm) so c_ego stays accurate behind an opponent."""
    u_r = float(rng.random())
    ra = (ring_r - 0.03) * (0.35 + 0.65 * (u_r ** 0.5))  # bias toward mid-to-outer ring (0.28..0.76 m)
    ang_a = float(rng.uniform(0.0, 2.0 * math.pi))
    ax, ay = ra * math.cos(ang_a), ra * math.sin(ang_a)
    ya = float(rng.uniform(-math.pi, math.pi))
    for _ in range(25):
        dist = float(rng.uniform(0.175, 0.34))
        bearing = float(rng.uniform(-math.radians(42.0), math.radians(42.0)))
        ang = ya + bearing
        bx = ax + dist * math.cos(ang)
        by = ay + dist * math.sin(ang)
        if math.hypot(bx, by) <= ring_r + 0.04:
            yb = float(rng.uniform(-math.pi, math.pi))
            return (ax, ay, ya), (bx, by, yb)
    return _sample_random_pose_pair(rng, ring_r)


def _collect_worker(args: tuple[int, int, int, int, int, str]) -> str:
    worker_id, n_frames, seed, img_w, img_h, out_dir = args
    os.environ.setdefault("MUJOCO_GL", "egl")

    from sumosim.env import JetBotSumoEnv
    from sumosim.opponents import ScriptedSumoOpponent

    rng = np.random.default_rng(seed + worker_id * 100003)
    env = JetBotSumoEnv(
        img_width=img_w,
        img_height=img_h,
        opponent_mode="mixed",
        opponent_strength=0.85,
        randomize=True,
        max_steps=160,
    )
    sparring = ScriptedSumoOpponent(strength=0.85, vary_style=True)

    # Store consecutive 2-frame Sim-only pairs: [prev_rgb, curr_rgb] (never any real footage!)
    prev_imgs = np.empty((n_frames, img_h, img_w, 3), dtype=np.uint8)
    imgs = np.empty((n_frames, img_h, img_w, 3), dtype=np.uint8)
    labels = np.empty((n_frames, LABEL_DIM), dtype=np.float32)

    n_random = int(0.30 * n_frames)
    n_occ = int(0.20 * n_frames)
    idx = 0
    ep_seed = seed + worker_id * 10000
    try:
        # Part 1 (30%): diverse randomized poses stepped forward 1-2 MuJoCo ticks for true 50 ms optical flow
        while idx < n_random:
            env.reset(seed=ep_seed)
            ep_seed += 1
            batch = min(16, n_random - idx)
            for _ in range(batch):
                pa, pb = _sample_random_pose_pair(rng, env.ring_radius)
                yr = float(rng.normal(0.0, 4.5)) if rng.random() < 0.55 else 0.0
                obs0, _ = env.render_pose(pa, pb, yaw_rate_a=yr)
                # Real 50 ms MuJoCo step gives authentic 2-frame visual motion + blur
                u_a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                u_b = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                env._duty["bot_a"] = u_a.astype(np.float64)
                env._duty["bot_b"] = u_b.astype(np.float64)
                obs1, _, _, _, _ = env.step_both(u_a, u_b)
                prev_imgs[idx] = obs0
                imgs[idx] = obs1
                labels[idx] = _pack_label(env.get_ego_labels("bot_a"))
                idx += 1

        # Part 2 (20%): targeted close-contact & near-edge ring occlusion bursts (teaches c_ego behind opponents!)
        while idx < n_random + n_occ:
            env.reset(seed=ep_seed)
            ep_seed += 1
            batch = min(10, n_random + n_occ - idx)
            for _ in range(batch):
                pa, pb = _sample_close_occlusion_pair(rng, env.ring_radius)
                obs_prev, _ = env.render_pose(pa, pb, yaw_rate_a=0.0)
                u_a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                u_b = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                env._duty["bot_a"] = u_a.astype(np.float64)
                env._duty["bot_b"] = u_b.astype(np.float64)
                obs_curr, _, _, _, _ = env.step_both(u_a, u_b)
                prev_imgs[idx] = obs_prev
                imgs[idx] = obs_curr
                labels[idx] = _pack_label(env.get_ego_labels("bot_a"))
                idx += 1

        # Part 3 (50%): dynamic MuJoCo combat rollouts (true consecutive frames, clashes, edge saves & motion blur)
        while idx < n_frames:
            obs, _ = env.reset(seed=ep_seed)
            ep_seed += 1
            sparring.reset(rng)
            prev_obs = obs
            prev_imgs[idx] = prev_obs
            imgs[idx] = obs
            labels[idx] = _pack_label(env.get_ego_labels("bot_a"))
            idx += 1
            done = False
            while not done and idx < n_frames:
                sa = env._get_bot_state(env._bot_a_body_id)
                sb = env._get_bot_state(env._bot_b_body_id)
                if rng.random() < 0.14:
                    act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                else:
                    act = sparring.act(None, sa, sb, env.ring_radius)
                obs, _, term, trunc, _ = env.step(act)
                done = term or trunc
                prev_imgs[idx] = prev_obs
                imgs[idx] = obs
                labels[idx] = _pack_label(env.get_ego_labels("bot_a"))
                prev_obs = obs
                idx += 1
    finally:
        env.close()

    shard_path = Path(out_dir) / f"shard_{worker_id:02d}.npz"
    np.savez(shard_path, prev_images=prev_imgs, images=imgs, labels=labels)
    return str(shard_path)


def collect_mix_dataset(
    n_frames: int = 80000,
    n_workers: int = 8,
    seed: int = 42,
    out_dir: str | Path = DEFAULT_ENC_DIR / "dataset",
    img_w: int = ENC_W,
    img_h: int = ENC_H,
) -> Path:
    """Collect a parallel 50/50 Mix-Dataset (randomized poses + dynamic combat rollouts)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(n_workers), n_frames))
    per_w = [n_frames // n_workers + (1 if i < n_frames % n_workers else 0) for i in range(n_workers)]
    jobs = [(i, cnt, seed, img_w, img_h, str(out)) for i, cnt in enumerate(per_w)]

    t0 = time.perf_counter()
    print(f"Collecting {n_frames} frames ({img_w}x{img_h}, 50% random poses + 50% combat rollouts) on {n_workers} workers...")
    if n_workers == 1:
        shards = [_collect_worker(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            shards = list(pool.map(_collect_worker, jobs))
    dt = time.perf_counter() - t0
    print(f"Collected {n_frames} frames into {len(shards)} shards in {dt:.1f}s ({n_frames / max(dt, 1e-3):.0f} fps)")
    return out


# ======================================================================
# Dataset, Sim2Real Augmentations & Supervised Trainer
# ======================================================================

class EgoDataset(Dataset):
    """In-memory 2-frame dataset with consistent horizontal-flip symmetry & Sim2Real photometric augmentations."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        prev_images: np.ndarray | None = None,
        augment: bool = True,
    ) -> None:
        self.images = images            # (N, H, W, 3) uint8
        self.prev_images = prev_images  # (N, H, W, 3) uint8 or None (legacy 1-frame)
        self.labels = labels            # (N, 10) float32
        self.augment = bool(augment)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32) * (1.0 / 255.0)
        lbl = self.labels[idx].copy()
        two_frame = self.prev_images is not None
        if two_frame:
            # 8% duplicate-frame dropout teaches robust t=0 single-frame fallback
            if self.augment and np.random.random() < 0.08:
                prev = img.copy()
            else:
                prev = self.prev_images[idx].astype(np.float32) * (1.0 / 255.0)

        if self.augment:
            # 1. Exact horizontal-flip symmetry applied consistently to BOTH frames
            if np.random.random() < 0.5:
                img = img[:, ::-1, :].copy()
                if two_frame:
                    prev = prev[:, ::-1, :].copy()
                lbl[1] = -lbl[1]          # cy_ego
                lbl[5] = -lbl[5]          # dy_b
                lbl[6] = -lbl[6]          # sin_rel
                lbl[8] = 1.0 - lbl[8]     # u_b

            # 2. Consistent Sim2Real photometric jitter (brightness, contrast, gamma, RGB tint)
            if np.random.random() < 0.85:
                gain = np.random.uniform(0.75, 1.28)
                bias = np.random.uniform(-0.07, 0.07)
                rgb_tint = np.random.uniform(0.90, 1.12, size=(1, 1, 3)).astype(np.float32)
                scale = gain * rgb_tint
                img = img * scale + bias
                if two_frame:
                    prev = prev * scale + bias
                if np.random.random() < 0.4:
                    gamma = np.random.uniform(0.80, 1.25)
                    img = np.power(np.clip(img, 1e-4, 1.0), gamma)
                    if two_frame:
                        prev = np.power(np.clip(prev, 1e-4, 1.0), gamma)

            # 3. Subtle lighting gradient / floor glare simulation
            if np.random.random() < 0.35:
                h, w, _ = img.shape
                gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
                gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
                ang = np.random.uniform(0.0, 2.0 * math.pi)
                amp = np.random.uniform(-0.10, 0.10)
                grad = amp * (math.cos(ang) * gx + math.sin(ang) * gy)[..., None]
                img = img + grad
                if two_frame:
                    prev = prev + grad

            # 4. Independent per-frame sensor noise
            if np.random.random() < 0.65:
                std = np.random.uniform(0.004, 0.030)
                img = img + np.random.normal(0.0, std, img.shape).astype(np.float32)
                if two_frame:
                    prev = prev + np.random.normal(0.0, std, prev.shape).astype(np.float32)

            # 5. Random small distractor cutout (feet, cables, reflections)
            if np.random.random() < 0.25:
                h, w, _ = img.shape
                ch = int(np.random.randint(8, 22))
                cw = int(np.random.randint(8, 26))
                y0 = int(np.random.randint(0, h - ch))
                x0 = int(np.random.randint(0, w - cw))
                patch = np.random.uniform(0.05, 0.85, size=(1, 1, 3)).astype(np.float32)
                img[y0 : y0 + ch, x0 : x0 + cw] = patch
                if two_frame and np.random.random() < 0.5:
                    prev[y0 : y0 + ch, x0 : x0 + cw] = patch

            img = np.clip(img, 0.0, 1.0)
            if two_frame:
                prev = np.clip(prev, 0.0, 1.0)

        if two_frame:
            stacked = np.concatenate([prev.transpose(2, 0, 1), img.transpose(2, 0, 1)], axis=0)
            x = torch.from_numpy(np.ascontiguousarray(stacked))
        else:
            x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        y = torch.from_numpy(lbl)
        return x, y


def _encoder_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-task masked loss for the 10D Ego-Encoder output."""
    ring_vis = target[:, 2]  # 0 or 1
    opp_vis = target[:, 3]   # 0 or 1

    loss_ring_cls = F.binary_cross_entropy_with_logits(pred[:, 2], ring_vis)
    loss_vis_cls = F.binary_cross_entropy_with_logits(pred[:, 3], opp_vis)

    # Arena center vector loss (masked to frames where white ring is visible)
    r_mask = ring_vis.unsqueeze(-1)
    r_denom = r_mask.sum().clamp(min=1.0)
    loss_c = (F.smooth_l1_loss(pred[:, 0:2], target[:, 0:2], beta=0.05, reduction="none") * r_mask).sum() / (2.0 * r_denom)

    # Opponent relative position, relative yaw & auxiliary 2D keypoint (masked to visible opponent)
    o_mask = opp_vis.unsqueeze(-1)
    o_denom = o_mask.sum().clamp(min=1.0)
    loss_d = (F.smooth_l1_loss(pred[:, 4:6], target[:, 4:6], beta=0.05, reduction="none") * o_mask).sum() / (2.0 * o_denom)
    loss_yaw = (F.mse_loss(pred[:, 6:8], target[:, 6:8], reduction="none") * o_mask).sum() / (2.0 * o_denom)
    loss_uv = (F.smooth_l1_loss(pred[:, 8:10], target[:, 8:10], beta=0.03, reduction="none") * o_mask).sum() / (2.0 * o_denom)

    total = 8.0 * loss_c + 10.0 * loss_d + 2.0 * loss_yaw + 4.0 * loss_uv + 1.0 * loss_vis_cls + 0.6 * loss_ring_cls
    stats = {
        "loss": float(total.item()),
        "c_l1": float(loss_c.item()),
        "d_l1": float(loss_d.item()),
        "vis_bce": float(loss_vis_cls.item()),
    }
    return total, stats


def load_dataset_shards(dataset_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    shards = sorted(Path(dataset_dir).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz files found in {dataset_dir}")
    imgs_list, prev_list, lbls_list = [], [], []
    has_prev = True
    for sp in shards:
        d = np.load(sp)
        imgs_list.append(d["images"])
        lbls_list.append(d["labels"])
        if "prev_images" in d:
            prev_list.append(d["prev_images"])
        else:
            has_prev = False
    prev_all = np.concatenate(prev_list, axis=0) if (has_prev and prev_list) else None
    return np.concatenate(imgs_list, axis=0), np.concatenate(lbls_list, axis=0), prev_all


def train_encoder(
    dataset_dir: str | Path,
    out_dir: str | Path = DEFAULT_ENC_DIR,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2e-3,
    device: str = "auto",
    seed: int = 42,
) -> tuple[WspEgoEncoder, dict[str, float]]:
    """Train ``WspEgoEncoder`` on a Sim-only Mix-Dataset, save best weights, and export TorchScript/ONNX."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))

    images, labels, prev_images = load_dataset_shards(dataset_dir)
    n_frames = 2 if prev_images is not None else 1
    n = len(images)
    perm = np.random.default_rng(seed).permutation(n)
    n_val = max(1, int(0.10 * n))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    ds_tr = EgoDataset(images[tr_idx], labels[tr_idx], prev_images[tr_idx] if prev_images is not None else None, augment=True)
    ds_va = EgoDataset(images[va_idx], labels[va_idx], prev_images[va_idx] if prev_images is not None else None, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=min(4, os.cpu_count() or 1), pin_memory=(dev.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=min(2, os.cpu_count() or 1), pin_memory=(dev.type == "cuda"))

    model = WspEgoEncoder(img_h=images.shape[1], img_w=images.shape[2], n_frames=n_frames).to(dev)
    print(f"Training {n_frames}-frame WspEgoEncoder ({count_parameters(model):,} params) on {dev} | train={len(ds_tr)} val={len(ds_va)}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "wsp_encoder.pt"

    best_val = float("inf")
    best_metrics: dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for xb, yb in dl_tr:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss, _ = _encoder_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        # Validation metrics in physical units (cm, deg, accuracy)
        model.eval()
        va_loss = 0.0
        va_b = 0
        c_errs, d_errs, yaw_errs = [], [], []
        vis_ok = ring_ok = tot = 0
        with torch.no_grad():
            for xb, yb in dl_va:
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                pred = model(xb)
                loss, _ = _encoder_loss(pred, yb)
                va_loss += float(loss.item())
                va_b += 1

                p_np = pred.cpu().numpy()
                y_np = yb.cpu().numpy()
                tot += len(y_np)
                vis_ok += int(((p_np[:, 3] >= 0.0) == (y_np[:, 3] >= 0.5)).sum())
                ring_ok += int(((p_np[:, 2] >= 0.0) == (y_np[:, 2] >= 0.5)).sum())

                rm = y_np[:, 2] >= 0.5
                if rm.any():
                    c_errs.append(np.hypot(p_np[rm, 0] - y_np[rm, 0], p_np[rm, 1] - y_np[rm, 1]) * 100.0)
                om = y_np[:, 3] >= 0.5
                if om.any():
                    d_errs.append(np.hypot(p_np[om, 4] - y_np[om, 4], p_np[om, 5] - y_np[om, 5]) * 100.0)
                    yp = np.arctan2(p_np[om, 6], p_np[om, 7])
                    yt = np.arctan2(y_np[om, 6], y_np[om, 7])
                    dy = np.abs((yp - yt + np.pi) % (2.0 * np.pi) - np.pi)
                    yaw_errs.append(np.rad2deg(dy))

        va_loss /= max(va_b, 1)
        c_mae = float(np.concatenate(c_errs).mean()) if c_errs else 0.0
        d_mae = float(np.concatenate(d_errs).mean()) if d_errs else 0.0
        yaw_mae = float(np.concatenate(yaw_errs).mean()) if yaw_errs else 0.0
        vis_acc = 100.0 * vis_ok / max(tot, 1)
        ring_acc = 100.0 * ring_ok / max(tot, 1)

        if va_loss < best_val:
            best_val = va_loss
            best_metrics = {
                "val_loss": va_loss,
                "c_ego_mae_cm": c_mae,
                "opp_pos_mae_cm": d_mae,
                "opp_yaw_mae_deg": yaw_mae,
                "opp_vis_acc_pct": vis_acc,
                "ring_vis_acc_pct": ring_acc,
            }
            save_encoder(model, ckpt_path, meta=best_metrics)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:2d}/{epochs}: tr={tr_loss / max(n_b, 1):.4f} va={va_loss:.4f} | "
                f"c_ego={c_mae:.2f}cm opp={d_mae:.2f}cm yaw={yaw_mae:.1f}deg vis={vis_acc:.1f}% ring={ring_acc:.1f}%"
            )

    best_model = load_encoder(ckpt_path, device="cpu")
    exported = export_encoder(best_model, out_path)
    (out_path / "encoder_metrics.json").write_text(
        json.dumps({"metrics": best_metrics, "exported": exported, "params": count_parameters(best_model)}, indent=2) + "\n"
    )
    print(f"Saved best encoder to {ckpt_path} | exports: {exported}")
    return best_model, best_metrics


# ======================================================================
# Sim2Real Visual Diagnostic Overlay on Real JetBot Recordings
# ======================================================================

def _draw_ego_radar(obs: EgoObservation, size: int = 240, ring_radius: float = ARENA_RADIUS) -> Image.Image:
    """Draw a top-down ego-frame radar (our bot at center facing UP, predicted ring + opponent)."""
    im = Image.new("RGB", (size, size), (22, 24, 28))
    draw = ImageDraw.Draw(im)
    cx_px, cy_px = size // 2, int(size * 0.56)
    scale = (size * 0.36) / ring_radius  # pixels per meter

    def to_px(x_fwd: float, y_left: float) -> tuple[int, int]:
        # Ego +x is UP, +y is LEFT
        return int(round(cx_px - y_left * scale)), int(round(cy_px - x_fwd * scale))

    # Draw 125-deg FOV cone lines
    for sgn in (-1.0, 1.0):
        ang = sgn * math.radians(62.5)
        ex, ey = to_px(1.1 * math.cos(ang), 1.1 * math.sin(ang))
        draw.line([(cx_px, cy_px), (ex, ey)], fill=(55, 65, 80), width=1)

    # Predicted arena white ring centered at (cx_ego, cy_ego)
    rcx, rcy = to_px(obs.cx_ego, obs.cy_ego)
    rr = int(round(ring_radius * scale))
    ring_col = (240, 240, 245) if obs.p_ring >= 0.5 else (110, 110, 120)
    draw.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=ring_col, width=2)
    draw.ellipse([rcx - 3, rcy - 3, rcx + 3, rcy + 3], fill=ring_col)

    # Our JetBot (green triangle facing up)
    draw.polygon([(cx_px, cy_px - 10), (cx_px - 7, cy_px + 7), (cx_px + 7, cy_px + 7)], fill=(70, 210, 95))

    # Predicted opponent (red/orange box + heading arrow)
    if obs.p_vis >= 0.4:
        bx, by = to_px(obs.dx_b, obs.dy_b)
        col = (245, 75, 65) if obs.p_vis >= 0.5 else (230, 165, 50)
        draw.ellipse([bx - 8, by - 8, bx + 8, by + 8], fill=col, outline=(255, 255, 255))
        hx, hy = to_px(obs.dx_b + 0.16 * obs.cos_rel, obs.dy_b + 0.16 * obs.sin_rel)
        draw.line([(bx, by), (hx, hy)], fill=(255, 230, 90), width=2)

    draw.text((8, 6), f"p_ring={obs.p_ring:.2f} r_a={math.hypot(obs.cx_ego, obs.cy_ego):.2f}m", fill=(220, 225, 235))
    draw.text((8, 20), f"p_vis={obs.p_vis:.2f} d_b={math.hypot(obs.dx_b, obs.dy_b):.2f}m", fill=(245, 160, 140))
    return im


def render_real_recording_overlay(
    encoder: WspEgoEncoder,
    recordings_dir: str | Path,
    out_video: str | Path,
    max_frames_per_run: int = 180,
    stride: int = 3,
    device: str = "cpu",
) -> Path | None:
    """Run ``WspEgoEncoder`` on real lab JetBot recordings (``video.mkv`` or ``frames/*.jpg``) and save an overlay MP4."""
    rec_root = Path(recordings_dir)
    if not rec_root.exists():
        return None
    run_dirs = sorted(
        p for p in rec_root.iterdir()
        if p.is_dir() and ((p / "video.mkv").exists() or (p / "video.mp4").exists() or (p / "frames").is_dir())
    )
    if not run_dirs:
        return None

    encoder = encoder.to(device).eval()
    frames_out: list[np.ndarray] = []
    cam_w, cam_h = 320, 240
    step = max(1, int(stride))

    for rdir in run_dirs:
        # Keep genuine consecutive ~50ms frame pairs (prev_raw, curr_raw) even when subsampling output video!
        raw_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        vid_path = (rdir / "video.mkv") if (rdir / "video.mkv").exists() else (rdir / "video.mp4")
        if vid_path.exists():
            reader = imageio.get_reader(str(vid_path))
            try:
                prev_raw: np.ndarray | None = None
                for idx, frm in enumerate(reader):
                    curr_raw = np.asarray(frm[..., :3], dtype=np.uint8)
                    if idx % step == 0:
                        raw_pairs.append((prev_raw if prev_raw is not None else curr_raw, curr_raw))
                        if len(raw_pairs) >= max_frames_per_run:
                            break
                    prev_raw = curr_raw
            finally:
                reader.close()
        else:
            all_jpgs = sorted((rdir / "frames").glob("*.jpg"))
            for idx in range(0, len(all_jpgs), step):
                curr_raw = np.asarray(Image.open(all_jpgs[idx]).convert("RGB"), dtype=np.uint8)
                prev_idx = max(0, idx - 1)
                prev_raw = np.asarray(Image.open(all_jpgs[prev_idx]).convert("RGB"), dtype=np.uint8)
                raw_pairs.append((prev_raw, curr_raw))
                if len(raw_pairs) >= max_frames_per_run:
                    break

        for prev_rgb, raw_rgb in raw_pairs:
            prev_128 = preprocess_real_frame(prev_rgb, encoder.img_w, encoder.img_h)
            obs_128 = preprocess_real_frame(raw_rgb, encoder.img_w, encoder.img_h)
            pred = encoder.predict_frame(obs_128, device=device, prev_frame_hwc_u8=prev_128)

            left = Image.fromarray(raw_rgb).resize((cam_w, cam_h), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(left)
            if pred.p_vis >= 0.45:
                px = int(round(pred.u_b * cam_w))
                py = int(round(pred.v_b * cam_h))
                col = (255, 65, 55) if pred.p_vis >= 0.5 else (255, 190, 40)
                draw.ellipse([px - 10, py - 10, px + 10, py + 10], outline=col, width=2)
                draw.line([(px - 14, py), (px + 14, py)], fill=col, width=1)
                draw.line([(px, py - 14), (px, py + 14)], fill=col, width=1)
            draw.rectangle([0, 0, cam_w, 22], fill=(0, 0, 0))
            draw.text((6, 5), f"REAL {rdir.name} | vis={pred.p_vis:.2f} ring={pred.p_ring:.2f}", fill=(255, 255, 255))

            right = _draw_ego_radar(pred, size=cam_h)
            canvas = Image.new("RGB", (cam_w + cam_h, cam_h))
            canvas.paste(left, (0, 0))
            canvas.paste(right, (cam_w, 0))
            frames_out.append(np.asarray(canvas, dtype=np.uint8))

    if not frames_out:
        return None
    out_p = Path(out_video)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_p), frames_out, fps=15)
    print(f"Saved Sim2Real real-recording diagnostic overlay ({len(frames_out)} frames) to {out_p}")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Mix-Dataset, train WSP Ego-Encoder & verify Sim2Real.")
    parser.add_argument("--frames", type=int, default=80000, help="Total Mix-Dataset frames to collect")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="Parallel MuJoCo workers")
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_ENC_DIR / "dataset"), help="Dataset shards directory")
    parser.add_argument("--skip-collect", action="store_true", help="Reuse existing dataset shards")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_ENC_DIR), help="Output directory for checkpoints & exports")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak AdamW learning rate")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cuda', 'cpu')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--real-recordings",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "assets" / "jetbot-recordings"),
        help="Optional directory of real JetBot recordings for Sim2Real overlay video",
    )
    args = parser.parse_args()

    if not args.skip_collect:
        collect_mix_dataset(
            n_frames=args.frames,
            n_workers=args.workers,
            seed=args.seed,
            out_dir=args.dataset_dir,
        )
    model, metrics = train_encoder(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
    )
    print("Final validation metrics:", json.dumps(metrics, indent=2))
    if args.real_recordings and Path(args.real_recordings).exists():
        render_real_recording_overlay(
            model,
            args.real_recordings,
            Path(args.out_dir) / "sim2real_real_recordings_overlay.mp4",
        )


if __name__ == "__main__":
    main()
