"""Measure the real robot from teleop recordings and check the simulation against them.

Recordings come from ~/workspace/jetbot (jetbot.py, button A): video.mkv (MJPEG 640x480),
frames.csv (capture time per frame, bot clock) and actions.csv (motor commands as they reached
the driver, bot clock). Needs ffmpeg.

REC is a recording folder, or its name inside $SUMOSIM_RECORDINGS (default
~/workspace/jetbot/recordings), or ``arena`` for the three arena runs of 2026-12-16 that the
values in sumosim.realism come from.

    python -m sumosim.calibrate turn   REC [REC ...]   # dead time, lag and turn gain of the drive
    python -m sumosim.calibrate spins  REC [REC ...]   # find full turns -> image pixels per 360 deg
    python -m sumosim.calibrate lens   REC [REC ...]   # fisheye focal length, distortion, pitch
    python -m sumosim.calibrate colors REC [REC ...]   # floor/line colours and the colour shading
    python -m sumosim.calibrate replay REC [REC ...]   # drive the sim with the recorded commands
                                                       # and compare its turning with the video

The lens is self-calibrated: the image flow of a pure rotation does not depend on depth, so the
flow measured in many small tiles during in-place turns fixes focal length, distortion and pitch.
Best input: slow in-place turns (several full turns each way) with nothing close to the camera.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np

W, H = 320, 240          # analysis resolution (half of the camera's 640x480)
BAND = (20, 140)         # rows used for the global rotation estimate (room above the floor)

DEFAULT_RECORDINGS = "~/workspace/jetbot/recordings"
# The arena runs of 2026-12-16 behind the values in sumosim.realism (16-49-29 is carpet, elsewhere)
ARENA_RUNS = ("2026-12-16_16-50-35", "2026-12-16_16-51-35", "2026-12-16_16-53-04")


def recordings_dir() -> Path:
    """Folder that holds the recordings: $SUMOSIM_RECORDINGS, else the jetbot repo's recordings."""
    return Path(os.environ.get("SUMOSIM_RECORDINGS", DEFAULT_RECORDINGS)).expanduser()


def resolve_recordings(args: list[str]) -> list[Path]:
    """Recording folders from paths, names inside ``recordings_dir()``, or ``arena`` (ARENA_RUNS)."""
    out = []
    for arg in args:
        for name in ARENA_RUNS if arg == "arena" else (arg,):
            path = Path(name).expanduser()
            if not (path / "frames.csv").exists():
                path = recordings_dir() / name
            if not (path / "frames.csv").exists():
                raise FileNotFoundError(f"recording {name!r} not found, neither as a path nor in {recordings_dir()} "
                                        f"(set SUMOSIM_RECORDINGS to the folder with the recordings)")
            out.append(path)
    return out


# ----------------------------------------------------------------------------- loading
def decode(rec: Path, w: int = W, h: int = H, gray: bool = True) -> np.ndarray:
    """All frames of video.mkv, one per row of frames.csv (no frame dropping or duplication)."""
    fmt = "gray" if gray else "rgb24"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(rec / "video.mkv"), "-fps_mode", "passthrough",
           "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", fmt, "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    ch = 1 if gray else 3
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, ch)
    return frames[..., 0] if gray else frames


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


class Recording:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.frames_csv = read_csv(self.path / "frames.csv")
        self.actions = read_csv(self.path / "actions.csv")
        self._gray: np.ndarray | None = None
        self._motion: dict[str, np.ndarray] | None = None

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def t(self) -> np.ndarray:
        return self.frames_csv["t"]

    def gray(self) -> np.ndarray:
        if self._gray is None:
            self._gray = decode(self.path).astype(np.float32)
            if len(self._gray) != len(self.t):
                raise RuntimeError(f"{self.name}: {len(self._gray)} frames decoded, frames.csv has {len(self.t)}")
        return self._gray

    def motion(self) -> dict[str, np.ndarray]:
        """Global image shift between consecutive frames (upper band), with correlation peak."""
        if self._motion is None:
            cache = Path.home() / ".cache" / "sumosim" / f"{self.name}_motion.npz"
            if cache.exists():
                self._motion = dict(np.load(cache))
            else:
                g = self.gray()[:, BAND[0]:BAND[1]]
                win = np.outer(np.hanning(g.shape[1]), np.hanning(W)).astype(np.float32)
                n = len(g)
                dx, dy, pk = np.zeros(n), np.zeros(n), np.zeros(n)
                for k in range(1, n):
                    dx[k], dy[k], pk[k] = phase_shift(g[k - 1], g[k], win)
                self._motion = {"dx": dx, "dy": dy, "pk": pk}
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, **self._motion)
        return self._motion

    def usable(self, min_peak: float = 0.12) -> np.ndarray:
        """Frames whose shift estimate is trustworthy (no gap, lens not covered)."""
        m = self.motion()
        ok = np.zeros(len(self.t), bool)
        ok[1:] = (m["pk"][1:] > min_peak) & (np.diff(self.frames_csv["camera_frame"]) == 1)
        return ok


def phase_shift(a: np.ndarray, b: np.ndarray, win: np.ndarray) -> tuple[float, float, float]:
    """Shift (dx, dy) in pixels that moves image a onto image b, and the correlation peak."""
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.fft.irfft2(r, s=a.shape)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape
    peak = float(c[iy, ix])

    def sub(cm: float, c0: float, cp: float) -> float:
        d = cm - 2 * c0 + cp
        return 0.0 if d == 0 else 0.5 * (cm - cp) / d

    x = ix + sub(c[iy, (ix - 1) % w], peak, c[iy, (ix + 1) % w])
    y = iy + sub(c[(iy - 1) % h, ix], peak, c[(iy + 1) % h, ix])
    if x > w / 2:
        x -= w
    if y > h / 2:
        y -= h
    return float(x), float(y), peak


# ----------------------------------------------------------------------------- drive dynamics
def first_order_shift(t_cmd: np.ndarray, u: np.ndarray, t_frames: np.ndarray, dead: float, tau: float,
                      deadband: float) -> np.ndarray:
    """Integral over each frame interval of a dead-time + first-order response to the
    piecewise-constant command u (exact, no time stepping)."""
    g = np.sign(u) * np.maximum(0.0, np.abs(u) - deadband)
    tc = np.concatenate([[-1e3], t_cmd + dead])
    gs = np.concatenate([[0.0], g])
    n = len(tc)
    y0, Y0 = np.zeros(n), np.zeros(n)
    for k in range(n - 1):
        dt = tc[k + 1] - tc[k]
        if tau > 0:
            e = np.exp(-dt / tau)
            y0[k + 1] = gs[k] + (y0[k] - gs[k]) * e
            Y0[k + 1] = Y0[k] + gs[k] * dt + (y0[k] - gs[k]) * tau * (1 - e)
        else:
            y0[k + 1] = gs[k]
            Y0[k + 1] = Y0[k] + gs[k] * dt

    def integ(t: np.ndarray) -> np.ndarray:
        k = np.clip(np.searchsorted(tc, t, side="right") - 1, 0, n - 1)
        s = t - tc[k]
        if tau > 0:
            return Y0[k] + gs[k] * s + (y0[k] - gs[k]) * tau * (1 - np.exp(-s / tau))
        return Y0[k] + gs[k] * s

    out = np.zeros(len(t_frames))
    out[1:] = integ(t_frames[1:]) - integ(t_frames[:-1])
    return out


def turn_command(rec: Recording) -> np.ndarray:
    """(left - right) / 2: positive = turning right (clockwise seen from above)."""
    return 0.5 * (rec.actions["left"] - rec.actions["right"])


def fit_turn(recs: list[Recording]) -> dict[str, float]:
    """Fit image rotation = -K * lag(deadband(turn command)) to the recordings."""
    data = [(r, r.usable(), r.motion()) for r in recs]

    def evaluate(dead: float, tau: float, db: float, keep=None):
        X = np.concatenate([first_order_shift(r.actions["t"], turn_command(r), r.t, dead, tau, db)[ok] for r, ok, _ in data])
        Y = np.concatenate([-m["dx"][ok] for r, ok, m in data])
        sel = np.ones(len(X), bool) if keep is None else keep
        K = float(X[sel] @ Y[sel] / (X[sel] @ X[sel]))
        return K, Y - K * X, X, Y

    best = None
    for dead in np.arange(0.0, 0.2001, 0.01):
        for tau in (0.0, 0.015, 0.03, 0.045, 0.06, 0.08, 0.1, 0.13, 0.16):
            for db in (0.0, 0.03, 0.06, 0.09, 0.12):
                K, res, _, _ = evaluate(dead, tau, db)
                thr = np.quantile(np.abs(res), 0.9)
                K, res, _, _ = evaluate(dead, tau, db, np.abs(res) <= thr)
                cost = float(np.sum(np.minimum(res ** 2, thr ** 2)))
                if best is None or cost < best[0]:
                    best = (cost, dead, tau, db)
    _, dead, tau, db = best
    K, res, X, Y = evaluate(dead, tau, db)
    r2 = 1 - np.sum(res ** 2) / np.sum((Y - Y.mean()) ** 2)
    return {"dead_time_s": dead, "tau_s": tau, "deadband": db, "px_per_s_per_unit": K, "r2": float(r2), "frames": len(X)}


def find_spins(rec: Recording, min_accum: float = 500.0, top: int = 5) -> list[tuple]:
    """Frame pairs that show the same view after a large accumulated rotation (full turns)."""
    g = rec.gray()[:, BAND[0]:BAND[1]]
    win = np.outer(np.hanning(g.shape[1]), np.hanning(W)).astype(np.float32)
    m = rec.motion()
    cum = np.cumsum(np.where(rec.usable(), m["dx"], 0.0))
    idx = np.arange(0, len(g), 2)
    out = []
    for i in idx:
        cand = idx[(idx > i + 40) & (np.abs(cum[idx] - cum[i]) > min_accum)]
        for j in cand:
            dx, dy, p = phase_shift(g[i], g[j], win)
            out.append((p, int(i), int(j), dx, dy, float(cum[j] - cum[i])))
    out.sort(reverse=True)
    return out[:top]


# ----------------------------------------------------------------------------- lens
def theta_from_radius(r: np.ndarray, f: float, k1: float) -> np.ndarray:
    t = r / f
    th = t.copy()
    for _ in range(8):
        th -= (th + k1 * th ** 3 - t) / (1 + 3 * k1 * th ** 2)
    return th


def unproject(px, py, f, k1, cx, cy):
    x, y = px - cx, py - cy
    rho = np.hypot(x, y) + 1e-9
    th = theta_from_radius(rho, f, k1)
    s = np.sin(th)
    return np.stack([s * x / rho, s * y / rho, np.cos(th)], -1)


def project(d, f, k1, cx, cy):
    rxy = np.hypot(d[..., 0], d[..., 1]) + 1e-12
    th = np.arctan2(rxy, d[..., 2])
    r = f * (th + k1 * th ** 3)
    return cx + r * d[..., 0] / rxy, cy + r * d[..., 1] / rxy


def tile_flows(recs: list[Recording], tile: int = 48, step: int = 24) -> np.ndarray:
    """Per-tile flow in frames of clean in-place turning. Rows: frame id, x, y, dx, dy."""
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    rows = []
    for ri, rec in enumerate(recs):
        g = rec.gray()
        m = rec.motion()
        ok = rec.usable(0.15)
        for k in np.nonzero(ok & (np.abs(m["dx"]) > 5) & (np.abs(m["dy"]) < 2))[0]:
            for y in range(tile // 2, H - tile // 2 + 1, step):
                for x in range(tile // 2, W - tile // 2 + 1, step):
                    a = g[k - 1, y - tile // 2:y + tile // 2, x - tile // 2:x + tile // 2]
                    if a.std() < 6:
                        continue
                    b = g[k, y - tile // 2:y + tile // 2, x - tile // 2:x + tile // 2]
                    dx, dy, p = phase_shift(a, b, win)
                    if p > 0.25 and abs(dx) < 20 and abs(dy) < 10:
                        rows.append((ri * 100000 + k, x + 0.5, y + 0.5, dx, dy))
    return np.array(rows)


def fit_lens(rows: np.ndarray, free=("f", "k1", "pitch", "roll"), iters: int = 30) -> dict[str, float]:
    """Fit f, k1, pitch, roll (principal point at the centre) to rotation flow fields.
    Pitch > 0 = camera looking down. Units: pixels at 320x240."""
    names = ["f", "k1", "cx", "cy", "pitch", "roll"]
    P = np.array([150.0, 0.0, W / 2, H / 2, 0.0, 0.0])
    fi = [names.index(n) for n in free]
    _, fid = np.unique(rows[:, 0], return_inverse=True)
    nf = int(fid.max()) + 1

    def up(pitch, roll):
        u = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])
        c, s = np.cos(roll), np.sin(roll)
        return np.array([c * u[0] - s * u[1], s * u[0] + c * u[1], u[2]])

    def predict(P, psi):
        f, k1, cx, cy, pitch, roll = P
        d = unproject(rows[:, 1], rows[:, 2], f, k1, cx, cy)
        k = up(pitch, roll)
        a = psi[:, None]
        d2 = d * np.cos(a) + np.cross(k[None], d) * np.sin(a) + k[None] * (d @ k)[:, None] * (1 - np.cos(a))
        qx, qy = project(d2, f, k1, cx, cy)
        return qx - rows[:, 1], qy - rows[:, 2]

    def residual(P, w, psi_f=None):
        psi_f = np.zeros(nf) if psi_f is None else psi_f.copy()
        for _ in range(4):   # per-frame rotation angle, Gauss-Newton
            px, py = predict(P, psi_f[fid])
            qx, qy = predict(P, psi_f[fid] + 1e-4)
            jx, jy = (qx - px) / 1e-4, (qy - py) / 1e-4
            rx, ry = rows[:, 3] - px, rows[:, 4] - py
            psi_f += np.bincount(fid, w * (jx * rx + jy * ry), nf) / (np.bincount(fid, w * (jx * jx + jy * jy), nf) + 1e-9)
        px, py = predict(P, psi_f[fid])
        return np.concatenate([rows[:, 3] - px, rows[:, 4] - py]), psi_f

    w = np.ones(len(rows))
    lam = 1e-2
    steps = [0.5, 0.01, 0.5, 0.5, 0.005, 0.005]
    for _ in range(iters):
        r, psi = residual(P, w)
        e = np.hypot(r[:len(rows)], r[len(rows):])
        sc = 1.4826 * np.median(e) + 1e-6
        w = np.where(e < 2 * sc, 1.0, 2 * sc / e)
        W2 = np.concatenate([w, w])
        r, psi = residual(P, w, psi)
        J = np.zeros((len(r), len(fi)))
        for j, i in enumerate(fi):
            dP = P.copy()
            dP[i] += steps[i]
            J[:, j] = (residual(dP, w, psi)[0] - r) / steps[i]
        A = J.T @ (J * W2[:, None])
        step = np.linalg.solve(A + lam * np.diag(np.diag(A)), -(J.T @ (W2 * r)))
        Pn = P.copy()
        Pn[fi] += step
        if np.sum(W2 * residual(Pn, w, psi)[0] ** 2) < np.sum(W2 * r ** 2):
            P, lam = Pn, lam * 0.3
        else:
            lam *= 10
    r, _ = residual(P, w)
    e = np.hypot(r[:len(rows)], r[len(rows):])
    out = dict(zip(names, map(float, P)))
    out.update(median_err_px=float(np.median(e)), tiles=len(rows), frames=nf)
    return out


# ----------------------------------------------------------------------------- replay in the sim
def replay(rec: Recording, px_per_turn: float, battery: float | None = None) -> dict[str, float]:
    """Drive the simulated bot alone with the recorded motor commands (with the measured dead time)
    and compare its yaw rate with the yaw rate seen in the video."""
    from sumosim.env import JetBotSumoEnv
    from sumosim.realism import DEAD_TIME_MEASURED

    a = rec.actions
    batt = battery if battery is not None else float(np.nanmedian(a["battery_v"]))
    env = JetBotSumoEnv(opponent_mode="stationary", randomize=False, frame_skip=1)
    env.reset(seed=0, options={"params": {"battery_a": batt, "latency_a": DEAD_TIME_MEASURED, "mismatch_a": 0.0},
                               "start": ((0.0, 0.0, 0.0), (6.0, 6.0, 0.0))})
    dt = env.model.opt.timestep
    t_end = rec.t[-1]
    yaw = []
    times = []
    k = 0
    t = 0.0
    while t < t_end:
        while k + 1 < len(a["t"]) and a["t"][k + 1] <= t:
            k += 1
        cmd = np.array([a["left"][k], a["right"][k]]) if a["t"][0] <= t else np.zeros(2)
        env.step_both(cmd, np.zeros(2))
        # keep the bot near the centre: this checks turning, not where it drives
        q = env._qpos_adr["bot_a"]
        env.data.qpos[q:q + 2] = 0.0
        t += dt
        times.append(t)
        xm = env.data.xmat[env._body["bot_a"]].reshape(3, 3)
        yaw.append(np.arctan2(xm[1, 0], xm[0, 0]))
    env.close()
    yaw = np.unwrap(np.array(yaw))
    times = np.array(times)
    yaw_f = np.interp(rec.t, times, yaw)
    sim_rate = np.zeros(len(rec.t))
    sim_rate[1:] = np.diff(yaw_f) / np.diff(rec.t)
    m = rec.motion()
    real_rate = np.zeros(len(rec.t))
    real_rate[1:] = m["dx"][1:] * (2 * np.pi / px_per_turn) / np.diff(rec.t)
    ok = rec.usable()
    s, r = sim_rate[ok], real_rate[ok]
    gain = float(s @ r / (s @ s))
    corr = float(np.corrcoef(s, r)[0, 1])
    return {"battery_v": batt, "corr": corr, "real_over_sim": gain, "frames": int(ok.sum()),
            "real_rms": float(np.sqrt(np.mean(r ** 2))), "sim_rms": float(np.sqrt(np.mean(s ** 2)))}


# ----------------------------------------------------------------------------- colours
def colors(recs: list[Recording]) -> dict:
    acc, n = np.zeros((120, 160, 3)), 0
    floor, white = [], []
    for rec in recs:
        fr = decode(rec.path, 160, 120, gray=False).astype(np.float64)
        acc += fr.sum(0)
        n += len(fr)
        low = fr[:, 84:112, 30:130]
        ll = low.mean(-1)
        med = np.median(ll, axis=(1, 2))[:, None, None]
        floor.append(low[ll < med + 15])
        white.append(low[ll > med + 70])
    mean = acc / n
    yy, xx = np.mgrid[0:120, 0:160]
    r = np.hypot((xx - 79.5) / 100.0, (yy - 59.5) / 100.0)
    shading = []
    for lo in np.arange(0, 1.0, 0.1):
        sel = (r >= lo) & (r < lo + 0.1)
        g = mean[..., 1][sel].mean()
        shading.append((round(lo + 0.05, 2), round(mean[..., 0][sel].mean() / g, 3), round(mean[..., 2][sel].mean() / g, 3)))
    return {"frames": n, "floor_rgb": np.median(np.concatenate(floor), 0).round().tolist(),
            "white_on_floor_rgb": np.median(np.concatenate(white), 0).round().tolist(),
            "shading_r_rg_bg": shading}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["turn", "spins", "lens", "colors", "replay"])
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--px-per-turn", type=float, default=836.0,
                    help="image shift (px at 320 wide) of one full turn, from 'spins' (default: 2026-12-16 value)")
    ap.add_argument("--ymax", type=float, default=120, help="lens: only tiles above this row (far scene)")
    args = ap.parse_args()
    recs = [Recording(p) for p in resolve_recordings(args.recordings)]

    if args.what == "turn":
        res = fit_turn(recs)
        print("dead time %.0f ms, lag %.0f ms, dead band %.2f, %.0f px/s per unit turn command (320 px wide), R2 %.2f, %d frames" % (
            1000 * res["dead_time_s"], 1000 * res["tau_s"], res["deadband"], res["px_per_s_per_unit"], res["r2"], res["frames"]))
        print("yaw rate per unit turn command: %.1f rad/s (using %.0f px per full turn)" % (
            res["px_per_s_per_unit"] * 2 * np.pi / args.px_per_turn, args.px_per_turn))
    elif args.what == "spins":
        for rec in recs:
            print(rec.name)
            for p, i, j, dx, dy, acc in find_spins(rec):
                print("  frames %4d -> %4d  match %.2f  accumulated %6.0f px, rest %5.1f px  => one turn = %.0f px" % (
                    i, j, p, acc, dx, abs(acc - dx)))
    elif args.what == "lens":
        rows = tile_flows(recs)
        rows = rows[rows[:, 2] < args.ymax]
        for free in (("f", "pitch", "roll"), ("f", "k1", "pitch", "roll")):
            res = fit_lens(rows, free)
            th_h = float(theta_from_radius(np.array(W / 2), res["f"], res["k1"]))
            print("%-26s f %.1f px (320 wide) = %.0f px at 640, k1 %+.3f, pitch %+.1f deg (down), roll %+.1f deg, "
                  "HFOV %.0f deg, median error %.2f px, %d tiles in %d frames" % (
                      "+".join(free), res["f"], 2 * res["f"], res["k1"], np.degrees(res["pitch"]), np.degrees(res["roll"]),
                      2 * np.degrees(th_h), res["median_err_px"], res["tiles"], res["frames"]))
    elif args.what == "colors":
        res = colors(recs)
        print("frames", res["frames"], "floor RGB", res["floor_rgb"], "white on floor RGB", res["white_on_floor_rgb"])
        print("radius  R/G   B/G")
        for r, rg, bg in res["shading_r_rg_bg"]:
            print("%.2f   %.3f %.3f" % (r, rg, bg))
    elif args.what == "replay":
        for rec in recs:
            res = replay(rec, args.px_per_turn)
            print("%s: battery %.2f V, yaw rate correlation sim/real %.2f, real = %.2f x sim, rms real %.2f / sim %.2f rad/s (%d frames)" % (
                rec.name, res["battery_v"], res["corr"], res["real_over_sim"], res["real_rms"], res["sim_rms"], res["frames"]))


if __name__ == "__main__":
    main()
