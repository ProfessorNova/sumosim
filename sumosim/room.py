"""The lab room around the arena as plain data, editable in Blender.

Room frame: +X points south, to the band of windows; +Y is east (on the left when looking out of the
windows from inside), +Z up, metres. A layout holds

  * the room (inner faces of the walls) and its height,
  * the windows in the south wall (the env adds the exterior blinds, curtains and the view outside),
  * boxes for everything else: furniture, cabinets, devices on the benches, lamps on the ceiling,
  * where the arena is in the room and how far that varies per episode (the room is also turned
    about the arena at random, so the policy does not learn one fixed view).

``assets/room_layout.json`` is used when it exists, else ``default_layout()``. Round trip with Blender:

    uv run sumosim-room export assets/room.blend     # layout -> .blend
    (arrange the room in Blender, save)
    uv run sumosim-room import assets/room.blend     # .blend -> assets/room_layout.json

This module needs neither MuJoCo nor numpy, so ``sumosim/blender_room.py`` can use it inside
Blender's own Python.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
DEFAULT_LAYOUT_PATH = ASSETS / "room_layout.json"
BLENDER_SCRIPT = Path(__file__).resolve().parent / "blender_room.py"

# what a box is; decides how the env varies its colour and whether it stands on the floor
KINDS = ("furniture", "cabinet", "device", "lamp")


@dataclass
class Box:
    """A box in the room frame: half sizes, centre, turn about +Z (degrees), colour, kind, and the
    group it belongs to (a desk row ...; in Blender the group is a parent to move it as a whole)."""

    name: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    yaw_deg: float = 0.0
    rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
    kind: str = "furniture"
    group: str = ""

    def __post_init__(self) -> None:
        yaw = round(float(self.yaw_deg) % 360.0, 4)
        self.yaw_deg = yaw - 360.0 if yaw > 180.0 else yaw       # (-180, 180]
        self.rgba = tuple(float(v) for v in self.rgba)


@dataclass
class Window:
    """An opening in the south wall: centre along the wall (y), half width, sill and top height."""

    y: float
    half_width: float
    z0: float
    z1: float


@dataclass
class Curtain:
    """A curtain in front of the south wall, as it hangs when open (gathered): centre along the wall
    (y), half width and top. Drawn, it spreads to halfway to the next curtain on either side (or to
    the end of the windows), so drawn curtains together cover all windows."""

    y: float
    half_width: float = 0.35
    top: float = 2.95


@dataclass
class Cross:
    """A red tape cross on the floor of the arena (room frame), arms ``half`` long either side.
    It belongs to the arena: when the arena moves in the room per episode, the crosses go with it."""

    x: float
    y: float
    yaw_deg: float = 0.0          # 0: arms along the room's axes (parallel to the walls)
    half: float = 0.045


@dataclass
class RoomLayout:
    x_min: float = -5.0              # north wall (inner face)
    x_max: float = 5.0               # south wall with the windows
    y_min: float = -7.0              # west wall
    y_max: float = 7.0               # east wall
    height: float = 3.0
    wall_rgba: tuple[float, float, float, float] = (0.84, 0.86, 0.80, 1.0)   # white, slightly green under the tubes [rec, domain_gap]
    windows: list[Window] = field(default_factory=list)
    curtains: list[Curtain] | None = None       # None: default_curtains()
    boxes: list[Box] = field(default_factory=list)
    arena: tuple[float, float] = (0.0, 0.0)     # arena centre in the room frame
    arena_jitter: float = 1.2                   # +- per episode, in x and in y
    crosses: list[Cross] | None = None          # None: default_crosses()

    # ------------------------------------------------------------------ io
    def to_json(self) -> str:
        def tidy(v):                     # 0.1 mm is plenty, and keeps the file free of float noise
            if isinstance(v, float):
                return round(v, 4)
            if isinstance(v, dict):
                return {k: tidy(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [tidy(x) for x in v]
            return v
        return json.dumps(tidy(asdict(self)), indent=1)

    @staticmethod
    def from_dict(d: dict) -> RoomLayout:
        d = dict(d)
        d["windows"] = sorted((Window(**w) for w in d.get("windows", [])), key=lambda w: w.y)
        if d.get("curtains") is not None:
            d["curtains"] = sorted((Curtain(**c) for c in d["curtains"]), key=lambda c: c.y)
        d["boxes"] = [Box(**{**b, "size": tuple(b["size"]), "pos": tuple(b["pos"]), "rgba": tuple(b["rgba"])})
                      for b in d.get("boxes", [])]
        d["wall_rgba"] = tuple(d.get("wall_rgba", RoomLayout.wall_rgba))
        d["arena"] = tuple(d.get("arena", (0.0, 0.0)))
        if d.get("crosses") is not None:
            d["crosses"] = [Cross(**c) for c in d["crosses"]]
        lay = RoomLayout(**d)
        lay.check()
        return lay

    def __post_init__(self) -> None:
        if self.curtains is None:
            self.curtains = self.default_curtains()
        if self.crosses is None:
            self.crosses = self.default_crosses()

    def default_crosses(self, offset: float = 0.3) -> list[Cross]:
        """Two crosses either side of the arena centre, on the line towards the windows (x)."""
        ax, ay = self.arena
        return [Cross(x=round(ax + s * offset, 4), y=round(ay, 4)) for s in (-1, 1)]

    def default_curtains(self, pairs: int = 2, half_width: float = 0.35) -> list[Curtain]:
        """Floor-length curtains in ``pairs``: the window band is split into that many parts, and each
        part has a curtain gathered at either end of it (at the ends of the band on the band's edge).
        Drawn, the two curtains of a part meet in its middle. As in the lab: one curtain at each end,
        two in the middle."""
        lo, hi = self.window_span()
        if hi <= lo:
            return []
        out, part = [], (hi - lo) / pairs
        for k in range(pairs):
            a, b = lo + k * part, lo + (k + 1) * part
            ya = max(lo, self.y_min + half_width) if k == 0 else a + half_width
            yb = min(hi, self.y_max - half_width) if k == pairs - 1 else b - half_width
            out += [Curtain(y=round(y, 4), half_width=half_width, top=round(self.height - 0.05, 4)) for y in (ya, yb)]
        return out

    def window_span(self) -> tuple[float, float]:
        """From the first to the last window edge along the south wall."""
        if not self.windows:
            return (0.0, 0.0)
        return (min(w.y - w.half_width for w in self.windows), max(w.y + w.half_width for w in self.windows))

    def curtain_spans(self) -> list[tuple[float, float]]:
        """Where each curtain hangs when fully drawn (y from, y to): to halfway to its neighbours, and
        at the ends 10 cm past the windows (or to the curtain's own edge if that is further out)."""
        lo, hi = self.window_span()
        cs = self.curtains or []
        out = []
        for k, c in enumerate(cs):
            a = (cs[k - 1].y + cs[k - 1].half_width + c.y - c.half_width) / 2 if k > 0 else min(lo - 0.1, c.y - c.half_width)
            b = (c.y + c.half_width + cs[k + 1].y - cs[k + 1].half_width) / 2 if k + 1 < len(cs) else max(hi + 0.1, c.y + c.half_width)
            out.append((a, b))
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    # ------------------------------------------------------------------ checks and queries
    def check(self) -> None:
        if not (self.x_min < self.x_max and self.y_min < self.y_max and self.height > 1.0):
            raise ValueError("room: x_min < x_max, y_min < y_max and a height above 1 m are needed")
        for i, a in enumerate(self.windows):           # windows may sit side by side or one above the other
            for b in self.windows[i + 1:]:
                if (min(a.y + a.half_width, b.y + b.half_width) - max(a.y - a.half_width, b.y - b.half_width) > 1e-6
                        and min(a.z1, b.z1) - max(a.z0, b.z0) > 1e-6):
                    raise ValueError(f"windows at y = {a.y:.2f}, z = {a.z0:.2f} and y = {b.y:.2f}, z = {b.z0:.2f} overlap")
        for w in self.windows:
            if w.y - w.half_width < self.y_min or w.y + w.half_width > self.y_max or not 0.0 <= w.z0 < w.z1 <= self.height:
                raise ValueError(f"window at y = {w.y:.2f} does not fit into the south wall")
        for c in self.curtains or []:
            if not (self.y_min <= c.y - c.half_width and c.y + c.half_width <= self.y_max and 0.5 < c.top <= self.height):
                raise ValueError(f"curtain at y = {c.y:.2f} does not fit in front of the south wall")
        for c in self.crosses or []:
            if not (self.x_min < c.x < self.x_max and self.y_min < c.y < self.y_max and 0.01 < c.half < 0.5):
                raise ValueError(f"cross at ({c.x:.2f}, {c.y:.2f}) is outside the room or has arms of {c.half:.2f} m")
        for b in self.boxes:
            if b.kind not in KINDS:
                raise ValueError(f"{b.name}: kind {b.kind!r}, expected one of {KINDS}")

    def south_wall(self, overhang: float = 0.0) -> list[tuple[float, float, float, float]]:
        """The south wall without its window openings, as rectangles (y0, y1, z0, z1): vertical strips
        between the window edges, each cut at the windows it holds; neighbouring strips that are cut
        the same way are merged. Window edges less than ``snap`` apart count as one (windows drawn by
        hand rarely line up exactly). ``overhang`` extends the wall beyond the side walls."""
        snap = 0.015
        lo, hi = self.y_min - overhang, self.y_max + overhang
        cuts = [lo]
        for v in sorted({w.y + s * w.half_width for w in self.windows for s in (-1, 1)}):
            if v - cuts[-1] >= snap and hi - v >= snap:
                cuts.append(v)
        cuts.append(hi)
        strips: list[tuple[float, float, list]] = []
        for a, b in zip(cuts, cuts[1:], strict=False):
            holes = sorted((w.z0, w.z1) for w in self.windows
                           if w.y - w.half_width <= a + snap and w.y + w.half_width >= b - snap)
            solid, z = [], 0.0
            for z0, z1 in holes + [(self.height, self.height)]:
                if z0 - z > 1e-6:
                    solid.append((z, z0))
                z = max(z, z1)
            if strips and strips[-1][2] == solid and abs(strips[-1][1] - a) < 1e-6:
                strips[-1] = (strips[-1][0], b, solid)
            else:
                strips.append((a, b, solid))
        return [(a, b, z0, z1) for a, b, solid in strips for z0, z1 in solid]

    def floor_boxes(self) -> list[Box]:
        """Boxes that stand on the floor (or reach down below 1.2 m): nobody stands in them."""
        return [b for b in self.boxes if b.kind != "lamp" and b.pos[2] - b.size[2] < 1.2]

    def crosses_in_arena(self) -> list[tuple[float, float, float, float]]:
        """The crosses relative to the arena centre: (dx, dy, yaw in rad, half arm length)."""
        ax, ay = self.arena
        return [(c.x - ax, c.y - ay, math.radians(c.yaw_deg), c.half) for c in self.crosses or []]

    def free(self, x: float, y: float, margin: float) -> bool:
        """Whether the floor point (room frame) is inside the room and ``margin`` clear of furniture."""
        if not (self.x_min + margin < x < self.x_max - margin and self.y_min + margin < y < self.y_max - margin):
            return False
        for b in self.floor_boxes():
            c, s = math.cos(math.radians(b.yaw_deg)), math.sin(math.radians(b.yaw_deg))
            dx, dy = x - b.pos[0], y - b.pos[1]
            if abs(c * dx + s * dy) < b.size[0] + margin and abs(-s * dx + c * dy) < b.size[1] + margin:
                return False
        return True


def geom_name(i: int, box: Box) -> str:
    """MuJoCo geom name of the i-th box (unique, and apart from the room's own walls and windows)."""
    return f"room_obj{i}_" + re.sub(r"[^A-Za-z0-9_]", "_", box.name)[:40]


def load_layout(path: str | Path | None = None) -> RoomLayout:
    """The layout from ``path``, else ``assets/room_layout.json`` if it exists, else the default."""
    p = Path(path) if path is not None else DEFAULT_LAYOUT_PATH
    if p.exists():
        return RoomLayout.from_dict(json.loads(p.read_text()))
    if path is not None:
        raise FileNotFoundError(p)
    return default_layout()


def lamp_rows(lay: RoomLayout, rows: int = 3, length: float = 1.5, width: float = 0.12,
              pitch: float = 1.8) -> list[Box]:
    """Long, narrow ceiling lights in ``rows`` rows running towards the window wall (+x), as in the
    recordings, where three lines of lights converge on the windows."""
    out, k = [], 0
    n = int((lay.x_max - lay.x_min - 0.6) // pitch)
    x_mid = (lay.x_min + lay.x_max) / 2
    for i in range(rows):
        y = lay.y_min + (lay.y_max - lay.y_min) * (i + 0.5) / rows
        for j in range(n):
            x = x_mid + (j - (n - 1) / 2) * pitch
            out.append(Box(f"lamp{k}", (length / 2, width / 2, 0.015), (round(x, 4), round(y, 4), lay.height - 0.03),
                           rgba=(1, 1, 1, 1), kind="lamp"))
            k += 1
    return out


def default_layout() -> RoomLayout:
    """The room as it was (cabinets, benches, whiteboard, light strips), with the south wall after
    the team's photo: one band of windows with narrow piers and a radiator under each window."""
    lay = RoomLayout()
    lx = lay.x_max
    for j in range(7):                                       # 1.6 m windows, 0.2 m piers
        y = (j - 3) * 1.8
        lay.windows.append(Window(y=y, half_width=0.8, z0=0.9, z1=2.75))
        lay.boxes.append(Box(f"radiator{j}", (0.05, 0.68, 0.22), (lx - 0.12, y, 0.45), rgba=(0.90, 0.90, 0.88, 1)))
    lay.boxes += lamp_rows(lay)
    for j, (x, y, sx, sy) in enumerate([(-4.65, -3.0, 0.3, 0.45), (-4.65, -1.9, 0.3, 0.45), (-4.65, 2.5, 0.3, 0.6),
                                         (-1.5, -6.65, 0.45, 0.3), (2.2, -6.65, 0.6, 0.3), (3.4, 6.65, 0.5, 0.3)]):
        lay.boxes.append(Box(f"cabinet{j}", (sx, sy, 0.95), (x, y, 0.95), rgba=(0.66, 0.66, 0.64, 1), kind="cabinet"))
    for j, (x, y, yaw) in enumerate([(-4.2, 0.6, 90), (4.2, -2.8, 90), (0.5, 6.3, 0), (-2.5, 6.3, 0), (0.8, -6.2, 0)]):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

        def at(px: float, py: float, pz: float, x=x, y=y, c=c, s=s) -> tuple[float, float, float]:
            return (round(x + c * px - s * py, 3), round(y + s * px + c * py, 3), pz)

        lay.boxes.append(Box(f"bench{j}_top", (0.80, 0.40, 0.02), at(0, 0, 0.75), yaw, (0.30, 0.30, 0.32, 1)))
        for n, lxx in enumerate((-0.74, 0.74)):
            lay.boxes.append(Box(f"bench{j}_leg{n}", (0.02, 0.36, 0.37), at(lxx, 0, 0.37), yaw, (0.75, 0.75, 0.75, 1)))
        for n, (size, (px, py, pz), rgba) in enumerate((((0.18, 0.15, 0.10), (-0.4, 0.1, 0.87), (0.20, 0.20, 0.22, 1)),
                                                         ((0.25, 0.02, 0.17), (0.25, 0.25, 0.94), (0.10, 0.10, 0.12, 1)),
                                                         ((0.12, 0.12, 0.08), (0.45, -0.15, 0.85), (0.75, 0.75, 0.78, 1)))):
            lay.boxes.append(Box(f"bench{j}_device{n}", size, at(px, py, pz), yaw, rgba, kind="device"))
    lay.boxes.append(Box("whiteboard", (0.02, 1.1, 0.6), (lay.x_min + 0.03, 4.6, 1.5), rgba=(0.95, 0.95, 0.95, 1)))
    lay.check()
    return lay


# ----------------------------------------------------------------------------- desk rows
DESK_TOP = (0.90, 0.90, 0.88, 1.0)
DESK_LEG = (0.20, 0.20, 0.21, 1.0)
SCREEN = (0.06, 0.06, 0.07, 1.0)
KEYBOARD = (0.09, 0.09, 0.10, 1.0)
CHAIR_ORANGE = (0.85, 0.50, 0.20, 1.0)
CHAIR_BLACK = (0.12, 0.12, 0.13, 1.0)
CHAIR_BASE = (0.08, 0.08, 0.08, 1.0)


def _place(origin: tuple[float, float], yaw_deg: float, x: float, y: float) -> tuple[float, float]:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return (round(origin[0] + c * x - s * y, 4), round(origin[1] + s * x + c * y, 4))


def chair(name: str, xy: tuple[float, float], facing_deg: float, rgba: tuple, group: str) -> list[Box]:
    """Office chair (seat, back, column, five-star base as two bars) facing ``facing_deg``."""
    yaw = facing_deg - 90.0                     # local +y is where the sitter looks
    def at(x: float, y: float) -> tuple[float, float]:
        return _place(xy, yaw, x, y)
    return [Box(f"{name}_seat", (0.22, 0.21, 0.025), (*at(0, 0), 0.47), yaw, rgba, group=group),
            Box(f"{name}_back", (0.21, 0.025, 0.17), (*at(0, -0.2), 0.74), yaw, rgba, group=group),
            Box(f"{name}_column", (0.025, 0.025, 0.2), (*at(0, 0), 0.25), yaw, CHAIR_BASE, group=group),
            Box(f"{name}_base0", (0.3, 0.025, 0.015), (*at(0, 0), 0.05), yaw + 20.0, CHAIR_BASE, group=group),
            Box(f"{name}_base1", (0.3, 0.025, 0.015), (*at(0, 0), 0.05), yaw + 92.0, CHAIR_BASE, group=group)]


def desk(name: str, xy: tuple[float, float], yaw_deg: float, length: float, depth: float, group: str,
         monitors: int = 2, chair_rgba: tuple | None = CHAIR_ORANGE) -> list[Box]:
    """White desk on four legs. Local frame: x along the desk, the sitter at -y looking to +y.
    With monitors (at the back edge) and keyboards, and one chair per monitor."""
    def at(x: float, y: float) -> tuple[float, float]:
        return _place(xy, yaw_deg, x, y)
    top_z = 0.74
    out = [Box(f"{name}_top", (length / 2, depth / 2, 0.015), (*at(0, 0), top_z), yaw_deg, DESK_TOP, group=group)]
    for k, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        out.append(Box(f"{name}_leg{k}", (0.02, 0.02, (top_z - 0.015) / 2),
                       (*at(sx * (length / 2 - 0.06), sy * (depth / 2 - 0.06)), (top_z - 0.015) / 2), yaw_deg, DESK_LEG, group=group))
    for k in range(monitors):
        x = (k + 0.5) * length / monitors - length / 2
        out += [Box(f"{name}_screen{k}", (0.27, 0.015, 0.17), (*at(x, depth / 2 - 0.15), top_z + 0.26), yaw_deg, SCREEN, group=group),
                Box(f"{name}_stand{k}", (0.1, 0.08, 0.05), (*at(x, depth / 2 - 0.12), top_z + 0.065), yaw_deg, SCREEN, group=group),
                Box(f"{name}_keyboard{k}", (0.22, 0.07, 0.012), (*at(x, -depth / 2 + 0.2), top_z + 0.027), yaw_deg, KEYBOARD, group=group)]
        if chair_rgba is not None:
            out += chair(f"{name}_chair{k}", at(x, -depth / 2 - 0.4), yaw_deg + 90.0, chair_rgba, group)
    return out


def desk_row(group: str, start: tuple[float, float], yaw_deg: float, n: int, length: float = 1.6, depth: float = 0.8,
             double: bool = False, chairs: tuple = (CHAIR_ORANGE, CHAIR_ORANGE), monitors: tuple[int, int] = (2, 2),
             rail: bool = False, end_length: float = 0.0) -> list[Box]:
    """``n`` desks in a row from ``start`` along ``yaw_deg``; the sitters of a single row face to the
    left of the row direction. ``double``: a second row back to back with the first, sitters facing
    the other way, with an optional equipment rail above the monitors along the middle. Per side
    (first, second): ``monitors`` per desk, and ``chairs``: one colour, a list with one colour per
    desk, or None for no chairs. ``end_length``: a plain table at the end of the row."""
    sides = ((0.0, 0),) if not double else ((-depth / 2, 0), (depth / 2, 1))
    out: list[Box] = []
    for k in range(n):
        x = (k + 0.5) * length
        for off, side in sides:
            yaw = yaw_deg if side == 0 else yaw_deg + 180.0
            colour = chairs[side][k] if isinstance(chairs[side], list) else chairs[side]
            out += desk(f"{group}_desk{k}{'ab'[side]}", _place(start, yaw_deg, x, off), yaw, length, depth, group,
                        monitors=monitors[side], chair_rgba=colour)
        if rail:
            out += [Box(f"{group}_rail{k}", (length / 2, 0.04, 0.07), (*_place(start, yaw_deg, x, 0.0), 1.32), yaw_deg,
                        (0.92, 0.92, 0.90, 1.0), group=group),
                    Box(f"{group}_post{k}", (0.02, 0.02, 0.29), (*_place(start, yaw_deg, x - length / 2 + 0.05, 0.0), 1.03),
                        yaw_deg, (0.75, 0.75, 0.75, 1.0), group=group)]
    if end_length > 0:
        x = n * length + end_length / 2
        for off, side in sides:
            yaw = yaw_deg if side == 0 else yaw_deg + 180.0
            out += desk(f"{group}_end{'ab'[side]}", _place(start, yaw_deg, x, off), yaw, end_length, depth, group,
                        monitors=0, chair_rgba=None)
    return out


# ----------------------------------------------------------------------------- Blender round trip
def _blender() -> str:
    exe = shutil.which("blender")
    if exe is None:
        raise SystemExit("blender not found on PATH")
    return exe


def _run_blender(args: list[str]) -> str:
    proc = subprocess.run([_blender(), "--background", "--factory-startup", *args], capture_output=True, text=True)
    said = [line for line in proc.stdout.splitlines() if line.startswith("room:")]
    if proc.returncode != 0 or any("FEHLER" in line for line in said):
        detail = "\n".join(said) or (proc.stderr or proc.stdout).strip()[-2000:]
        raise RuntimeError(f"Blender failed:\n{detail}")
    return "\n".join(said)


def export_blend(blend: str | Path, layout: RoomLayout, arena_radius: float) -> None:
    """Write ``layout`` as a .blend file to arrange in Blender."""
    with tempfile.TemporaryDirectory() as tmp:
        js = Path(tmp) / "layout.json"
        layout.save(js)
        _run_blender(["--python", str(BLENDER_SCRIPT), "--", "export", str(js), str(Path(blend).resolve()), str(arena_radius)])


def import_blend(blend: str | Path) -> RoomLayout:
    """Read the room back from a .blend file written by ``export_blend`` (and arranged since)."""
    with tempfile.TemporaryDirectory() as tmp:
        js = Path(tmp) / "layout.json"
        said = _run_blender([str(Path(blend).resolve()), "--python", str(BLENDER_SCRIPT), "--", "import", str(js)])
        if said:
            print(said)
        return RoomLayout.from_dict(json.loads(js.read_text()))


def main() -> None:
    from sumosim.realism import ARENA_RADIUS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["export", "import"])
    ap.add_argument("blend", help=".blend file to write (export) or read (import)")
    ap.add_argument("--layout", default=None, help="layout JSON (export: the source, default the current layout; "
                                                    "import: the target, default assets/room_layout.json)")
    args = ap.parse_args()
    if args.what == "export":
        export_blend(args.blend, load_layout(args.layout), ARENA_RADIUS)
        print(f"wrote {args.blend}")
    else:
        lay = import_blend(args.blend)
        out = Path(args.layout) if args.layout else DEFAULT_LAYOUT_PATH
        lay.save(out)
        print(f"wrote {out}: room {lay.x_max - lay.x_min:.2f} x {lay.y_max - lay.y_min:.2f} x {lay.height:.2f} m, "
              f"{len(lay.windows)} windows, {len(lay.boxes)} boxes, arena at ({lay.arena[0]:.2f}, {lay.arena[1]:.2f}) "
              f"+- {lay.arena_jitter:.2f} m")


if __name__ == "__main__":
    sys.exit(main())
