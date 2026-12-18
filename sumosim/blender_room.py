"""Runs inside Blender (``blender --background --python sumosim/blender_room.py -- ...``), called by
``sumosim-room export|import`` (``sumosim.room``).

  export <layout.json> <out.blend> <arena radius>   build the room as Blender objects and save
  import <out.json>                                  read the opened .blend back into a layout

In Blender every box is a cube scaled to its size; only its position, size and turn about the
vertical axis count (and its colour: Object properties > Viewport Display > Color). Collections:

  Raum        "Raum": the room; its walls are the cube's faces (seen from inside), the top is the ceiling
  Fenster     openings in the south wall (+X); only their position along the wall, width and height count
  Vorhänge    curtains as they hang when open; drawn, each spreads to halfway to its neighbours
  Möbel       furniture, radiators, whiteboard ...    Schränke   cabinets, racks (colour varies more)
  Geräte      devices on the benches (random colours)  Lampen     light strips on the ceiling
  Hilfen      "Arena": move it to where the arena is; not part of the room
  Kreuze      red tape crosses on the arena floor; they hang on the arena and move with it
Desk rows and other groups hang on an empty (arrows) in their middle: move or turn it to move the group.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

_spec = importlib.util.spec_from_file_location("sumosim_room", Path(__file__).with_name("room.py"))
room = importlib.util.module_from_spec(_spec)
sys.modules["sumosim_room"] = room
_spec.loader.exec_module(room)

COLLECTIONS = {"furniture": "Möbel", "cabinet": "Schränke", "device": "Geräte", "lamp": "Lampen"}
KIND_OF = {v: k for k, v in COLLECTIONS.items()}
ROOM, WINDOWS, CURTAINS, HELP, ARENA, CROSSES = "Raum", "Fenster", "Vorhänge", "Hilfen", "Arena", "Kreuze"


# ----------------------------------------------------------------------------- export
def _cube(name: str, inward: bool = False) -> bpy.types.Mesh:
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    if inward:
        f = [tuple(reversed(q)) for q in f]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def _disc(name: str, r: float, h: float, n: int = 96) -> bpy.types.Mesh:
    v = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for z in (0.0, h) for k in range(n)]
    f = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    f += [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def _cross_mesh(name: str, half: float, w: float = 0.009, h: float = 0.004) -> bpy.types.Mesh:
    v, f = [], []
    for sx, sy in ((half, w), (w, half)):
        o = len(v)
        v += [(x, y, z) for z in (0.0, h) for x, y in ((-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy))]
        f += [(o + 3, o + 2, o + 1, o), (o + 4, o + 5, o + 6, o + 7)]
        f += [(o + k, o + (k + 1) % 4, o + 4 + (k + 1) % 4, o + 4 + k) for k in range(4)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def _collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def _box(col, name: str, size, pos, yaw_deg: float, rgba, inward: bool = False) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, _cube(name, inward))
    obj.location = pos
    obj.scale = size
    obj.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
    obj.color = rgba
    obj.lock_rotation = (True, True, False)
    col.objects.link(obj)
    return obj


def export(layout_json: str, out: str, arena_radius: float) -> None:
    lay = room.RoomLayout.from_dict(json.loads(Path(layout_json).read_text()))
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.scene.unit_settings.system = "METRIC"

    col = _collection(ROOM)
    cx, cy = 0.5 * (lay.x_min + lay.x_max), 0.5 * (lay.y_min + lay.y_max)
    r = _box(col, ROOM, (0.5 * (lay.x_max - lay.x_min), 0.5 * (lay.y_max - lay.y_min), 0.5 * lay.height),
             (cx, cy, 0.5 * lay.height), 0.0, lay.wall_rgba, inward=True)
    r.lock_rotation = (True, True, True)

    col = _collection(WINDOWS)
    for j, w in enumerate(lay.windows):
        _box(col, f"Fenster{j}", (0.06, w.half_width, 0.5 * (w.z1 - w.z0)), (lay.x_max, w.y, 0.5 * (w.z0 + w.z1)), 0.0,
             (0.55, 0.75, 0.95, 1.0)).lock_rotation = (True, True, True)

    col = _collection(CURTAINS)
    for k, c in enumerate(lay.curtains):
        _box(col, f"Vorhang{k}", (0.05, c.half_width, c.top / 2), (lay.x_max - 0.3, c.y, c.top / 2), 0.0,
             (0.12, 0.17, 0.42, 1.0)).lock_rotation = (True, True, True)

    cols = {kind: _collection(name) for kind, name in COLLECTIONS.items()}
    # a group (a desk row ...) hangs on an empty at its middle: move or turn that to move the whole group
    groups = {}
    for g in dict.fromkeys(b.group for b in lay.boxes if b.group):
        members = [b for b in lay.boxes if b.group == g]
        xs, ys = [b.pos[0] for b in members], [b.pos[1] for b in members]
        empty = bpy.data.objects.new(g, None)
        empty.empty_display_type = "ARROWS"
        empty.empty_display_size = 0.6
        empty.location = (round((min(xs) + max(xs)) / 2, 3), round((min(ys) + max(ys)) / 2, 3), 0.0)
        empty.lock_location = (False, False, True)
        empty.lock_rotation = (True, True, False)
        cols[members[0].kind].objects.link(empty)
        groups[g] = empty
    for i, b in enumerate(lay.boxes):
        pos = b.pos
        if b.group:
            e = groups[b.group].location
            pos = (b.pos[0] - e.x, b.pos[1] - e.y, b.pos[2])
        obj = _box(cols[b.kind], b.name, b.size, pos, b.yaw_deg, b.rgba)
        obj["order"] = i                        # keeps the order on import
        if b.group:
            obj.parent = groups[b.group]

    col = _collection(HELP)
    arena = bpy.data.objects.new(ARENA, _disc(ARENA, arena_radius, 0.004))
    arena.location = (lay.arena[0], lay.arena[1], 0.0)
    arena.color = (0.95, 0.95, 0.95, 1.0)
    arena.lock_location = (False, False, True)
    arena.lock_rotation = (True, True, True)
    arena["Variation_m"] = float(lay.arena_jitter)
    arena.id_properties_ui("Variation_m").update(min=0.0, max=3.0, description="per episode the arena moves up to this far "
                                                                              "in x and in y (the room is also turned about it)")
    col.objects.link(arena)
    inner = bpy.data.objects.new("Arena_innen", _disc("Arena_innen", arena_radius - 0.035, 0.008))
    inner.parent = arena
    inner.color = (0.25, 0.25, 0.27, 1.0)
    inner.hide_select = True
    col.objects.link(inner)

    col = _collection(CROSSES)
    for k, c in enumerate(lay.crosses):
        obj = bpy.data.objects.new(f"Kreuz{k}", _cross_mesh(f"Kreuz{k}", c.half))
        obj.parent = arena                       # moves with the arena
        obj.location = (c.x - lay.arena[0], c.y - lay.arena[1], 0.004)
        obj.rotation_euler = (0.0, 0.0, math.radians(c.yaw_deg))
        obj.lock_location = (False, False, True)
        obj.lock_rotation = (True, True, False)
        obj.color = (0.85, 0.15, 0.2, 1.0)
        col.objects.link(obj)

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                space.shading.type = "SOLID"
                space.shading.color_type = "OBJECT"
                space.shading.show_backface_culling = True
                space.clip_end = 300.0
                space.overlay.show_floor = True
                rv = space.region_3d
                rv.view_perspective = "PERSP"
                rv.view_location = (cx, cy, 1.0)
                rv.view_distance = 1.3 * max(lay.x_max - lay.x_min, lay.y_max - lay.y_min)
                # (view_rotation is the view's own orientation) from the north-west, 35 deg down, windows at the back
                rv.view_rotation = Euler((math.radians(55.0), 0.0, math.radians(-60.0)), "XYZ").to_quaternion()
    bpy.ops.wm.save_as_mainfile(filepath=out, check_existing=False, compress=True)


# ----------------------------------------------------------------------------- import
def _world_corners(obj) -> list[Vector]:
    return [obj.matrix_world @ Vector(c) for c in obj.bound_box]


def _aabb(obj) -> tuple[Vector, Vector]:
    cs = _world_corners(obj)
    return (Vector([min(c[i] for c in cs) for i in range(3)]), Vector([max(c[i] for c in cs) for i in range(3)]))


def _oriented(obj) -> tuple[tuple, tuple, float, float]:
    """Centre, half sizes, yaw (deg) and tilt (deg) of the object's box."""
    lo = Vector([min(c[i] for c in obj.bound_box) for i in range(3)])
    hi = Vector([max(c[i] for c in obj.bound_box) for i in range(3)])
    _, rot, scale = obj.matrix_world.decompose()
    centre = obj.matrix_world @ ((lo + hi) / 2)
    half = [(hi[i] - lo[i]) / 2 * abs(scale[i]) for i in range(3)]
    e = rot.to_euler("XYZ")
    return (tuple(round(v, 4) for v in centre), tuple(round(v, 4) for v in half), round(math.degrees(e.z), 2),
            math.degrees(max(abs(e.x), abs(e.y))))


def _rgba(obj) -> tuple:
    return tuple(round(float(v), 3) for v in obj.color)


def import_(out: str) -> None:
    def say(msg: str) -> None:
        print("room: " + msg)

    r = bpy.data.objects.get(ROOM)
    if r is None:
        raise SystemExit(f"no object named {ROOM!r}")
    lo, hi = _aabb(r)
    lay = room.RoomLayout(x_min=round(lo.x, 4), x_max=round(hi.x, 4), y_min=round(lo.y, 4), y_max=round(hi.y, 4),
                          height=round(hi.z, 4), wall_rgba=_rgba(r))
    if abs(lo.z) > 0.02:
        say(f"Warnung: der Boden des Raums liegt bei z = {lo.z:.2f} m statt 0")
    arena = bpy.data.objects.get(ARENA)
    if arena is not None:
        lay.arena = (round(arena.location.x, 4), round(arena.location.y, 4))
        lay.arena_jitter = float(arena.get("Variation_m", lay.arena_jitter))
    taken: set[str] = set()
    lay.crosses = []
    for obj in sorted(bpy.data.objects, key=lambda o: (o.get("order", 10 ** 6), o.name)):
        cols = {c.name for c in obj.users_collection}
        if obj.type == "MESH" and CROSSES in cols:
            loc, rot, scale = obj.matrix_world.decompose()
            arm = max(obj.dimensions.x, obj.dimensions.y) / 2
            lay.crosses.append(room.Cross(x=round(loc.x, 4), y=round(loc.y, 4),
                                          yaw_deg=round(math.degrees(rot.to_euler().z), 2), half=round(arm, 4)))
            continue
        if obj.type != "MESH" or obj in (r, arena) or (obj.parent is not None and obj.parent == arena):
            continue
        if HELP in cols:
            continue
        if CURTAINS in cols:
            clo, chi = _aabb(obj)
            lay.curtains.append(room.Curtain(y=round(0.5 * (clo.y + chi.y), 4), half_width=round(0.5 * (chi.y - clo.y), 4),
                                             top=round(min(chi.z, lay.height), 4)))
            continue
        if WINDOWS in cols:
            wlo, whi = _aabb(obj)
            if abs(0.5 * (wlo.x + whi.x) - lay.x_max) > 0.3:
                say(f"Warnung: {obj.name} sitzt nicht in der Südwand (x = {0.5 * (wlo.x + whi.x):.2f}, "
                    f"Wand bei {lay.x_max:.2f}); es zählt nur seine Lage entlang der Wand")
            lay.windows.append(room.Window(y=round(0.5 * (wlo.y + whi.y), 4), half_width=round(0.5 * (whi.y - wlo.y), 4),
                                           z0=round(max(wlo.z, 0.0), 4), z1=round(min(whi.z, lay.height), 4)))
            continue
        kind = next((KIND_OF[c] for c in cols if c in KIND_OF), "furniture")
        centre, half, yaw, tilt = _oriented(obj)
        if tilt > 1.0:
            say(f"Warnung: {obj.name} ist um {tilt:.0f} Grad gekippt; es zählt nur die Drehung um die Hochachse")
        name = obj.name.replace(".", "_")
        while name in taken:
            name += "_"
        taken.add(name)
        group = obj.parent.name if obj.parent is not None and obj.parent.type == "EMPTY" else ""
        lay.boxes.append(room.Box(name=name, size=half, pos=centre, yaw_deg=yaw, rgba=_rgba(obj), kind=kind, group=group))
    lay.windows.sort(key=lambda w: w.y)
    if not any(CURTAINS == c.name for c in bpy.data.collections):
        lay.curtains = None                     # a file from before there were curtains: the defaults
    if not any(CROSSES == c.name for c in bpy.data.collections):
        lay.crosses = None
    lay.__post_init__()
    lay.curtains.sort(key=lambda c: c.y)
    lay.check()
    if not lay.free(lay.arena[0], lay.arena[1], 0.8):
        say("Warnung: die Arena steht in Möbeln oder an der Wand")
    Path(out).write_text(lay.to_json())
    say(f"{len(lay.windows)} Fenster, {len(lay.curtains)} Vorhänge, {len(lay.crosses)} Kreuze, {len(lay.boxes)} Kästen")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    try:
        if argv[0] == "export":
            export(argv[1], argv[2], float(argv[3]))
        elif argv[0] == "import":
            import_(argv[1])
        else:
            raise ValueError(f"unknown command {argv[0]!r}")
    except Exception as e:      # reported to sumosim.room, which raises it there
        print(f"room: FEHLER: {e}")
        sys.exit(1)
