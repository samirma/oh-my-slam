"""The ProcTHOR floor plan in the simulator world: rooms, walls, door gaps, objects, a raster and
ray casting.

Simulator world (x, y, z) = THOR (x, z, y): THOR's y is up. A ProcTHOR wall is a zero-thickness
segment (one per room side). A door's ``holePolygon`` x values are offsets along its ``wall0``
from the wall's first polygon point; the gap between them is the door's free width.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rpl_geometry import Arr, rot_z, yaw_of_R
from rpl_layout import LayoutError, need

OUTSIDE, FLOOR, WALL, BORDER, DOOR = 0, 1, 2, 3, 4
INSIDE_M = 0.015  # map.md §5: what lies in an object is lower than its top by more than this
WALL_ID = re.compile(r"^wall\|[^|]*\|(-?[\d.]+)\|(-?[\d.]+)\|(-?[\d.]+)\|(-?[\d.]+)")


@dataclass
class Door:
    id: str
    a: Arr  # gap end points (world x, y)
    b: Arr

    @property
    def centre(self) -> Arr:
        return (self.a + self.b) / 2.0

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.b - self.a))


@dataclass
class TruthObject:
    id: str
    label: str
    centre: Arr  # world x, y, z
    parent: str | None = None  # id of the object it rests on
    support_z: float | None = None  # truth height of the surface it rests on, when known
    size: Arr | None = None  # world extent, when the truth gives one
    origin: str = "centre"  # where `centre` sits on the object: its centre, or its base
    R: Arr | None = None  # its rotation in the world, when the truth gives one

    def base(self) -> Arr:
        """The centre of its underside, for an object of known size or base origin."""
        if self.origin == "base":
            return self.centre
        assert self.size is not None
        return self.centre - np.array([0.0, 0.0, self.size[2] / 2.0])

    def box(self, P: Arr) -> tuple[Arr, Arr]:
        """The world points ``P`` (n, 3) along the axes of its upright box, from the box's centre,
        and half the box's size."""
        assert self.size is not None
        axes = rot_z(0.0 if self.R is None else yaw_of_R(self.R))
        half = np.asarray(self.size, dtype=np.float64) / 2.0
        return (P - self.base() - np.array([0.0, 0.0, half[2]])) @ axes, half

    def hides(self, eye: Arr, P: Arr) -> Any:
        """For each point of ``P`` (n, 3): whether the segment from ``eye`` to it crosses the
        upright box."""
        (a, *_), half = self.box(eye[None])
        d = self.box(P)[0] - a
        with np.errstate(divide="ignore", invalid="ignore"):
            ends = np.stack([(-half - a) / d, (half - a) / d])
        enter, leave = np.nanmin(ends, axis=0).max(axis=1), np.nanmax(ends, axis=0).min(axis=1)
        return (enter < leave) & (leave > 0) & (enter < 1)


def lies_in(t: TruthObject, objects: list[TruthObject]) -> str | None:
    """The object that ``t`` lies in by map.md §5, "" for none: the nearest of those it rests on,
    one on another, whose box seen from above holds the centre of its underside, lower than the
    box's top by more than ``INSIDE_M``. None when the truth lacks a size that this needs."""
    by_id = {o.id: o for o in objects}
    held = t
    while held.parent is not None:
        held = by_id[held.parent]
        if held.size is None or (t.size is None and t.origin != "base"):
            return None
        (q, *_), half = held.box(t.base()[None])
        if abs(q[0]) <= half[0] and abs(q[1]) <= half[1] and q[2] < half[2] - INSIDE_M:
            return held.id
    return ""


def resting(objects: list[TruthObject]) -> None:
    """Sets the ``parent`` of each of ``objects`` that stands within the box of another, above its
    underside and below its top: solid things leave it nothing else to rest on. The one with the
    highest underside, when there are several."""
    for t in objects:
        if t.origin != "base" and t.size is None:
            continue
        under = []
        for o in objects:
            if o is not t and o.size is not None:
                (q, *_), half = o.box(t.base()[None])
                if abs(q[0]) <= half[0] and abs(q[1]) <= half[1] and -half[2] < q[2] < half[2]:
                    under.append(o)
        t.parent = max(under, key=lambda o: float(o.base()[2])).id if under else None


@dataclass
class FloorPlan:
    rooms: list[Arr] = field(default_factory=list)  # polygons (n, 2)
    walls: list[tuple[Arr, Arr]] = field(default_factory=list)  # solid segments, door gaps cut
    doors: list[Door] = field(default_factory=list)
    objects: list[TruthObject] = field(default_factory=list)

    @property
    def has_rooms(self) -> bool:
        return bool(self.rooms)


def thor_xy(p: Any, where: str) -> Arr:
    return np.array([float(need(p, "x", where)), float(need(p, "z", where))])


def label_of(thor_id: str) -> str:
    return thor_id.split("|")[0]


def _wall_ends(wall: dict[str, Any], where: str) -> tuple[Arr, Arr]:
    poly = wall.get("polygon")
    if poly:
        p0 = thor_xy(poly[0], where)
        for q in poly[1:]:
            p1 = thor_xy(q, where)
            if np.linalg.norm(p1 - p0) > 1e-6:
                return p0, p1
    m = WALL_ID.match(str(wall.get("id", "")))
    if m is None:
        raise LayoutError(f"{where}: a wall needs 'polygon' or an id 'wall|room|x0|z0|x1|z1'")
    x0, z0, x1, z1 = (float(v) for v in m.groups())
    return np.array([x0, z0]), np.array([x1, z1])


def _cut(seg: tuple[Arr, Arr], gaps: list[Door], tol: float = 0.02) -> list[tuple[Arr, Arr]]:
    """The parts of a wall segment outside the door gaps that lie on it."""
    p0, p1 = seg
    d = p1 - p0
    length = float(np.linalg.norm(d))
    u = d / length
    normal = np.array([-u[1], u[0]])
    cuts: list[tuple[float, float]] = []
    for g in gaps:
        if abs(float(normal @ (g.a - p0))) < tol and abs(float(normal @ (g.b - p0))) < tol:
            lo, hi = sorted((float(u @ (g.a - p0)), float(u @ (g.b - p0))))
            if hi > 0 and lo < length:
                cuts.append((max(lo, 0.0), min(hi, length)))
    pieces: list[tuple[Arr, Arr]] = []
    start = 0.0
    for lo, hi in sorted(cuts):
        if lo > start + 1e-6:
            pieces.append((p0 + u * start, p0 + u * lo))
        start = max(start, hi)
    if length > start + 1e-6:
        pieces.append((p0 + u * start, p1))
    return pieces


def _objects(items: list[Any], parent: TruthObject | None, out: list[TruthObject],
             floor_z: float | None) -> None:
    for i, o in enumerate(items):
        where = f"house objects[{i}]"
        oid = str(need(o, "id", where))
        pos = need(o, "position", where)
        centre = np.array([float(need(pos, "x", where)), float(need(pos, "z", where)),
                           float(need(pos, "y", where))])
        obj = TruthObject(oid, label_of(oid), centre,
                          parent=parent.id if parent else None,
                          support_z=floor_z if parent is None else None)
        out.append(obj)
        _objects(o.get("children") or [], obj, out, floor_z)


def scene_names(scene: str) -> list[str]:
    """The file names a scene's house JSON may carry: the scene, with ':' as '_', its last
    token."""
    names = [scene, scene.replace(":", "_"), re.split(r"[:/]", scene)[-1]]
    return list(dict.fromkeys(n for n in names if n))


def is_house(path: Path) -> bool:
    """Whether a file reads as a ProcTHOR house JSON: an object whose rooms hold floorPolygon."""
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    rooms = data.get("rooms") if isinstance(data, dict) else None
    return bool(rooms) and isinstance(rooms, list) and all(
        isinstance(r, dict) and "floorPolygon" in r for r in rooms)


def find_house(root: Path, patterns: list[str], scene: str) -> Path | None:
    """The house JSON an episode folder holds: the first file matching ``patterns`` (globs
    relative to ``root``, ``{scene}`` filled with each of ``scene_names``) that is a house."""
    for pattern in patterns:
        globs = ([pattern.format(scene=n) for n in scene_names(scene)] if "{scene}" in pattern
                 else [pattern])
        for g in globs:
            for path in sorted(root.glob(g)):
                if path.is_file() and is_house(path):
                    return path
    return None


def load_house(house: dict[str, Any], floor_z: float | None = None,
               origin: str = "centre") -> FloorPlan:
    """The floor plan of a ProcTHOR house JSON (keys rooms, walls, doors, objects)."""
    plan = FloorPlan()
    for i, room in enumerate(house.get("rooms") or []):
        poly = need(room, "floorPolygon", f"house rooms[{i}]")
        plan.rooms.append(np.array([thor_xy(p, f"house rooms[{i}].floorPolygon") for p in poly]))
    walls: dict[str, tuple[Arr, Arr]] = {}
    for i, wall in enumerate(house.get("walls") or []):
        walls[str(wall.get("id", i))] = _wall_ends(wall, f"house walls[{i}]")
    for i, door in enumerate(house.get("doors") or []):
        where = f"house doors[{i}]"
        wid = str(need(door, "wall0", where))
        if wid not in walls:
            raise LayoutError(f"{where}: wall0 '{wid}' is not a wall id")
        hole = need(door, "holePolygon", where)
        p0, p1 = walls[wid]
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        lo, hi = sorted(float(need(h, "x", where)) for h in hole[:2])
        plan.doors.append(Door(str(door.get("id", i)), p0 + u * lo, p0 + u * hi))
    for seg in walls.values():
        plan.walls.extend(_cut(seg, plan.doors))
    _objects(house.get("objects") or [], None, plan.objects, floor_z)
    for o in plan.objects:
        o.origin = origin
    return plan


def seg_distance(P: Arr, a: Arr, b: Arr) -> Arr:
    """Distance of each point of P (n, 2) to segment ab."""
    d = b - a
    t = np.clip(((P - a) @ d) / max(float(d @ d), 1e-12), 0.0, 1.0)
    return np.asarray(np.linalg.norm(P - (a + t[:, None] * d), axis=1), dtype=np.float64)


def inside(P: Arr, poly: Arr) -> Arr:
    """Even-odd point-in-polygon test of each point of P (n, 2)."""
    x, y = P[:, 0], P[:, 1]
    result = np.zeros(len(P), dtype=bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        result ^= crosses & (x < xc)
    return result


def poly_distance(P: Arr, poly: Arr) -> Arr:
    """0 inside the polygon, else the distance to its boundary."""
    d = np.min([seg_distance(P, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))],
               axis=0)
    return np.where(inside(P, poly), 0.0, d)


@dataclass
class Raster:
    """Truth classes of the floor plan on a world grid: FLOOR inside rooms, WALL within
    ``wall_half_m`` of a solid wall, BORDER (not judged) up to ``border_m`` from it, DOOR on a
    door gap, OUTSIDE elsewhere."""

    origin: Arr
    cell: float
    classes: Any  # (rows, cols) uint8

    def classify(self, P: Arr) -> Any:
        """The class at each world point (n, 2); OUTSIDE off the raster."""
        ij = np.floor((P - self.origin) / self.cell).astype(int)
        rows, cols = self.classes.shape
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < cols) & (ij[:, 1] >= 0) & (ij[:, 1] < rows)
        out = np.full(len(P), OUTSIDE, dtype=np.uint8)
        out[ok] = self.classes[ij[ok, 1], ij[ok, 0]]
        return out



def rasterise(plan: FloorPlan, cell: float = 0.05, wall_half_m: float = 0.075,
              border_m: float = 0.15, margin_m: float = 0.5) -> Raster:
    pts = np.vstack(plan.rooms + [np.array([a, b]) for a, b in plan.walls])
    lo = pts.min(axis=0) - margin_m
    hi = pts.max(axis=0) + margin_m
    cols, rows = (np.ceil((hi - lo) / cell)).astype(int)
    xs = lo[0] + (np.arange(cols) + 0.5) * cell
    ys = lo[1] + (np.arange(rows) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    P = np.column_stack([gx.ravel(), gy.ravel()])
    classes = np.full(len(P), OUTSIDE, dtype=np.uint8)
    for poly in plan.rooms:
        classes[inside(P, poly)] = FLOOR
    for door in plan.doors:
        classes[seg_distance(P, door.a, door.b) <= wall_half_m] = DOOR
    if plan.walls:  # a solid wall wins over a door gap at the jambs
        dist = np.min([seg_distance(P, a, b) for a, b in plan.walls], axis=0)
        classes[(dist > wall_half_m) & (dist <= border_m) & (classes == FLOOR)] = BORDER
        classes[dist <= wall_half_m] = WALL
    return Raster(lo, cell, classes.reshape(rows, cols))


def ray_cast(plan: FloorPlan, origin: Arr, yaw_deg: float, max_m: float = 50.0) -> float | None:
    """Distance from ``origin`` (x, y) along heading ``yaw_deg`` to the nearest solid wall."""
    d = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
    best: float | None = None
    for a, b in plan.walls:
        e = b - a
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-12:
            continue
        w = a - origin
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
        u = (d[0] * w[1] - d[1] * w[0]) / den
        if t > 1e-9 and -1e-9 <= u <= 1 + 1e-9 and t <= max_m and (best is None or t < best):
            best = float(t)
    return best


def wall_between(plan: FloorPlan, origin: Arr, P: Arr) -> Arr:
    """For each point of ``P`` (n, 2): whether the segment from ``origin`` (x, y) to it crosses
    a solid wall of the floor plan (door gaps are cut out of the walls)."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    out = np.zeros(len(P), dtype=bool)
    o = np.asarray(origin, dtype=np.float64)[:2]
    d = P - o
    for a, b in plan.walls:
        e = b - a
        den = d[:, 0] * (-e[1]) - d[:, 1] * (-e[0])
        w = a - o
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
            u = (d[:, 0] * w[1] - d[:, 1] * w[0]) / den
        out |= (np.abs(den) > 1e-12) & (t > 1e-9) & (t < 1 - 1e-9) & (u >= -1e-9) & \
            (u <= 1 + 1e-9)
    return out
