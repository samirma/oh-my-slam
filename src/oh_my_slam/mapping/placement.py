"""Where images lie, from an answer of LoopMap (README "How images are placed").

LoopMap gives every image of one call a pose, a focal length and a depth in one frame of its own,
in one unit of its own. These functions say which of them to trust (``ties``), how the answer
lies on the map (``fits``), and which way is up on a new map (``level``). They hold no state:
``mapping.register`` calls the model and keeps the results.

* **Which images hold together.** The model improves its poses pass by pass. Two images hold
  together when its last two passes agree on their relative pose (``TURN_DEG``, ``SHIFT``).
* **How the answer lies on the map.** Each old image that holds together with another gives one
  similarity: its stored pose, and its stored depth over the new one. The images the largest
  agreeing set of old ones holds, directly or through each other, are placed by it; nothing else
  places an image. Other agreeing sets are the other places that fit (``fits``).
* **How far the cameras travelled.** Where the model takes the lens for another than it is, its
  cameras stand too far apart or too near each other for its depths. Where the old ones, whose
  places the map knows, show it, they correct the new ones (``_shows_travel_off``, ``_fit``).
* **Level.** Up is the direction that most of the surfaces which the images show face and that the
  images' own ups bear out (``level``)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.geometry import unproject_pixels
from oh_my_slam.mapping.checks import median_depth

Array = NDArray[np.float64]

TURN_DEG = 0.5  # the last two passes agree on two images' relative turn ...
SHIFT = 0.02  # ... and relative position, as a share of the scene's median depth
AGREE_DEG = 3.0  # two old images agree on how the answer lies on the map: turn, ...
AGREE_SHIFT = 0.1  # ... position (share of the scene's depth, or of their distance), ...
AGREE_SIZE = 0.1  # ... size (ln)
TRAVEL_PER_LENS = 3.0  # an answer's travel is off by this many times what its lens is off (ln) ...
TRAVEL_SHOWN = 0.8  # ... when correcting it leaves at most this share of the old cameras' errors
MEET = 0.05  # a match lies where the answer puts it: rays apart, about ``AGREE_DEG``
OWN_DEG, OWN_SHIFT = 6.0, 0.3  # the pose that two images' matches give is near the answer's: turn,
OWN_MEET = 0.02  # ... position (share of the depth); a match lies this near where that puts it
TRAVEL_FAR = 0.4  # cameras this far apart (of the depth) tell by how much an answer's travel is off
TRAVEL_NEAR = 0.1  # ... and this far apart, that it is right
TRAVEL_PAIRS = 3  # so many pairs of images far apart tell it
TRAVEL_OFF = 0.15  # ... when all pairs say more than this (ln); those of right answers say 0.11
TRAVEL_COS = 0.87  # the matches of a pair put the other camera where the answer does, within 30 deg
SIGMA_SHIFT = 0.03  # one sigma (3-D RMS) of a placed image: share of the scene's depth, ...
SIGMA_DEG = 1.2  # ... and its turn, as measured (README "Pose sigmas")
HEADING_MIN = 0.1  # a camera within about 6 deg of straight down or up has no heading of its own
LEVEL_COS = 0.985  # surfaces that face within 10 deg of a direction are level along it
LEVEL_SAMPLE = 2000  # points among which the direction that most surfaces face is sought
LEVEL_TILT_DEG = 7.0  # an image's up bears out a direction the less the farther it is, and none
#   twice as far as the images' ups are apart (their mean angle, or this when it is less)
MONOCULAR_SIGMA_REL = 0.65  # the metres the monocular model sees, as measured (ln)


@dataclass
class View:
    """One image of an answer: its camera-to-world pose in the last pass and in the one before,
    the lens ``K`` on the grid of its ``depth`` (0: an ignored pixel), and by how much the focal
    length that the model found is longer (ln)."""

    before: Array
    T: Array
    depth: NDArray[np.float32]
    K: Array
    lens_off: float = 0.0


@dataclass
class Similarity:
    """How an answer lies on the map: ``x_map = size R x + t``, its cameras at
    ``travel size R x + t``."""

    size: float
    R: Array
    t: Array
    travel: Array = field(default_factory=lambda: np.eye(3))

    def pose(self, T: Array) -> Array:
        out = np.eye(4)
        out[:3, :3] = self.R @ T[:3, :3]
        out[:3, 3] = self.travel @ (self.size * self.R @ T[:3, 3]) + self.t
        return out

    def view(self, v: View) -> View:
        """An image of the answer on the map, its depth in metres."""
        return replace(v, T=self.pose(v.T), depth=(v.depth * self.size).astype(np.float32))


@dataclass
class Old:
    """An image the map holds: its pose and its depth (metres) there, its sigmas, and its turn in
    the order of addition."""

    T: Array
    depth: NDArray[np.float32]
    sigma_pos_m: float
    sigma_rot_deg: float
    order: int = 0


@dataclass
class Fit:
    """One way the answer lies on the map: the old images that agree on it (indices), those of
    the new ones it places, the sigmas (of the position, for every image of the answer), and every
    image that holds together with these old ones, through whichever images."""

    onto: Similarity
    old: list[int]
    new: set[int]
    sigma_pos_m: Array
    sigma_rot_deg: float
    reach: set[int]
    spread_m: float  # how far these old images disagree on where they are


def turn_deg(R: Array) -> float:
    """The angle of a rotation, in degrees."""
    c = (float(np.trace(R[:3, :3])) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def apart(A: Array, B: Array) -> tuple[float, float]:
    """Distance (m) and angle (deg) between two poses."""
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), turn_deg(A[:3, :3].T @ B[:3, :3])


def natural_key(name: str) -> tuple[Any, ...]:
    """The key of names in natural order (map.md §1, Name order): a run of digits compares as a
    number and comes before any other character; names alike go by their characters' codes."""
    out: list[tuple[int, int, str]] = []
    for part in re.findall(r"[0-9]+|[^0-9]", name):
        digits = part.lstrip("0")  # a longer number is larger, whatever its length
        out.append((0, len(digits), digits) if part[0] in "0123456789" else (1, ord(part), ""))
    return tuple(out), name


def choose(votes: Sequence[dict[str, int]], n: int) -> list[str]:
    """At most ``n`` old images: the best verified matches of each image (``votes``: old image ->
    matches) in turn."""
    best = [sorted(v, key=lambda k: (-v[k], k)) for v in votes]
    turns = [ids[i] for i in range(max(map(len, best), default=0)) for ids in best if i < len(ids)]
    return list(dict.fromkeys(turns))[:n]


def scene_depth(views: Sequence[View]) -> float:
    """The scene's median depth, in the answer's unit."""
    return float(np.median([m for v in views if (m := median_depth(v.depth)) is not None]))


def sigma_m(views: Sequence[View], size: float) -> float:
    """The position sigma (m) of the images of an answer whose unit is ``size`` metres."""
    return SIGMA_SHIFT * size * scene_depth(views)


def _travel_off(views: Sequence[View]) -> float:
    """How far off (ln) an answer's camera distances may be, one sigma: the more, the more the
    lens that the model found is off."""
    return TRAVEL_PER_LENS * abs(float(np.median([v.lens_off for v in views])))


def ties(views: Sequence[View], turn: float = TURN_DEG, shift: float = SHIFT
         ) -> NDArray[np.bool_]:
    """On which pairs of images the last two passes agree, within ``turn`` degrees and ``shift``
    of the scene's median depth."""
    a, b = (np.array([getattr(v, k) for v in views]) for k in ("before", "T"))

    def spread(T: Array) -> float:
        return float(np.linalg.norm(T[:, :3, 3] - T[:, :3, 3].mean(0), axis=1).sum())

    a[:, :3, 3] *= spread(b) / max(spread(a), 1e-9)  # each pass has its own unit
    depth = scene_depth(views)
    n = len(views)
    out = np.zeros((n, n), bool)
    for p, q in ((i, j) for i in range(n) for j in range(i)):
        moved = [(np.linalg.inv(a[i]) @ a[j], np.linalg.inv(b[i]) @ b[j])
                 for i, j in ((p, q), (q, p))]
        out[p, q] = out[q, p] = turn_deg(moved[0][0][:3, :3].T @ moved[0][1][:3, :3]) <= turn \
            and all(np.linalg.norm(x[:3, 3] - y[:3, 3]) <= shift * depth for x, y in moved)
    return out


def _points(v: View, rays: Array) -> tuple[Array, NDArray[np.bool_]]:
    """What a view sees along ``rays`` (``Intrinsics.rays``), at its depth, and where it has one."""
    h, width = v.depth.shape
    cols, rows = (rays * v.K[[0, 1], [0, 1]] + v.K[:2, 2]).astype(int).T
    z = v.depth[rows.clip(0, h - 1), cols.clip(0, width - 1)].astype(float)
    return np.column_stack([rays, np.ones(len(rays))]) * z[:, None], z > 0


def meeting(a: View, b: View, rays_a: Array, rays_b: Array) -> int:
    """How many matches of two images (their rays) the answer explains: each point, at its depth,
    is seen from the other image where its partner is (``MEET``)."""
    ok = np.ones(len(rays_a), bool)
    for v, w, seen, there in ((a, b, rays_a, rays_b), (b, a, rays_b, rays_a)):
        T = np.linalg.inv(w.T) @ v.T
        points, has = _points(v, seen)
        x = points @ T[:3, :3].T + T[:3, 3]
        front = has & (x[:, 2] > 0)
        at = x[:, :2] / np.where(front, x[:, 2], 1.0)[:, None]
        ok &= front & (np.linalg.norm(at - there, axis=1) < MEET)
    return len(np.unique(rays_a[ok].round(3), axis=0))


def _own_pose(a: View, b: View, rays_a: Array, rays_b: Array) -> tuple[Array, int, float]:
    """The pose of ``b`` in ``a`` that the matches of the two images give with the depths of ``a``,
    how many of them give it (0 when most do not), and their median depth."""
    points, has = _points(a, rays_a)
    if has.sum() < 6:
        return np.eye(4), 0, 0.0
    points, there = points[has], rays_b[has].astype(float)
    found, turn, shift, on = cv2.solvePnPRansac(points, there, np.eye(3), None, None, None, False,
                                                300, OWN_MEET, 0.999)
    if not found or 2 * len(on) < len(rays_a):
        return np.eye(4), 0, 0.0
    own = np.eye(4)
    own[:3, :3], own[:3, 3] = cv2.Rodrigues(turn)[0], shift[:, 0]
    return np.linalg.inv(own), len(on), float(np.median(points[:, 2]))


def bearing_out(a: View, b: View, rays_a: Array, rays_b: Array) -> int:
    """How many matches of two images give, with the depths of ``a``, about the pose of ``b`` that
    the answer gives (``OWN_DEG``, ``OWN_SHIFT``); none when most of them do not."""
    own, on, depth = _own_pose(a, b, rays_a, rays_b)
    off, deg = apart(own, np.linalg.inv(a.T) @ b.T)
    return on if deg < OWN_DEG and off < OWN_SHIFT * depth else 0


def travel(a: View, b: View, rays_a: Array, rays_b: Array, least: int
           ) -> tuple[float, float] | None:
    """How much farther apart the matches of two images put the cameras, with the depths of
    either, than the answer does (ln), and how far apart that is (share of the depth). None where
    fewer than ``least`` say so, or they put the other camera in another direction, as those of a
    repeated pattern do."""
    said = []
    for v, w, seen, there in ((a, b, rays_a, rays_b), (b, a, rays_b, rays_a)):
        own, on, depth = _own_pose(v, w, seen, there)
        x, was = own[:3, 3], (np.linalg.inv(v.T) @ w.T)[:3, 3]
        far, near = float(np.linalg.norm(x)), float(np.linalg.norm(was))
        if on < least or x @ was <= TRAVEL_COS * far * near:
            return None
        said.append((math.log(far / near), far / depth))
    return sum(s for s, _ in said) / 2, min(f for _, f in said)


def stretch(said: dict[tuple[int, int], tuple[float, float]]) -> float:
    """By how much an answer's camera positions are to be scaled to go with its depths, from what
    its pairs of images say (``travel``): the median of those far apart, where every pair says much
    more. 1 where one image is in all of them: it alone may lie wrong. An answer puts cameras too
    near each other, not too far; it is a repeated pattern that says less."""
    far = {pair: by for pair, (by, apart) in said.items() if apart >= TRAVEL_FAR}
    if len(far) < TRAVEL_PAIRS or set.intersection(*map(set, far)):
        return 1.0
    if min(by for by, _ in said.values()) <= TRAVEL_OFF:
        return 1.0
    return math.exp(float(np.median(list(far.values()))))


def joined(tied: NDArray[np.bool_], start: Iterable[int], among: Iterable[int]) -> set[int]:
    """``start`` and the images of ``among`` that hold together with it, directly or through
    each other."""
    out, left = set(start), set(among)
    while more := {q for q in left - out if tied[q, list(out)].any()}:
        out |= more
    return out


def _size(old: Old, view: View) -> float:
    """The answer's unit in map metres, by one old image: its stored depth over the new one."""
    h, w = view.depth.shape
    rows, cols = (np.arange(0, n, 4) for n in (h, w))
    H, W = old.depth.shape
    was = old.depth[rows * H // h][:, cols * W // w]
    now = view.depth[rows][:, cols]
    ok = (was > 0) & (now > 0)
    return float(np.median(was[ok] / now[ok])) if ok.any() else 0.0


def fits(views: Sequence[View], old: Sequence[Old], tied: NDArray[np.bool_]) -> list[Fit]:
    """The ways an answer lies on the map, those that two old images or more agree on first, and of
    these the one with the newest image, as later images win (map.md §3); the first ``len(old)``
    views are of the old images. An answer has one unit: its metres are the median of what the old
    images give, without those that differ from the first way's."""
    n, everything = len(old), range(len(views))

    def onto(p: int, size: float) -> Similarity:
        R = old[p].T[:3, :3] @ views[p].T[:3, :3].T
        return Similarity(size, R, old[p].T[:3, 3] - size * R @ views[p].T[:3, 3])

    single = {p: onto(p, size) for p in range(n)
              if tied[p].any() and (size := _size(old[p], views[p])) > 0}
    depth, shown = scene_depth(views), _shows_travel_off(views, old, single)
    off = math.exp(_travel_off(views)) if shown else 1.0

    def agree(p: int, q: int) -> bool:
        a, b = single[p], single[q]
        was, now = (T[:3, 3] - old[p].T[:3, 3] for T in (old[q].T, a.pose(views[q].T)))
        now *= min(max(float(now @ was) / max(float(now @ now), 1e-12), 1.0 / off), off)
        near = AGREE_SHIFT * max(a.size * depth, float(np.linalg.norm(was)))
        return turn_deg(a.R.T @ b.R) <= AGREE_DEG and abs(math.log(a.size / b.size)) <= AGREE_SIZE \
            and float(np.linalg.norm(now - was)) <= near

    group = {p: joined(tied, [p], everything) for p in single}
    out: list[Fit] = []
    left = set(single)
    while left:
        best = max(([q for q in sorted(left) if q in group[p] and agree(p, q)]
                    for p in sorted(left)), key=lambda b: (
                       len(b) > 1, max(old[q].order for q in b), len(b)))
        if not out:
            first = float(np.median([math.log(single[p].size) for p in best]))
            near = [m for s in single.values() if abs((m := math.log(s.size)) - first) <= AGREE_SIZE]
            single = {p: onto(p, math.exp(float(np.median(near)))) for p in single}
        left -= set(best)
        out.append(_fit(views, old, tied, best, single, shown))
    return out


def _laid(views: Sequence[View], old: Sequence[Old], single: dict[int, Similarity],
          among: list[int]) -> tuple[float, Array, Array, Array]:
    """The size and the turn that the old images ``among`` give together, where the map has their
    cameras, and where every camera of the answer lies by that size and turn (but for a shift)."""
    U, _, V = np.linalg.svd(sum((single[p].R for p in among), np.zeros((3, 3))))
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ V)]) @ V
    size = math.exp(float(np.median([math.log(single[p].size) for p in among])))
    return size, R, np.array([old[p].T[:3, 3] for p in among]), \
        np.array([size * R @ v.T[:3, 3] for v in views])


def _travel(was: Array, seen: Array, noise: float, off: float) -> tuple[Array, Array]:
    """What turns the places ``seen`` of cameras, about their mean, into those they have (``was``):
    least squares, against no change, as they are seen to ``noise`` m and their distances may be
    ``off`` (one sigma, as a share). Also how unsure that leaves another place, over ``noise``."""
    x = seen - seen.mean(0)
    unsure = off ** 2 * np.linalg.inv(noise ** 2 * np.eye(3) + off ** 2 * x.T @ x)
    return np.eye(3) + (was - was.mean(0) - x).T @ x @ unsure, unsure


def _shows_travel_off(views: Sequence[View], old: Sequence[Old], single: dict[int, Similarity]
                      ) -> bool:
    """Whether the old images show that the answer's cameras stand too far apart or too near each
    other: each lies nearer its place when the others correct it (``TRAVEL_SHOWN``). Two cannot:
    the one says nothing of the other."""
    if len(single) < 3:
        return False
    size, _, was, seen = _laid(views, old, single, among := list(single))
    seen = seen[among]

    def error(off: float) -> float:
        out = 0.0
        for i in range(len(among)):
            rest = np.arange(len(among)) != i
            by, _ = _travel(was[rest], seen[rest], sigma_m(views, size), off)
            miss = by @ (seen[i] - seen[rest].mean(0)) + was[rest].mean(0) - was[i]
            out += float(miss @ miss)
        return out

    return error(_travel_off(views)) < TRAVEL_SHOWN * error(0.0)


def _fit(views: Sequence[View], old: Sequence[Old], tied: NDArray[np.bool_], best: list[int],
         single: dict[int, Similarity], shown: bool) -> Fit:
    """The agreeing old images ``best`` as one fit. The answer's cameras are spread or drawn
    together where the old ones show (``shown``) that it is needed. The sigmas are the measured ones, larger
    by how much these images disagree and by what they do not say of an image away from them, and
    never below their own."""
    size, R, was, seen = _laid(views, old, single, best)
    away = seen - seen[best].mean(0)
    base, off = sigma_m(views, size), _travel_off(views)
    if not shown:  # nor can it be more than what would move them by as much as they are unsure
        off = min(off, base / max(float(np.linalg.norm(away[best])), 1e-9))
    by, unsure = _travel(was, seen[best], base, off)
    by = by if shown else np.eye(3)
    onto = Similarity(size, R, np.median(was - seen[best] @ by.T, axis=0), by)
    miss = np.array([apart(onto.pose(views[p].T), old[p].T) for p in best])
    spread = np.sqrt((miss ** 2).mean(0))
    own = np.median([[old[p].sigma_pos_m, old[p].sigma_rot_deg] for p in best], axis=0)
    each = base * np.sqrt(1.0 + (away @ unsure * away).sum(1))
    new = joined(tied, best, range(len(old), len(views))) - set(best)
    return Fit(onto, best, new, np.maximum(np.hypot(each, spread[0]), own[0]),
               max(math.hypot(SIGMA_DEG, spread[1]), own[1]),
               joined(tied, best, range(len(views))), float(spread[0]))


# -- a new map's level ------------------------------------------------------------------------------


def _facing(views: Sequence[View]) -> Array:
    """The direction that the surface at each point of an answer (every third pixel) faces."""
    out = []
    for view in views:
        z = view.depth[::3, ::3].astype(np.float64)
        z[z <= 0] = np.nan
        v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]] * 3 + 0.5
        X = unproject_pixels(u, v, z, view.K)
        n = np.cross(X[2:, 1:-1] - X[:-2, 1:-1], X[1:-1, 2:] - X[1:-1, :-2])
        n *= -np.sign((n * X[1:-1, 1:-1]).sum(-1, keepdims=True))  # towards the camera
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        out.append(n[np.isfinite(n).all(-1)] @ view.T[:3, :3].T)
    return np.concatenate(out)


def _borne_out(directions: Array, ups: Array) -> Array:
    """How well the up directions of the images (``ups``) bear out each of ``directions``, 0 to 1:
    those of images that look straight down are often about 90 deg off (README "Scale")."""
    apart = np.degrees(np.arccos(np.clip(ups @ ups.T, -1.0, 1.0)))
    off = np.degrees(np.arccos(np.clip(directions @ ups.T, -1.0, 1.0)))
    width = 2.0 * max(float(apart.mean()), LEVEL_TILT_DEG)
    out: Array = np.maximum(1.0 - (off / width) ** 2, 0.0).mean(1)
    return out


def level(views: Sequence[View], ups: Sequence[Array]) -> Array:
    """The up direction of an answer: the one that most surfaces face and that the up directions
    its images show in their cameras (``ups``) bear out; without one, the up that is nearest to all
    the others."""
    seen = np.array([v.T[:3, :3] @ u for v, u in zip(views, ups, strict=True)])
    facing = _facing(views)
    some = facing[::len(facing) // LEVEL_SAMPLE + 1]
    along = some @ some.T > LEVEL_COS
    score = along.sum(1) * _borne_out(some, seen)
    if score.max(initial=0.0) <= 0:
        nearest: Array = seen[int(np.argmax((seen @ seen.T).sum(1)))]
        return nearest
    near = some[along[int(np.argmax(score))]].mean(0)
    up: Array = np.median(facing[facing @ near > LEVEL_COS * np.linalg.norm(near)], axis=0)
    return up / np.linalg.norm(up)


def first_pose(up_cam: Array) -> Array:
    """The pose of the camera that fixes a map's frame (map.md §1): at the origin, +z up
    (``up_cam`` in its frame), +x its heading. Looking straight down or up its heading is the
    direction of the image's top or bottom edge."""
    up = up_cam / np.linalg.norm(up_cam)
    ahead = np.array([0.0, 0.0, 1.0])
    if math.hypot(up[0], up[1]) < HEADING_MIN:
        ahead = np.array([0.0, -1.0 if up[2] < 0 else 1.0, 0.0])
    x = ahead - (ahead @ up) * up
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(up, x), up])  # rows: the map's axes in the camera
    return T
