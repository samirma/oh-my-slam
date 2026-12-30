"""Where images lie, from an answer of LoopMap (README "How images are placed").

LoopMap gives every image of one call a pose, a focal length and a depth in one frame of its own,
in one unit of its own. These functions say which of them to trust (``ties``), how the answer
lies on the map (``fits``), and what a new map's level and metres are (``level``). They hold no
state: ``mapping.register`` calls the model and keeps the results.

* **Which images hold together.** The model improves its poses pass by pass. Two images hold
  together when its last two passes agree on their relative pose (``TURN_DEG``, ``SHIFT``).
* **How the answer lies on the map.** Each old image that holds together with another gives one
  similarity: its stored pose, and its stored depth over the new one. The images the largest
  agreeing set of old ones holds, directly or through each other, are placed by it; nothing else
  places an image. Other agreeing sets are the other places that fit (``fits``).
* **Level and metres.** The floor is the level surface above which every camera stands at the
  height sent for it, with one size for all of them (``level``)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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
MEET = 0.05  # a match lies where the answer puts it: rays apart, about ``AGREE_DEG``
OWN_DEG, OWN_SHIFT = 6.0, 0.3  # the pose that two images' matches give is near the answer's: turn,
OWN_MEET = 0.02  # ... position (share of the depth); a match lies this near where that puts it
TRAVEL_FAR = 0.4  # cameras this far apart (of the depth) tell by how much an answer's travel is off
TRAVEL_NEAR = 0.1  # ... and this far apart, that it is right
TRAVEL_PAIRS = 3  # so many pairs of images far apart tell it
TRAVEL_OFF = 0.15  # ... when all pairs say more than this (ln); those of right answers say 0.08
TRAVEL_COS = 0.87  # the matches of a pair put the other camera where the answer does, within 30 deg
SIGMA_SHIFT = 0.03  # one sigma (3-D RMS) of a placed image: share of the scene's depth, ...
SIGMA_DEG = 1.2  # ... and its turn, as measured (README "Pose sigmas")
HEADING_MIN = 0.1  # a camera within about 6 deg of straight down or up has no heading of its own
LEVEL_COS = (0.9, 0.96, 0.985)  # surfaces that face up, sought ever closer to the up direction
LEVEL_POINTS = 200
LEVEL_TILT_DEG = 10.0, 45.0  # how far the level surfaces may lie from the up the images show:
#   as far as these disagree, within these bounds (past the last a wall is as near as the floor)
LEVEL_M = 0.02  # points this near a level belong to it
LEVEL_CAMERAS = 0.06  # the cameras' sizes over one level: their median deviation at most (ln)
LEVEL_SHOWN = 0.02  # an image shows the floor with this share of its points on it
MONOCULAR_SIGMA_REL = 0.65  # the metres the monocular model sees, as measured (ln)


@dataclass
class View:
    """One image of an answer: its camera-to-world pose in the last pass and in the one before,
    and the lens ``K`` on the grid of its ``depth`` (0: an ignored pixel)."""

    before: Array
    T: Array
    depth: NDArray[np.float32]
    K: Array


@dataclass
class Similarity:
    """How an answer lies on the map: ``x_map = size R x + t``."""

    size: float
    R: Array
    t: Array

    def pose(self, T: Array) -> Array:
        out = np.eye(4)
        out[:3, :3] = self.R @ T[:3, :3]
        out[:3, 3] = self.size * self.R @ T[:3, 3] + self.t
        return out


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
    the new ones it places, the sigmas of these, and every image that holds together with these
    old ones, through whichever images."""

    onto: Similarity
    old: list[int]
    new: set[int]
    sigma_pos_m: float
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
    depth = scene_depth(views)

    def agree(p: int, q: int) -> bool:
        a, b = single[p], single[q]
        near = AGREE_SHIFT * max(a.size * depth, apart(old[p].T, old[q].T)[0])
        return turn_deg(a.R.T @ b.R) <= AGREE_DEG and abs(math.log(a.size / b.size)) <= AGREE_SIZE \
            and float(np.linalg.norm(a.pose(views[q].T)[:3, 3] - old[q].T[:3, 3])) <= near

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
        out.append(_fit(views, old, tied, best, single))
    return out


def _fit(views: Sequence[View], old: Sequence[Old], tied: NDArray[np.bool_], best: list[int],
         single: dict[int, Similarity]) -> Fit:
    """The agreeing old images ``best`` as one fit. Its sigmas are the measured ones, larger by
    how much these images disagree, and never below their own."""
    U, _, V = np.linalg.svd(sum((single[p].R for p in best), np.zeros((3, 3))))
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ V)]) @ V
    size = math.exp(float(np.median([math.log(single[p].size) for p in best])))
    onto = Similarity(size, R, np.median(
        [old[p].T[:3, 3] - size * R @ views[p].T[:3, 3] for p in best], axis=0))
    off = np.array([apart(onto.pose(views[p].T), old[p].T) for p in best])
    spread = np.sqrt((off ** 2).mean(0))
    own = np.median([[old[p].sigma_pos_m, old[p].sigma_rot_deg] for p in best], axis=0)
    base = sigma_m(views, size)
    new = joined(tied, best, range(len(old), len(views))) - set(best)
    return Fit(onto, best, new, max(math.hypot(base, spread[0]), own[0]),
               max(math.hypot(SIGMA_DEG, spread[1]), own[1]),
               joined(tied, best, range(len(views))), float(spread[0]))


# -- a new map's level and metres ------------------------------------------------------------------


@dataclass
class Level:
    """The level of an answer: its up direction, and with camera heights that fit it the floor's
    level along it, the metres of one unit, and the images that show the floor."""

    up: Array
    floor: float | None = None
    size: float | None = None
    shown: tuple[int, ...] = ()


def _facing_up(views: Sequence[View]) -> tuple[Array, Array, NDArray[np.int64]]:
    """The points of an answer (every third pixel), the direction each one's surface faces, and
    the image each is of."""
    points, facing, image = [], [], []
    for i, view in enumerate(views):
        z = view.depth[::3, ::3].astype(np.float64)
        z[z <= 0] = np.nan
        v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]] * 3 + 0.5
        X = unproject_pixels(u, v, z, view.K)
        n = np.cross(X[2:, 1:-1] - X[:-2, 1:-1], X[1:-1, 2:] - X[1:-1, :-2])
        c = X[1:-1, 1:-1]
        n *= -np.sign((n * c).sum(-1, keepdims=True))  # towards the camera
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        ok = np.isfinite(n).all(-1) & np.isfinite(c).all(-1)
        points.append(c[ok] @ view.T[:3, :3].T + view.T[:3, 3])
        facing.append(n[ok] @ view.T[:3, :3].T)
        image.append(np.full(int(ok.sum()), i))
    return np.concatenate(points), np.concatenate(facing), np.concatenate(image)


def mean_up(ups: Sequence[Array]) -> Array:
    """One up direction of several, as unit vectors: their median, which a few wrong ones do not
    move."""
    m = np.median(np.array(ups), axis=0)
    out: Array = m / np.linalg.norm(m)
    return out


def level(views: Sequence[View], ups: Sequence[Array], heights: Sequence[float | None],
          own: float) -> Level:
    """The level of an answer: ``ups`` are the up directions its images show, in their cameras,
    ``heights`` the camera heights sent, ``own`` the answer's unit as the monocular model sees it.
    The up direction is that of the level surfaces near the images' own mean, as near as these
    agree with it: they say little of images that look straight down. The floor is the level
    below every camera above which those with a height stand at it with one size, holding the most
    points; when all have one height each level fits with a size of its own, so the points count
    the less the farther that is from ``own``. The size is the median of the images that show the
    floor, without those farther than ``AGREE_SIZE`` from what all the heights say together."""
    each = np.array([v.T[:3, :3] @ u for v, u in zip(views, ups, strict=True)])
    seen = up = mean_up(list(each))
    spread = math.degrees(math.acos(min(1.0, max(-1.0, float(np.median(each @ seen))))))
    near = math.cos(math.radians(min(max(spread, LEVEL_TILT_DEG[0]), LEVEL_TILT_DEG[1])))
    points, facing, image = _facing_up(views)
    for least in (min(LEVEL_COS[0], near), *LEVEL_COS[1:]):
        flat = facing @ up > least
        if flat.sum() < LEVEL_POINTS:
            break
        up = mean_up([np.median(facing[flat], axis=0)])
    if float(up @ seen) < near:
        up = seen
    flat = facing @ up > LEVEL_COS[-1]
    y, image = points[flat] @ up, image[flat]
    centres = np.array([v.T[:3, 3] @ up for v in views])
    known = [i for i, h in enumerate(heights) if h is not None]
    if not known or len(y) < LEVEL_POINTS:
        return Level(up)
    sent = np.array([h for h in heights if h is not None])
    best: tuple[float, float, float] | None = None  # score, level, ln of the size
    for g in np.quantile(y, np.linspace(0.002, 0.6, 400)):
        if (centres <= g).any():
            break
        sizes = np.log(sent / (centres[known] - g))
        k = float(np.median(sizes))
        off = float(np.median(np.abs(sizes - k)))
        score = float(np.count_nonzero(np.abs(y - g) < LEVEL_M / math.exp(k))) \
            * math.exp(-(2 * off / LEVEL_CAMERAS) ** 2
                       - ((k - math.log(own)) / MONOCULAR_SIGMA_REL) ** 2 / 2)
        if off <= LEVEL_CAMERAS and (best is None or score > best[0]):
            best = score, float(g), k
    if best is None:
        return Level(up)
    on = np.abs(y - best[1]) < LEVEL_M / math.exp(best[2])
    floor = float(np.median(y[on]))
    sizes = np.log(sent / (centres[known] - floor))
    shown = [j for j, i in enumerate(known) if abs(sizes[j] - np.median(sizes)) <= AGREE_SIZE
             and np.count_nonzero(on & (image == i)) >= LEVEL_SHOWN * views[i].depth[::3, ::3].size]
    if not shown:
        return Level(up)
    return Level(up, floor, math.exp(float(np.median(sizes[shown]))),
                 tuple(known[j] for j in shown))


def first_pose(up_cam: Array, height_m: float) -> Array:
    """The pose of the camera that fixes a map's frame (map.md §1): +z up (``up_cam`` in its
    frame), +x its heading, ``height_m`` above the origin. Looking straight down or up its heading
    is the direction of the image's top or bottom edge."""
    up = up_cam / np.linalg.norm(up_cam)
    ahead = np.array([0.0, 0.0, 1.0])
    if math.hypot(up[0], up[1]) < HEADING_MIN:
        ahead = np.array([0.0, -1.0 if up[2] < 0 else 1.0, 0.0])
    x = ahead - (ahead @ up) * up
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(up, x), up])  # rows: the map's axes in the camera
    T[2, 3] = height_m
    return T
