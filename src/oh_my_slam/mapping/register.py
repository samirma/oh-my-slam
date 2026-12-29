"""Placing images on a map (README "How images are placed"; map.md §1, §2, api.md §4, §6): the
one way an update, a dry run and a locate find where an image was taken.

``register`` places the images of an update, ``locate`` one image by itself. Both ask the
multi-view model about the new images together with a few the map holds, and take its answer as
``mapping.placement`` judges it. They read the map and change nothing of it: an update adds what
``register`` returns (``FusedMap.add``)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.images import on_grid
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import placement as at
from oh_my_slam.mapping.checks import TOO_CLOSE_M, median_depth
from oh_my_slam.mapping.floor import (
    DEFAULT_HEIGHT_SIGMA_M,
    FLOOR_JUDGED_REL,
    K_SIGMA,
    floor_band,
    own_floor,
)
from oh_my_slam.mapping.fused_map import FusedMap, Keyframe
from oh_my_slam.mapping.matching import MIN_MATCHES, Features, shows_same, verified
from oh_my_slam.reconstruction.multiview import MAX_IMAGES, Answer

Array = NDArray[np.float64]

OLD_MIN, OLD_MAX = 4, 8  # old images that go along: as many as new ones, within these
MATCH_THREADS = 8  # old images matched at once (OpenCV and numpy release the GIL)
CONFIRMED_BY = 2  # an image that holds together with this many others is never ``too_close``
DUPLICATE_M, DUPLICATE_DEG = 0.02, 2.0  # api.md §4
HEIGHTS_SIGMA_REL = 0.03  # of a map's metres from camera heights, at least (README "Scale")
RIVAL_M, RIVAL_DEG = 0.10, 5.0  # api.md §6 "Ambiguity": a rival is farther off, ...
RIVAL_SUPPORT = 0.25  # ... and supported by this share of the best place's images


@dataclass
class Photo:
    """An image to place, on its camera's canonical pinhole."""

    name: str
    camera_id: str
    path: Path
    rgb: NDArray[np.uint8]
    K: Intrinsics
    feats: Features
    ignore: NDArray[np.bool_] | None = None
    height_m: float | None = None  # of the camera above the floor, as sent; and its sigma
    height_sigma_m: float | None = None
    few: bool = False  # it has ``few_features``: it holds together only with what it matches

    @property
    def can_match(self) -> bool:
        """Whether it is worth asking about."""
        return not self.few or len(self.feats.at) >= MIN_MATCHES


@dataclass
class Single:
    """What one image shows by itself: its depth in the monocular model's metres (0: none, or
    ignored), with the grid's intrinsics, and the up direction in its camera when asked for."""

    depth: NDArray[np.float32]
    K: Intrinsics
    up: Array | None = None


class Models(Protocol):
    def stop(self) -> bool:
        """Whether the answers are not wanted any more: ``views`` and ``single`` then raise."""

    def views(self, images: list[Path]) -> list[Answer]: ...

    def single(self, photo: Photo, up: bool = False) -> Single: ...


@dataclass
class Placed:
    """What became of an image: its place (``keyframe``), or the ``reason`` it has none."""

    name: str
    reason: str | None = None
    keyframe: Keyframe | None = None
    scene_m: float | None = None  # its median distance to the scene, with ``too_close``
    duplicate_of: str | None = None


@dataclass
class Registration:
    """What ``register`` found: every image by name, the scale (the map's, or the one a first
    update gives it), whether the images contradict the map beyond repair (map.md §4: more of them
    are ``rotation_inconsistent`` than placed), the placed images whose sent camera height is
    compared (``height_ratios``), what the model said of images by themselves, the images of an
    earlier call that a later call found an equal of with an earlier name (by theirs), and per call
    each image's camera, lens and focal length found (in pixels of the image;
    ``focal_warnings``)."""

    placed: dict[str, Placed] = field(default_factory=dict)
    scale_source: str = ""
    scale_sigma_rel: float = 0.0
    on_floor: bool = False
    contradicted: bool = False
    heights: list[tuple[Keyframe, Photo]] = field(default_factory=list)
    single: dict[str, Single] = field(default_factory=dict)
    replaced: dict[str, str] = field(default_factory=dict)
    focal: list[list[tuple[str, Intrinsics, float]]] = field(default_factory=list)


@dataclass
class _Call:
    """One call of the model: the old images it held, then the new ones."""

    old: list[Keyframe]
    new: list[Photo]
    views: list[at.View]
    grids: list[Intrinsics]
    tied: NDArray[np.bool_]
    focal: list[tuple[str, Intrinsics, float]]


def _ask(fm: FusedMap, held: Sequence[Keyframe], new: list[Photo], models: Models) -> _Call:
    """The model's answer on ``new`` with the images of ``held`` that show most of the same."""
    by_name = {k.name: k for k in held}
    votes: list[dict[str, int]] = [{} for _ in new]

    def matched(k: Keyframe) -> list[int]:
        return [0 if models.stop() else verified(p.feats, p.K, fm.feats_of(k), k.K) for p in new]

    with ThreadPoolExecutor(MATCH_THREADS) as pool:
        for k, each in zip(held, pool.map(matched, held), strict=True):
            for n, vote in zip(each, votes, strict=True):
                if n:
                    vote[k.name] = n
    names = at.choose(votes, [k.name for k in held], min(max(OLD_MIN, len(new)), OLD_MAX))
    old = [by_name[n] for n in names]
    images = [(k.camera_id, k.K, fm.ignore_of(k)) for k in old] \
        + [(p.camera_id, p.K, p.ignore) for p in new]
    got = models.views([fm.image_path(k) for k in old] + [p.path for p in new])
    grids = []
    for (_, K, ignore), a in zip(images, got, strict=True):
        grids.append(K.resized(a.depth.shape[1], a.depth.shape[0]))
        if (off := on_grid(ignore, a.depth.shape)) is not None:
            a.depth[off] = 0.0
    views = [at.View(a.before, a.T, a.depth, G.K()) for a, G in zip(got, grids, strict=True)]
    tied, seen = at.ties(views), [(fm.feats_of(k), k.K) for k in old] + [(p.feats, p.K) for p in new]
    for i, p in enumerate(new, len(old)):
        for j in np.flatnonzero(tied[i]) if p.few else ():
            tied[i, j] = tied[j, i] = verified(*seen[i], *seen[j]) > 0
    return _Call(old, new, views, grids, tied,
                 [(cid, K, a.fx * K.width / G.width)
                  for (cid, K, _), a, G in zip(images, got, grids, strict=True)])


def _fits(fm: FusedMap, call: _Call) -> list[at.Fit]:
    return at.fits(call.views, [at.Old(k.T, fm.depth_of(k), k.sigma_pos_m, k.sigma_rot_deg)
                                for k in call.old], call.tied)


def _keyframe(call: _Call, i: int, onto: at.Similarity, sigma_pos_m: float, sigma_rot_deg: float,
              solve_m: float) -> Keyframe:
    """New image ``i`` of a call where ``onto`` puts it, with its depth in the map's metres."""
    p, view, K_grid = call.new[i], call.views[len(call.old) + i], call.grids[len(call.old) + i]
    return Keyframe("", p.name, p.camera_id, p.K, onto.pose(view.T), round(sigma_pos_m, 4),
                    round(sigma_rot_deg, 3), K_grid, round(solve_m, 4), p.height_m,
                    p.height_sigma_m, feats=p.feats,
                    depth=(view.depth * onto.size).astype(np.float32), rgb=p.rgb,
                    ignore=on_grid(p.ignore, view.depth.shape), path=p.path)


def _too_near(call: _Call, i: int, k: Keyframe) -> float | None:
    """How near the scene a placed new image is when that rejects it (api.md §4,
    ``too_close``)."""
    assert k.depth is not None
    scene = median_depth(k.depth)
    ties = int(call.tied[len(call.old) + i].sum())
    return scene if scene is not None and scene < TOO_CLOSE_M and ties < CONFIRMED_BY else None


# -- an update -----------------------------------------------------------------------------------


def register(fm: FusedMap, photos: Sequence[Photo], models: Models) -> Registration:
    """Place the images of an update on the map ``fm`` (without keyframes: a new one), whatever
    their order. At most ``MAX_IMAGES`` images go into a call: more take several, in the order of
    their names, the ones a call places being known to the next. One that nothing ties is asked
    about again once a later call placed some. The images that stay fix a new map's frame and
    metres (``_fix``). Of two equal images the later in name order is the duplicate: where it was
    placed first, all is done again without it."""
    out = Registration(scale_source=fm.scale_source, scale_sigma_rel=fm.scale_sigma_rel,
                       on_floor=fm.on_floor)
    held, floor_z = list(fm.keyframes), fm.floor_z
    by_name = {p.name: p for p in photos}
    stored = len(held)
    todo, idle = sorted(photos, key=lambda p: at.natural_key(p.name)), 0
    confirmed: set[str] = set()  # by enough other images, wherever they are

    def alone(p: Photo) -> Single:
        if p.name not in out.single:
            out.single[p.name] = models.single(p, up=not stored)  # a new map's level
        return out.single[p.name]

    while len(todo) > idle:
        room = MAX_IMAGES - (OLD_MAX if held else 0)
        batch, todo = todo[:min(room, len(todo) - idle)], todo[min(room, len(todo) - idle):]
        call = _ask(fm, held, batch, models)
        out.focal.append(call.focal)
        confirmed |= {p.name for p, ties in zip(batch, call.tied[len(call.old):], strict=True)
                      if ties.sum() >= CONFIRMED_BY}
        got = _add(fm, call, held, out) if held else _begin(fm, call, alone, held, out)
        left = [p for p in batch if out.placed[p.name].reason == "no_overlap"]
        todo += left
        idle = len(left) if got else idle + len(left)
    if out.replaced:
        again = register(fm, [p for p in photos if p.name not in out.replaced], models)
        for late, name in out.replaced.items():  # what shows the same goes the same way
            kept = again.placed[name]
            again.placed[late] = Placed(late, "duplicate", duplicate_of=name) \
                if kept.keyframe is not None else replace(kept, name=late)
        return again
    turned = sum(p.reason == "rotation_inconsistent" for p in out.placed.values())
    out.contradicted = turned > len(held) - stored
    for p in (p for p in todo if p.name not in confirmed):  # it may be too near the scene
        scene = median_depth(alone(p).depth)
        if scene is not None and scene < TOO_CLOSE_M:
            out.placed[p.name] = Placed(p.name, "too_close", scene_m=scene)
    new = sorted(held[stored:], key=lambda k: at.natural_key(k.name))
    if not stored:
        floor_z = _fix(fm, new, [by_name[k.name] for k in new], alone, out)
    for k in (k for k in new if k.height_m is not None):
        if out.scale_source != "camera_height" or _withhold(k, floor_z):
            out.heights.append((k, by_name[k.name]))
    return out


def height_ratios(reg: Registration, models: Models) -> list[float]:
    """The ratios of ``quality.scale_check`` (api.md §4): each sent camera height over the one the
    image shows by itself, where it shows the floor. Apart from ``register``: an update asks for
    them while it fuses."""
    out = []
    for k, p in reg.heights:
        assert k.height_m is not None
        s = reg.single.get(p.name) or models.single(p)
        shown = own_floor(s.depth, s.K, k.T[:3, :3], k.height_m,
                          floor_band("mono", k.height_m, k.height_sigma_m))
        if shown is not None:
            out.append(k.height_m / shown)
    return out


def _begin(fm: FusedMap, call: _Call, alone: Callable[[Photo], Single], held: list[Keyframe],
           out: Registration) -> bool:
    """A map's first images: those that hold together with the first one, in the frame of the
    answer. One too near the scene gives way to the next. Whether any was placed."""
    for p in call.new:
        out.placed[p.name] = Placed(p.name, "no_overlap")
    left = [i for i, p in enumerate(call.new) if not p.few or call.tied[i].any()]
    while left and not held:
        first = left[0]
        group = sorted(at.joined(call.tied, [first], left))
        views = [call.views[i] for i in group]
        _, size = _metres(views, [call.new[i] for i in group], alone)
        onto = at.Similarity(size, np.eye(3), np.zeros(3))
        _keep(fm, call, {i: _keyframe(call, i, onto, at.sigma_m(views, size), at.SIGMA_DEG, 0.0)
                         for i in group}, {first}, held, out)
        left = [i for i in left if out.placed[call.new[i].name].reason == "no_overlap"]
    return bool(held)


def _keep(fm: FusedMap, call: _Call, new: dict[int, Keyframe], known: set[int],
          held: list[Keyframe], out: Registration) -> bool:
    """Add to ``held`` the placed images ``new`` that hold together with ``known``, directly or
    through each other; not one too near the scene or that shows what another gives, nor one that
    only such an image holds (map.md §1). Whether any was added."""
    kept: dict[int, Keyframe] = {}
    for i in sorted(new, key=lambda i: at.natural_key(new[i].name)):
        k = new[i]
        if (scene := _too_near(call, i - len(call.old), k)) is not None:
            out.placed[k.name] = Placed(k.name, "too_close", scene_m=scene)
        elif (o := _shown(fm, k, [*held, *kept.values()])) is not None:
            out.placed[k.name] = Placed(k.name, "duplicate", duplicate_of=o.name)
        else:
            kept[i] = k
    stay = at.joined(call.tied, known - (new.keys() - kept.keys()), kept) & kept.keys()
    for i in sorted(stay):
        out.placed[kept[i].name] = Placed(kept[i].name, keyframe=kept[i])
        held.append(kept[i])
    here = {k.name for k in held}
    for k in new.values():
        first = out.placed[k.name].duplicate_of
        if first is not None and first not in here:
            out.placed[k.name] = Placed(k.name, "no_overlap")
        elif first in out.placed and at.natural_key(first) > at.natural_key(k.name):
            out.replaced[first] = k.name
    return bool(stay)


def _fix(fm: FusedMap, new: Sequence[Keyframe], photos: Sequence[Photo],
         alone: Callable[[Photo], Single], out: Registration) -> float | None:
    """A new map's frame and metres (map.md §1), by the images it keeps, the first of which fixes
    the frame; the floor's height in it."""
    out.scale_source, out.scale_sigma_rel = "monocular", at.MONOCULAR_SIGMA_REL
    if not new:
        return None
    level, size = _metres([at.View(k.T, k.T, fm.depth_of(k), k.K_grid.K())
                           for k in new], photos, alone)
    if level.size is not None:
        known = min((photos[i].height_sigma_m or DEFAULT_HEIGHT_SIGMA_M)
                    / (photos[i].height_m or math.inf) for i in level.shown)
        out.scale_source = "camera_height"
        out.scale_sigma_rel = round(math.hypot(HEIGHTS_SIGMA_REL, known), 5)
    T = new[0].T
    above = None if level.floor is None else size * (float(T[:3, 3] @ level.up) - level.floor)
    out.on_floor = above is not None and photos[0].height_m is not None
    T_map = at.first_pose(T[:3, :3].T @ level.up, (above or 0.0) if out.on_floor else 0.0)
    R = T_map[:3, :3] @ T[:3, :3].T
    onto = at.Similarity(size, R, T_map[:3, 3] - size * R @ T[:3, 3])
    for k in new:
        k.T, k.depth = onto.pose(k.T), (fm.depth_of(k) * size).astype(np.float32)
        k.sigma_pos_m, k.solve_m = round(k.sigma_pos_m * size, 4), round(k.solve_m * size, 4)
    return None if above is None else float(T_map[2, 3]) - above


def _metres(views: Sequence[at.View], photos: Sequence[Photo], alone: Callable[[Photo], Single]
            ) -> tuple[at.Level, float]:
    """The level of images placed together and the metres of their unit: by the camera heights
    sent, else as the monocular model sees them."""
    singles = [alone(p) for p in photos]
    own = _own_size(views, singles)
    level = at.level(views, [s.up for s in singles if s.up is not None],
                     [p.height_m for p in photos], own)
    return level, level.size or own


def _own_size(views: Sequence[at.View], singles: Sequence[Single]) -> float:
    """The metres of an answer's unit as the monocular model sees the same images."""
    each = []
    for v, s in zip(views, singles, strict=True):
        h, w = v.depth.shape
        H, W = s.depth.shape
        own = s.depth[np.ix_(np.arange(h) * H // h, np.arange(w) * W // w)]
        ok = (own > 0) & (v.depth > 0)
        if ok.any():
            each.append(float(np.median(own[ok] / v.depth[ok])))
    return float(np.median(each)) if each else 1.0


def _add(fm: FusedMap, call: _Call, held: list[Keyframe], out: Registration) -> bool:
    """New images onto a map, by the old ones that hold together with them; whether any was
    placed. None is where these old images contradict each other on the place, nor those an old
    image says are turned otherwise (map.md §4)."""
    for p in call.new:
        out.placed[p.name] = Placed(p.name, "no_overlap")
    fits = _fits(fm, call)
    if not fits:
        return False
    fit, n = fits[0], len(call.old)
    for j in fit.contradicted:
        out.placed[call.new[j - n].name].reason = "rotation_inconsistent"
    return not fit.contested_m and _keep(
        fm, call, {j: _keyframe(call, j - n, fit.onto, fit.sigma_pos_m, fit.sigma_rot_deg,
                                fit.spread_m) for j in fit.new - fit.contradicted},
        set(fit.old), held, out)


def _shown(fm: FusedMap, k: Keyframe, held: Sequence[Keyframe]) -> Keyframe | None:
    """The image of ``held`` that already gives the view of ``k`` (api.md §4, ``duplicate``)."""
    assert k.rgb is not None and k.feats is not None
    for o in held:
        m, deg = at.apart(k.T, o.T)
        if o.camera_id == k.camera_id and m <= DUPLICATE_M and deg <= DUPLICATE_DEG \
                and shows_same(k.rgb, k.feats, fm.image_of(o), fm.feats_of(o), k.ignore,
                               fm.ignore_of(o)):
            return o
    return None


def _withhold(k: Keyframe, floor_z: float | None) -> bool:
    """What the height sent with a placed image says of its content (map.md §2 "Content
    withheld"), on a map whose metres come from camera heights; whether the image shows the
    floor. A level surface nearer than the map's floor is a thing on it, not the floor."""
    assert k.height_m is not None and k.depth is not None
    near = FLOOR_JUDGED_REL * k.height_m
    above = k.height_m if floor_z is None else float(k.T[2, 3]) - floor_z
    if k.height_sigma_m is not None:
        k.height_wrong = abs(above - k.height_m) > K_SIGMA * math.hypot(
            k.height_sigma_m or DEFAULT_HEIGHT_SIGMA_M, k.sigma_pos_m / math.sqrt(3.0))
    shown = own_floor(k.depth, k.K_grid, k.T[:3, :3], above, near)
    if shown is None or shown < above - near:
        return False
    k.floor_unjudged = bool(abs(shown - k.height_m) > near)
    return True


# -- one image by itself ---------------------------------------------------------------------------


@dataclass
class Located:
    """Where an image was taken: its pose, the other places that fit as (m, deg, support), the
    strongest first, and whether its height is the expected one (None: none is)."""

    T: Array
    sigma_pos_m: float
    sigma_rot_deg: float
    rivals: list[tuple[float, float, float]]
    height_consistent: bool | None


def locate(fm: FusedMap, photo: Photo, models: Models) -> Located | None:
    """Where an image was taken on the map, None when nothing ties it. The place most old images
    agree on comes first, one that contradicts the expected camera height after every other
    (api.md §6)."""
    call = _ask(fm, fm.keyframes, [photo], models)
    n = len(call.old)
    fits = [f for f in _fits(fm, call) if n in f.new]
    if not fits:
        return None
    best = max(len(f.old) for f in fits)
    places = []
    for f in fits:
        T = f.onto.pose(call.views[n].T)
        off, sure = _height_off(fm, photo, T, f, call)
        places.append((off is None or sure, len(f.old) / best, T, f, off))
    places.sort(key=lambda p: (not p[0], -p[1]))
    sure, _, T, fit, off = places[0]
    rivals: list[tuple[Array, float]] = []
    for _, support, other, _, _ in sorted(places[1:], key=lambda p: -p[1]):
        if support >= RIVAL_SUPPORT and all(
                _elsewhere(other, x) for x in [T, *(r[0] for r in rivals)]):
            rivals.append((other, support))
    return Located(T, max(fit.sigma_pos_m, off or 0.0, fit.contested_m), fit.sigma_rot_deg,
                   [(*at.apart(r, T), support) for r, support in rivals],
                   None if off is None else sure)


def _elsewhere(A: Array, B: Array) -> bool:
    m, deg = at.apart(A, B)
    return m > RIVAL_M or deg > RIVAL_DEG


def _height_off(fm: FusedMap, photo: Photo, T: Array, fit: at.Fit, call: _Call
                ) -> tuple[float | None, bool]:
    """How far a place is off the expected camera height (None: none is), and whether that is
    within three sigmas of the two."""
    if photo.height_m is None or fm.floor_z is None or fm.scale_source != "camera_height":
        return None, True
    near = [call.old[i] for i in fit.old]
    sent = [k.height_sigma_m for k in near if k.height_sigma_m is not None]
    sigma = photo.height_sigma_m or (float(np.median(sent)) if sent else None) \
        or float(np.median([k.sigma_pos_m for k in near])) / math.sqrt(3.0) \
        or DEFAULT_HEIGHT_SIGMA_M
    off = abs(float(T[2, 3]) - fm.floor_z - photo.height_m)
    return off, off <= K_SIGMA * math.hypot(sigma, fit.sigma_pos_m / math.sqrt(3.0))

