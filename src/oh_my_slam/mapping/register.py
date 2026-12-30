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
from dataclasses import dataclass, field
from functools import cache
from itertools import combinations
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
from oh_my_slam.mapping.matching import MIN_MATCHES, Features, matches, shows_same, verified
from oh_my_slam.reconstruction.multiview import MAX_IMAGES, Answer

Array = NDArray[np.float64]

OLD_MIN, OLD_MAX = 4, 8  # old images that go along: as many as new ones, within these
MATCH_THREADS = 8  # old images matched at once (OpenCV and numpy release the GIL)
FEW_FEATURES = 60  # placed images with fewer were up to 6.5 deg off, with 120 or more 1.6 deg
MEETING = 3  # matches that lie where the answer puts them: details two images share
CONFIRMED_BY = 2  # an image that holds together with this many others is never ``too_close``
DUPLICATE_M, DUPLICATE_DEG = 0.02, 2.0  # api.md §4
HEIGHTS_SIGMA_REL = 0.03  # of a map's metres from camera heights, at least (README "Scale")
RIVAL_M, RIVAL_DEG = 0.10, 5.0  # api.md §6 "Ambiguity": a rival is farther off, ...
RIVAL_SUPPORT = 0.25  # ... and supported by this share of the best place's images


def _few(f: Features) -> bool:
    return len(f.at) < FEW_FEATURES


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

    @property
    def few(self) -> bool:
        """Whether it has ``few_features``: it holds together only with what it matches."""
        return _few(self.feats)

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
    update gives it), the placed images whose sent camera height
    is compared (``height_ratios``), what the model said of images by themselves, and per call each
    image's camera, lens and focal length found (in pixels of the image; ``focal_warnings``)."""

    placed: dict[str, Placed] = field(default_factory=dict)
    scale_source: str = ""
    scale_sigma_rel: float = 0.0
    on_floor: bool = False
    heights: list[tuple[Keyframe, Photo]] = field(default_factory=list)
    single: dict[str, Single] = field(default_factory=dict)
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


def _along(fm: FusedMap, held: Sequence[Keyframe], new: list[Photo], models: Models
           ) -> list[Keyframe]:
    """The images of ``held`` that go along with ``new``: those that match them best, then those
    that match these, as one that shows another place misleads the model; the last ones placed
    when none matches."""
    by_name = {k.name: k for k in held}
    most = min(max(OLD_MIN, len(new)), OLD_MAX)

    def best(seen: list[tuple[Features, Intrinsics]]) -> list[str]:
        def matched(k: Keyframe) -> list[int]:
            return [0 if models.stop() else verified(f, K, fm.feats_of(k), k.K) for f, K in seen]

        with ThreadPoolExecutor(MATCH_THREADS) as pool:
            rows = list(pool.map(matched, held))
        return at.choose([{k.name: row[i] for k, row in zip(held, rows, strict=True) if row[i]}
                          for i in range(len(seen))], most)

    names = best([(p.feats, p.K) for p in new])
    if 0 < len(names) < most:
        names += best([(fm.feats_of(k), k.K) for k in map(by_name.__getitem__, names)])
    names = names or [k.name for k in reversed(held)]
    return [by_name[n] for n in list(dict.fromkeys(names))[:most]]


def _ask(fm: FusedMap, held: Sequence[Keyframe], new: list[Photo], models: Models) -> _Call:
    """The model's answer on ``new`` with the images of ``held`` that show most of the same."""
    old = _along(fm, held, new, models)
    images = [(k.camera_id, k.K, fm.ignore_of(k)) for k in old] \
        + [(p.camera_id, p.K, p.ignore) for p in new]
    got = models.views([fm.image_path(k) for k in old] + [p.path for p in new])
    grids = []
    for (_, K, ignore), a in zip(images, got, strict=True):
        grids.append(K.resized(a.depth.shape[1], a.depth.shape[0]))
        if (off := on_grid(ignore, a.depth.shape)) is not None:
            a.depth[off] = 0.0
    views = [at.View(a.before, a.T, a.depth, G.K()) for a, G in zip(got, grids, strict=True)]
    seen = [(fm.feats_of(k), k.K) for k in old] + [(p.feats, p.K) for p in new]
    few = [_few(f) for f, _ in seen]
    tied, near = at.ties(views), at.ties(views, at.AGREE_DEG, at.AGREE_SHIFT)
    for i in range(len(old), len(seen)):
        for j in np.flatnonzero(near[i]):
            if few[i] or few[j] or not tied[i, j]:
                tied[i, j] = tied[j, i] = verified(*seen[i], *seen[j]) > 0
    _stretch(tied, len(old), views, seen, models.stop)
    _doubt(tied, len(old), views, seen, models.stop)
    return _Call(old, new, views, grids, tied,
                 [(cid, K, a.fx * K.width / G.width)
                  for (cid, K, _), a, G in zip(images, got, grids, strict=True)])


def _fits(fm: FusedMap, call: _Call, photos: Sequence[Photo]) -> list[at.Fit]:
    """How a call's answer lies on the map; the images of the update, ``photos``, are newer than
    the map's, in their order in the request (map.md §3)."""
    turn = {x.name: i for i, x in enumerate([*fm.keyframes, *photos])}
    old = [at.Old(k.T, fm.depth_of(k), k.sigma_pos_m, k.sigma_rot_deg, turn[k.name])
           for k in call.old]
    return at.fits(call.views, old, call.tied)


def _shared(seen: Sequence[tuple[Features, Intrinsics]], i: int, j: int) -> tuple[Array, Array]:
    """The rays of the details that two images share, in the one and in the other."""
    (f, K), (g, L) = seen[i], seen[j]
    a, b = matches(f, g)
    return K.rays(f.at[a]), L.rays(g.at[b])


def _stretch(tied: NDArray[np.bool_], n: int, views: Sequence[at.View],
             seen: Sequence[tuple[Features, Intrinsics]], stop: Callable[[], bool]) -> None:
    """Scale the positions of an answer to go with its depths, where the details that its images
    share say that the cameras are much farther apart, or nearer, than it does. Asked are the
    images that hold together, and the first ``n``, old ones, whether they do or not."""
    least = at.TRAVEL_FAR / 2 * at.scene_depth(views)
    far = [(i, j) for i, j in combinations(range(len(views)), 2) if (tied[i, j] or j < n)
           and at.apart(views[i].T, views[j].T)[0] >= least]
    said = {(i, j): at.travel(views[i], views[j], *_shared(seen, i, j), MIN_MATCHES)
            for i, j in far if not stop()}
    by = at.stretch({pair: s for pair, s in said.items() if s is not None})
    for v in views:
        v.T = v.T.copy()
        v.T[:3, 3] *= by


def _doubt(tied: NDArray[np.bool_], n: int, views: Sequence[at.View],
           seen: Sequence[tuple[Features, Intrinsics]], stop: Callable[[], bool]) -> None:
    """Take from ``tied`` what the model's two passes agree on though the images, of which the
    first ``n`` are old, share no details: a place found that way is often wrong. Each new image
    shares some with another; of new images that hold together, one at least with an old one."""

    @cache
    def share(i: int, j: int) -> bool:
        if stop():
            return False
        both = views[i], views[j], *_shared(seen, i, j)
        return at.meeting(*both) >= MEETING or at.bearing_out(*both) >= MIN_MATCHES

    everything = range(len(seen))
    alone = [i for i in everything[n:] if tied[i].any()
             and not any(share(min(i, j), max(i, j)) for j in everything if j != i)]
    tied[alone] = tied[:, alone] = False
    left = set(everything[n:])
    while left:
        group = sorted(at.joined(tied, [min(left)], left))
        left -= set(group)
        if tied[group, :n].any() and not any(share(o, i) for o in range(n) for i in group):
            tied[group, :n] = tied[:n, group] = False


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
    their order, but that the later of two that contradict each other wins. At most ``MAX_IMAGES``
    images go into a call: more take several, in the order of their names, the ones a call places
    being known to the next. One that nothing ties is asked about again once a later call placed
    some. The images that stay fix a new map's frame and metres (``_fix``)."""
    out = Registration(scale_source=fm.scale_source, scale_sigma_rel=fm.scale_sigma_rel,
                       on_floor=fm.on_floor)
    held, floor_z = list(fm.keyframes), fm.floor_z
    links = _Links(fm, list(held))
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
        out.placed |= {p.name: Placed(p.name, "no_overlap") for p in batch}
        if held:
            _add(fm, call, photos, links, out)
        else:
            _begin(call, alone, links, out)
        held = links.settle(out)
        got = any(out.placed[p.name].keyframe is not None for p in batch)
        left = [p for p in batch if out.placed[p.name].reason == "no_overlap"]
        todo += left
        idle = len(left) if got else idle + len(left)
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


def _begin(call: _Call, alone: Callable[[Photo], Single], links: _Links, out: Registration
           ) -> None:
    """A map's first images: those that hold together with the first one, in the frame of the
    answer. One too near the scene gives way to the next."""
    left = [i for i, p in enumerate(call.new) if not p.few or call.tied[i].any()]
    while left and not links.base:
        group = sorted(at.joined(call.tied, [left[0]], left))
        views = [call.views[i] for i in group]
        _, size = _metres(views, [call.new[i] for i in group], alone)
        onto = at.Similarity(size, np.eye(3), np.zeros(3))
        links.put(call, {i: _keyframe(call, i, onto, at.sigma_m(views, size), at.SIGMA_DEG, 0.0)
                         for i in group}, set(), out)
        if first := links.found.get(call.new[left[0]].name):
            links.base.append(first)
        else:
            links.found.clear()
        left = [i for i in left if out.placed[call.new[i].name].reason == "no_overlap"]


@dataclass
class _Links:
    """What the calls of an update say together: the images they place, by name, and which hold
    together with which. ``base``: the map's images, or a new map's first one."""

    fm: FusedMap
    base: list[Keyframe]
    found: dict[str, Keyframe] = field(default_factory=dict)
    ties: dict[str, set[str]] = field(default_factory=dict)

    def put(self, call: _Call, new: dict[int, Keyframe], known: set[int],
            out: Registration) -> None:
        """The images ``new`` of a call and what they hold together with, among each other and
        ``known``; not one too near the scene."""
        names = [k.name for k in call.old] + [p.name for p in call.new]
        for i, k in new.items():
            if (scene := _too_near(call, i - len(call.old), k)) is not None:
                out.placed[k.name] = Placed(k.name, "too_close", scene_m=scene)
                self.found.pop(k.name, None)
                continue
            self.found[k.name] = k
            self.ties.setdefault(k.name, set())
            for j in (j for j in known | new.keys() if call.tied[i, j]):
                self.ties[k.name].add(names[j])
                self.ties.setdefault(names[j], set()).add(k.name)

    def settle(self, out: Registration) -> list[Keyframe]:
        """Say of every image found whether it is on the map (map.md §1) or shows what another
        gives (api.md §4, ``duplicate``); the images on the map, the new ones in name order. Of two
        equal images the later in name order is the duplicate, unless the other is on the map by
        it alone; the first names go first."""
        order = sorted(self.found, key=at.natural_key)
        first: list[str] = []
        kept, same = self._grow(set())
        for i, name in enumerate(order):
            if same.get(name) in order[i + 1:]:
                # is it on the map, with those before it, when the later equals of them all wait?
                now = self._grow({o for n in (*first, name) for o in order[order.index(n) + 1:]
                                  if _equal(self.fm, self.found[n], self.found[o])})
                if now[0].keys() >= {*first, name}:
                    kept, same = now
            if name in kept:
                first.append(name)
        for name, k in self.found.items():
            if name in kept:
                out.placed[name] = Placed(name, keyframe=k)
            elif name in same:
                out.placed[name] = Placed(name, "duplicate", duplicate_of=same[name])
            else:
                out.placed[name] = Placed(name, "no_overlap")
        return [*self.fm.keyframes, *(self.found[name] for name in order if name in kept)]

    def _grow(self, last: set[str]) -> tuple[dict[str, Keyframe], dict[str, str]]:
        """From ``base``, one image after the other that holds together with one on the map, the
        first in name order each time, those of ``last`` after all others; those that show what
        one on the map gives, with its name."""
        kept = {k.name: k for k in self.base}
        same: dict[str, str] = {}
        while near := [n for n in self.found if n not in kept and n not in same
                       and not self.ties[n].isdisjoint(kept)]:
            k = self.found[min(near, key=lambda n: (n in last, at.natural_key(n)))]
            equal = next((o for o in kept.values() if _equal(self.fm, k, o)), None)
            if equal is None:
                kept[k.name] = k
            else:
                same[k.name] = equal.name
        return kept, same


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


def _add(fm: FusedMap, call: _Call, photos: Sequence[Photo], links: _Links, out: Registration
         ) -> None:
    """New images onto a map, each by the newest agreeing old ones that hold together with it
    (map.md §3)."""
    n = len(call.old)
    done: set[int] = set()
    for fit in _fits(fm, call, photos):
        links.put(call, {j: _keyframe(call, j - n, fit.onto, fit.sigma_pos_m, fit.sigma_rot_deg,
                                      fit.spread_m) for j in fit.new - done}, set(fit.old), out)
        done |= fit.new


def _equal(fm: FusedMap, k: Keyframe, o: Keyframe) -> bool:
    """Whether ``o`` already gives the view of ``k`` (api.md §4, ``duplicate``)."""
    assert k.rgb is not None and k.feats is not None
    m, deg = at.apart(k.T, o.T)
    return o.camera_id == k.camera_id and m <= DUPLICATE_M and deg <= DUPLICATE_DEG \
        and shows_same(k.rgb, k.feats, fm.image_of(o), fm.feats_of(o), k.ignore, fm.ignore_of(o))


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
    """Where an image was taken on the map, None when nothing ties it. The place an update would
    give it comes first, one that contradicts the expected camera height after every other
    (api.md §6)."""
    call = _ask(fm, fm.keyframes, [photo], models)
    n = len(call.old)
    fits = [f for f in _fits(fm, call, []) if n in f.reach]  # none that ties to it is left out
    if not fits:
        return None
    best = max(len(f.old) for f in fits)
    places = []
    for f in fits:
        T = f.onto.pose(call.views[n].T)
        off, sure = _height_off(fm, photo, T, f, call)
        places.append((off is None or sure, len(f.old) / best, T, f, off))
    places.sort(key=lambda p: (not p[0], n not in p[3].new))  # each in the order of ``fits``
    sure, _, T, fit, off = places[0]
    rivals: list[tuple[Array, float]] = []
    for _, support, other, _, _ in sorted(places[1:], key=lambda p: -p[1]):
        if support >= RIVAL_SUPPORT and all(
                _elsewhere(other, x) for x in [T, *(r[0] for r in rivals)]):
            rivals.append((other, support))
    return Located(T, max(fit.sigma_pos_m, off or 0.0), fit.sigma_rot_deg,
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

