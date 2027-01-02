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
from oh_my_slam.mapping import adjust
from oh_my_slam.mapping import placement as at
from oh_my_slam.mapping.checks import TOO_CLOSE_M, median_depth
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
    """What ``register`` found: every image by name, the relative sigma of the map's size (the
    map's, or the one a first update gives it), what the model said of images by themselves, and
    per call each image's camera, lens and focal length found (in pixels of the image;
    ``focal_warnings``)."""

    placed: dict[str, Placed] = field(default_factory=dict)
    scale_sigma_rel: float = 0.0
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
    views = [at.View(a.before, a.T, a.depth, G.K(), math.log(a.fx / G.fx))
             for a, G in zip(got, grids, strict=True)]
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
    share say that the cameras are much farther apart than it does. Asked are the images that
    hold together, and the first ``n``, old ones, whether they do or not."""
    least = at.TRAVEL_NEAR * at.scene_depth(views)
    moved = [(i, j) for i, j in combinations(range(len(views)), 2) if (tied[i, j] or j < n)
           and at.apart(views[i].T, views[j].T)[0] >= least]
    said = {(i, j): at.travel(views[i], views[j], *_shared(seen, i, j), MIN_MATCHES)
            for i, j in moved if not stop()}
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


@dataclass
class _Lies:
    """Where an image lies on the map, and one sigma of its place (m) and turn (degrees)."""

    view: at.View
    sigma_pos_m: float
    sigma_rot_deg: float


def _cured(fm: FusedMap, call: _Call, groups: Sequence[dict[int, _Lies]], models: Models
           ) -> Sequence[dict[int, _Lies]]:
    """``groups`` of images of a call (by their places in it) as they are placed, moved to where the
    lenses that the request states see them, but for the old ones; as they are when that does not
    hold up for every group (``adjust``). An image that is moved is no surer than the old ones."""
    n = len(call.old)

    def picture(i: int) -> adjust.Picture:
        if i < n:
            k = call.old[i]
            return adjust.picture(fm.image_of(k), k.K, fm.ignore_of(k))
        p = call.new[i - n]
        return adjust.picture(p.rgb, p.K, p.ignore)

    pictures = {i: picture(i) for i in set().union(*groups)}
    out = []
    for group in groups:
        held = [[x.sigma_pos_m, x.sigma_rot_deg] for i, x in group.items() if i < n]
        got = adjust.adjust([pictures[i] for i in group], [call.views[i] for i in group],
                            [x.view for x in group.values()], len(held), models.stop)
        if got is None:
            return groups
        sigmas = np.maximum(got[1], np.median(held, axis=0) if held else 0.0)
        out.append({i: _Lies(v, float(m), float(deg))
                    for i, v, (m, deg) in zip(group, got[0], sigmas, strict=True)})
    return out


def _keyframe(call: _Call, i: int, lies: _Lies, solve_m: float) -> Keyframe:
    """New image ``i`` of a call where it lies."""
    p, view = call.new[i - len(call.old)], lies.view
    return Keyframe("", p.name, p.camera_id, p.K, view.T, round(lies.sigma_pos_m, 4),
                    round(lies.sigma_rot_deg, 3), call.grids[i], round(solve_m, 4), feats=p.feats,
                    depth=view.depth, rgb=p.rgb, ignore=on_grid(p.ignore, view.depth.shape),
                    path=p.path)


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
    some. The images that stay fix a new map's frame and size (``_fix``)."""
    out = Registration(scale_sigma_rel=fm.scale_sigma_rel)
    held = list(fm.keyframes)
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
            _add(fm, call, photos, links, out, models)
        else:
            _begin(call, alone, links, out, models)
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
        out.scale_sigma_rel = at.MONOCULAR_SIGMA_REL
        if new:
            _fix(fm, new, [alone(by_name[k.name]) for k in new])
    return out


def _begin(call: _Call, alone: Callable[[Photo], Single], links: _Links, out: Registration,
           models: Models) -> None:
    """A map's first images: those that hold together with the first one, in the frame of the
    answer. One too near the scene gives way to the next."""
    left = [i for i, p in enumerate(call.new) if not p.few or call.tied[i].any()]
    while left and not links.base:
        group = sorted(at.joined(call.tied, [left[0]], left))
        views = [call.views[i] for i in group]
        size = _own_size(views, [alone(call.new[i]) for i in group])
        onto, sigma_m = at.Similarity(size, np.eye(3), np.zeros(3)), at.sigma_m(views, size)
        [cured] = _cured(links.fm, call, [{i: _Lies(onto.view(call.views[i]), sigma_m, at.SIGMA_DEG)
                                           for i in group}], models)
        links.put(call, {i: _keyframe(call, i, lies, 0.0) for i, lies in cured.items()}, set(), out)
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


def _fix(fm: FusedMap, new: Sequence[Keyframe], singles: Sequence[Single]) -> None:
    """A new map's frame and size (map.md §1), by the images it keeps, the first of which fixes the
    frame."""
    views = [at.View(k.T, k.T, fm.depth_of(k), k.K_grid.K()) for k in new]
    size, up = _own_size(views, singles), at.level(views, [s.up for s in singles])
    T = new[0].T
    R = at.first_pose(T[:3, :3].T @ up)[:3, :3] @ T[:3, :3].T
    onto = at.Similarity(size, R, -size * R @ T[:3, 3])
    for k in new:
        k.T, k.depth = onto.pose(k.T), (fm.depth_of(k) * size).astype(np.float32)
        k.sigma_pos_m, k.solve_m = round(k.sigma_pos_m * size, 4), round(k.solve_m * size, 4)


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


def _add(fm: FusedMap, call: _Call, photos: Sequence[Photo], links: _Links, out: Registration,
         models: Models) -> None:
    """New images onto a map, each by the newest agreeing old ones that hold together with it
    (map.md §3)."""
    fits: list[tuple[at.Fit, dict[int, _Lies]]] = []
    done: set[int] = set()
    for fit in _fits(fm, call, photos):
        if new := fit.new - done:
            fits.append((fit, _laid(fm, call, fit, new)))
            done |= new
    for (fit, _), group in zip(fits, _cured(fm, call, [x for _, x in fits], models), strict=True):
        links.put(call, {i: _keyframe(call, i, lies, fit.spread_m)
                         for i, lies in group.items() if i >= len(call.old)}, set(fit.old), out)


def _laid(fm: FusedMap, call: _Call, fit: at.Fit, new: set[int]) -> dict[int, _Lies]:
    """On the map: the old images of a fit as it has them, and the ``new`` ones that they place."""
    old = ((i, call.old[i]) for i in sorted(fit.old))
    return {i: _Lies(at.View(k.T, k.T, fm.depth_of(k), k.K_grid.K()), k.sigma_pos_m,
                     k.sigma_rot_deg) for i, k in old} \
        | {i: _Lies(fit.onto.view(call.views[i]), float(fit.sigma_pos_m[i]), fit.sigma_rot_deg)
           for i in sorted(new)}


def _equal(fm: FusedMap, k: Keyframe, o: Keyframe) -> bool:
    """Whether ``o`` already gives the view of ``k`` (api.md §4, ``duplicate``)."""
    assert k.rgb is not None and k.feats is not None
    m, deg = at.apart(k.T, o.T)
    return o.camera_id == k.camera_id and m <= DUPLICATE_M and deg <= DUPLICATE_DEG \
        and shows_same(k.rgb, k.feats, fm.image_of(o), fm.feats_of(o), k.ignore, fm.ignore_of(o))


# -- one image by itself ---------------------------------------------------------------------------


@dataclass
class Located:
    """Where an image was taken: its pose and the other places that fit as (m, deg, support), the
    strongest first."""

    T: Array
    sigma_pos_m: float
    sigma_rot_deg: float
    rivals: list[tuple[float, float, float]]


def locate(fm: FusedMap, photo: Photo, models: Models) -> Located | None:
    """Where an image was taken on the map, None when nothing ties it. The place an update would
    give it comes first (api.md §6)."""
    call = _ask(fm, fm.keyframes, [photo], models)
    n = len(call.old)
    fits = [f for f in _fits(fm, call, []) if n in f.reach]  # none that ties to it is left out
    if not fits:
        return None
    first = next((f for f in fits if n in f.new), fits[0])
    [cured] = _cured(fm, call, [_laid(fm, call, first, {n})], models)
    # a rival is another place than the one reported, and than that was before it was adjusted: a
    # fit to the same place, itself not adjusted, is none
    here = [cured[n].view.T, first.onto.pose(call.views[n].T)]
    best = max(len(f.old) for f in fits)
    rivals: list[tuple[Array, float]] = []
    for f in sorted((f for f in fits if f is not first), key=lambda f: -len(f.old)):
        other, support = f.onto.pose(call.views[n].T), len(f.old) / best
        if support >= RIVAL_SUPPORT and all(
                _elsewhere(other, x) for x in [*here, *(r[0] for r in rivals)]):
            rivals.append((other, support))
    return Located(here[0], cured[n].sigma_pos_m, cured[n].sigma_rot_deg,
                   [(*at.apart(r, here[0]), support) for r, support in rivals])


def _elsewhere(A: Array, B: Array) -> bool:
    m, deg = at.apart(A, B)
    return m > RIVAL_M or deg > RIVAL_DEG
