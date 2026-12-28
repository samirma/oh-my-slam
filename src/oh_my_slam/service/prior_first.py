"""The registration, fusion and commit of an update job (``mapping.anchored``; README "Geometric
registration").

A map's frames are placed by their images alone and registered against the stored keyframes, and
only the new keyframes are fused. The mapper's frame is the map frame, and stored poses never
move.

1. The checks (``update.Updater._check``) have run: frames they reject never reach the engine,
   so a job whose frames are all rejected ends in the time of the checks.
2. The monocular depth of every frame the geometric engine gets without a depth image, and on a
   new map the gravity of every frame, is asked of the inference server, two frames in flight,
   while the engine registers the frames over the job's match graph (map.md §2: the outcome does
   not depend on the request order).
3. The engine (``AnchoredMap.update``) places and fuses the frames in a clone of the map's
   mapper folder, the multi-view engine the frames map.md §2 gives it (``_MaRun``); the
   detections of every frame, asked after the depth, are fused into the map's objects for the
   new keyframes only (``fuse_objects``: ``mapping.anchored_objects``); the job reports one
   ``InputStatus`` per frame and the quality report; if the gate passes, the clone is committed
   as the new state's mapper map, with its object records."""

from __future__ import annotations

import functools
import math
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core import multiview_engines
from oh_my_slam.core.images import on_grid, size_at_max_side
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import register_ma, sigmas, standpoint
from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.mapping.anchored import (
    MIN_DEPTH_M,
    TOO_CLOSE_M,
    AnchoredMap,
    Features,
    FrameIn,
    Keyframe,
    Placement,
    epipolar,
    job_features,
    natural_key,
    pose_residual,
    rot_deg,
)
from oh_my_slam.mapping.anchored_objects import ObjectMap, fuse_objects
from oh_my_slam.mapping.quality import (
    displacement_quality,
    displacements,
    gate,
    residual_stats,
    scale_check,
    too_close,
)
from oh_my_slam.service import focal_check
from oh_my_slam.service.backend import MONO_GRID_SIDE, Mono
from oh_my_slam.service.store import (
    State,
    clone_tree,
    cloud_box,
    depth_unused,
    own_scale_sigma,
)
from oh_my_slam.service.timings import fusion_class

if TYPE_CHECKING:
    from pathlib import Path

    from oh_my_slam.service.jobs import Job
    from oh_my_slam.service.update import Updater, UpdateWork, _Frame

INFERENCE_IN_FLIGHT = 2
LOW_CONFIDENCE_SIGMA_M = 0.10  # as update.LOW_CONFIDENCE_SIGMA_M
IN_FRONT = 3.0  # ``no_surface``
FRONT_PX = 15  # ``shared_front``: the width of what it takes (depth pixels),
FRONT_COLOUR = 25.0  # and how far each colour channel (0-255) may differ between the photos
FRONT_AGREE = 0.1  # how far off two photos may measure the surface behind it (``_votes``)
FRONT_BESIDE = 0.2  # the share of a pixel's surroundings that is taken where it goes on beside it
# a placed photo (``shared_front``): pose, depth camera matrix, depth, monocular depth, photo
View = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float32], NDArray[np.float32],
             NDArray[np.uint8]]
LINK_THREADS = 6  # ``_MaRun._links``: about 25 ms a pair of 4000 keypoints on them all
NONE_ENGINE_ENV = multiview_engines.NONE_ENGINE_ENV


def none_engine() -> str:
    """The multi-view engine (``register_ma``): ``OH_MY_SLAM_NONE_ENGINE``
    (``mapanything``, ``geometric`` or an external engine), else the default
    (``core.multiview_engines.none_engine``)."""
    v = multiview_engines.none_engine()
    engines = (*register_ma.ENGINES, *multiview_engines.names())
    if v not in engines:
        raise ValueError(f"{NONE_ENGINE_ENV}={v!r}: expected one of {engines}")
    return v


def multiview_none() -> bool:
    """Whether a multi-view network (MapAnything, or the external engine in its place) takes
    the frames map.md §2 step 7 gives it, not the geometric engine alone."""
    return none_engine() != register_ma.GEOMETRIC


def monocular(w: UpdateWork) -> int:
    """The frames of a request the multi-view engine gets first: those without a depth image
    (map.md §2 step 7)."""
    return sum(f.depth is None for f in w.frames) if multiview_none() else 0


def classes(w: UpdateWork) -> dict[str, int]:
    """The request's frames by fusion class (the job's ETA, ``Timings.predict_phases``)."""
    return dict(Counter(fusion_class(f.depth is not None) for f in w.frames))


class _MaRun:
    """MapAnything over a job's monocular frames and those the geometric engine left unplaced
    (``register_ma``), each registered one added
    as a keyframe; its depth scale is the map's, and its camera height feeds the map's depth
    scale (``ScaleState``) as a monocular keyframe's does. Every frame is inferred once
    (``Registration.run``); order independence (map.md §2) re-tests the frames no reference
    confirmed (``no_overlap``) against what registered since from their output
    (``Registration.recheck``), and infers one again only while the pool of anchors grew
    since its last call (``Registration.retry``). The frames go in canonical order
    (name, camera). ``feats``: the frames' features by request index, the job's static content
    left out (``job_features``). With an external engine selected, it takes MapAnything's place
    (``register_ma.Joint``); ``check`` is the job's checkpoint around its long calls, and the
    job gets the seconds of every call by engine, failed ones too (``timings_s``), and what the
    engine's focal lengths say of the stated ones (``focal_warnings``)."""

    def __init__(self, up: Updater, am: AnchoredMap, frames: list[_Frame], workdir: Path,
                 pairs: standpoint.Pairs, feats: dict[int, Features], job: Job,
                 check: Callable[[], None]) -> None:
        self.check, self.job = check, job
        self.calls = 0
        self.up, self.am, self.workdir, self.pairs, self.feats = up, am, workdir, pairs, feats
        self.frames = sorted(frames, key=_canonical)  # canonical order (map.md §2)
        self.got: dict[int, Placement] = {}
        self.kf_of: dict[str, str] = {}  # ``new<index>`` anchor key -> its keyframe's id
        self.reg: register_ma.Registration | None = None
        self.linked: dict[tuple[str, str], int] = {}  # ``_links``
        self.reg_s = self.fuse_s = 0.0

    def first(self) -> list[Keyframe]:
        """Infer every frame once and register what the map confirms; the keyframes added."""
        t = time.perf_counter()
        am = self.am
        am.save()  # this update's keyframes get their image and depth on disk: anchors
        stored = [register_ma.Stored(k.id, img, k.K, k.T, i, _anchor_depth(am, k),
                                     k.depth_kind == "sensor" and k.lifts(),
                                     functools.partial(am.ignore_of, k.id))
                  for i, k in enumerate(am.keyframes)
                  # a suspect keyframe is no anchor (map.md §2, §4)
                  if k.reference() for img in [am.image_path(k.id)] if img is not None]
        if not stored:  # nothing confirmed to register against
            for fr in self.frames:
                self.got[fr.work.index] = Placement(fr.work.name, "rejected", "no_overlap")
            self.reg_s += time.perf_counter() - t
            return []
        new = []
        for fr in self.frames:
            assert fr.path is not None and fr.measures is not None
            new.append(register_ma.New(fr.work.index, fr.path, fr.cam.canonical(),
                                       fr.depth_m if _has_depth(fr) else None,
                                       fr.measures.features, fr.ignore))
        self.reg = register_ma.Registration(self._mapanything, new, stored, self._ambiguous,
                                            self._joint(), self._links)
        self.reg.run()
        self.reg.recheck()  # across the calls: what later calls registered
        # a frame still unconfirmed is inferred again, once each time the pool grew since its
        # call (its first call's anchors may not have seen its view)
        self.reg.retry()
        self.reg_s += time.perf_counter() - t
        return self._place(self.frames)

    def _links(self, pairs: list[tuple[str, str]]) -> list[int]:
        """The epipolar inliers of pairs of views (``register_ma.Links``), each measured once per
        job, on ``LINK_THREADS`` threads."""
        by_index = {fr.work.index: fr for fr in self.frames}

        def view(key: str) -> tuple[Features, Intrinsics] | None:
            if key.startswith("new"):
                fr = by_index[int(key[3:])]
                got = self.feats.get(fr.work.index)
                return None if got is None else (got, fr.cam.canonical())
            k = self.am.keyframe(key)
            v = None if k is None else standpoint.keyframe_view(self.am, k)
            return None if v is None else (v.feats, v.K)

        todo = [p for p in dict.fromkeys(pairs) if p not in self.linked]
        views = {key: view(key) for key in dict.fromkeys(key for p in todo for key in p)}

        def count(p: tuple[str, str]) -> int:
            a, b = views[p[0]], views[p[1]]
            e = None if a is None or b is None else epipolar(*a, *b)
            return 0 if e is None else len(e.ua)

        with ThreadPoolExecutor(LINK_THREADS) as pool:
            self.linked.update(zip(todo, pool.map(count, todo), strict=True))
        return [self.linked[p] for p in pairs]

    def _mapanything(self, images: list[Path], Ks: list[Intrinsics], poses: list[Any]) -> Any:
        self.check()  # a cancelled job starts no call
        return self._timed(register_ma.MAPANYTHING, lambda out: self.up.backend.geometry_views(
            images, Ks, poses, out))

    def _joint(self) -> register_ma.Joint | None:
        """The external engine in MapAnything's place, None without one."""
        e = multiview_engines.selected()
        if e is None:
            return None

        def views(images: list[Path], Ks: list[Intrinsics]) -> Any:
            self.check()  # a cancelled job starts no call
            try:
                got = self._timed(e.name, lambda out: self.up.backend.joint_views(
                    e.name, images, Ks, out, self.am.stop))
            except register_ma.JointFailedError:
                self.check()  # the cancel ended it: no engine takes over
                raise
            self._focal(images, Ks, got)
            return got

        return register_ma.Joint(e.name, e.max_views, e.overlap, views)

    def _focal(self, images: list[Path], Ks: list[Intrinsics], got: list[register_ma.MvView]
               ) -> None:
        """The call's focal warnings, before any check of its placements (api.md §4)."""
        cams = {self.am.image_path(k.id): k.camera_id for k in self.am.keyframes}
        cams |= {fr.path: fr.work.camera_id for fr in self.frames}
        views = {p: (cams[p], K, v.fx_px) for p, K, v in zip(images, Ks, got, strict=True)}
        self.job.focal_warnings = focal_check.merged(self.job.focal_warnings,
                                                     focal_check.of_call(views.values()))

    def _timed(self, engine: str, call: Callable[[Path], Any]) -> Any:
        self.calls += 1
        t = time.perf_counter()
        try:
            return call(self.workdir / f"mv{self.calls}")
        finally:
            if multiview_engines.selected() is not None:
                # which engines were called (``multiview_mapanything``: it took over)
                tm, key = self.job.timings_s, f"multiview_{engine}"
                tm[key] = round(tm.get(key, 0.0) + time.perf_counter() - t, 3)

    def _ambiguous(self, f: register_ma.New, key: str, T: Any) -> bool:
        """The registration gate's rule (map.md §1 "Symmetric scenes", "Translational twins",
        §2 step 2) for MapAnything (``register_ma.confirms``): whether the pair of new frame
        ``f`` and the view of anchor ``key`` (a keyframe id, or ``new<index>`` for a frame of
        this job) keeps that anchor from placing ``f`` at the candidate's relative pose ``T``
        (the anchor's camera in the frame's), through the job's two-view fits
        (``standpoint.places``)."""
        def view(fr: _Frame) -> standpoint.View | None:
            got = self.feats.get(fr.work.index)
            d = _depth_image(fr)
            return None if got is None else standpoint.View(
                fr.work.name, fr.cam.canonical(), got, np.eye(3), np.zeros(3),
                depth=lambda: d)

        by_index = {fr.work.index: fr for fr in self.frames}
        a = view(by_index[f.index])
        if key.startswith("new"):
            b = view(by_index[int(key[3:])])
        else:
            k = self.am.keyframe(key)
            b = None if k is None else standpoint.keyframe_view(self.am, k)
        return a is not None and b is not None and not standpoint.places(a, b, T, self.pairs)

    def _place(self, frames: list[_Frame]) -> list[Keyframe]:
        """``frames``' placements (``Registration.placements``) into ``got``: the distance
        limit, one standpoint (map.md §1), each registered one a keyframe (the pose duplicates
        are the job's last pass: ``AnchoredMap.end_job``)."""
        assert self.reg is not None
        t = time.perf_counter()
        am, feats, res = self.am, self.feats, self.reg.placements
        # frames of one standpoint: a pure rotation about its centre (map.md §1). MapAnything
        # matches its views internally (no features of ours reach it): the static image content
        # is left out of the features the service matches, those of standpoints and duplicates
        turned = standpoint.standpoints(
            am, [standpoint.NewFrame(fr.work.name, fr.cam.canonical(), fr.work.index,
                                     _has_depth(fr), p.T, feats[fr.work.index],
                                     _depth_image(fr)) for fr in frames
                 for p in [res[fr.work.index]] if p.status == "registered" and p.T is not None],
            self.pairs)
        self.reg_s += time.perf_counter() - t
        t = time.perf_counter()
        self._look_again([fr for fr in frames if res[fr.work.index].status == "registered"
                     and not _has_depth(fr)])
        no_surfaces = self._no_surfaces(frames, res, turned)
        added = []
        for fr in frames:
            p = res[fr.work.index]
            scene = fr.scene_m if fr.scene_m is not None else p.scene_m
            # MapAnything gives no image feature inliers: depth agreement never counts toward
            # the 300-inlier exemption (api.md §4, depth never overrides too_close)
            if too_close(scene, 0):
                self.reg.waiting.pop(fr.work.index, None)
                self.got[fr.work.index] = Placement(fr.work.name, "rejected", "too_close",
                                                    inliers=p.inliers, scene_m=scene)
                continue
            if p.status == "rejected":
                self.got[fr.work.index] = Placement(fr.work.name, "rejected", p.reason)
                continue
            assert p.T is not None and p.depth is not None and p.K_depth is not None
            T, sp, sr = turned.get(fr.work.index) or (p.T, *sigmas.calibrated(
                p.sigma_pos_m or 0.0, p.sigma_rot_deg or 0.0, _has_depth(fr)))
            # a call of a single anchor: never tighter than its floor (map.md §2 step 8)
            sr = max(sr, p.sigma_rot_floor)
            f = _frame_in(fr, None)
            # the sent camera height as a z measurement of its pose (map.md §2)
            image = (sp, sr)
            T, sp, sr, ht = am.with_height(f, T, np.zeros((6, 6)), sp, sr)
            # its sigmas calibrated as every image pose's (``mapping.sigmas``); its
            # displacement (map.md §1): the committed pose against MapAnything's image-only
            # one, 0 unless a standpoint turned it or its height moved it
            pl = Placement(fr.work.name, "registered", None, T, round(sp, 4), round(sr, 3),
                           p.inliers, "rotation" if fr.work.index in turned else p.engine,
                           align_T=p.T,
                           map_residual=(round(float(np.linalg.norm(T[:3, 3] - p.T[:3, 3])), 4)
                                         if ht else 0.0,
                                         round(rot_deg(T[:3, :3].T @ p.T[:3, :3]), 3)),
                           image_sigmas=image if ht else None, height_term=ht,
                           # its call's anchors
                           refs=tuple(self.kf_of.get(a, a) for a in p.anchors),
                           # a standpoint or a height moved it off its solve's position
                           solve_m=round(math.hypot(p.solve_m, float(np.linalg.norm(
                               T[:3, 3] - p.T[:3, 3]))), 4))
            # a pose its anchors leave unconstrained in translation counts only its rotation in
            # displacement (map.md §1 "New-frame displacement"); a turned one is rotation-only
            pl.unconstrained = fr.work.index not in turned and am.unconstrained_against(
                f, feats[fr.work.index], p.T[:3, :3], p.T[:3, 3],
                [am.keyframe(r) for r in pl.refs])
            # its anchors' own sigmas composed in (map.md §2 "Reference sigma")
            pl = am.composed_with_refs(pl)
            h, w = p.depth.shape
            Kg = Intrinsics(float(p.K_depth[0, 0]), float(p.K_depth[1, 1]),
                            float(p.K_depth[0, 2]), float(p.K_depth[1, 2]), w, h)
            depth = p.depth
            kind = "sensor" if _has_depth(fr) else "mono"
            if kind == "sensor":  # its depth image's residual against the map (scale_sigma_rel)
                am.depth_residual(f, T, depth, Kg)
            if fr.work.index in no_surfaces:  # an engine gives every pixel a depth, the sky's too
                depth = without_ignored((depth, None, None, None),
                                        no_surfaces[fr.work.index])[0]
            if kind == "mono":  # its camera height refines the scale (not an unjudged frame's)
                depth, _ = am.refine_scale(f, T, sp, depth, Kg, am.scale.k)
            assert fr.rgb is not None
            added.append(am.add(f, feats[fr.work.index], pl, depth, Kg, kind, None,
                                multi_view=kind == "mono"))
            self.kf_of[f"new{fr.work.index}"] = added[-1].id
            if fr.second is not None and fr.second[1] is not None:
                am.ups[added[-1].id] = fr.second[1]
            self.got[fr.work.index] = pl
        self.fuse_s += time.perf_counter() - t
        return added

    @staticmethod
    def _no_surfaces(frames: list[_Frame], res: dict[int, Any], turned: dict[int, Any]
                     ) -> dict[int, NDArray[np.bool_]]:
        """Per frame looked at again (``_look_again``), where its depth holds no surface
        (``no_surface``, ``shared_front``)."""
        views = {}
        for fr in frames:
            p = res[fr.work.index]
            if p.status == "registered" and fr.second is not None and fr.rgb is not None:
                T = turned[fr.work.index][0] if fr.work.index in turned else p.T
                views[fr.work.index] = (T, p.K_depth, p.depth, fr.second[0], fr.rgb)
        return dict(zip(views, shared_front(list(views.values())), strict=True))

    def _look_again(self, frames: list[_Frame]) -> None:
        """What the monocular depth model says of each of ``frames`` an engine placed
        (``_Frame.second``, once per job): its depth, and on a new map the camera's
        up direction (``AnchoredMap.ups``)."""
        todo = [fr for fr in frames if fr.second is None]
        new = self.am.levels()

        def see(fr: _Frame) -> None:
            self.check()  # a cancelled job starts no inference
            assert fr.path is not None
            depth, _, _, up = self.up.backend.infer(fr.path, fr.cam.canonical(), new,
                                                       fr.ignore).as_tuple()
            fr.second = depth, up if new else None

        with ThreadPoolExecutor(INFERENCE_IN_FLIGHT) as pool:
            list(pool.map(see, todo))


def no_surface(depth: NDArray[np.float32], mono: NDArray[np.float32]) -> NDArray[np.bool_]:
    """Where a multi-view engine's ``depth`` of a photo holds no surface, by the photo's
    monocular depth ``mono`` (any grid of it): the sky (no depth there), and what the monocular
    depth, at the scale of the median pixel, puts more than ``IN_FRONT`` times nearer: something
    right before the lens, which no other view shares and the engine paints on the wall
    behind."""
    h, w = depth.shape
    m = _grid(mono, w, h)
    out: NDArray[np.bool_] = (m <= 0) | _front(depth, m)[0]
    return out


def _grid(depth: NDArray[np.float32], w: int, h: int) -> NDArray[np.float32]:
    return np.asarray(cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST), np.float32)


def _front(depth: NDArray[np.float32], m: NDArray[np.float32]
           ) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    """The pixels right before the lens (``no_surface``), and the monocular depth ``m`` at the
    scale of the median pixel."""
    ok = (m > 0) & (depth > 0)
    m = m * (float(np.median(depth[ok] / m[ok])) if ok.any() else 1.0)
    out: NDArray[np.bool_] = ok & (m * IN_FRONT < depth)
    return out, m


@dataclass(frozen=True)
class _Look:
    """A placed photo as ``shared_front`` compares it: its pose, its depth and camera matrix, its
    smoothed colours, the monocular depth at the depth's scale, and what that puts right before
    the lens (``_front``)."""

    T: NDArray[np.float64]
    K: NDArray[np.float64]
    depth: NDArray[np.float32]
    colour: NDArray[np.float32]
    near: NDArray[np.float32]
    front: NDArray[np.bool_]

    def lift(self, v: NDArray[np.int64], u: NDArray[np.int64], z: NDArray[np.float32]
             ) -> NDArray[np.float64]:
        """The map points of the pixels ``v, u`` at the depths ``z``."""
        rays = np.stack([(u + 0.5 - self.K[0, 2]) / self.K[0, 0],
                         (v + 0.5 - self.K[1, 2]) / self.K[1, 1], np.ones(len(u))], -1)
        out: NDArray[np.float64] = (rays * z[:, None]) @ self.T[:3, :3].T + self.T[:3, 3]
        return out

    def project(self, points: NDArray[np.float64]
                ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64],
                           NDArray[np.bool_]]:
        """The pixels and depths of map points, and which lie in the photo (pixel 0, 0 for the
        others)."""
        X = (points - self.T[:3, 3]) @ self.T[:3, :3]
        z = X[:, 2]
        safe = np.maximum(z, MIN_DEPTH_M)
        u = np.floor(self.K[0, 0] * X[:, 0] / safe + self.K[0, 2])
        v = np.floor(self.K[1, 1] * X[:, 1] / safe + self.K[1, 2])
        h, w = self.depth.shape
        on = (z > MIN_DEPTH_M) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return (np.where(on, v, 0).astype(np.int64), np.where(on, u, 0).astype(np.int64), z, on)


def _alike(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.bool_]:
    out: NDArray[np.bool_] = np.abs(a - b).max(axis=1) < FRONT_COLOUR
    return out


def _votes(looks: list[_Look], i: int, v: NDArray[np.int64], u: NDArray[np.int64],
           near: NDArray[np.float64]) -> NDArray[np.int8]:
    """What each photo (rows) says the pixels ``v, u`` of photo ``i`` show: 1 the surface its
    depth gives, -1 the thing right before the lens at the map points ``near``, 0 neither. Only
    a photo where the two lie more than ``FRONT_PX`` apart tells: it is for the surface where it
    measures that surface there (``FRONT_AGREE``) in the same colour, and for the thing where it
    recognises it itself, in that colour. The surface stands where more photos are for it: a
    white wardrobe looks like a white thing anywhere on it."""
    me = looks[i]
    surface = me.lift(v, u, me.depth[v, u])
    colour = me.colour[v, u]
    votes = np.zeros((len(looks), len(v)), np.int8)
    for k, other in enumerate(looks):
        if k == i:
            continue
        sv, su, sz, son = other.project(surface)
        nv, nu, _, non = other.project(near)
        apart = ~non | (np.maximum(np.abs(sv - nv), np.abs(su - nu)) > FRONT_PX)
        d = other.depth[sv, su]
        votes[k] += son & apart & ~other.front[sv, su] & (np.abs(d - sz) < FRONT_AGREE * sz) \
            & _alike(other.colour[sv, su], colour)
        votes[k] -= non & apart & other.front[nv, nu] & _alike(other.colour[nv, nu], colour)
    return votes


def _patches(shape: tuple[int, ...], v: NDArray[np.int64], u: NDArray[np.int64]
             ) -> NDArray[np.bool_]:
    """The pixels ``v, u``, sampled two apart and moved by a projection, as closed areas."""
    one = np.zeros(shape, np.uint8)
    one[v, u] = 1
    return np.asarray(cv2.morphologyEx(one, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0)


def shared_front(views: list[View]) -> list[NDArray[np.bool_]]:
    """``no_surface`` of each of a job's views (pose, depth camera matrix, depth, monocular
    depth, photo), and what another view shows there right before the lens. The monocular model
    recognises such a thing in one photo and paints it on the wall in the next one from the same
    place: the thing as the one measured it is projected into the other, and counts where it is
    more than ``IN_FRONT`` times nearer than the depth there and the photos look alike
    (``FRONT_COLOUR``). Only the inside of a recognised region is evidence, and only a region
    ``FRONT_PX`` wide is taken: its edges are out of focus and mixed with the wall. A surface that
    the other photos show stays (``_votes``), in the photo that takes it for the thing's as in the
    one it would be taken from; that one is no witness against the first, for it may have the
    thing painted on that surface. So may others, which then speak for each other: what looks
    like the thing right beside a taken piece, in that piece's colour, is taken with it."""
    patch = np.ones((FRONT_PX, FRONT_PX), np.uint8)
    looks, out = [], []
    for T, K, depth, mono, rgb in views:
        h, w = depth.shape
        colour = cv2.GaussianBlur(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                                  .astype(np.float32), (0, 0), 2.0)
        front, near = _front(depth, _grid(mono, w, h))
        looks.append(_Look(T, K, depth, np.asarray(colour, np.float32), near, front))
        out.append(no_surface(depth, mono))
    things: list[tuple[NDArray[np.float64], NDArray[np.float32], NDArray[np.int8],
                       NDArray[np.int64]]] = []
    for me in looks:
        inside = cv2.erode(me.front.astype(np.uint8), patch, borderValue=1)
        v, u = 2 * np.stack(np.nonzero(inside[::2, ::2]))  # the closing below fills the gaps
        points = me.lift(v, u, me.near[v, u])
        votes = _votes(looks, len(things), v, u, points)
        things.append((points, me.colour[v, u], votes, votes.sum(axis=0)))
    for i, me in enumerate(looks):
        shared, maybe = np.zeros((2, *me.depth.shape), bool)
        for j, (points, colour, votes, total) in enumerate(things):
            if j == i or not len(points):
                continue
            v, u, z, on = me.project(points)
            hit = np.nonzero(on & (z * IN_FRONT < me.depth[v, u])
                             & _alike(me.colour[v, u], colour))[0]
            maybe |= _patches(me.depth.shape, v[hit], u[hit])
            hit = hit[(total - votes[i])[hit] <= 0]
            hit = hit[_votes(looks, i, v[hit], u[hit], points[hit]).sum(axis=0) <= 0]
            shared |= _patches(me.depth.shape, v[hit], u[hit])
        taken = cv2.morphologyEx(shared.astype(np.uint8), cv2.MORPH_OPEN, patch)
        side = (2 * FRONT_PX + 1, 2 * FRONT_PX + 1)
        share = cv2.boxFilter(taken.astype(np.float32), -1, side)
        mean = cv2.boxFilter(me.colour * taken[..., None], -1, side) \
            / np.maximum(share, 1e-6)[..., None]
        out[i] = out[i] | (taken > 0) | maybe & (share > FRONT_BESIDE) \
            & (np.abs(me.colour - mean).max(axis=2) < FRONT_COLOUR)
    return out


def _canonical(fr: _Frame) -> tuple[Any, ...]:
    """A frame's canonical order (map.md §2): its name in natural order, its camera."""
    return natural_key(fr.work.name), fr.work.camera_id, fr.work.index


def _late(up: Updater, am: AnchoredMap, late: list[_Frame], feats: dict[int, Features],
          placements: dict[int, Placement], workdir: Path, progress: Callable[[str], None],
          pairs: standpoint.Pairs, job: Job, check: Callable[[], None]) -> tuple[float, float]:
    """The frames of the multi-view engine, after the geometric engine's (``_MaRun``): their
    placements, and the registration and fusion seconds."""
    run = _MaRun(up, am, late, workdir, pairs, feats, job, check)
    run.first()
    for fr in late:
        pl = placements[fr.work.index] = run.got[fr.work.index]
        progress(f"{fr.work.name}: {pl.status} ({pl.reason or pl.method})")
    return run.reg_s, run.fuse_s


def frame_class(fr: _Frame) -> str:
    """A frame's fusion class (``timings.fusion_class``)."""
    return fusion_class(_has_depth(fr))


def _fusion_by_class(up: Updater, geo: list[_Frame], late: list[_Frame],
                     placements: dict[int, Placement], fused: dict[str, float], shared: float
                     ) -> None:
    """The fusion seconds per kept frame by fusion class (``Timings``): each engine's fusion
    over its kept frames, plus the objects and the save (``shared``) over every kept frame."""
    kept = {g: [fr for fr in frs if placements[fr.work.index].status != "rejected"]
            for g, frs in (("geo", geo), ("late", late))}
    total = sum(len(v) for v in kept.values())
    per: dict[str, list[float]] = {}
    for g, frs in kept.items():
        for fr in frs:
            per.setdefault(frame_class(fr), []).append(fused[g] / len(frs) + shared / total)
    for cls, v in per.items():
        up.timings.add(f"fusion_per_frame_{cls}", float(np.mean(v)), len(v))


def detection_grid(K: Intrinsics) -> tuple[int, int]:
    """The grid (width, height) a frame's detections are asked on: its monocular depth grid."""
    return size_at_max_side(K.width, K.height, MONO_GRID_SIDE)


def _waiter(fut: Future[Mono], ignore: NDArray[np.bool_] | None = None
            ) -> Callable[[], tuple[Any, Any, Any, Any]]:
    """A frame's monocular depth when it is ready, none on its ignored pixels (map.md §2: no
    depth point, scale evidence or scene distance from them)."""
    def get() -> tuple[Any, Any, Any, Any]:
        return without_ignored(fut.result().as_tuple(), ignore)

    return get


def without_ignored(mono: tuple[Any, Any, Any, Any], ignore: NDArray[np.bool_] | None
                    ) -> tuple[Any, Any, Any, Any]:
    """A monocular depth ``(depth, K_grid, descriptor, up)``, inferred on the unaltered image,
    with no depth on its ignored pixels (``ignore``, any grid of the image; map.md §2)."""
    d, K, desc, up = mono
    m = on_grid(ignore, d.shape)
    return (d if m is None else np.where(m, 0.0, d).astype(np.float32)), K, desc, up


def _frame_in(fr: _Frame, mono: Callable[[], tuple[Any, Any, Any, Any]] | None) -> FrameIn:
    f = fr.work
    assert fr.rgb is not None
    height, sigma = (f.height_m, f.height_sigma_m) if f.height_m is not None else (
        fr.cam.height_above_floor_m, fr.cam.height_sigma_m)
    return FrameIn(f.name, f.camera_id, fr.rgb, fr.cam.canonical(), depth=fr.depth_m,
                   ignore=fr.ignore, height_m=height, height_sigma_m=sigma, mono=mono,
                   check_close=fr.deferred)


def _anchor_depth(am: AnchoredMap, k: Keyframe) -> Callable[[], Any]:
    """A stored keyframe's depth as MapAnything's anchor (``register_ma.Stored``): none for one
    the floor check did not judge, whose depth lifts no later frame."""
    if not k.lifts():
        return lambda: None
    return functools.partial(am.depth_of, k.id)


def _has_depth(fr: _Frame) -> bool:
    return fr.depth_m is not None and bool(np.count_nonzero(fr.depth_m > 0))


def _depth_image(fr: _Frame) -> tuple[NDArray[np.float32], Intrinsics] | None:
    """A frame's depth image for its two-view fits (``standpoint.NewFrame``): on its canonical
    pixels, its ignored pixels holding none (``anchored.depth_image``); None without one."""
    if not _has_depth(fr):
        return None
    assert fr.depth_m is not None
    K = fr.cam.canonical()
    m = on_grid(fr.ignore, fr.depth_m.shape)
    d = fr.depth_m.astype(np.float32) if m is None else np.where(m, 0.0, fr.depth_m).astype(
        np.float32)
    return d, K


def _input(fr: _Frame, pl: Placement | None, am: AnchoredMap | None) -> dict[str, Any]:
    """The ``InputStatus`` of a frame (api.md §4): as placed, or rejected by the checks (``pl``
    None)."""
    pl = pl or Placement(fr.work.name, "rejected", fr.reason, scene_m=fr.scene_m,
                         duplicate_of=fr.duplicate_of)
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    row = {"name": fr.work.name, "camera_id": fr.work.camera_id, "status": pl.status,
           "reason": pl.reason, "inliers": pl.inliers,
           "T_map_cam": None if pl.T is None else np.asarray(pl.T).round(6).tolist(),
           "sigma_pos_m": pl.sigma_pos_m, "sigma_rot_deg": pl.sigma_rot_deg,
           # a rejected frame's image pose has one too
           "inlier_floor_share": pl.inlier_floor_share,
           "detail": "floor_not_judged" if k is not None and k.floor_unjudged else None}
    if pl.status == "rejected":
        row.update(T_map_cam=None, sigma_pos_m=None, sigma_rot_deg=None)
    elif k is not None and k.depth_scale is not None:  # its own, from the floor check
        row["depth_scale"] = round(k.depth_scale, 5)
    row.update(reason_fields(fr, pl))
    return row


def reason_fields(fr: _Frame, pl: Placement) -> dict[str, Any]:
    """What a rejected frame's reason adds to its ``InputStatus`` and its ``DryRunFrame``."""
    if pl.reason == "too_close":
        return {"min_distance_m": TOO_CLOSE_M, "scene_distance_m": round(pl.scene_m or 0.0, 3)}
    if pl.reason == "duplicate":
        return {"duplicate_of": pl.duplicate_of or fr.work.name}
    if pl.reason == "depth_inconsistent":
        return {"depth_inconsistent_with": list(pl.depth_with)}
    return {}


def report(am: AnchoredMap | None, registered: list[Placement], sent: int,
           shifts: list[tuple[float, float]] | None, rotations: tuple[bool, list[dict[str, Any]]],
           depths: tuple[bool, list[dict[str, Any]]], ratios: list[float],
           accept_if: dict[str, float] | None) -> dict[str, Any]:
    """The quality report with its gate (map.md §4) of an update, or of its dry run, that
    registered ``registered`` of the ``sent`` frames: ``shifts`` are the stored frames'
    movements (None: a first update), ``rotations`` and ``depths`` the hard limits' verdicts and
    pairs, ``ratios`` the frames' H / h_f (``AnchoredMap.floor_ratios``). ``am`` None: no frame
    reached the engine."""
    low = sum((pl.sigma_pos_m or 0.0) > LOW_CONFIDENCE_SIGMA_M for pl in registered)
    return gate({
        "gauge_shift": None if shifts is None else {
            "translation_m": round(float(np.median([m for m, _ in shifts])), 4),
            "rotation_deg": round(float(np.median([d for _, d in shifts])), 3)},
        # the new frames against their image-only poses (map.md §1)
        **displacement_quality(displacements([*registered])),
        "height_inconsistent": [] if am is None else list(am.height_inconsistent),
        "floor_inconsistent": [] if am is None else list(am.floor_inconsistent),
        "rotation_pairs": rotations[1], "depth_pairs": depths[1],
        "suspect_keyframes": [] if am is None else standpoint.suspect_keyframes(am),
        "previous_residuals": residual_stats(shifts or []),
        "rejected_share": round(1.0 - len(registered) / sent, 4),
        "low_confidence_share": round(low / len(registered), 4) if registered else 0.0,
        "scale_check": scale_check(ratios)},
        bool(registered), accept_if, rotation_inconsistent=rotations[0],
        depth_inconsistent=depths[0])


def _stored(prev: dict[str, Any], am: AnchoredMap | None
            ) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    """The rows of the stored frames ``prev`` as the job would commit them, and how far each
    moved from the base state."""
    rows, shifts = [], []
    for r in prev["frames"]:
        k = None if am is None else am.keyframe(r["internal"])
        row = r if k is None else {**r, "T_map_cam": k.T.tolist()}
        if k is not None and k.suspect is not None:
            # marked by this job's depth consistency (map.md §4), or an earlier one's
            row = {"depth_suspect": k.suspect, **row}
        shifts.append(pose_residual(np.asarray(row["T_map_cam"]), np.asarray(r["T_map_cam"])))
        rows.append(row)
    return rows, shifts


def _row(fr: _Frame, pl: Placement, k: Keyframe) -> dict[str, Any]:
    """The state's row of a registered frame, its keyframe ``k``."""
    return {"name": fr.work.name, "camera_id": fr.work.camera_id, "internal": k.id,
            "T_map_cam": k.T.tolist(), "sigma_pos_m": pl.sigma_pos_m,
            "sigma_rot_deg": pl.sigma_rot_deg, "pose_state": "fused", "sha256": fr.sha,
            "inliers": pl.inliers, "method": pl.method, "depth_kind": k.depth_kind,
            # out of content by the height gate, by the floor check (map.md §2)
            "height_inconsistent": not k.height_ok, "floor_inconsistent": k.floor_withheld(),
            # its camera height sigma (locate's height_sigma, api.md §6)
            "height_sigma_m": k.height_sigma_m,
            # not judged by the floor check: its depth lifts no locate
            **depth_unused(not k.lifts()),
            # its own depth scale's sigma: locate's reference scale
            **own_scale_sigma(k.own_scale_sigma)}


def run_anchored(up: Updater, job: Job, w: UpdateWork, frames: list[_Frame],
                 base: State | None, workdir: Path,
                 changed: Callable[[], None] = lambda: None) -> None:
    """The job's frames that the checks keep, registered and fused on a clone of the map's state
    ``base`` (None: a new map), and committed when the gate passes."""
    prev = None if base is None else base.record
    tm = job.timings_s
    todo = [fr for fr in frames if fr.reason is None and fr.path is not None]
    placements: dict[int, Placement] = {}
    am: AnchoredMap | None = None
    mapper = workdir / "anchored"
    om: ObjectMap | None = None
    n_objects = 0
    pairs = standpoint.Pairs()  # the two-view fits of this update (standpoints, the hard limit)
    rotations: tuple[bool, list[dict[str, Any]]] = (False, [])  # the hard limits (map.md §4)
    depths: tuple[bool, list[dict[str, Any]]] = (False, [])
    ratios: list[float] = []
    # the map's label vocabulary with this update's labels (map.md §5): every detection of the
    # job prompts with it and the defaults
    from oh_my_slam.service.update import map_labels

    labels = map_labels(prev, w.labels)
    if todo:
        t = time.perf_counter()
        if base is not None:
            clone_tree(base.mapper, mapper)
            am = AnchoredMap.load(mapper)
        else:
            mapper.mkdir(parents=True, exist_ok=True)
            am = AnchoredMap(mapper)
        am.begin_job()
        am.stop = job.cancelling  # a cancel ends its fusion within one keyframe (map.md §3)
        # whichever engine registers a frame, the cloud takes the request's order (map.md §3)
        am.job_order = {fr.work.name: fr.work.index for fr in todo}
        # the stored-to-stored pairs' fits are kept with the map (map.md §1)
        pairs.cache = am.pair_cache
        tm["clone"] = round(time.perf_counter() - t, 3)
        pool = ThreadPoolExecutor(INFERENCE_IN_FLIGHT)
        # the engine order (map.md §2 step 7): frames with depth images go to the geometric
        # engine first, as a dry run registers them; monocular ones go to the multi-view engine
        # after them (but a new map's origin), and so do those the geometric engine leaves
        # unplaced
        ma = multiview_none()
        origin = min(todo, key=_canonical) if prev is None else None
        late = [fr for fr in todo if fr is not origin and not _has_depth(fr)] if ma else []
        geo = [fr for fr in todo if all(fr is not x for x in late)]
        monos: dict[int, Future[Mono]] = {}

        def geometric(fr: _Frame) -> FrameIn:
            """A frame for the geometric engine: its monocular depth is asked when it has no
            depth image, and on a new map, which every frame's gravity levels (map.md §1)."""
            if _has_depth(fr) and prev is not None:
                return _frame_in(fr, None)
            assert fr.path is not None
            fut = monos[fr.work.index] = pool.submit(
                up.backend.infer, fr.path, fr.cam.canonical(), prev is None, fr.ignore)
            return _frame_in(fr, _waiter(fut, fr.ignore))

        ins = [geometric(fr) for fr in geo]
        # the job's static image content, over every frame whichever engine registers it;
        # without a multi-view engine the geometric one measures it (``AnchoredMap.update``)
        late_feats = dict(zip([fr.work.index for fr in late], job_features(
            ins + [_frame_in(fr, None) for fr in late])[len(ins):], strict=True)) if ma else {}
        # the detections queue behind the monocular depth registration waits for
        dets = {fr.work.index: pool.submit(up.backend.detect, fr.path,
                                           detection_grid(fr.cam.canonical()), labels)
                for fr in todo if fr.path is not None}
        done = [0]

        def progress(msg: str) -> None:
            done[0] += 1
            job.progress = round(0.1 + 0.8 * min(1.0, done[0] / len(todo)), 3)
            changed()

        # a frame the geometric engine registers joins a standpoint
        am.standpoint = functools.partial(standpoint.join_standpoint, am, pairs)
        am.rotation_plan = functools.partial(standpoint.rotation_plan, am, pairs)
        try:
            # the job as it starts: a second registration starts again from it (map.md §2
            # match graph: a pose duplicate that served the job)
            start = am.job_start()
            geo0, ins0, late0, late_feats0 = list(geo), list(ins), list(late), dict(late_feats)
            reg_s = fuse_s = late_r = 0.0
            spilled: list[_Frame] = []
            while True:
                # the job stays open until both engines registered (``AnchoredMap.end_job``:
                # the pose-duplicate pass over all of them, then the fusion)
                pls = am.update(ins, progress, static=not ma, hold=True) if ins else []
                reg_s += am.timings.get("register", 0.0)
                fuse_s += am.timings.get("fuse", 0.0)
                # a new map whose origin was rejected: the next frame in canonical order is
                # offered as the origin
                while prev is None and late and not am.keyframes:
                    origin = min(late, key=_canonical)
                    late.remove(origin)
                    geo.append(origin)
                    fin = geometric(origin)
                    fin.feats = late_feats.pop(origin.work.index)
                    ins.append(fin)
                    pls += am.update([fin], progress, static=False, hold=True)
                    reg_s += am.timings.get("register", 0.0)
                    fuse_s += am.timings.get("fuse", 0.0)
                for fr, pl in zip(geo, pls, strict=True):
                    placements[fr.work.index] = pl
                # the frames it left unplaced: the multi-view engine's too (map.md §2)
                spilled = []
                for fr, f in zip(geo, ins, strict=True):
                    pl = placements[fr.work.index]
                    if ma and pl.reason == "no_overlap" and f.feats is not None:
                        spilled.append(fr)
                        late_feats[fr.work.index] = f.feats
                late = [*late, *spilled]
                geo_s = reg_s - late_r
                fused = {"geo": fuse_s, "late": 0.0}  # each engine's fusion seconds
                if late:  # their scene distance is MapAnything's depth (``register_ma``)
                    r, fu = _late(up, am, late, late_feats, placements, workdir, progress, pairs,
                                  job, changed)
                    late_r += r
                    reg_s, fuse_s = reg_s + r, fuse_s + fu
                    fused["late"] = fu
                job_pls = [placements[fr.work.index] for fr in todo]
                if not am.plan_rerun(job_pls) and not am.plan_depth_rerun(job_pls) \
                        and not am.plan_rotation_rerun(job_pls):
                    break
                # once more from the job's start, without what the plan leaves out
                am.job_restart(start)
                placements.clear()
                geo, ins, late = list(geo0), list(ins0), []
                late_feats = dict(late_feats0)
                for fr in late0:
                    if fr.work.name in am.excluded():
                        placements[fr.work.index] = am.excluded()[fr.work.name]
                    else:
                        late.append(fr)
            if geo:
                up.timings.add("registration_per_frame", geo_s / len(geo), len(geo))
            if late:
                up.timings.add("registration_multiview_per_frame", late_r / len(late),
                               len(late))
            if prev is None:  # the gravity of the frames it registers levels a new map
                for i, fut in monos.items():
                    kid = placements[i].keyframe
                    if kid is not None and placements[i].method != "origin":
                        am.ups[kid] = fut.result().as_tuple()[3]
            dups, end_s = am.end_job([placements[fr.work.index] for fr in todo], prev is None)
            for fr in todo:
                if fr.work.name in dups:
                    placements[fr.work.index] = dups[fr.work.name]
            fuse_s += end_s
            fused["geo"] += end_s
            # the committed poses against the images' relative rotations and against each
            # other's depth images (map.md §4)
            t = time.perf_counter()
            rotations = standpoint.rotation_check(am, list(placements.values()), pairs)
            reg_s += time.perf_counter() - t
            t = time.perf_counter()
            depths = standpoint.depth_consistency(am, list(placements.values()))
            tm["depth_consistency"] = round(time.perf_counter() - t, 3)
            reg_s += tm["depth_consistency"]
            t = time.perf_counter()
            if am.keyframes:  # else no frame could be the origin
                om, n_objects = fuse_objects(am, [(placements[fr.work.index], fr.ignore,
                                                   fr.path, dets[fr.work.index]) for fr in todo],
                                             functools.partial(up.backend.look_closer,
                                                               labels=labels),
                                             turned=functools.partial(standpoint.turned, am, pairs),
                                             asked=labels)
            tm["objects"] = round(time.perf_counter() - t, 3)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        t = time.perf_counter()
        ratios = am.floor_ratios()  # before ``save`` forgets the job's keyframes
        if not job.cancelling():
            am.save(final=True)  # nothing of a frame the job dropped stays (map.md §2)
            if om is not None:
                om.save()
        tm["register"] = round(reg_s, 3)
        tm["fusion"] = round(fuse_s + tm["objects"] + time.perf_counter() - t, 3)
        n_kept = sum(pl.status != "rejected" for pl in placements.values())
        if n_kept and not job.cancelling():
            up.timings.add("fusion_per_frame", tm["fusion"] / n_kept, n_kept)
            _fusion_by_class(up, [fr for fr in geo if all(fr is not x for x in spilled)],
                             late, placements, fused, tm["fusion"] - fuse_s)
    # api.md §4: the seconds measuring stored-to-stored pairs (part of register)
    tm["stored_pairs"] = round(pairs.stored_s, 3)
    # registration is complete: the job's next checkpoint is its last, once it has its quality
    # report (map.md §4), so a pending cancel ends it there; no checkpoint here to skip
    job.progress = 0.95
    t = time.perf_counter()
    job.inputs = [_input(fr, placements.get(fr.work.index), am) for fr in frames]
    kept = [(fr, placements[fr.work.index]) for fr in todo
            if placements[fr.work.index].status != "rejected"]
    # the stored frames at the poses this job would commit (their keyframes')
    rows, shifts = ([], None) if prev is None else _stored(prev, am)
    job.quality = report(am, [pl for _, pl in kept], len(frames), shifts, rotations, depths,
                         ratios, w.accept_if)
    if am is not None:
        job.scale_source, sigma = am.scale_summary()
        job.scale_sigma_rel = round(sigma, 5)
    job.checkpoint(commit=True)  # a cancel requested from here on changes nothing
    if not job.quality["accepted"]:
        job.state, job.progress = "rejected", 1.0
        return
    assert am is not None and om is not None
    for fr, pl in kept:
        k = am.keyframe(pl.keyframe or "")
        assert k is not None  # a registered frame's
        rows.append(_row(fr, pl, k))
    record = {"job_id": job.id, "sim3": Sim3().to_dict(), "scale_source": job.scale_source,
              "scale_sigma_rel": job.scale_sigma_rel, "frames": rows, "objects": n_objects,
              # the places cleared of what is gone (map.md §5), for the grid (``derived``)
              "cleared": [c.to_json() for c in om.cleared],
              "floor_z_m": None if om.floor_z is None else round(om.floor_z, 4),
              "floor_sigma_m": round(om.floor_sigma, 4),
              "bounds_m": cloud_box(am.bounds()),
              "points": len(am.cloud.keys), "labels": labels}
    job.updated_at = up.store.commit(w.map, record, mapper, om.records(), w.cameras, w.masks)
    job.state, job.progress = "committed", 1.0
    tm["commit"] = round(time.perf_counter() - t, 3)
