"""The update job of an anchored map: prior-first registration (``mapping.anchored``; README
"Prior-first registration").

A map whose first update carries a metric or drifting prior on a frame the checks keep is
anchored: its frames are placed by their priors and refined against the stored keyframes, and
only the new keyframes are fused. Its versions record ``engine: anchored`` and the identity
similarity: the mapper's frame is the map frame, and stored poses never move.

1. The checks (``update.Updater._check``) have run: frames they reject never reach the engine,
   so a job whose frames are all rejected ends in the time of the checks.
2. The monocular depth of every kept frame without a depth image is asked of the inference
   server, two frames in flight, while the engine registers the frames over the job's match
   graph (map.md §2: the outcome does not depend on the request order).
3. The engine (``AnchoredMap.update``) places, keeps and fuses the frames in a clone of the
   map's mapper folder; the detections of every frame, asked after the depth, are fused into the
   map's objects for the new keyframes only (``fuse_objects``: ``mapping.anchored_objects``);
   the job reports one ``InputStatus`` per frame and the quality report; if the gate passes, the
   clone is committed with the new version and its object records (``versions/<n>.objects.json``,
   read by ``service.objects``)."""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Callable, Sequence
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
    MONOCULAR_SIGMA_REL,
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
    drift_correction,
    gate,
    prior_scale,
    replaced,
    reregistered,
    residual_stats,
    scale_check,
    too_close,
)
from oh_my_slam.service import focal_check, prior_level
from oh_my_slam.service.backend import MONO_GRID_SIDE, Mono
from oh_my_slam.service.store import (
    DEPTH_UNUSED,
    NO_STAND,
    POSE_STATES,
    clone_tree,
    depth_unused,
    no_stand,
    own_scale_sigma,
)
from oh_my_slam.service.timings import fusion_class

if TYPE_CHECKING:
    from pathlib import Path

    from oh_my_slam.service.jobs import Job
    from oh_my_slam.service.update import Updater, UpdateWork, _Frame

INFERENCE_IN_FLIGHT = 2
# the other engine's keyframes joining the anchor pool mid-job (``_MaRun.more``): the most
# recent, after the stored keyframes and this engine's own frames
ANCHOR_ORDER = 2 * 10 ** 9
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
    """The engine of the frames without a prior (``register_ma``): ``OH_MY_SLAM_NONE_ENGINE``
    (``mapanything``, ``geometric`` or an external engine), else the default
    (``core.multiview_engines.none_engine``)."""
    v = multiview_engines.none_engine()
    engines = (*register_ma.ENGINES, *multiview_engines.names())
    if v not in engines:
        raise ValueError(f"{NONE_ENGINE_ENV}={v!r}: expected one of {engines}")
    return v


def multiview_none() -> bool:
    """Whether a multi-view network (MapAnything, or the external engine in its place) takes
    the frames map.md §2 step 8 gives it, not the geometric engine alone."""
    return none_engine() != register_ma.GEOMETRIC


def camera_only(w: UpdateWork) -> int:
    """The frames of a request MapAnything registers (``none_engine``): the monocular ones
    without a metric or drifting prior (map.md §2 step 8: frames with depth images go to the
    geometric engine first)."""
    if not multiview_none():
        return 0
    return sum(f.trust not in ("metric", "drifting") and f.depth is None for f in w.frames)


def _trusted(fr: _Frame) -> bool:
    return fr.work.trust in ("metric", "drifting")


class _MaRun:
    """MapAnything over a job's camera-only frames (``register_ma``), each registered one added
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
        self.frames = sorted(frames, key=_canonical)  # canonical order (map.md §2 step 7)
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
                  # a suspect keyframe is no anchor (map.md §2, §4, oms/2.16)
                  if k.reference() for img in [am.image_path(k.id)] if img is not None]
        if not stored:  # nothing confirmed to register against (a camera-only map, no origin)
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

    def more(self, extra: list[Keyframe]) -> list[Keyframe]:
        """The frames still unconfirmed tested again against ``extra`` (keyframes the other
        engine added since: anchors and references from now on) and what they bring, then
        inferred again, once per growth of the anchor pool (``Registration.retry``); the
        keyframes added."""
        assert self.reg is not None  # only after ``first`` added keyframes
        t = time.perf_counter()
        am = self.am
        am.save()  # their image and depth on disk: anchors
        self.reg.add_anchors([register_ma.Stored(k.id, img, k.K, k.T, ANCHOR_ORDER + i,
                                                 _anchor_depth(am, k),
                                                 k.depth_kind == "sensor" and k.lifts(),
                                                 functools.partial(am.ignore_of, k.id))
                              for i, k in enumerate(extra)
                              for img in [am.image_path(k.id)] if img is not None])
        got = set(self.reg.recheck())
        got |= set(self.reg.retry())
        self.reg_s += time.perf_counter() - t
        return self._place([fr for fr in self.frames if fr.work.index in got])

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
                p.sigma_pos_m or 0.0, p.sigma_rot_deg or 0.0, _has_depth(fr), None))
            # a call of a single anchor: never tighter than its floor (map.md §2 step 8)
            sr = max(sr, p.sigma_rot_floor)
            f = _frame_in(fr, None)
            # the sent camera height as a z measurement of its pose (map.md §2, oms/2.4)
            image = (sp, sr)
            T, sp, sr, ht = am.with_height(f, T, np.zeros((6, 6)), sp, sr)
            # its sigmas calibrated as every image pose's (``mapping.sigmas``; no prior); its
            # displacement (map.md §1): the committed pose against MapAnything's image-only
            # one, 0 unless a standpoint turned it or its height moved it
            pl = Placement(fr.work.name, "registered", None, T, round(sp, 4), round(sr, 3),
                           p.inliers, "rotation" if fr.work.index in turned else p.engine,
                           align_T=p.T,
                           map_residual=(round(float(np.linalg.norm(T[:3, 3] - p.T[:3, 3])), 4)
                                         if ht else 0.0,
                                         round(rot_deg(T[:3, :3].T @ p.T[:3, :3]), 3)),
                           image_sigmas=image if ht else None, height_term=ht,
                           # its call's anchors (a seeded component's floor, ``_seed_floor``)
                           refs=tuple(self.kf_of.get(a, a) for a in p.anchors),
                           # a standpoint or a height moved it off its solve's position
                           solve_m=round(math.hypot(p.solve_m, float(np.linalg.norm(
                               T[:3, 3] - p.T[:3, 3]))), 4))
            # a pose its anchors leave unconstrained in translation counts only its rotation in
            # displacement (map.md §1 "New-frame displacement"); a turned one is rotation-only
            pl.unconstrained = fr.work.index not in turned and am.unconstrained_against(
                f, feats[fr.work.index], p.T[:3, :3], p.T[:3, 3],
                [am.keyframe(r) for r in pl.refs])
            # its anchors' own sigmas composed in (map.md §2 "Reference sigma", oms/2.18)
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
        (``_Frame.second``, once per job): its depth, and on a new camera-only map the camera's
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


def _late(up: Updater, am: AnchoredMap, geo: list[_Frame], ins: list[FrameIn],
          late: list[_Frame], feats: dict[int, Features], placements: dict[int, Placement],
          stored: list[Keyframe], workdir: Path, progress: Callable[[str], None],
          pairs: standpoint.Pairs, job: Job, check: Callable[[], None]) -> tuple[float, float]:
    """The frames without a prior by MapAnything after the others (``_MaRun``), then one match
    graph over both engines (map.md §2: the same fixed point whatever the request order): the
    job's frames with a prior still kept for want of an image pose are placed again against the
    frames MapAnything registered (``AnchoredMap.retry_kept``), and the frames MapAnything left
    unplaced are tested again against those (never inferred again), until neither adds a frame.
    The stored kept keyframes the new frames overlap are re-registered (map.md §2). Returns the
    registration and fusion seconds."""
    run = _MaRun(up, am, late, workdir, pairs, feats, job, check)
    added = run.first()
    new = list(added)
    while added:
        t = time.perf_counter()
        kept = [(f, k) for fr, f in zip(geo, ins, strict=True)
                for pl in [placements[fr.work.index]]
                if pl.status == "kept_at_prior" and pl.keyframe is not None
                for k in [am.keyframe(pl.keyframe)] if k is not None]
        again = am.retry_kept(kept, added)
        placements.update({fr.work.index: again[fr.work.name] for fr in geo
                           if fr.work.name in again})
        confirmed = [k for got in again.values() if got.status == "registered"
                     for k in [am.keyframe(got.keyframe or "")] if k is not None]
        new += confirmed
        run.reg_s += time.perf_counter() - t
        added = run.more(confirmed) if confirmed else []
        new += added
    for fr in late:
        pl = placements[fr.work.index] = run.got[fr.work.index]
        progress(f"{fr.work.name}: {pl.status} ({pl.reason or pl.method})")
    am.reregistered += am.reregister([k for k in stored if not k.usable()], new)
    return run.reg_s, run.fuse_s


def frame_class(fr: _Frame) -> str:
    """A frame's fusion class (``timings.fusion_class``): its prior's trust, its depth kind."""
    return fusion_class(_trusted(fr), _has_depth(fr))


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


def classes(w: UpdateWork) -> dict[str, int]:
    """The request's frames by fusion class (the job's ETA, ``Timings.predict_phases``)."""
    out: dict[str, int] = {}
    for f in w.frames:
        c = fusion_class(f.trust in ("metric", "drifting"), f.depth is not None)
        out[c] = out.get(c, 0) + 1
    return out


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


def _frame_in(fr: _Frame, mono: Future[Mono] | None) -> FrameIn:
    f = fr.work
    assert fr.rgb is not None and fr.measures is not None
    prior = f.prior if f.trust in ("metric", "drifting") else None
    height, sigma = (f.height_m, f.height_sigma_m) if f.height_m is not None else (
        fr.cam.height_above_floor_m, fr.cam.height_sigma_m)
    return FrameIn(f.name, f.camera_id, fr.rgb, fr.cam.canonical(), prior, fr.depth_m, fr.ignore,
                   height, sigma, fr.measures.features, None if mono is None else _waiter(mono, fr.ignore),
                   check_close=fr.deferred, unconfirmed=fr.unconfirmed, body=f.body)


def _depth_kind(am: AnchoredMap | None, pl: Placement) -> str:
    """The depth kind (``sensor``, ``mono``, ``none``) of a placed frame's keyframe."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return "none" if k is None else k.depth_kind


def _anchor_depth(am: AnchoredMap, k: Keyframe) -> Callable[[], Any]:
    """A stored keyframe's depth as MapAnything's anchor (``register_ma.Stored``): none for one
    the floor check did not judge, whose depth lifts no later frame (P30d)."""
    if not k.lifts():
        return lambda: None
    return functools.partial(am.depth_of, k.id)


def _unjudged(am: AnchoredMap | None, pl: Placement) -> dict[str, bool]:
    """A version row's ``DEPTH_UNUSED`` entry (``store.depth_unused``): a keyframe the floor
    check did not judge, whose depth gives locate no keypoint points (api.md §6, P30d)."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return depth_unused(k is not None and not k.lifts())


def _own_scale_sigma(am: AnchoredMap | None, pl: Placement) -> float | None:
    """The sigma of a placed frame's keyframe's own depth scale (``Keyframe.own_scale_sigma``),
    None without one."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return None if k is None else k.own_scale_sigma


def _contributes(am: AnchoredMap | None, pl: Placement) -> bool:
    """Whether a placed frame's keyframe carries content (``Keyframe.contributes``)."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return k is not None and k.contributes()


def _height_off(am: AnchoredMap | None, pl: Placement) -> bool:
    """Whether the height gate left a placed frame's keyframe out of content (map.md §2)."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return k is not None and not k.height_ok


def _height_sigma(am: AnchoredMap | None, pl: Placement) -> float | None:
    """The camera height sigma a placed frame's keyframe carries (its own, else its
    camera's), or None."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return None if k is None else k.height_sigma_m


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


def _input(fr: _Frame, pl: Placement | None, am: AnchoredMap | None = None) -> dict[str, Any]:
    """The ``InputStatus`` of a frame: rejected by the checks (``pl`` None) or as placed; a
    monocular keyframe's own depth scale from the floor check (``depth_scale``, map.md §2)."""
    if pl is None:  # rejected by the checks
        row = input_row(fr.work.name, "rejected", fr.reason, 0, None, None, None, None,
                        fr.scene_m, fr.duplicate_of)
        link = body_link(fr, None, am)
        if link is not None:
            row["body_link"] = link
        return row
    res = pl.prior_residual if fr.work.trust in ("metric", "drifting") else None
    k = None if am is None or pl.keyframe is None \
        or pl.status not in ("registered", "provisional") else am.keyframe(pl.keyframe)
    # a registered or provisional monocular frame the floor check did not judge (map.md §2,
    # api.md §4 ``detail``, oms/2.5)
    detail = "floor_not_judged" if k is not None and k.floor_unjudged else pl.detail
    row = input_row(fr.work.name, pl.status, pl.reason, pl.inliers, pl.T, pl.sigma_pos_m,
                    pl.sigma_rot_deg, res, pl.scene_m, pl.duplicate_of, detail,
                    _depth_scale(am, pl), sent_residual(pl.T, fr.work.prior, fr.work.trust),
                    pl.inlier_floor_share)
    got = stereo_scale(k)
    if got is not None:
        row["stereo_scale"] = got
    if pl.status in ("registered", "provisional"):
        row["group_seed"] = group_seed(am, pl)
    if pl.reason == "depth_inconsistent":  # oms/2.16 (map.md §4 "Resolution")
        row["depth_inconsistent_with"] = list(pl.depth_with)
    link = body_link(fr, pl, am)
    if link is not None:
        row["body_link"] = link
    return row


def group_seed(am: AnchoredMap | None, pl: Placement) -> str | None:
    """The name of the frame at whose prior alone a registered frame's group stands (api.md §4
    ``group_seed``, oms/2.26; map.md §2 match graph, step 2): None when images tie the frame to
    the map's origin. A seed dropped as a duplicate leaves the group's first frame to name it."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    if am is None or k is None or k.seed is None:
        return None
    return (am.keyframe(k.seed) or next(m for m in am.keyframes if m.seed == k.seed)).name


def job_bodies(frames: list[_Frame]) -> dict[str, Any]:
    """The body records of a job's frames by name (map.md §1 "Body links": a frame the checks
    rejected still composes paths within its job), a repeated name's first."""
    out: dict[str, Any] = {}
    for fr in frames:
        if fr.work.body is not None and fr.reason != "duplicate":
            out.setdefault(fr.work.name, fr.work.body)
    return out


def link_map(up: Updater, w: UpdateWork, frames: list[_Frame], prev: dict[str, Any] | None
             ) -> AnchoredMap:
    """The map that the body links of a job whose frames the checks all rejected are reported
    against (``body_link``, api.md §4: from the request and the stored body records alone, as
    the dry run reports them): the stored mapper map's keyframes, read and never written, and
    the job's body records."""
    src = up.store.mapper_dir(w.map)
    am = AnchoredMap.load(src) if prev is not None and src.exists() else AnchoredMap(src)
    am.job_bodies = job_bodies(frames)
    am.set_bodies([])
    return am


def body_link(fr: _Frame, pl: Placement | None, am: AnchoredMap | None) -> dict[str, Any] | None:
    """A frame's ``body_link`` (api.md §4, oms/2.15): its placement's when the mapper placed it,
    else (a frame the checks rejected) its link before matching (``AnchoredMap.link_report``:
    reason ``no_match`` once the link is usable); without a prior-first map ``engine``; None
    without ``body.motion``."""
    b = fr.work.body
    if b is None or b.motion is None:
        return None
    if pl is not None and pl.link is not None:
        return dict(pl.link)
    assert am is not None  # ``link_map`` when no frame reached the engine
    got = am.link_report(b)[0]
    assert got is not None
    return got


def stereo_scale(k: Keyframe | None) -> dict[str, Any] | None:
    """A keyframe's ``stereo_scale`` (api.md §4, oms/2.14): its own monocular depth scale by
    motion stereo (map.md §1 "Keyframe depth scale"), its relative sigma, the neighbours it was
    measured against and whether it decided the floor check (``Keyframe.stereo_judged``); None
    without a measurement."""
    if k is None or k.stereo_scale is None or k.stereo_sigma is None:
        return None
    # oms/2.15 ``link_neighbours``: the pairs whose baseline was a body link path (empty
    # when none was)
    return {"scale": round(k.stereo_scale, 5), "sigma_rel": round(k.stereo_sigma, 5),
            "neighbours": list(k.stereo_pairs or []), "judged": k.stereo_judged,
            "link_neighbours": list(k.stereo_links or [])}


def sent_residual(T: Any, prior: dict[str, Any] | None, trust: str | None
                  ) -> tuple[float, float] | None:
    """A frame's pose ``T`` against its prior as sent (api.md §4 ``prior_residual_sent_*``,
    oms/2.13), before any drift estimate placed it; None without a pose or a prior."""
    if T is None or prior is None or trust not in ("metric", "drifting"):
        return None
    return pose_residual(np.asarray(T, np.float64), np.asarray(prior["T_map_cam"], np.float64))


def _depth_scale(am: AnchoredMap | None, pl: Placement) -> float | None:
    """A placed frame's own depth scale (``Keyframe.depth_scale``), None without one."""
    k = None if am is None or pl.keyframe is None or pl.status == "rejected" \
        else am.keyframe(pl.keyframe)
    return None if k is None else k.depth_scale


def _floor_off(am: AnchoredMap | None, pl: Placement) -> bool:
    """Whether the floor check left a placed frame's keyframe out of content (map.md §2): it
    excluded it, or did not judge it (a monocular frame beyond the scale bound, P29b; only the
    first is listed in ``floor_inconsistent``, ``AnchoredMap.floor_inconsistent``)."""
    k = None if am is None or pl.keyframe is None else am.keyframe(pl.keyframe)
    return k is not None and k.floor_withheld()


def input_row(name: str, status: str, reason: str | None, inliers: int, T: Any,
              sigma_pos_m: float | None, sigma_rot_deg: float | None,
              residual: tuple[float, float] | None, scene_m: float | None,
              duplicate_of: str | None = None, detail: str | None = None,
              depth_scale: float | None = None, sent: tuple[float, float] | None = None,
              floor_share: float | None = None) -> dict[str, Any]:
    """An ``InputStatus`` (api.md §4): pose and sigmas null when rejected, the prior residuals
    null without a prior, with reason ``too_close`` the distance limit and the frame's median
    scene depth, with reason ``duplicate`` the frame it duplicates, and ``detail``: why the
    images did not confirm a kept frame, only on a ``kept_at_prior`` frame (on one kept for a
    failed check only ``conflict_unsupported``, since P30c); ``floor_not_judged`` (oms/2.5) only on a ``registered`` or ``provisional``
    frame."""
    kept = status != "rejected"
    row = {"name": name, "status": status, "reason": reason, "inliers": inliers,
           "T_map_cam": np.asarray(T).round(6).tolist() if kept and T is not None else None,
           "sigma_pos_m": sigma_pos_m if kept else None,
           "sigma_rot_deg": sigma_rot_deg if kept else None,
           "prior_residual_m": None if residual is None else round(residual[0], 4),
           "prior_residual_deg": None if residual is None else round(residual[1], 3),
           # oms/2.13: against the prior as sent, and the image pose's floor share
           "prior_residual_sent_m": None if sent is None or not kept else round(sent[0], 4),
           "prior_residual_sent_deg": None if sent is None or not kept else round(sent[1], 3),
           # every status with an image pose's points fit, a rejected one's too (api.md §4)
           "inlier_floor_share": floor_share,
           "detail": detail if (status == "kept_at_prior") != (detail == "floor_not_judged")
           and status != "rejected" else None}
    if reason == "too_close":
        row["min_distance_m"] = TOO_CLOSE_M
        row["scene_distance_m"] = round(scene_m if scene_m is not None else 0.0, 3)
    if reason == "duplicate":
        row["duplicate_of"] = duplicate_of or name
    if depth_scale is not None and kept:  # the floor check's own scale (map.md §2, oms/2.4)
        row["depth_scale"] = round(depth_scale, 5)
    return row


def job_drift_correction(am: AnchoredMap | None, frames: list[_Frame]) -> dict[str, Any] | None:
    """``quality.drift_correction`` (map.md §4, oms/2.5) of a job's (or a dry run's) frames
    with a ``drifting`` prior, through the estimate they were placed with (``am``'s
    ``drift_moves``; the identity without a map); None without such a frame."""
    priors = [fr.work.prior for fr in frames
              if fr.work.trust == "drifting" and fr.work.prior is not None]
    if not priors:
        return None
    moved, odo = am.drift_moves(priors) if am is not None else ([(0.0, 0.0)] * len(priors), 1.0)
    return drift_correction(moved, odo, None if am is None else am.drift_rule(),
                            None if am is None else am.reanchored)


def prior_frames_rejected(frames: list[_Frame], status: dict[int, str]) -> bool:
    """Whether every prior-carrying frame of a map's first update is rejected (map.md §1):
    ``status`` holds each frame's status by index (absent: rejected by the checks)."""
    trusted = [fr for fr in frames if fr.work.trust in ("metric", "drifting")]
    return bool(trusted) and all(status.get(fr.work.index, "rejected") == "rejected"
                                 for fr in trusted)


def job_priors(frames: Sequence[_Frame]) -> list[dict[str, Any]]:
    """Every frame's prior, one the input checks rejected included: the epochs a job's priors
    name (map.md §1 "Odometry epochs"), in a job as in its
    dry run."""
    return [fr.work.prior for fr in frames if _trusted(fr) and fr.work.prior is not None]


def run_anchored(up: Updater, job: Job, w: UpdateWork, frames: list[_Frame],
                 prev: dict[str, Any] | None, workdir: Path,
                 changed: Callable[[], None] = lambda: None) -> None:
    tm = job.timings_s
    todo = [fr for fr in frames if fr.reason is None and fr.path is not None]
    placements: dict[int, Placement] = {}
    am: AnchoredMap | None = None
    stored: list[Keyframe] = []
    k_prev: float | None = None
    mapper = workdir / "anchored"
    om: ObjectMap | None = None
    n_objects = 0
    pairs = standpoint.Pairs()  # the two-view fits of this update (standpoints, the hard limit)
    rotations_bad = False
    rotation_pairs: list[dict[str, Any]] = []  # the rotation check's pairs (map.md §4)
    depths_bad = False
    depth_rows: list[dict[str, Any]] = []  # the depth-consistency limit's pairs (oms/2.6)
    level: dict[str, Any] | None = None  # ``quality.prior_gravity`` (oms/2.24)
    scale_ratios: list[float] = []  # the frames' H / h_f (``quality.scale_check``, oms/2.8)
    # the map's label vocabulary with this update's labels (map.md §5): every detection of the
    # job prompts with it and the defaults
    from oh_my_slam.service.update import map_labels

    labels = map_labels(prev, w.labels)
    if todo:
        t = time.perf_counter()
        if prev is not None and up.store.mapper_dir(w.map).exists():
            clone_tree(up.store.mapper_dir(w.map), mapper)
            am = AnchoredMap.load(mapper)
            k_prev = am.scale.k
            stored = list(am.keyframes)
        else:
            mapper.mkdir(parents=True, exist_ok=True)
            # a new mapper map numbers its objects and surfaces past every id the map gave
            # (a revert to a version without a stored mapper map: map.md §2 Revert)
            up.store.seed_ids(w.map, mapper)
            am = AnchoredMap(mapper)
        am.begin_job()
        am.job_bodies = job_bodies(frames)  # every frame's body record (oms/2.15)
        am.job_priors = job_priors(frames)
        am.stop = job.cancelling  # a cancel ends its fusion within one keyframe (map.md §3)
        # whichever engine registers a frame, the cloud takes the request's order (map.md §3)
        am.job_order = {fr.work.name: fr.work.index for fr in todo}
        # the stored-to-stored pairs' fits are kept with the map (map.md §1, P27)
        pairs.cache = am.pair_cache
        tm["clone"] = round(time.perf_counter() - t, 3)
        pool = ThreadPoolExecutor(INFERENCE_IN_FLIGHT)
        # a camera-only map's origin frame (its first registered) also gives gravity, its up; so
        # do the frames that tell whether a new map's priors are level (map.md §1)
        origin = None
        if prev is None:  # in canonical name order (map.md §1, §2)
            origin = min([fr for fr in todo if _trusted(fr)] or todo, key=_canonical)
        camera_only_origin = origin is not None and not _trusted(origin)
        # the engine order (map.md §2 step 8): frames with depth images go to the geometric
        # engine first, as a dry run registers them; monocular frames without a prior go to
        # MapAnything after the others (a new camera-only map's origin is the prior-first
        # engine's), and so do the frames without a prior the geometric engine leaves unplaced
        ma = multiview_none()
        late = [fr for fr in todo if not _trusted(fr) and fr is not origin
                and not _has_depth(fr)] if ma else []
        geo = [fr for fr in todo if all(fr is not x for x in late)]
        # MapAnything may take some of them: the job's static content is measured over all
        spill = ma and any(not _trusted(fr) for fr in geo)
        ins = []
        told = prior_level.sample(todo, prev)
        monos: dict[int, Future[Mono]] = {}
        for fr in geo:
            up_too = fr is origin or any(fr is x for x in told)
            if not _has_depth(fr) or up_too:
                assert fr.path is not None
                monos[fr.work.index] = pool.submit(up.backend.infer, fr.path, fr.cam.canonical(),
                                                   up_too, fr.ignore)
            # (a depth image's frame but the origin registers without its monocular depth)
            ins.append(_frame_in(fr, monos.get(fr.work.index)
                                 if not _has_depth(fr) or fr is origin else None))
        # the job's static image content, over every frame whichever engine registers it
        late_ins = [_frame_in(fr, None) for fr in late]
        shared = bool(late) or spill  # else the engine measures it (``AnchoredMap.update``)
        late_feats = dict(zip([fr.work.index for fr in late], job_features(ins + late_ins)[len(ins):],
                              strict=True)) if shared else {}
        # the detections queue behind the monocular depth registration waits for
        dets = {fr.work.index: pool.submit(up.backend.detect, fr.path,
                                           detection_grid(fr.cam.canonical()), labels)
                for fr in todo if fr.path is not None}
        done = [0]

        def progress(msg: str) -> None:
            done[0] += 1
            job.progress = round(0.1 + 0.8 * min(1.0, done[0] / len(todo)), 3)
            changed()

        # a frame without a prior registered by the prior-first engine joins a standpoint
        am.standpoint = functools.partial(standpoint.join_standpoint, am, pairs)
        if not any(_trusted(fr) for fr in frames):  # the rotation limit applies (map.md §4)
            am.rotation_plan = functools.partial(standpoint.rotation_plan, am, pairs)
        try:
            # the job as it starts: a second registration starts again from it (map.md §2
            # match graph: a pose duplicate that served the job, a cross-engine drift fit)
            if not ins:  # MapAnything's frames only: no ``update`` reads the job's epochs
                am._new_epoch([])
            start = am.job_start()
            geo0, ins0, late0, late_feats0 = list(geo), list(ins), list(late), dict(late_feats)
            reg_s = fuse_s = late_r = 0.0
            spilled: list[_Frame] = []
            while True:
                # the job stays open until both engines registered (``AnchoredMap.end_job``:
                # the pose-duplicate pass over all of them, then the fusion)
                pls = am.update(ins, progress, static=not shared, hold=True) if ins else []
                reg_s += am.timings.get("register", 0.0)
                fuse_s += am.timings.get("fuse", 0.0)
                # a new camera-only map whose origin was rejected: the next frame in canonical
                # order is offered as the origin (map.md §1: the first *registered* frame)
                while camera_only_origin and late and not am.confirmed():
                    origin = min(late, key=_canonical)
                    late.remove(origin)
                    geo.append(origin)
                    assert origin.path is not None
                    fin = _frame_in(origin, pool.submit(up.backend.infer, origin.path,
                                                        origin.cam.canonical(), True, origin.ignore))
                    fin.feats = late_feats.pop(origin.work.index)
                    ins.append(fin)
                    pls += am.update([fin], progress, static=False, hold=True)
                    reg_s += am.timings.get("register", 0.0)
                    fuse_s += am.timings.get("fuse", 0.0)
                for fr, pl in zip(geo, pls, strict=True):
                    placements[fr.work.index] = pl
                # the frames without a prior it left unplaced: MapAnything's too (map.md §2)
                spilled = []
                for fr, f in zip(geo, ins, strict=True):
                    pl = placements[fr.work.index]
                    if ma and not _trusted(fr) and pl.status == "rejected" \
                            and pl.reason == "no_overlap" and f.feats is not None:
                        spilled.append(fr)
                        late_feats[fr.work.index] = f.feats
                late = [*late, *spilled]
                geo_s = reg_s - late_r
                fused = {"geo": fuse_s, "late": 0.0}  # each engine's fusion seconds
                if late:  # their scene distance is MapAnything's depth (``register_ma``)
                    r, fu = _late(up, am, geo, ins, late, late_feats, placements, stored,
                                  workdir, progress, pairs, job, changed)
                    late_r += r
                    reg_s, fuse_s = reg_s + r, fuse_s + fu
                    fused["late"] = fu
                job_pls = [placements[fr.work.index] for fr in todo
                           if fr.work.index in placements]
                if not am.plan_drift_rerun(ins, [placements[fr.work.index] for fr in geo]) \
                        and not am.plan_rerun(job_pls) and not am.plan_depth_rerun(job_pls) \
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
            # the drift takes the frames the cross-engine retries confirmed too
            am.close_job(ins, [placements[fr.work.index] for fr in geo])
            dups, end_s = am.end_job([placements[fr.work.index] for fr in todo
                                      if fr.work.index in placements], prev is None)
            for fr in todo:
                if fr.work.name in dups:
                    placements[fr.work.index] = dups[fr.work.name]
            fuse_s += end_s
            fused["geo"] += end_s
            if not any(_trusted(fr) for fr in frames):
                # an update without priors: committed relative rotations against the images'
                # (map.md §4 rotation_inconsistent; registered frames only)
                t = time.perf_counter()
                rotations_bad, rotation_pairs = standpoint.rotation_check(
                    am, list(placements.values()), pairs)
                reg_s += time.perf_counter() - t
            # every update with sensor depth, with or without priors: the committed views
            # against each other's depth images (map.md §4 depth_inconsistent, P30)
            t = time.perf_counter()
            depths_bad, depth_rows = standpoint.depth_consistency(am, list(placements.values()))
            tm["depth_consistency"] = round(time.perf_counter() - t, 3)
            reg_s += tm["depth_consistency"]
            t = time.perf_counter()
            version = (prev["version"] + 1) if prev else 1
            again = []  # the re-registered keyframes' objects: their stored image's detections
            for e in am.reregistered:  # confirmed from their stored image: it exists
                if e.get("objects"):  # the too-close exception: its detections are in already
                    continue
                kf, path = am.keyframe(e["keyframe"]), am.image_path(e["keyframe"])
                assert kf is not None and path is not None
                again.append((kf, pool.submit(up.backend.detect, path, detection_grid(kf.K),
                                              labels)))
            if am.keyframes:  # else no origin: every frame with a prior was rejected
                om, n_objects = fuse_objects(am, [(placements[fr.work.index], fr.ignore,
                                                   fr.path, dets[fr.work.index]) for fr in todo],
                                             version, functools.partial(
                                                 up.backend.look_closer, labels=labels), again,
                                             functools.partial(standpoint.turned, am, pairs), labels)
            tm["objects"] = round(time.perf_counter() - t, 3)
            level = prior_level.measure(told, lambda fr: monos[fr.work.index].result())
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        t = time.perf_counter()
        scale_ratios = am.floor_ratios()  # before ``save`` forgets the job's keyframes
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
    # api.md §4 (oms/2.4): the seconds measuring stored-to-stored pairs (part of register)
    tm["stored_pairs"] = round(pairs.stored_s, 3)
    # registration is complete: the job's next checkpoint is its last, once it has its quality
    # report (map.md §4), so a pending cancel ends it there; no checkpoint here to skip
    job.progress = 0.95
    t = time.perf_counter()
    # no frame reached the mapper: the links of the frames the checks rejected are still
    # reported against the stored body records (``link_map``)
    links = am if am is not None or not any(
        fr.work.body is not None and fr.work.body.motion is not None for fr in frames) \
        else link_map(up, w, frames, prev)
    job.inputs = [_input(fr, placements.get(fr.work.index), links) for fr in frames]
    kept = [(fr, placements[fr.work.index]) for fr in todo
            if placements[fr.work.index].status != "rejected"]
    version = (prev["version"] + 1) if prev else 1
    # the stored frames at the poses this version would commit (their keyframes'), and how far
    # each moved from the previous version: the gauge shift and ``previous_residuals``
    by_id = {k.id: k for k in am.keyframes} if am is not None else {}
    again_ids = {e["keyframe"] for e in am.reregistered} if am is not None else set()
    # re-placed under a changed prior scale (map.md §1, oms/2.18): in ``replaced`` only
    moved_ids = {e["keyframe"] for e in am.replaced} if am is not None else set()
    rows, shifts = [], []
    for r in prev["frames"] if prev else []:
        k = by_id.get(r.get("internal") or "")
        if k is not None and k.id in again_ids:
            # confirmed by this job's images (map.md §2): registered now; the movement of its
            # confirmation is in ``reregistered`` only, not in the gauge shift or the residuals
            # (it counts normally from now on, free-by-rule cells included: map.md §2, P30b)
            rows.append({**{x: v for x, v in r.items() if x not in (NO_STAND, DEPTH_UNUSED)},
                         **depth_unused(not k.lifts()), **own_scale_sigma(k.own_scale_sigma),
                         "T_map_cam": k.T.tolist(), "sigma_pos_m": k.sigma_pos_m,
                         "sigma_rot_deg": k.sigma_rot_deg, "pose_state": "fused",
                         "inliers": k.inliers, "method": k.method,
                         # its gate and floor check at its confirmed pose (map.md §2)
                         "height_inconsistent": not k.height_ok,
                         "floor_inconsistent": k.floor_withheld()})
            continue
        row = r if k is None else {**r, "T_map_cam": k.T.tolist()}
        if k is not None and k.suspect is not None and "depth_suspect" not in row:
            # marked suspect by this job's depth consistency (map.md §4, oms/2.16): part of
            # the version it commits
            row = {**row, "depth_suspect": {"version": version, **k.suspect}}
        # (a re-placed keyframe's movement is in ``replaced`` only)
        shifts += [] if k is not None and k.id in moved_ids else [
            pose_residual(np.asarray(row["T_map_cam"]), np.asarray(r["T_map_cam"]))]
        rows.append(row)
    for fr, pl in kept:
        assert pl.T is not None
        p = fr.work.prior
        rows.append({"name": fr.work.name, "camera_id": fr.work.camera_id,
                     "internal": pl.keyframe, "T_map_cam": pl.T.tolist(),
                     "sigma_pos_m": pl.sigma_pos_m, "sigma_rot_deg": pl.sigma_rot_deg,
                     "pose_state": "fused" if pl.status == "registered" else "kept_at_prior",
                     "added_version": version, "sha256": fr.sha, "inliers": pl.inliers,
                     "method": pl.method, "depth_kind": _depth_kind(am, pl),
                     "prior": p if p is not None and p["trust"] == "metric" else None,
                     # the too-close exception (api.md §4): a kept frame whose in-range depth
                     # feeds occupancy and heights (``derived``)
                     "content": _contributes(am, pl),
                     # the height gate (map.md §2): a reference, but no content
                     "height_inconsistent": _height_off(am, pl),
                     # the floor check (map.md §2, oms/2.4): likewise
                     "floor_inconsistent": _floor_off(am, pl),
                     # its camera height sigma (locate's height_sigma, api.md §6)
                     "height_sigma_m": _height_sigma(am, pl),
                     # kept at a prior its image pose contradicts: not even free-by-rule cells
                     # (map.md §2, §6, P30b/P30c)
                     **no_stand(pl.status == "kept_at_prior"
                                and pl.detail == "conflict_unsupported"),
                     # not judged by the floor check: its depth lifts no locate (P30d)
                     **_unjudged(am, pl),
                     # its own depth scale's sigma: locate's reference scale (oms/2.12)
                     **own_scale_sigma(_own_scale_sigma(am, pl))})
    prior_res = [pose_residual(np.asarray(r["T_map_cam"]), np.asarray(r["prior"]["T_map_cam"]))
                 for r in rows if r.get("prior")]
    source, sigma = am.scale_summary() if am is not None else ("monocular",
                                                                    MONOCULAR_SIGMA_REL)
    ratio = None
    if prev is not None:
        # the monocular keyframes' depth follows k; positions and depth images do not move. A
        # later job that changes no scale reports 1, one rejected before any frame reached the
        # engine included (map.md §4)
        mono = am is not None and any(k.depth_kind == "mono" for k in am.keyframes)
        ratio = round(am.scale.k / k_prev, 5) if am is not None and mono and k_prev else 1.0
    # registered inputs whose pose sigma exceeds the threshold (map.md §4)
    registered = [pl for _, pl in kept if pl.status == "registered"]
    low = sum((pl.sigma_pos_m or 0.0) > LOW_CONFIDENCE_SIGMA_M for pl in registered)
    gauge = None
    if prev is not None:
        gauge = {"translation_m": round(float(np.median([m for m, _ in shifts])), 4)
                 if shifts else 0.0,
                 "rotation_deg": round(float(np.median([d for _, d in shifts])), 3)
                 if shifts else 0.0, "scale_ratio": 1.0}
    # the new frames against their image-only poses (map.md §1, ``max_displacement_*``)
    moved = displacements([pl for _, pl in kept])
    q: dict[str, Any] = {
        "scale_ratio_vs_prev": ratio,
        "gauge_shift": gauge,
        **displacement_quality(moved),
        "prior_disagreement_deg": 0.0 if am is None else am.prior_disagreement_deg,
        "reregistered": [] if am is None else reregistered(am.reregistered),
        "prior_scale": prior_scale(None if am is None else am.pscale),
        "replaced": [] if am is None else replaced(am.replaced),
        "height_inconsistent": [] if am is None else list(am.height_inconsistent),
        "floor_inconsistent": [] if am is None else list(am.floor_inconsistent),
        "rotation_pairs": rotation_pairs,
        "depth_pairs": depth_rows,
        "suspect_keyframes": [] if am is None else standpoint.suspect_keyframes(am),
        "drift_correction": job_drift_correction(
            am if am is not None or prev is None or not up.store.mapper_dir(w.map).exists()
            else AnchoredMap.load(up.store.mapper_dir(w.map)), frames),
        "prior_residuals": residual_stats(prior_res),
        "previous_residuals": residual_stats(shifts) if prev else None,
        "rejected_share": round(1.0 - len(kept) / len(frames), 4),
        "low_confidence_share": round(low / len(registered), 4) if registered else 0.0,
        "rebuilt": False,
        "prior_gravity_deg": None if level is None else level["angle_deg"],
        "prior_gravity": level,
        "scale_check": scale_check(scale_ratios),
    }
    status = {i: pl.status for i, pl in placements.items()}
    job.quality = gate(q, bool(kept), w.accept_if,
                       prev is None and prior_frames_rejected(frames, status), rotations_bad,
                       depths_bad, prior_level.refuses(level))
    if am is not None:
        job.scale_source, job.scale_sigma_rel = source, round(sigma, 5)
    job.checkpoint(commit=True)  # a cancel requested from here on changes nothing
    if not job.quality["accepted"]:
        job.state, job.progress = "rejected", 1.0
        return
    assert am is not None and om is not None
    floor, floor_sigma, pts = om.floor_z, om.floor_sigma, am.bounds()
    record = {"kind": "update", "engine": "anchored", "job_id": job.id,
              "sim3": Sim3().to_dict(), "scale_source": source,
              "scale_sigma_rel": round(sigma, 5),
              # the map's monocular depth scale k (raw model depth to map metres): frame
              # analysis bounds a frame's own sent-height scale by it (api.md §7)
              "mono_depth_scale": round(float(am.scale.k), 6),
              "frames": rows, "objects": n_objects,
              "floor_z_m": None if floor is None else round(floor, 4),
              "floor_sigma_m": round(floor_sigma, 4), "pose_states": POSE_STATES,
              "bounds_m": {"min": pts.min(0).round(4).tolist(),
                           "max": pts.max(0).round(4).tolist()},
              "points": len(am.cloud.keys), "labels": labels, "prior_gravity": level}
    job.result_version = up.store.commit(w.map, record, mapper,
                                         {"objects.json": om.records()}, w.cameras, w.masks)
    job.state, job.progress = "committed", 1.0
    tm["commit"] = round(time.perf_counter() - t, 3)
