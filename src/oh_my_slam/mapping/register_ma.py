"""MapAnything registration of an anchored map's camera-only frames (prior ``none``; README
"Camera-only frames"), applied to the frames the prior-first engine hands it.

``OH_MY_SLAM_NONE_ENGINE`` picks the engine of an anchored map's frames without a prior:
``mapanything`` (this module) or ``geometric`` (``mapping.anchored``, as frames with priors).
Frames with priors always take the prior-first engine first; the frames without one come after,
against the map those placed (``service.prior_first``).

The new frames are registered in request order, in chunks. One multi-view call
(``Backend.geometry_views``) per chunk runs over:

* a bounded set of stored *anchor* keyframes (``MAX_ANCHORS``): the most similar to the chunk by
  thumbnail among the ``RECENT_POOL`` most recent, the most recent first on ties, with their
  stored map-frame poses as pose inputs (the first view of the call, MapAnything's reference);
* the chunk's frames with their intrinsics, unposed.

A call whose anchors' centres (nearly) coincide, for frames without depth images — a camera
turning in place — runs without pose inputs (``unposed``): pose inputs that close leave
MapAnything's translation normalisation degenerate and its depths inconsistent.

Each call's output is brought into the map frame by a rigid fit on its anchors (their stored
poses) and one scale: the frames' depth images when they have some, else the anchors' stored
depth (the map's own depth scale: its camera heights, ``mapping.anchored.ScaleState``, never
MapAnything's metres), else MapAnything's metres.

A frame is **registered** at MapAnything's map-frame pose when its depth (its depth image, else
MapAnything's, scaled) agrees with the map there: at least ``MIN_OVERLAP`` of its points land on a
reference view's depth and ``MIN_AGREEMENT`` of those agree within ``DEPTH_TOL``
(``mapping.anchored.agreement``) (``CALL_DEPTH_TOL``
between MapAnything's own depths of one call). The references are the anchors and the frames this
update already registered. A frame no reference confirms is rejected ``no_overlap`` (in updates
``few_features`` is only the checks' verdict, api.md §4). Each placement carries the frame's
median scene depth (``Placement.scene_m``): the caller applies the distance limit. MapAnything
gives no image feature inliers, so ``inliers`` (agreeing depth points) never counts toward its
300-inlier exemption (api.md §4: depth never overrides ``too_close``).

**An external engine** (``Joint``; README "External multi-view engines") takes MapAnything's place
where one is selected. It sees up to ``max_views`` views at once, unposed, in
capture order: at most ``overlap`` anchors that share the most verified image matches with the
chunk (``Registration._linked``; none does: those that together resemble it best), then the new
frames. More frames than fit go in further calls, which overlap through their anchors, the frames
registered before among them: each call's similarity onto the map is the fit above, and the same
checks decide. Out of memory halves the new frames of a call; an engine that is missing, fails or
does not fit ``MIN_JOINT_NEW`` new frames hands the frames left to MapAnything
(``notes["fallback"]``, a warning in the service's log and ``Placement.engine``)."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.images import on_grid
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchor
from oh_my_slam.mapping.anchor import Anchor, Sim3
from oh_my_slam.mapping.anchored import MIN_AGREEING, agreement, backproject, depth_confirmed
from oh_my_slam.mapping.anchored import DepthRef as Ref

Array = NDArray[np.float64]

log = logging.getLogger(__name__)

MAPANYTHING, GEOMETRIC = "mapanything", "geometric"
ENGINES = (MAPANYTHING, GEOMETRIC)  # and the external ones (``core.multiview_engines``)
MAX_VIEWS = 8  # views per MapAnything call (anchors + new): 18 GB beside the other models
MAX_ANCHORS = 4
MIN_JOINT_NEW = 4  # an external engine's smallest call after halving (as one of MapAnything's)
MIN_ANCHORS = 2  # an out-of-memory retry keeps at least this many
RECENT_POOL = 60  # anchors among the most recent registered keyframes
POSED_BASELINE_M = 0.30  # anchors closer than this leave a call without depth images unposed
DEPTH_TOL = 0.10  # relative depth agreement against depth images
CALL_DEPTH_TOL = 0.15  # between MapAnything's depths of one call (0.76 / 0.88 at 10 / 20 %)
MIN_DEPTH_M = 0.05
SIGMA_POS_FLOOR_M = 0.01
SIGMA_ROT_FLOOR_DEG = 0.1
MIN_SCALE_SIGMA_REL = 0.005
FEW_FEATURES = 150


@dataclass(frozen=True)
class SigmaFloors:
    """The least pose noise an engine's placements report before calibration (map.md §2 step 8):
    of a posed call, of an unposed one, and of a call with a single anchor, which has no anchor
    residual to estimate its rotation noise from."""

    pos_m: float = 0.05
    pos_rel: float = 0.03  # of the frame's median depth
    rot_deg: float = 1.5
    unposed_pos_rel: float = 0.10  # positions drift in a turn
    unposed_rot_deg: float = 5.0  # up to 15 deg at a turn of 120 deg
    # README "Camera-only frames": the largest rotation error such calls committed on the
    # client's wheeled turns, 17.7 deg, within 3 sigma (P20)
    single_anchor_rot_deg: float = 6.0


# MapAnything's, conservative for the external engines too: a tighter set needs an engine's errors
# against ground truth on real *and* rendered captures (README "External multi-view engines")
CONSERVATIVE = SigmaFloors()
FLOORS: dict[str, SigmaFloors] = {MAPANYTHING: CONSERVATIVE}


def floors(engine: str) -> SigmaFloors:
    return FLOORS.get(engine, CONSERVATIVE)


@dataclass
class MvView:
    """One view of a multi-view call (the backend's ``geometry_views``): its pose (4x4
    camera-to-world in the call's frame), its z-depth (0 = none) and the 3x3 intrinsics of the
    depth's grid."""

    pose: NDArray[np.float64]
    depth: NDArray[np.float32]
    K: NDArray[np.float64]
    fx_px: float | None = None  # the engine's own focal length in pixels of the image, if any


def out_of_memory(exc: BaseException) -> bool:
    """Whether a multi-view call failed for want of device memory: the service's typed error
    ``out_of_memory`` (its ``code``)."""
    return getattr(exc, "code", None) == "out_of_memory"


Multiview = Callable[[list[Path], list[Intrinsics], list[Array | None]], list[MvView]]


class JointFailedError(RuntimeError):
    """An external engine gave no answer (``Joint.views``): MapAnything takes the frames."""


@dataclass(frozen=True)
class Joint:
    """An external engine (``core.multiview_engines``): ``views(images, Ks)`` gives every view's
    pose and depth in one world and one scale of its own, the depth on a grid with our ``Ks``."""

    name: str
    max_views: int
    overlap: int
    views: Callable[[list[Path], list[Intrinsics]], list[MvView]]


@dataclass
class Stored:
    """A keyframe of the current version, as an anchor and a reference."""

    name: str
    image: Path
    K: Intrinsics  # of the image
    T: Array  # T_map_cam
    order: int  # its position in the map (later = more recent)
    depth: Callable[[], NDArray[np.float32] | None] = lambda: None  # metric, on its grid
    sensor: bool = False  # its depth is a depth image (the depth confirmation's references)
    # its ignored pixels (any grid of the image), None: none; MapAnything's depth there and its
    # thumbnail's pixels count for nothing (map.md §2 "Ignored pixels")
    ignore: Callable[[], NDArray[np.bool_] | None] = lambda: None


@dataclass
class New:
    """A frame to register (canonical pinhole)."""

    index: int
    image: Path
    K: Intrinsics
    depth: NDArray[np.float32] | None = None  # metric, on the image's pixels
    features: int = FEW_FEATURES
    # its ignored pixels (the union of its camera's and its own mask, on the image's pixels):
    # MapAnything's depth there counts for nothing, neither scale, agreement nor fusion (map.md
    # §2 "Ignored pixels")
    ignore: NDArray[np.bool_] | None = None


def _without_ignored(out: list[MvView], ignores: list[NDArray[np.bool_] | None]
                     ) -> list[MvView]:
    """A call's views (anchors, then new frames) with their ignored pixels (``ignores``, one
    per view, any grid of its image) holding no depth: MapAnything saw the unaltered images."""
    views = list(out)
    for i, ign in enumerate(ignores):
        v = views[i]
        m = on_grid(ign, v.depth.shape)
        if m is not None:
            views[i] = MvView(v.pose, np.where(m, 0.0, v.depth).astype(np.float32), v.K)
    return views


@dataclass
class Placement:
    status: str  # registered / rejected
    reason: str | None = None
    T: Array | None = None
    sigma_pos_m: float | None = None
    sigma_rot_deg: float | None = None
    inliers: int = 0  # agreeing depth points
    depth: NDArray[np.float32] | None = None  # metric depth for fusion, on the grid of ``K_depth``
    K_depth: Array | None = None  # 3x3
    scene_m: float | None = None  # the frame's median scene depth (the distance limit)
    # the keys of the anchors its call's alignment rests on (a stored keyframe's name, or
    # ``new<index>`` for a frame of this update)
    anchors: tuple[str, ...] = ()
    engine: str = MAPANYTHING  # the engine that gave its pose
    solve_m: float = 0.0  # its call's position residual on its anchors (RMS, no floor)

    @property
    def sigma_rot_floor(self) -> float:
        """The rotation sigma it reports at least (``SigmaFloors.single_anchor_rot_deg`` for a
        call of a single anchor), whatever pass refines it (a standpoint's rotation sigma)."""
        return floors(self.engine).single_anchor_rot_deg if len(self.anchors) == 1 else 0.0


@dataclass
class Result:
    placements: dict[int, Placement]
    calls: int = 0
    views: int = 0
    notes: dict[str, Any] = field(default_factory=dict)


# -- geometry ------------------------------------------------------------------------------------


def resized_K(K: Intrinsics, shape: tuple[int, ...]) -> Array:
    """The 3x3 intrinsics of ``K``'s image resampled to ``shape`` (rows, cols)."""
    sx, sy = shape[1] / K.width, shape[0] / K.height
    return np.array([[K.fx * sx, 0.0, K.cx * sx], [0.0, K.fy * sy, K.cy * sy], [0.0, 0.0, 1.0]])


def robust_ratio(ratios: list[float], floor_rel: float = 0.0) -> tuple[float, float]:
    """The median of ``ratios`` and its relative sigma (MAD of the logs over sqrt(n), combined
    with ``floor_rel``)."""
    r = np.log(np.array(ratios))
    mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    sigma = math.sqrt(mad ** 2 + floor_rel ** 2) / math.sqrt(len(r))
    return float(np.exp(np.median(r))), max(sigma, MIN_SCALE_SIGMA_REL)


def depth_ratio(target: NDArray[np.float32], depth: NDArray[np.float32]) -> float | None:
    """The median ratio of ``target`` to ``depth`` (same image, any grids) where both have one."""
    t = cv2.resize(target, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
    ok = (t > MIN_DEPTH_M) & (depth > MIN_DEPTH_M) & np.isfinite(t) & np.isfinite(depth)
    if int(ok.sum()) < 100:
        return None
    return float(np.median(t[ok] / depth[ok]))


def baseline(poses: list[Array]) -> float:
    """The largest distance between two of the poses' centres (0 with fewer than two)."""
    if len(poses) < 2:
        return 0.0
    C = np.array([np.asarray(T)[:3, 3] for T in poses])
    return float(np.max(np.linalg.norm(C[:, None] - C[None], axis=2)))


def median_depth(d: NDArray[np.float32]) -> float | None:
    v = d[np.isfinite(d) & (d > 0)]
    return float(np.median(v)) if v.size else None


def _thumb(path: Path, ignore: NDArray[np.bool_] | None = None) -> NDArray[np.float32] | None:
    """A view's normalised 32 x 24 thumbnail, its ignored pixels (``ignore``, any grid of the
    image) taking no part: each cell the mean of its other pixels, 0 (the mean) without any."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    m = on_grid(ignore, img.shape)
    keep = np.ones(img.shape, np.float32) if m is None else (~m).astype(np.float32)
    num = cv2.resize(img.astype(np.float32) * keep, (32, 24), interpolation=cv2.INTER_AREA)
    den = cv2.resize(keep, (32, 24), interpolation=cv2.INTER_AREA)
    has = den > 1e-6
    t = num / np.maximum(den, 1e-6)
    t = np.where(has, t - float(t[has].mean()) if has.any() else 0.0, 0.0)
    n = float(np.linalg.norm(t))
    out: NDArray[np.float32] = (t / n if n > 1e-6 else t).astype(np.float32)
    return out


def confirms(f: New, T: Array, depth: NDArray[np.float32], Kd: Array, images: list[Ref],
             ambiguous: Callable[[Ref, Array], bool] | None = None) -> bool:
    """The depth confirmation of a candidate pose (map.md §2 step 2, every engine;
    ``anchored.depth_confirmed``) of a frame carrying a depth image, against the reference
    carrying one (``images``) that sees most of its points agree (at least ``MIN_AGREEING``
    seen); True for a monocular frame or with no such reference seeing it. A reference whose
    pair with the frame is ambiguous for the pose (``ambiguous(reference, T_frame_reference)``:
    two distinct hypotheses both pass the confirmation, map.md §1 "Symmetric scenes", or the
    pair's fit is a translational twin of the pose that the parallax picks or cannot separate
    from it, "Translational twins") places it in neither pose: the next such reference must
    confirm it, and with none left the pose is no placement (as
    ``AnchoredMap.depth_confirms``). A pose a reference rejects is no placement."""
    if f.depth is None:
        return True
    pts = backproject(depth, Kd)
    seen: list[tuple[int, int, Ref]] = []
    for k, r in enumerate(images):
        a = agreement(pts, T, [r], DEPTH_TOL)
        if a.agree + a.conflict >= MIN_AGREEING:
            seen.append((-a.agree, k, r))
    for _, _, r in sorted(seen, key=lambda e: (e[0], e[1])):
        if not depth_confirmed(Ref(T, depth, Kd), r, DEPTH_TOL):
            return False
        # (only a pose the depth confirms asks whether another one would pass too)
        if ambiguous is None or not ambiguous(r, np.linalg.inv(T) @ r.T):
            return True
    return not seen


# -- the registration ----------------------------------------------------------------------------


@dataclass
class _Posed:
    """A view placed by this update or stored: a candidate anchor and reference."""

    key: str
    image: Path
    K: Intrinsics
    T: Array
    order: int
    depth: Callable[[], tuple[NDArray[np.float32], Array] | None]  # metric depth, grid's K
    sensor: bool = False  # that depth is a depth image
    ignore: Callable[[], NDArray[np.bool_] | None] = lambda: None  # its ignored pixels
    _cache: list[tuple[NDArray[np.float32], Array] | None] = field(default_factory=list)

    def ref(self) -> Ref | None:
        if not self._cache:
            self._cache.append(self.depth())
        d = self._cache[0]
        return None if d is None else Ref(self.T, d[0], d[1], self.key)


def _stored_depth(s: Stored) -> Callable[[], tuple[NDArray[np.float32], Array] | None]:
    def load() -> tuple[NDArray[np.float32], Array] | None:
        d = s.depth()
        return None if d is None else (d, resized_K(s.K, d.shape))
    return load


Ambiguous = Callable[[New, str, Array], bool]
# the verified image matches (epipolar inliers, 0: too few) of pairs of views, each view by its key
# (``_Posed.key``, ``new<index>`` for a frame of this update)
Links = Callable[[list[tuple[str, str]]], list[int]]


class Registration:
    """The camera-only frames ``new`` against the map's keyframes ``stored`` (at least one).
    ``ambiguous(frame, key, T_frame_reference)``: whether the pair of a new frame and the view
    of a reference (``_Posed.key``: a stored keyframe's ``Stored.name``, ``new<index>`` for a
    frame of this update) keeps that reference from placing the frame at the candidate pose
    (map.md §1 "Symmetric scenes", "Translational twins", the registration gate's rule:
    ``confirms``); None: no pair does. ``links``: the views' verified image matches, which choose
    a joint call's anchors; None: their thumbnails do."""

    def __init__(self, multiview: Multiview, new: list[New], stored: list[Stored],
                 ambiguous: Ambiguous | None = None, joint: Joint | None = None,
                 links: Links | None = None) -> None:
        self.views_of = multiview
        self.joint = joint  # None: MapAnything
        self.ambiguous = ambiguous
        self.links = links
        self.new = new
        self.pool: list[_Posed] = [
            _Posed(s.name, s.image, s.K, s.T, s.order, _stored_depth(s), s.sensor, s.ignore)
            for s in stored]
        self.placements: dict[int, Placement] = {}
        self.scenes: dict[int, float | None] = {}  # each new frame's median scene depth
        self.calls = 0
        self.views = 0
        self.max_new = MAX_VIEWS - MAX_ANCHORS if joint is None else joint.max_views - 1
        self.max_anchors = MAX_ANCHORS
        self.unposed = False  # the last call ran without pose inputs
        self.notes: dict[str, Any] = {"calls": []}
        self._thumbs: dict[str, NDArray[np.float32] | None] = {}
        # the frames no reference confirmed yet, with their call's output (``recheck``): each
        # frame is inferred once per job
        self.waiting: dict[int, tuple[New, Array, tuple[float, float, float], NDArray[np.float32],
                                      Array, tuple[str, ...]]] = {}
        self.engine_of: dict[int, str] = {}  # the engine of each new frame's last call
        self.order = {f.index: k for k, f in enumerate(new)}
        # the pool's size when each frame was inferred (``retry``: again only once it grew)
        self.pool_at: dict[int, int] = {}

    @property
    def engine(self) -> str:
        """The engine of the calls now."""
        return MAPANYTHING if self.joint is None else self.joint.name

    def _thumb(self, key: str, path: Path, ignore: Callable[[], NDArray[np.bool_] | None]
               ) -> NDArray[np.float32] | None:
        if key not in self._thumbs:
            self._thumbs[key] = _thumb(path, ignore())
        return self._thumbs[key]

    def anchors(self, chunk: list[New]) -> list[_Posed]:
        """The pool views most similar to the chunk by thumbnail among the most recent, the
        most recent first on ties; a joint call's by their image matches (``_linked``)."""
        recent = sorted(self.pool, key=lambda v: -v.order)[:RECENT_POOL]
        if self.joint is not None:
            linked = self._linked(recent, chunk, self.joint.overlap)
            if linked:
                return linked
        thumbs = [self._thumb(f"new{f.index}", f.image, lambda f=f: f.ignore) for f in chunk]

        def sim(v: _Posed) -> float:
            t = self._thumb(v.key, v.image, v.ignore)
            vals = [float((t * c).sum()) for c in thumbs if c is not None and t is not None]
            return max(vals) if vals else 0.0

        if self.joint is not None:
            return self._spread(recent, thumbs, self.joint.overlap)
        return sorted(recent, key=lambda v: (-sim(v), -v.order))[:self.max_anchors]

    def _linked(self, recent: list[_Posed], chunk: list[New], n: int) -> list[_Posed]:
        """The ``n`` views (at most) of ``recent`` with the most verified image matches with a
        joint call's new frames, in map order; empty without any. Taken one by one for the most
        they add to the sum over the new frames of the square root of their matches with the views
        taken: several views where the chunk continues the map, and views along it where it
        meets the map again. Once no view adds any, the rest match the views taken, so a call
        that one view joins to the map still has a baseline to be scaled on. A view that shares
        no content with the others is placed by the engine off by metres, and the similarity onto
        the map with it (README "Windows")."""
        if self.links is None:
            return []
        out: list[_Posed] = []
        left = list(recent)
        for keys in ([f"new{f.index}" for f in chunk], None):
            to = keys if keys is not None else [v.key for v in out]
            S = np.array(self.links([(v.key, k) for v in left for k in to]), np.float64
                         ).reshape(len(left), len(to))
            have = np.zeros(len(to))
            while left and len(out) < n:
                gain = (np.sqrt(have + S) - np.sqrt(have)).sum(axis=1)
                i = int(np.argmax(gain))  # the most recent on ties
                if gain[i] <= 0:
                    break
                have = have + S[i]
                S = np.delete(S, i, axis=0)
                out.append(left.pop(i))
            if not out or not left or len(out) >= n:
                break
        return sorted(out, key=lambda v: v.order)

    def _spread(self, recent: list[_Posed], thumbs: list[NDArray[np.float32] | None], n: int
                ) -> list[_Posed]:
        """The ``n`` views (at most) of ``recent`` that together resemble a joint call's new
        frames best, taken one by one for the most similarity they add over all of them (a long
        chunk needs anchors along it, not ``n`` views like one of its frames), in map order."""
        new = [c for c in thumbs if c is not None]
        S = np.array([[0.0 if t is None else float((t * c).sum()) for c in new]
                      for v in recent for t in [self._thumb(v.key, v.image, v.ignore)]])
        best = np.full(len(new), -1.0)
        left = list(range(len(recent)))
        out: list[_Posed] = []
        while left and len(out) < n:
            gain = [float(np.maximum(S[i] - best, 0.0).sum()) for i in left]
            i = left.pop(int(np.argmax(gain)))  # the most recent on ties
            best = np.maximum(best, S[i])
            out.append(recent[i])
        return sorted(out, key=lambda v: v.order)

    def _call(self, anchors: list[_Posed], chunk: list[New]) -> list[MvView]:
        images = [a.image for a in anchors] + [f.image for f in chunk]
        Ks = [a.K for a in anchors] + [f.K for f in chunk]
        if self.joint is not None:
            self.unposed = True
            out = self.joint.views(images, Ks)
            self.calls += 1
            self.views += len(images)
            return out
        poses: list[Array | None] = [a.T for a in anchors] + [None] * len(chunk)
        self.unposed = all(f.depth is None for f in chunk) \
            and baseline([a.T for a in anchors]) < POSED_BASELINE_M
        if self.unposed:
            poses = [None] * len(poses)
        self.calls += 1
        self.views += len(images)
        return self.views_of(images, Ks, poses)

    def _scale(self, anchors: list[_Posed], chunk: list[New], out: list[MvView]
               ) -> tuple[float, str]:
        """The call's scale (map metres per MapAnything unit) and its source: the frames' depth
        images, else the anchors' stored depth, else MapAnything's metres."""
        na = len(anchors)
        ratios = [r for i, f in enumerate(chunk) if f.depth is not None
                  for r in [depth_ratio(f.depth, out[na + i].depth)] if r]
        if ratios:
            return robust_ratio(ratios, 0.01)[0], "depth"
        stored = [r for i, a in enumerate(anchors) for ref in [a.ref()] if ref is not None
                  for r in [depth_ratio(ref.depth, out[i].depth)] if r]
        if stored:
            return robust_ratio(stored, 0.01)[0], "map"
        return 1.0, "mapanything"

    def _align(self, anchors: list[_Posed], chunk: list[New], out: list[MvView]
               ) -> tuple[Sim3, str, tuple[float, float, float]]:
        """The call's similarity onto the map, its scale source, and MapAnything's pose sigmas
        (position m, rotation deg) from the anchors' residuals, with their position residual
        itself (0 with a single anchor, which the call then agrees with)."""
        refs = [Anchor(a.key, "previous", out[i].pose, a.T) for i, a in enumerate(anchors)]
        s, src = self._scale(anchors, chunk, out)
        S = anchor.fit(refs, scale=s).sim
        res = [anchor.residual(S, a) for a in refs]
        rp = float(np.sqrt(np.mean([r[0] ** 2 for r in res])))
        rr = float(np.sqrt(np.mean([r[1] ** 2 for r in res])))
        least = floors(self.engine)
        floor_r = least.unposed_rot_deg if self.unposed else least.rot_deg
        if len(anchors) == 1:  # no residual to estimate from (map.md §2 step 8)
            floor_r = max(floor_r, least.single_anchor_rot_deg)
        return S, src, (max(rp, least.pos_m), max(rr, floor_r), rp)

    def _place_chunk(self, chunk: list[New], out: list[MvView], anchors: list[_Posed], S: Sim3,
                     ma_sigma: tuple[float, float, float]) -> None:
        """Place the call's new frames. A frame with a depth image is checked against the
        anchors' stored depth; one without, against the anchors' depth from the same call (one
        network pass predicts consistent depths), each at its map-frame pose."""
        na = len(anchors)
        keys = tuple(a.key for a in anchors)
        sensor = [r for a in anchors for r in [a.ref()] if r is not None]
        images = [r for a in anchors if a.sensor for r in [a.ref()] if r is not None]
        call = [Ref(a.T, (out[i].depth * S.s).astype(np.float32), out[i].K)
                for i, a in enumerate(anchors)]
        cand: dict[int, tuple[New, Array, tuple[float, float, float], NDArray[np.float32], Array,
                              NDArray[np.float32], Array]] = {}
        for i, f in enumerate(chunk):
            v = out[na + i]
            T = S.pose(v.pose)
            ma_depth = (v.depth * S.s).astype(np.float32)
            depth, Kd = (f.depth, resized_K(f.K, f.depth.shape)) if f.depth is not None \
                else (ma_depth, v.K)
            med = median_depth(depth)
            self.scenes[f.index] = med
            least = floors(self.engine)
            rel = least.unposed_pos_rel if self.unposed else least.pos_rel
            sig = (max(ma_sigma[0], rel * (med or 0.0)), *ma_sigma[1:])
            cand[f.index] = (f, T, sig, depth, Kd, ma_depth, v.K)
        changed = True
        while changed and cand:
            changed = False
            for idx in list(cand):
                f, T, sig, depth, Kd, ma_depth, Kma = cand[idx]
                refs = sensor if f.depth is not None else call
                tol = DEPTH_TOL if f.depth is not None else CALL_DEPTH_TOL
                a = agreement(backproject(depth, Kd), T, refs, tol)
                if not a.confirmed or not confirms(f, T, depth, Kd, images, self._gate(f)):
                    continue
                self._register(f, T, sig, depth, Kd, a.agree, keys)
                sensor.append(Ref(T, depth, Kd, f"new{f.index}"))
                if f.depth is not None:
                    images.append(Ref(T, depth, Kd, f"new{f.index}"))
                call.append(Ref(T, ma_depth, Kma))
                del cand[idx]
                changed = True
        for idx, (f, T, sig, depth, Kd, _ma, _K) in cand.items():
            # few_features is only the checks' verdict (api.md §4)
            self.placements[idx] = Placement("rejected", "no_overlap",
                                             scene_m=self.scenes.get(idx))
            self.waiting[idx] = (f, T, sig, depth, Kd, keys)

    def _gate(self, f: New) -> Callable[[Ref, Array], bool] | None:
        """The registration gate's ambiguous pairs of frame ``f`` (``confirms``), by the
        reference's key and the candidate's relative pose."""
        amb = self.ambiguous
        return None if amb is None else (lambda r, T: amb(f, r.key, T))

    def _register(self, f: New, T: Array, sig: tuple[float, float, float],
                  depth: NDArray[np.float32], Kd: Array, inliers: int, anchors: tuple[str, ...] = ()) -> None:
        self.placements[f.index] = Placement(
            "registered", None, T, round(max(sig[0], SIGMA_POS_FLOOR_M), 4),
            round(max(sig[1], SIGMA_ROT_FLOOR_DEG), 3), inliers, depth, Kd,
            self.scenes.get(f.index), anchors, self.engine_of[f.index], sig[2])
        got = (depth, Kd)
        self.pool.append(_Posed(f"new{f.index}", f.image, f.K, T, 10 ** 9 + f.index,
                                lambda: got, f.depth is not None, lambda: f.ignore))

    def add_anchors(self, stored: list[Stored]) -> None:
        """Views another engine registered during the job, joining the pool: anchors of later
        calls (``retry``: a frame is inferred again once the pool grew since its call) and
        references of ``recheck``."""
        self.pool += [_Posed(s.name, s.image, s.K, s.T, s.order, _stored_depth(s), s.sensor, s.ignore)
                      for s in stored]

    def recheck(self, extra: list[Ref] | None = None) -> list[int]:
        """The frames no reference confirmed (``waiting``) tested again, without inferring them
        again (their call's pose and depth), against every view registered since — this
        update's and ``extra`` (other engines' new keyframes) — in the order of ``new``, until
        none is added (map.md §2: the order of the frames does not matter). Returns the indices
        registered."""
        out: list[int] = []
        changed = True
        while changed:
            changed = False
            refs = [r for v in self.pool for r in [v.ref()] if r is not None] + list(extra or [])
            images = [r for v in self.pool if v.sensor for r in [v.ref()] if r is not None]
            for idx in sorted(self.waiting, key=lambda i: self.order[i]):
                f, T, sig, depth, Kd, keys = self.waiting[idx]
                tol = DEPTH_TOL if f.depth is not None else CALL_DEPTH_TOL
                a = agreement(backproject(depth, Kd), T, refs, tol)
                if not a.confirmed or not confirms(f, T, depth, Kd, images, self._gate(f)):
                    continue
                del self.waiting[idx]
                self._register(f, T, sig, depth, Kd, a.agree, keys)
                out.append(idx)
                changed = True
                break  # the references grew
        return out

    def run(self) -> Result:
        self._infer(list(self.new))
        return Result(self.placements, self.calls, self.views, self.notes)

    def retry(self) -> list[int]:
        """The frames still unconfirmed after ``recheck`` inferred again with the anchors the
        pool offers now, each only when it grew since its last call (frames registered since:
        a turn the first call's anchors did not see), then ``recheck``, until no frame is left
        to infer. Returns the indices registered."""
        out: list[int] = []
        while True:
            todo = [f for f in self.new if f.index in self.waiting
                    and self.pool_at.get(f.index, 0) < len(self.pool)]
            if not todo:
                return out
            for f in todo:
                del self.waiting[f.index]
            self._infer(todo)
            out += [f.index for f in todo if self.placements[f.index].status == "registered"]
            out += self.recheck()

    def _fall_back(self, why: str) -> None:
        """MapAnything for the rest of the job: the external engine gave no answer."""
        assert self.joint is not None
        log.warning("%s failed (%s): MapAnything registers the frames left", self.joint.name, why)
        self.notes["fallback"] = {"engine": self.joint.name, "error": why}
        self.joint, self.max_new = None, MAX_VIEWS - MAX_ANCHORS

    def _joint_failed(self, exc: Exception, new: int) -> bool:
        """Whether a failed call of ``new`` frames is sent again: an external engine's, with half
        the frames when it ran out of memory, else to MapAnything."""
        if self.joint is None:
            return False
        if out_of_memory(exc) and new >= 2 * MIN_JOINT_NEW:
            self.max_new = new // 2
        elif out_of_memory(exc) or isinstance(exc, JointFailedError):
            self._fall_back(str(exc))
        else:
            return False
        return True

    def _infer(self, todo: list[New]) -> None:
        """The engine over ``todo`` in calls of ``max_new`` frames (an external engine's as many
        as fit beside the anchors the pool offers) with their anchors."""
        while todo:
            room = self.max_new if self.joint is None else min(
                self.max_new, self.joint.max_views - min(self.joint.overlap, len(self.pool)))
            chunk = todo[:room]
            anchors = self.anchors(chunk)
            try:
                out = self._call(anchors, chunk)
            except Exception as exc:
                if self._joint_failed(exc, len(chunk)):
                    continue
                if not out_of_memory(exc) or (len(chunk) == 1
                                                   and self.max_anchors <= MIN_ANCHORS):
                    raise
                if len(chunk) > 1:
                    self.max_new = max(1, len(chunk) // 2)
                else:
                    self.max_anchors = MIN_ANCHORS
                continue
            for f in chunk:
                self.pool_at[f.index] = len(self.pool)
                self.engine_of[f.index] = self.engine
            out = _without_ignored(out, [a.ignore() for a in anchors] + [f.ignore for f in chunk])
            S, src, ma_sigma = self._align(anchors, chunk, out)
            self._place_chunk(chunk, out, anchors, S, ma_sigma)
            self.notes["calls"].append({"anchors": len(anchors), "new": len(chunk),
                                        "scale": round(S.s, 5), "scale_source": src,
                                        "unposed": self.unposed,
                                        "engine": self.engine_of[chunk[0].index]})
            todo = todo[len(chunk):]
