"""Locate with uncertainty (api.md §6, O5): one frame's pose in a map version, its sigmas from the
fit, and the rival hypothesis that makes it ambiguous.

The map side is a ``Index`` of keyframes: their SIFT keypoints and descriptors (``extract``), the
map-frame point of every keypoint that has a stored depth (``keyframe_points``), their poses and
sigmas. A frame is matched to the keyframes (all of them up to ``MATCH_ALL``; else the
``TOP_K`` with most nearest-neighbour votes, plus those near its prior), ratio test
``RATIO``. Then:

* **2-D/3-D fit.** Its keypoints matched to keyframe points give a RANSAC PnP
  (``PX_THRESHOLD`` px at 640 px of width) refined on the inliers. Its covariance is the
  Gauss-Newton one, ``s^2 (J^T J)^-1`` over the inliers' reprojection residuals (``s`` their RMS,
  at least ``MIN_PX_SIGMA``), for the rotation and the camera centre; ``sigma_pos_m`` and
  ``sigma_rot_deg`` are the square roots of their traces (the 3-D RMS), calibrated from the
  images alone (api.md §6 "Locate sigmas": ``mapping.sigmas.calibrated`` with trust class
  ``none``, the noise floor of depth keyframes or not; the prior never changes them). Combined
  with the matched keyframes' own map sigmas only when ``sigmas.locate_map_sigma`` is on
  (``OH_MY_SLAM_LOCATE_MAP_SIGMA``, off by default).
* **Turn fit.** Without enough of those, a frame whose matched keyframes were taken from one spot
  (centres within ``ONE_SPOT_REL`` of their depth, or ``ONE_SPOT_M``) is placed at their centre with
  the rotation that turns its rays onto theirs (``locate.turn_ransac``). Its sigmas take the
  weak-consensus minimum below ``LOW_RATIO`` too, as a point fit's.
* **Reference scale** (api.md §6, oms/2.12; ``reference_scale``). A pose resting on points
  lifted from stored depth (``Keyframe.lifted``: not triangulated, nor rescaled to triangulated
  points) holds that depth's scale error: its position sigma is hypot(σ_rel, s × d), s the mean
  over its inliers of their keyframe's depth scale sigma (``Keyframe.scale_sigma_rel``; 0 for a
  triangulated point), d the median distance from the located camera to its inlier points.
* **Hypotheses.** The pose fit, a second fit without its inliers, a fit on each of the
  ``RIVAL_KEYFRAMES`` keyframes with most correspondences alone, one on each of the
  ``RIVAL_PLACES`` places the matched keyframes were taken from (``places``), one on each of the
  ``RIVAL_GROUPS`` groups of reference keyframes (``reference_groups``: taken together and looking
  alike), each on its own correspondences, so that one biased group meets the others (api.md §6,
  oms/2.12), and one on the keyframes near the prior; a degenerate solve (``plausible``) is none.
  A hypothesis's support is its inliers over the best hypothesis's; it is supported at
  ``SUPPORT_MIN`` (``choose``).
* **The reported pose.** With a prior, the supported hypothesis nearest it (``sigmas.distance``)
  among those within the combined bound ``K_SIGMA`` × sqrt(σ_prior² + σ_hypothesis²), position
  and rotation separately, σ_hypothesis each hypothesis's own calibrated sigma
  (``sigmas.conflicts``); none there is ``prior_conflict``. Without a prior, the
  best-supported, preferring those at the camera's expected height. Its sigmas are its own fit's
  only, never the spread of its rivals.
* **Floor points** (api.md §6, oms/2.13; ``floor_points``). With a map floor (``Index.floor``),
  a correspondence whose map point lies within the floor band of it is a floor point: the
  hypotheses also hold a fit on the off-floor correspondences alone (tried too when the pooled
  solve on every correspondence fails, then the first hypothesis), and only one with
  ``MIN_INLIERS`` off-floor inliers (``standing``) can be reported; a floor-dominated one stays
  a rival. None standing is no pose (``no_overlap``).
* **Query depth** (api.md §6, oms/2.17; ``depth_verdicts``). A frame that sends a depth image
  (``Query.depth``) has each hypothesis tested against the sensor depth of its references
  (``Keyframe.sensor``) with registration's depth confirmation (map.md §1 "Depth agreement",
  ``anchored.depth_counts``): the reference carrying a depth image that holds most of the
  hypothesis's inliers (at least ``MIN_INLIERS``) decides, as in the registration gate; a pair
  that neither passes nor fails (fewer than ``MIN_AGREEING`` points measured either way) hands
  the decision to the next one; a confirmed one whose agreement falls short of the best confirmed
  one's by more than ``DEPTH_AGREEMENT_MARGIN`` is refused too. A refused hypothesis is no
  hypothesis: neither reported nor a
  rival, nor the support's base; when every hypothesis is refused the frame is
  ``depth_inconsistent``. Monocular references test nothing.
* **Rivals.** Every other supported hypothesis farther than ``RIVAL_POS_M`` or ``RIVAL_ROT_DEG``
  from the reported pose, whatever else its inliers explain, strongest first (``rivals_of``);
  ``ambiguity`` is the first (api.md §6)."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.constants import (
    DEPTH_POINT_SIGMA_REL,
    FLOOR_BAND_MIN_M,
    FLOOR_BAND_SIGMAS,
    REGISTRATION_MIN,
)
from oh_my_slam.mapping import sigmas
from oh_my_slam.mapping.anchor import DEFAULT_SIGMA_POS_M, DEFAULT_SIGMA_ROT_DEG
from oh_my_slam.mapping.anchored import (
    DEPTH_CONFIRM_AGREEMENT,
    MIN_AGREEING,
    SENSOR_DEPTH_TOL,
    DepthCounts,
    DepthRef,
    depth_counts,
)

Array = NDArray[np.float64]

MAX_FEATURES = 2000
WORK_SIDE = 1024  # features on the image scaled to at most this side
SIFT_CONTRAST = 0.01  # a quarter of OpenCV's default: simulated and indoor robot frames are low
FEATURES_TAG = "c01"  # in the derived feature cache's keys: features of these parameters
RATIO = 0.8
MATCH_ALL = 24
TOP_K = 12
VOTE_DIST = 230.0  # SIFT L2 distance of a nearest neighbour that votes
PRIOR_RADIUS_M = 1.0
PRIOR_KEYFRAMES = 6
MIN_PAIR_MATCHES = 8
MIN_INLIERS = REGISTRATION_MIN
PX_THRESHOLD = 4.0
RANSAC_ITERATIONS = 2000
MIN_PX_SIGMA = 0.3
ONE_SPOT_REL = 0.02
ONE_SPOT_M = 0.05
TURN_MIN_SHARE = 0.25
# a rotation from rays alone (``turn_ransac``): two-match rounds, inliers within this angle
TURN_INLIER_DEG = 0.5
TURN_RANSAC_ROUNDS = 500
RIVAL_KEYFRAMES = 6
RIVAL_PLACES = 4
PLACE_M = 1.5  # keyframes within this of a place's best-matched keyframe belong to it
RIVAL_POS_M = 0.10  # a rival lies farther than this from the reported pose...
RIVAL_ROT_DEG = 5.0  # ... or is turned more than this (api.md §6)
SUPPORT_MIN = 0.25  # a hypothesis is supported at this share of the best one's inliers
HEIGHT_SLACK_M = 0.05  # a pose agrees with the camera's height within 3 sigma plus this
LOW_RATIO = sigmas.LOW_RATIO  # an inlier ratio below this floors the sigmas at (README "Locate")
K_SIGMA = 3.0
DEFAULT_HEIGHT_SIGMA_M = 0.02
EDGE_REL = 0.04
DEPTH_SIGMA_REL = 0.05  # a keyframe point's depth, relative (README "Locate")
PIXEL_SIGMA = 1.0  # a keypoint's pixel noise at 640 px
HUBER_SIGMAS = 2.0
REFINE_ITERATIONS = 8
BEHIND_SIGMAS = 1e3
# reference groups (api.md §6 "Ambiguity", oms/2.12): the matched keyframes taken within GROUP_M of
# a group's first keyframe and looking within GROUP_DEG of it are one group of references; each
# group with GROUP_MIN_POINTS correspondences or more, at most RIVAL_GROUPS of them, is solved on its
# own correspondences
GROUP_M = 0.5
GROUP_DEG = 30.0
GROUP_MIN_POINTS = 2 * MIN_INLIERS
RIVAL_GROUPS = 4
SENSOR_SIDE = 160  # a keyframe's sensor depth kept for the query depth test (oms/2.17)
# a confirmed hypothesis whose depth agreement is this far below the best confirmed one's is
# refused (oms/2.17, README "Locate": tiled-wall twins 0.90-0.93 against 1.00)
DEPTH_AGREEMENT_MARGIN = 0.05


# ------------------------------------------------------------------------------------------------
# features


def kabsch(a: NDArray[Any], b: NDArray[Any]) -> NDArray[np.float64]:
    """The rotation ``R`` that best turns the unit vectors ``a`` (N, 3) onto ``b``: R a ~ b."""
    U, _, Vt = np.linalg.svd(np.asarray(a, np.float64).T @ np.asarray(b, np.float64))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(Vt.T @ U.T)))])
    return np.asarray(Vt.T @ D @ U.T, np.float64)


def _angles_deg(R: NDArray[Any], a: NDArray[Any], b: NDArray[Any]) -> NDArray[np.float64]:
    return np.degrees(np.arccos(np.clip(np.sum((a @ R.T) * b, axis=1), -1.0, 1.0)))


def turn_ransac(a: NDArray[Any], b: NDArray[Any]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """(rotation, inliers) turning the rays ``a`` onto ``b`` (see ``TURN_INLIER_DEG``): the
    two-match rotation with most inliers (seeded: one input, one result), refitted on them."""
    rng = np.random.default_rng(0)
    best: tuple[int, NDArray[np.float64]] = (-1, np.eye(3))
    for _ in range(TURN_RANSAC_ROUNDS):
        i = rng.choice(len(a), 2, replace=False)
        R = kabsch(a[i], b[i])
        n = int(np.sum(_angles_deg(R, a, b) < TURN_INLIER_DEG))
        if n > best[0]:
            best = (n, R)
    inl = _angles_deg(best[1], a, b) < TURN_INLIER_DEG
    if inl.sum() >= 2:
        R = kabsch(a[inl], b[inl])
        inl = _angles_deg(R, a, b) < TURN_INLIER_DEG
        return R, inl
    return best[1], inl


def work_scale(width: int, height: int) -> float:
    return min(1.0, WORK_SIDE / max(width, height))


def extract(gray: NDArray[np.uint8], mask: NDArray[np.bool_] | None = None
            ) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """SIFT keypoints (pixels of ``gray``) and descriptors, none on ``mask`` pixels, computed on
    the image scaled to ``WORK_SIDE``."""
    import cv2

    h, w = gray.shape
    s = work_scale(w, h)
    img = gray if s >= 1.0 else cv2.resize(gray, (round(w * s), round(h * s)),
                                           interpolation=cv2.INTER_AREA)
    keep = None
    if mask is not None and mask.any():
        keep = (cv2.resize((~mask).astype(np.uint8), (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_NEAREST) * 255)
    sift: Any = cv2.SIFT_create(nfeatures=MAX_FEATURES,  # type: ignore[attr-defined]
                                contrastThreshold=SIFT_CONTRAST)
    kps, desc = sift.detectAndCompute(img, keep)
    if desc is None or not kps:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    uv = (np.array([k.pt for k in kps], np.float32) + 0.5) / s - 0.5
    return uv.astype(np.float32), np.clip(np.round(desc), 0, 255).astype(np.uint8)


def reduced_depth(depth: NDArray[Any]) -> NDArray[np.float32]:
    """A depth image on a grid of at most ``SENSOR_SIDE`` per axis (every s-th pixel, at the
    centre of its s x s block): a keyframe's sensor depth as the locate index keeps it."""
    d = np.asarray(depth)
    h, w = d.shape
    s = max(1, math.ceil(max(h, w) / SENSOR_SIDE))
    return np.ascontiguousarray(d[s // 2:(h // s) * s:s, s // 2:(w // s) * s:s], np.float32)


def keyframe_points(uv: NDArray[Any], K: Array, depth: NDArray[Any] | None, T_map_cam: Array
                    ) -> NDArray[np.float32]:
    """Map-frame points of keypoints ``uv`` (pixels of an image of intrinsics ``K``) from a depth
    grid in metres (z along the optical axis; any size: nearest cell), off depth edges; NaN where
    there is none."""
    from oh_my_slam.core.geometry import depth_edge_mask, unproject_pixels

    out = np.full((len(uv), 3), np.nan, np.float32)
    if depth is None or not len(uv):
        return out
    d = np.asarray(depth, np.float64)
    gh, gw = d.shape
    W, H = 2 * K[0, 2], 2 * K[1, 2]
    col = np.clip(np.floor((uv[:, 0] + 0.5) * gw / W).astype(int), 0, gw - 1)
    row = np.clip(np.floor((uv[:, 1] + 0.5) * gh / H).astype(int), 0, gh - 1)
    ok_grid = np.isfinite(d) & (d > 0)
    ok_grid &= ~depth_edge_mask(np.where(ok_grid, d, 0.0), EDGE_REL)
    z = d[row, col]
    ok = ok_grid[row, col]
    cam = unproject_pixels(uv[:, 0], uv[:, 1], z, K)
    T = np.asarray(T_map_cam, np.float64)
    out[ok] = (cam[ok] @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
    return out


@dataclass
class Keyframe:
    name: str
    T: Array  # 4x4 T_map_cam
    K: Array  # 3x3, of the keypoints' pixels
    uv: NDArray[np.float32]
    desc: NDArray[np.uint8]
    xyz: NDArray[np.float32]  # map frame, NaN without depth
    sigma_pos_m: float = 0.0
    sigma_rot_deg: float = 0.0
    depth: bool = False  # its points come from a depth image (the calibration's data kind)
    height_sigma_m: float | None = None  # the camera height sigma its update frame carried
    # its images confirmed its pose (``pose_state`` not ``kept_at_prior``): only such a
    # reference's ``sigma_pos_m`` counts for ``z_sigma`` (api.md §6 step 3, P17)
    registered: bool = True
    # the relative sigma of its stored depth's scale (api.md §6 "Reference scale", oms/2.12): the
    # map's ``scale_sigma_rel``, or a monocular keyframe's own; 0: none known
    scale_sigma_rel: float = 0.0
    # per keypoint, whether its point is lifted from that depth as it was stored (neither
    # triangulated nor rescaled to triangulated points, ``triangulated``); None: every point
    lifted: NDArray[np.bool_] | None = None
    # its sensor depth image in map metres on a reduced grid (0: none) and that grid's 3x3
    # intrinsics: what a query's depth is tested against (api.md §6 "Query depth", oms/2.17);
    # None for a monocular keyframe, or one whose depth is unused
    sensor: NDArray[np.float32] | None = None
    sensor_K: Array | None = None

    def lifted_mask(self) -> NDArray[np.bool_]:
        """Per keypoint, whether its point is lifted from stored depth (``lifted``)."""
        has = np.isfinite(self.xyz).all(axis=1)
        return has if self.lifted is None else has & np.asarray(self.lifted, bool)

    @property
    def centre(self) -> Array:
        return self.T[:3, 3]

    def view_point(self) -> Array:
        """Where it looks: the mean of its keypoints' points, else 1 m along its optical axis."""
        ok = np.isfinite(self.xyz).all(axis=1)
        if ok.any():
            return np.asarray(self.xyz[ok].mean(axis=0), np.float64)
        return self.centre + self.T[:3, 2]


@dataclass
class Index:
    keyframes: list[Keyframe]
    # the version's map floor (its height and sigma; api.md §6 "Floor points", oms/2.13): its
    # floor points never place a frame alone; None without a map floor
    floor: tuple[float, float] | None = None
    # the relative sigma of the version's measured depth scale that widens a floor point's band
    # (0 for a monocular version, whose scale places no floor)
    floor_scale: float = 0.0
    _flann: Any = None
    _owner: NDArray[np.int64] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def prepare(self) -> None:
        """Build the nearest-neighbour index of every keyframe descriptor (once; locates of
        several requests share it, so it is built and searched under a lock)."""
        import cv2

        with self._lock:
            if self._owner is not None:
                return
            all_d = [k.desc for k in self.keyframes]
            owner = np.concatenate([np.full(len(d), i) for i, d in enumerate(all_d)]) \
                if all_d else np.zeros(0, np.int64)
            if len(owner):
                self._flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
                self._flann.add([np.concatenate(all_d).astype(np.float32)])
                self._flann.train()
            self._owner = owner

    def votes(self, desc: NDArray[np.uint8]) -> NDArray[np.int64]:
        """Per keyframe, how many of ``desc`` have their nearest keyframe descriptor in it
        within ``VOTE_DIST``."""
        n = len(self.keyframes)
        if not len(desc) or not n:
            return np.zeros(n, np.int64)
        self.prepare()
        if self._flann is None:
            return np.zeros(n, np.int64)
        with self._lock:
            m = self._flann.match(desc.astype(np.float32))
        assert self._owner is not None
        idx = np.array([x.trainIdx for x in m if x.distance < VOTE_DIST], np.int64)
        return np.bincount(self._owner[idx], minlength=n) if idx.size else np.zeros(n, np.int64)


# ------------------------------------------------------------------------------------------------
# geometry


def _rot_deg(A: Array, B: Array) -> float:
    c = (float(np.trace(A.T @ B)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pose_distance(A: Array, B: Array) -> tuple[float, float]:
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), _rot_deg(A[:3, :3], B[:3, :3])


def yaw_deg(T: Array) -> float:
    """Heading of a camera: its optical axis in the horizontal plane, CCW from map +x."""
    z = np.asarray(T, np.float64)[:3, 2]
    return math.degrees(math.atan2(z[1], z[0]))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _skew(w: Array) -> Array:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _exp(w: Array) -> Array:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + _skew(w)
    k = _skew(w / th)
    return np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * k @ k


def project(T: Array, K: Array, xyz: NDArray[Any]) -> tuple[Array, Array]:
    """(pixels (N, 2), depth along the optical axis) of map points seen by camera ``T``."""
    cam = (np.asarray(xyz, np.float64) - T[:3, 3]) @ T[:3, :3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = cam[:, :2] / z[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


def inliers_of(T: Array, K: Array, uv: NDArray[Any], xyz: NDArray[Any], px: float
               ) -> NDArray[np.bool_]:
    p, z = project(T, K, xyz)
    with np.errstate(invalid="ignore"):
        return (z > 0) & (np.hypot(*(p - uv).T) <= px)


def covariance(T: Array, K: Array, uv: NDArray[Any], xyz: NDArray[Any]) -> tuple[float, float]:
    """(3-D RMS of the centre in m, of the rotation in deg) of the Gauss-Newton covariance of the
    pose ``T`` fitted to correspondences (its inliers): ``s^2 (J^T J)^-1``, ``s`` the RMS
    reprojection residual (at least ``MIN_PX_SIGMA``)."""
    n = len(uv)
    R0, C0 = T[:3, :3], T[:3, 3]

    def res(p: Array) -> Array:
        Tp = np.eye(4)
        Tp[:3, :3] = _exp(p[:3]) @ R0
        Tp[:3, 3] = C0 + p[3:]
        q, _ = project(Tp, K, xyz)
        return np.asarray((q - uv).ravel(), np.float64)

    r0 = res(np.zeros(6))
    J = np.zeros((2 * n, 6))
    for i, eps in enumerate((1e-6,) * 3 + (1e-5,) * 3):
        e = np.zeros(6)
        e[i] = eps
        J[:, i] = (res(e) - res(-e)) / (2 * eps)
    dof = max(2 * n - 6, 1)
    s2 = max(float(r0 @ r0) / dof, MIN_PX_SIGMA ** 2)
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return math.inf, math.inf
    rot = math.degrees(math.sqrt(max(float(np.trace(cov[:3, :3])), 0.0)))
    pos = math.sqrt(max(float(np.trace(cov[3:, 3:])), 0.0))
    return pos, rot


def pnp(uv: NDArray[Any], xyz: NDArray[Any], K: Array, px: float, seed: int = 0
        ) -> tuple[Array, NDArray[np.bool_]] | None:
    """RANSAC PnP refined on its inliers: (T_map_cam, inliers), None below ``MIN_INLIERS``."""
    import cv2

    if len(uv) < max(MIN_INLIERS, 6):
        return None
    cv2.setRNGSeed(seed)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        np.ascontiguousarray(xyz, np.float64), np.ascontiguousarray(uv, np.float64), K, None,
        iterationsCount=RANSAC_ITERATIONS, reprojectionError=px, confidence=0.999,
        flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < MIN_INLIERS:
        return None
    idx = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(np.ascontiguousarray(xyz[idx], np.float64),
                                      np.ascontiguousarray(uv[idx], np.float64), K, None,
                                      rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ tvec.ravel()
    return T, inliers_of(T, K, uv, xyz, px)


# ------------------------------------------------------------------------------------------------
# a frame


@dataclass
class Query:
    uv: NDArray[np.float32]
    desc: NDArray[np.uint8]
    K: Array
    width: int
    height: int
    prior: Array | None = None  # T_map_cam
    # a prior's sigmas: its own, else its trust's defaults (``anchor.prior_sigmas``)
    prior_sigma_pos_m: float = DEFAULT_SIGMA_POS_M
    prior_sigma_rot_deg: float = DEFAULT_SIGMA_ROT_DEG
    # its ``sigma_tilt_deg`` (map.md §1 "Prior rotation sigma", oms/2.4): pitch and roll by it,
    # yaw by ``prior_sigma_rot_deg``; None: all three by the latter
    prior_sigma_tilt_deg: float | None = None
    camera_z: float | None = None  # expected map z of the camera (floor + height above it)
    # height_sigma (api.md §6, ``z_sigma``): the frame's own when ``camera_z_sigma_given``, else
    # the answer's reference keyframes', else this one (the README default)
    camera_z_sigma: float = DEFAULT_HEIGHT_SIGMA_M
    camera_z_sigma_given: bool = False
    # the map's scale comes from camera heights (api.md §6 "Camera-height scale"): a pose's
    # height disagreement joins its position sigma and ranks it (``height_consistent``)
    height_scale: bool = False
    # its own depth image in metres on its pixels (``K``; 0: no value, ignored pixels have none):
    # every hypothesis is tested against its references' sensor depth (oms/2.17); None: none sent
    depth: NDArray[np.float32] | None = None


@dataclass
class Hypothesis:
    T: Array
    inliers: int
    mask: NDArray[np.bool_]


@dataclass
class Outcome:
    T: Array | None = None
    sigma_pos_m: float | None = None
    sigma_rot_deg: float | None = None
    inlier_ratio: float | None = None
    inliers: int = 0
    ambiguity: dict[str, Any] | None = None
    consistent_with_prior: bool | None = None
    method: str = ""
    reason: str | None = None  # "prior_conflict": no supported hypothesis agrees with the prior
    rivals: list[dict[str, Any]] = field(default_factory=list)  # strongest first
    nearest: int | None = None  # keyframe index most similar by votes (for no_overlap)
    votes: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))
    height_sigma_m: float | None = None  # the height_sigma its height test used (``z_sigma``)
    # the share of its inliers that are floor points (api.md §6, oms/2.13); None without a
    # points fit or a map floor
    floor_share: float | None = None
    # with a query depth (oms/2.17): the distinct hypotheses it refused, and the reported pose's
    # verdict, "confirmed" or "untested" (None: no pose)
    depth_refused: int = 0
    depth_pose: str | None = None

    @property
    def located(self) -> bool:
        return self.T is not None


def _matches(q: Query, kf: Keyframe) -> NDArray[np.int64]:
    """(M, 2) index pairs (query, keyframe) passing the ratio test."""
    import cv2

    if len(q.desc) < 2 or len(kf.desc) < 2:
        return np.zeros((0, 2), np.int64)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = bf.knnMatch(q.desc.astype(np.float32), kf.desc.astype(np.float32), k=2)
    out = [(m.queryIdx, m.trainIdx) for m, n in (p for p in pairs if len(p) == 2)
           if m.distance < RATIO * n.distance]
    return np.array(out, np.int64).reshape(-1, 2)


# Keyframe points from the keyframes' own geometry: each keyframe's keypoints are matched to those of
# its TRIANGULATE_NEIGHBOURS nearest keyframes whose baseline is at least TRIANGULATE_BASELINE_REL of
# its scene depth (optical axes within TRIANGULATE_MAX_ANGLE_DEG), triangulated with the stored poses,
# and kept when both reprojections are within TRIANGULATE_PX (at 640 px) and the rays meet at
# TRIANGULATE_MIN_RAY_DEG or more. Those points agree with the keyframe poses; the depth points of
# the other keypoints are scaled to them (median ratio over at least DEPTH_SCALE_MIN_POINTS).
TRIANGULATE_NEIGHBOURS = 4
TRIANGULATE_BASELINE_REL = 0.05
TRIANGULATE_MAX_ANGLE_DEG = 60.0
TRIANGULATE_PX = 2.0
TRIANGULATE_MIN_RAY_DEG = 2.0
DEPTH_SCALE_MIN_POINTS = 20
TRIANGULATE_SCALE_RANGE = (0.67, 1.5)  # a keyframe's triangulation against its depth
TRIANGULATE_DEPTH_TOL = 0.5  # a point this far (relative) from its depth is dropped
PLAUSIBLE_NEAR_M = 2.0  # a located pose at most this far from every keyframe...
PLAUSIBLE_BOUNDS_M = 1.0  # ... and inside the keyframes' bounds grown by this
PLAUSIBLE_KEYFRAMES = 2  # inliers on this many keyframes, or twice MIN_INLIERS on one


def _depth_of(kf_xyz: NDArray[Any], T: Array) -> Array:
    """Z along the optical axis of map points (NaN where none)."""
    return np.asarray(((np.asarray(kf_xyz, np.float64) - T[:3, 3]) @ T[:3, :3])[:, 2])


def triangulated(kfs: Sequence[Keyframe], pair_matches: Any = None
                 ) -> tuple[list[NDArray[np.float32]], list[NDArray[np.bool_]]]:
    """Each keyframe's keypoint points (see above): triangulated where possible, else its depth
    points scaled to those; and per keypoint whether its point is lifted from the depth as stored
    (``Keyframe.lifted``: not triangulated, and not rescaled to triangulated points).
    ``pair_matches(i, j)`` gives the ratio-test matches of two keyframes (default: computed); a
    cache may stand in for it."""
    import cv2

    n = len(kfs)
    out = [k.xyz.copy() for k in kfs]
    lifted = [np.isfinite(k.xyz).all(axis=1) for k in kfs]
    if n < 2:
        return out, lifted
    C = np.array([k.centre for k in kfs])
    depth = []
    for k in kfs:
        z = _depth_of(k.xyz, k.T)
        z = z[np.isfinite(z) & (z > 0)]
        depth.append(float(np.median(z)) if z.size else 2.0)
    match = pair_matches or (lambda i, j: _pair(kfs[i], kfs[j]))
    for i, a in enumerate(kfs):
        d = np.linalg.norm(C - C[i], axis=1)
        cand = [j for j in np.argsort(d) if j != i and d[j] >= TRIANGULATE_BASELINE_REL * depth[i]
                and float(a.T[:3, 2] @ kfs[j].T[:3, 2]) >= math.cos(
                    math.radians(TRIANGULATE_MAX_ANGLE_DEG))][:TRIANGULATE_NEIGHBOURS]
        pts: list[list[Array]] = [[] for _ in range(len(a.uv))]
        for j in cand:
            b = kfs[j]
            m = match(i, int(j))
            if len(m) < MIN_PAIR_MATCHES:
                continue
            Pa = a.K @ np.linalg.inv(a.T)[:3]
            Pb = b.K @ np.linalg.inv(b.T)[:3]
            X = cv2.triangulatePoints(Pa, Pb, a.uv[m[:, 0]].T.astype(np.float64),
                                      b.uv[m[:, 1]].T.astype(np.float64))
            X = (X[:3] / X[3]).T
            ok = np.isfinite(X).all(axis=1)
            px = TRIANGULATE_PX * max(2 * a.K[0, 2], 2 * a.K[1, 2]) / 640.0
            for kf, uvs in ((a, a.uv[m[:, 0]]), (b, b.uv[m[:, 1]])):
                p, z = project(kf.T, kf.K, X)
                with np.errstate(invalid="ignore"):
                    ok &= (z > 0) & (np.hypot(*(p - uvs).T) <= px)
            ra, rb = X - a.centre, X - b.centre
            with np.errstate(invalid="ignore"):
                cosang = np.sum(ra * rb, axis=1) / (np.linalg.norm(ra, axis=1)
                                                    * np.linalg.norm(rb, axis=1))
            ok &= cosang <= math.cos(math.radians(TRIANGULATE_MIN_RAY_DEG))
            for k_a, x in zip(m[ok, 0], X[ok], strict=True):
                pts[int(k_a)].append(x)
        tri = np.array([np.median(p, axis=0) if p else [np.nan] * 3 for p in pts],
                       np.float64).reshape(-1, 3)
        has = np.isfinite(tri).all(axis=1)
        if not has.any():
            continue
        z_d = _depth_of(a.xyz, a.T)
        z_t = _depth_of(tri, a.T)
        both = has & np.isfinite(z_d) & (z_d > 0)
        measured = int(both.sum()) >= DEPTH_SCALE_MIN_POINTS
        scale = float(np.median(z_t[both] / z_d[both])) if measured else 1.0
        if not TRIANGULATE_SCALE_RANGE[0] <= scale <= TRIANGULATE_SCALE_RANGE[1]:
            # the triangulation disagrees with the keyframe's own depth as a whole (poses that
            # the images did not confirm, rays too parallel): the depth points stand
            continue
        # a triangulated point far from the keyframe's own depth is a bad match or ray
        with np.errstate(invalid="ignore"):
            off = np.isfinite(z_d) & (z_d > 0) & (np.abs(z_t / (scale * z_d) - 1.0)
                                                  > TRIANGULATE_DEPTH_TOL)
        has &= ~off
        fill = a.centre + scale * (np.asarray(a.xyz, np.float64) - a.centre)
        out[i] = np.where(has[:, None], tri, fill).astype(np.float32)
        # the depth's own scale stays only where nothing triangulated measured it
        lifted[i] = lifted[i] & ~has & (not measured)
    return out, lifted


def _pair(a: Keyframe, b: Keyframe) -> NDArray[np.int64]:
    """Ratio-test matches (index pairs) of two keyframes' descriptors."""
    q = Query(a.uv, a.desc, a.K, 0, 0)
    return _matches(q, b)


def candidates(q: Query, index: Index) -> tuple[list[int], NDArray[np.int64]]:
    """(keyframes to match, votes per keyframe)."""
    n = len(index.keyframes)
    votes = index.votes(q.desc)
    if n <= MATCH_ALL:
        chosen = list(range(n))
    else:
        chosen = [int(i) for i in np.argsort(-votes, kind="stable")[:TOP_K] if votes[i] > 0]
    for i in near_prior(q, index)[:PRIOR_KEYFRAMES]:
        if i not in chosen:
            chosen.append(i)
    return chosen, votes


def near_prior(q: Query, index: Index) -> list[int]:
    """The keyframes near the frame's prior, nearest first: within max(``PRIOR_RADIUS_M``,
    ``K_SIGMA`` sigmas + 0.5 m), not looking against it; none without a prior."""
    if q.prior is None:
        return []
    C = q.prior[:3, 3]
    radius = max(PRIOR_RADIUS_M, K_SIGMA * q.prior_sigma_pos_m + 0.5)
    near = sorted((float(np.linalg.norm(k.centre - C)), i) for i, k in enumerate(index.keyframes)
                  if float(np.linalg.norm(k.centre - C)) <= radius
                  and float(k.T[:3, 2] @ q.prior[:3, 2]) > -0.2)
    return [i for _, i in near]


def places(per_kf: Sequence[tuple[int, int]], index: Index) -> list[list[int]]:
    """The matched keyframes (``(correspondences, keyframe)``) grouped by where they were taken:
    each, best-matched first, joins the first group whose first keyframe lies within ``PLACE_M``,
    else starts one. Groups by their correspondences, most first; none when all are one place
    (the pooled fit is that place's)."""
    groups: list[tuple[Array, list[int], list[int]]] = []
    for n, i in sorted(per_kf, reverse=True):
        c = index.keyframes[i].centre
        g = next((g for g in groups if float(np.linalg.norm(g[0] - c)) <= PLACE_M), None)
        if g is None:
            groups.append((c, [i], [n]))
        else:
            g[1].append(i)
            g[2].append(n)
    if len(groups) < 2:
        return []
    return [g[1] for g in sorted(groups, key=lambda g: -sum(g[2]))]


def reference_groups(per_kf: Sequence[tuple[int, int]], index: Index) -> list[list[int]]:
    """The matched keyframes (``(correspondences, keyframe)``) as groups of references (api.md
    §6 "Ambiguity", oms/2.12): each, best-matched first, joins the first group whose first
    keyframe was taken within ``GROUP_M`` of it and looks within ``GROUP_DEG`` of its direction,
    else starts one. The groups of at least ``GROUP_MIN_POINTS`` correspondences, most first, at
    most ``RIVAL_GROUPS``; none when fewer than two (the pooled fit is the one group's)."""
    cos = math.cos(math.radians(GROUP_DEG))
    groups: list[tuple[Keyframe, list[int], int]] = []
    for n, i in sorted(per_kf, reverse=True):
        k = index.keyframes[i]
        j = next((j for j, g in enumerate(groups)
                  if float(np.linalg.norm(g[0].centre - k.centre)) <= GROUP_M
                  and float(g[0].T[:3, 2] @ k.T[:3, 2]) >= cos), None)
        if j is None:
            groups.append((k, [i], n))
        else:
            groups[j] = (groups[j][0], [*groups[j][1], i], groups[j][2] + n)
    big = [g for g in sorted(groups, key=lambda g: -g[2]) if g[2] >= GROUP_MIN_POINTS]
    return [g[1] for g in big[:RIVAL_GROUPS]] if len(big) >= 2 else []


def reference_scale(T: Array, xyz: Array, srel: Array, mask: NDArray[np.bool_]) -> float:
    """The reference depth's scale error of a pose ``T`` (api.md §6 "Reference scale",
    oms/2.12), in metres: s × d, s the mean over its inlier correspondences (``mask``) of the
    scale sigma of the depth their points came from (``srel``: 0 for a triangulated point), d the
    median distance from the camera to those points; 0 without inliers."""
    if not mask.any():
        return 0.0
    d = float(np.median(np.linalg.norm(xyz[mask] - T[:3, 3], axis=1)))
    return float(np.mean(srel[mask])) * d


def prior_distance(q: Query, T: Array, sig: tuple[float, float] = (0.0, 0.0)) -> float:
    """How far a pose of calibrated sigmas ``sig`` lies from the frame's prior, over the
    combined prior and hypothesis sigmas (``sigmas.distance``); 0 without a prior."""
    if q.prior is None:
        return 0.0
    dp, dr = pose_distance(T, q.prior)
    return sigmas.distance(dp, dr, (q.prior_sigma_pos_m, q.prior_sigma_rot_deg), sig,
                           sigmas.tilt_of(T[:3, :3], q.prior[:3, :3], q.prior_sigma_tilt_deg))


def within_prior(q: Query, T: Array, sig: tuple[float, float] = (0.0, 0.0),
                 position: bool = True) -> bool:
    """Whether a pose of calibrated sigmas ``sig`` lies within the conflict bound of the prior
    (``sigmas.conflicts``: ``K_SIGMA`` × sqrt(σ_prior² + σ_hypothesis²), position and rotation
    each; only the rotation without ``position``); True without a prior."""
    if q.prior is None:
        return True
    dp, dr = pose_distance(T, q.prior)
    return not sigmas.conflicts(dp, dr, (q.prior_sigma_pos_m, q.prior_sigma_rot_deg), sig,
                                position, sigmas.tilt_of(T[:3, :3], q.prior[:3, :3],
                                                         q.prior_sigma_tilt_deg))


def _height_ok(q: Query, T: Array, zs: float | None = None) -> bool:
    if q.camera_z is None:
        return True
    return abs(float(T[2, 3]) - q.camera_z) <= K_SIGMA * (
        q.camera_z_sigma if zs is None else zs) + HEIGHT_SLACK_M


def z_sigma(q: Query, refs: Sequence[float | None], pos: Sequence[float] = ()) -> float:
    """A located pose's height_sigma (api.md §6, oms/2.2 P15), in this order: the frame's own
    ``height_sigma_m`` (``Query.camera_z_sigma`` when ``camera_z_sigma_given``); else the median
    ``height_sigma_m`` the answer's reference keyframes carried when they were sent (``refs``);
    else the median ``sigma_pos_m`` / √3 of the registered (image-confirmed) ones (``pos``,
    those above zero; kept references skipped by the caller, P17); else the README default (``Query.camera_z_sigma``, ``DEFAULT_HEIGHT_SIGMA_M``)."""
    if q.camera_z_sigma_given:
        return q.camera_z_sigma
    got = [float(r) for r in refs if r is not None]
    if got:
        return float(np.median(got))
    sp = [float(s) / math.sqrt(3.0) for s in pos if s > 0.0]
    if sp:
        return float(np.median(sp))
    return q.camera_z_sigma


def _ref_z_sigma(q: Query, used: NDArray[np.int64], index: Index) -> float:
    """``z_sigma`` over the keyframes ``used`` (indices: the answer's references); step 3 over
    the registered ones only (a kept reference's pose is its prior's, P17)."""
    kfs = [index.keyframes[int(i)] for i in np.unique(used)]
    return z_sigma(q, [k.height_sigma_m for k in kfs],
                   [k.sigma_pos_m for k in kfs if k.registered])


def height_consistent(q: Query, T: Array, sigma_pos_m: float, zs: float | None = None
                      ) -> bool | None:
    """With a camera-height scale and an expected camera height (api.md §6): whether a pose's
    camera height agrees with it within ``K_SIGMA`` × sqrt(height_sigma² + σ_z²), σ_z its
    image-only position sigma along z (a 3-D RMS sigma over √3), height_sigma ``zs``
    (``z_sigma``; ``Query.camera_z_sigma`` when None); None otherwise."""
    if not q.height_scale or q.camera_z is None:
        return None
    dz = abs(float(T[2, 3]) - q.camera_z)
    return dz <= K_SIGMA * math.hypot(q.camera_z_sigma if zs is None else zs,
                                      sigma_pos_m / math.sqrt(3.0))


def height_sigma(q: Query, T: Array, sigma_pos_m: float) -> float:
    """A located pose's position sigma with a camera-height scale (api.md §6): hypot(σ_rel,
    |z_located − z_expected|); σ_rel as it is otherwise."""
    if not q.height_scale or q.camera_z is None:
        return sigma_pos_m
    return math.hypot(sigma_pos_m, float(T[2, 3]) - q.camera_z)


def choose(q: Query, poses: Sequence[Array], inliers: Sequence[int],
           sig: Sequence[tuple[float, float]] | None = None,
           zs: Sequence[float] | None = None) -> int | None:
    """The hypothesis to report among ``poses`` (their inlier counts ``inliers``, their
    calibrated sigmas ``sig``, their height_sigmas ``zs``, ``z_sigma``): only those with support (inliers over the best's) at least
    ``SUPPORT_MIN`` compete. With a prior, the one nearest the prior (``prior_distance``) among
    those within the combined conflict bound (``within_prior``), None when none is
    (``prior_conflict``); without one, the best-supported, preferring those that agree with the
    camera's expected height."""
    best = max(inliers)
    sg = list(sig) if sig is not None else [(0.0, 0.0)] * len(poses)
    sup = [k for k in range(len(poses)) if inliers[k] >= SUPPORT_MIN * best]
    # with a camera-height scale, a height-inconsistent pose ranks below any consistent one
    z = list(zs) if zs is not None else [q.camera_z_sigma] * len(poses)
    off = [height_consistent(q, poses[k], sg[k][0], z[k]) is False for k in range(len(poses))]
    if q.prior is not None:
        near = [k for k in sup if within_prior(q, poses[k], sg[k])]
        if not near:
            return None
        return min(near, key=lambda k: (off[k], prior_distance(q, poses[k], sg[k]),
                                        -inliers[k], k))
    if any(off):
        sup = [k for k in sup if not off[k]] or sup
    level = [k for k in sup if _height_ok(q, poses[k], z[k])]
    return max(level or sup, key=lambda k: (inliers[k], -k))


def rivals_of(T: Array, poses: Sequence[Array], inliers: Sequence[int], best: int,
              outside: Sequence[bool] | None = None) -> list[dict[str, Any]]:
    """The supported rivals of the reported pose ``T`` (api.md §6), strongest first: the
    hypotheses farther than ``RIVAL_POS_M`` or ``RIVAL_ROT_DEG`` from it with support (inliers
    over ``best``, the best hypothesis's) at least ``SUPPORT_MIN``, whatever else their inliers
    explain. Hypotheses within that distance of a stronger rival are that rival again (the same
    solve from other keyframes) and are listed once. With ``outside`` (a frame with a prior:
    per hypothesis, whether it lies outside the prior's conflict bound, ``outside_prior``) each
    entry says so (api.md §6, oms/2.17)."""
    out: list[dict[str, Any]] = []
    kept: list[Array] = []
    for k in sorted(range(len(poses)), key=lambda k: (-inliers[k], k)):
        if best <= 0 or inliers[k] < SUPPORT_MIN * best:
            break
        dp, dr = pose_distance(poses[k], T)
        if dp <= RIVAL_POS_M and dr <= RIVAL_ROT_DEG:
            continue
        if any(_same_pose(poses[k], o) for o in kept):
            continue
        kept.append(poses[k])
        out.append({"pos_m": round(dp, 4), "rot_deg": round(dr, 3),
                    "support": round(min(inliers[k] / best, 1.0), 4)})
        if outside is not None:
            out[-1]["outside_prior"] = bool(outside[k])
    return out


def outside_prior(q: Query, poses: Sequence[Array], sig: Sequence[tuple[float, float]]
                  ) -> list[bool] | None:
    """Per hypothesis (its calibrated sigmas ``sig``), whether it lies outside the frame's
    prior's conflict bound (``within_prior``: ``K_SIGMA`` x sqrt(σ_prior² + σ_hypothesis²),
    position and rotation each, the bound of api.md §4 "Choosing a status"); None without a
    prior (api.md §6 ``rivals[].outside_prior``, oms/2.17)."""
    if q.prior is None:
        return None
    return [not within_prior(q, T, s) for T, s in zip(poses, sig, strict=True)]


def _same_pose(A: Array, B: Array) -> bool:
    dp, dr = pose_distance(A, B)
    return dp <= RIVAL_POS_M and dr <= RIVAL_ROT_DEG


def _first(h: Hypothesis, iq: NDArray[np.int64]) -> dict[int, int]:
    """Query keypoint -> its first inlier correspondence."""
    out: dict[int, int] = {}
    for c in np.flatnonzero(h.mask):
        out.setdefault(int(iq[c]), int(c))
    return out


def locate(q: Query, index: Index) -> Outcome:
    """The pose of a frame in the index's map (see the module docstring)."""
    chosen, votes = candidates(q, index)
    out = Outcome(votes=votes)
    if votes.size and votes.max() > 0:
        out.nearest = int(np.argmax(votes))
    elif q.prior is not None and index.keyframes:
        # no keyframe looks alike: a frame with a prior still gets the keyframe nearest it
        c = q.prior[:3, 3]
        out.nearest = int(np.argmin([float(np.linalg.norm(k.centre - c))
                                     for k in index.keyframes]))
    px = PX_THRESHOLD * max(q.width, q.height) / 640.0
    iq_l, xyz_l, kf_l, s_l, ray_q, ray_k, ray_kf, h_l = [], [], [], [], [], [], [], []
    per_kf: list[tuple[int, int]] = []
    for i in chosen:
        kf = index.keyframes[i]
        m = _matches(q, kf)
        if len(m) < MIN_PAIR_MATCHES:
            continue
        ray_q.append(m[:, 0])
        ray_k.append(kf.uv[m[:, 1]])
        ray_kf.append(np.full(len(m), i))
        pts = kf.xyz[m[:, 1]]
        ok = np.isfinite(pts).all(axis=1)
        iq_l.append(m[ok, 0])
        xyz_l.append(pts[ok])
        kf_l.append(np.full(int(ok.sum()), i))
        # the scale sigma of the depth each point came from (0: triangulated)
        s_l.append(np.where(kf.lifted_mask()[m[ok, 1]], kf.scale_sigma_rel, 0.0))
        # a floor point's height sigma (oms/2.13): its depth's relative sigma times the
        # keyframe camera's height above the floor
        if index.floor is not None:
            h = abs(float(kf.centre[2]) - index.floor[0])
            rel = math.hypot(index.floor_scale, DEPTH_SIGMA_REL if kf.depth
                             else DEPTH_POINT_SIGMA_REL)
            h_l.append(np.full(int(ok.sum()), rel * h))
        per_kf.append((int(ok.sum()), i))
    # every correspondence (a query keypoint may match points of several keyframes: a symmetric
    # room's twin views give each its own hypothesis); a pose's support counts query keypoints
    iq = np.concatenate(iq_l) if iq_l else np.zeros(0, np.int64)
    xyz = np.concatenate(xyz_l).astype(np.float64) if xyz_l else np.zeros((0, 3))
    kfs = np.concatenate(kf_l) if kf_l else np.zeros(0, np.int64)
    srel = np.concatenate(s_l).astype(np.float64) if s_l else np.zeros(0)
    uv = np.asarray(q.uv, np.float64)[iq].reshape(-1, 2)

    def hypothesis(T: Array) -> Hypothesis:
        mask = inliers_of(T, q.K, uv, xyz, px)
        return Hypothesis(T, int(np.unique(iq[mask]).size), mask)

    # floor points (api.md §6 "Floor points", oms/2.13): a pose needs MIN_INLIERS off them
    on_floor = floor_points(xyz, index.floor, np.concatenate(h_l) if h_l else 0.0)

    def standing(h: Hypothesis) -> bool:
        return index.floor is None or int(np.unique(iq[h.mask & ~on_floor]).size) >= MIN_INLIERS

    pooled = pnp(uv, xyz, q.K, px)
    first = hypothesis(pooled[0]) if pooled is not None else None
    alone = bool(on_floor.any())  # the fit on the off-floor correspondences alone is still to do
    if (first is None or first.inliers < MIN_INLIERS) and alone:
        # a failed pooled solve still leaves the off-floor fit as a hypothesis (oms/2.13)
        alone = False
        got = pnp(uv[~on_floor], xyz[~on_floor], q.K, px)
        first = hypothesis(got[0]) if got is not None else None
    if first is not None and first.inliers >= MIN_INLIERS:
        hyps = [first]
        subsets = [~hyps[0].mask]  # the second fit
        subsets += [kfs == i for _, i in sorted(per_kf, reverse=True)[:RIVAL_KEYFRAMES]]
        subsets += [np.isin(kfs, g) for g in places(per_kf, index)[:RIVAL_PLACES]]
        # separate groups of references, each on its own correspondences (oms/2.12)
        subsets += [np.isin(kfs, g) for g in reference_groups(per_kf, index)]
        near = near_prior(q, index)
        if near:
            subsets.append(np.isin(kfs, near))
        if alone:  # the fit on the off-floor correspondences alone (oms/2.13)
            subsets.append(~on_floor)
        for seed, sel in enumerate(subsets, 1):
            got = pnp(uv[sel], xyz[sel], q.K, px, seed=seed) if sel.any() else None
            if got is not None:
                hyps.append(hypothesis(got[0]))
        # a degenerate solve is no hypothesis (a wrong pose is worse than none)
        hyps = [h for h in hyps if plausible(h, kfs, index)]
        # one the query's own depth contradicts is none either (oms/2.17)
        verdicts = depth_verdicts(q, hyps, kfs, index)
        refused = [h.T for h, v in zip(hyps, verdicts, strict=True) if v == REFUSED]
        out.depth_refused = distinct(refused)
        hyps = [h for h, v in zip(hyps, verdicts, strict=True) if v != REFUSED]
        verdicts = [v for v in verdicts if v != REFUSED]
        if not hyps and refused:
            out.reason = "depth_inconsistent"
            return out
        # each hypothesis's own image-only calibrated sigmas: the conflict bound's (api.md §4)
        every = [_sigmas(h, q, uv, xyz, iq, None, _keyframe_sigmas(h, kfs, index),
                         _on_depth(h, kfs, index), srel) for h in hyps]
        # only a hypothesis standing off the floor, or one on the floor that only confirms the
        # prior, can be reported (oms/2.13); a floor-dominated one stays a rival
        keep = [j for j, h in enumerate(hyps) if standing(h) or confirms(q, h.T, every[j])]
        if not keep:
            return out
        cands = [hyps[j] for j in keep]
        sig = [every[j] for j in keep]
        cand_verdicts = [verdicts[j] for j in keep]
        zs = [_ref_z_sigma(q, kfs[h.mask], index) for h in cands]
        k = choose(q, [h.T for h in cands], [h.inliers for h in cands], sig, zs)
        if k is None:
            out.reason = "prior_conflict"
            return out
        origin = np.array([index.keyframes[int(i)].centre for i in kfs]).reshape(-1, 3)
        main, cov = _refined(hypothesis(_refine(cands[k], q.K, uv, xyz, iq)), hypothesis, q, uv,
                             xyz, origin, px)
        sp, sr = _sigmas(main, q, uv, xyz, iq, cov, _keyframe_sigmas(main, kfs, index),
                         _on_depth(main, kfs, index), srel)
        # the refinement left the prior, or the off-floor points: as it was
        if not within_prior(q, main.T, (sp, sr)) or not (standing(main)
                                                         or confirms(q, main.T, (sp, sr))):
            main, (sp, sr) = cands[k], sig[k]
        rest = [j for j, h in enumerate(hyps) if h is not cands[k]]
        others = [hyps[j] for j in rest]
        best = max([main.inliers, *(h.inliers for h in others)])
        out.rivals = rivals_of(main.T, [h.T for h in others], [h.inliers for h in others], best,
                               outside_prior(q, [h.T for h in others], [every[j] for j in rest]))
        out.inliers = main.inliers
        out.inlier_ratio = round(main.inliers / int(np.unique(iq).size), 4)
        out.method = "points"
        out.depth_pose = None if q.depth is None else cand_verdicts[k]
        if out.inlier_ratio < LOW_RATIO:  # most matches unexplained: never millimetres
            wp, wr = sigmas.weak_consensus()
            sp, sr = max(sp, wp), max(sr, wr)
        out.T, out.sigma_pos_m, out.sigma_rot_deg = main.T, round(sp, 4), round(sr, 3)
        out.height_sigma_m = _ref_z_sigma(q, kfs[main.mask], index)
        # (query keypoints, as support counts them)
        kps = np.unique(iq[main.mask]).size
        out.floor_share = None if index.floor is None or not kps \
            else round(np.unique(iq[main.mask & on_floor]).size / kps, 4)
        return _finish(q, out)
    if ray_q:
        turned = _turn(q, index, np.concatenate(ray_q), np.concatenate(ray_k),
                       np.concatenate(ray_kf))
        if turned is not None:
            # a turn fit stands at its keyframes' own centre: no depth test (oms/2.17)
            turned.depth_pose = None if q.depth is None else UNTESTED
            return _with_votes(turned, out)
    return out


CONFIRMED, REFUSED, UNTESTED = "confirmed", "refused", "untested"


def contradicts(c: DepthCounts) -> bool:
    """One way of a depth agreement fails (map.md §4: the depth confirmation's minimum count and
    agreement threshold): at least ``MIN_AGREEING`` points agree or contradict, and fewer than
    ``DEPTH_CONFIRM_AGREEMENT`` of them agree."""
    n = c.agree + c.through
    return n >= MIN_AGREEING and c.agree < DEPTH_CONFIRM_AGREEMENT * n


def _pair_counts(T: Array, q: Query, k: Keyframe) -> tuple[DepthCounts, DepthCounts]:
    """Both ways of the depth agreement of the query at pose ``T`` with keyframe ``k``'s sensor
    depth (``anchored.depth_counts``): the query's points seen by ``k``, ``k``'s seen by it."""
    assert q.depth is not None and k.sensor is not None and k.sensor_K is not None
    own, ref = DepthRef(T, q.depth, q.K), DepthRef(k.T, k.sensor, k.sensor_K)
    return depth_counts(own, ref, SENSOR_DEPTH_TOL), depth_counts(ref, own, SENSOR_DEPTH_TOL)


def depth_verdict(q: Query, h: Hypothesis, kfs: NDArray[np.int64], index: Index
                  ) -> tuple[str, int | None]:
    """A hypothesis tested against its references' sensor depth with the query's own (api.md §6
    "Query depth", oms/2.17): the references carrying a depth image (``Keyframe.sensor``) that
    hold at least ``MIN_INLIERS`` of its inliers, most first (ties: the lowest index), as the
    registration gate takes them (map.md §2 step 2). The first whose pair with the query at the
    hypothesis passes both ways (``DepthCounts.passes``) confirms it, the first one failing in
    either way (``contradicts``) refuses it; a pair with too few points measured both ways
    hands it to the next. With the verdict, the deciding reference (its index); ``UNTESTED``
    (None) without a query depth or such a reference."""
    if q.depth is None:
        return UNTESTED, None
    per = np.bincount(kfs[h.mask], minlength=len(index.keyframes))
    order = sorted((int(i) for i in np.flatnonzero(per >= MIN_INLIERS)
                    if index.keyframes[int(i)].sensor is not None), key=lambda i: (-per[i], i))
    for i in order:
        ab, ba = _pair_counts(h.T, q, index.keyframes[i])
        if contradicts(ab) or contradicts(ba):
            return REFUSED, i
        if ab.passes and ba.passes:
            return CONFIRMED, i
    return UNTESTED, None


def agreement_over(T: Array, q: Query, refs: Sequence[Keyframe]) -> float | None:
    """The lowest agreement ratio (``DepthCounts.ratio``) of the query at pose ``T`` over the
    ways of its pairs with ``refs`` that measure at least ``MIN_AGREEING`` points (agreeing or
    contradicting); None when none does. The true pose agrees with every reference's depth."""
    got = [c.ratio for k in refs for c in _pair_counts(T, q, k)
           if c.agree + c.through >= MIN_AGREEING]
    return min(got) if got else None


def depth_verdicts(q: Query, hyps: Sequence[Hypothesis], kfs: NDArray[np.int64], index: Index
                   ) -> list[str]:
    """Each hypothesis's ``depth_verdict``; then, between the confirmed ones, the depth tells
    which pose the scene is (as the parallax picks between translational twins in registration,
    map.md §1): each is measured against every reference that decided one of them
    (``agreement_over``), and one whose agreement falls short of the best one's by more than
    ``DEPTH_AGREEMENT_MARGIN`` is refused too (a twin along a tiled wall agrees at about 0.9,
    the true pose at 1.0)."""
    got = [depth_verdict(q, h, kfs, index) for h in hyps]
    refs = [index.keyframes[i] for i in sorted({i for v, i in got if v == CONFIRMED
                                                and i is not None})]
    score = [agreement_over(h.T, q, refs) if v == CONFIRMED else None
             for h, (v, _) in zip(hyps, got, strict=True)]
    best = max((r for r in score if r is not None), default=None)
    return [REFUSED if r is not None and best is not None and r < best - DEPTH_AGREEMENT_MARGIN
            else v for (v, _), r in zip(got, score, strict=True)]


def distinct(poses: Sequence[Array]) -> int:
    """How many distinct poses: one within ``RIVAL_POS_M`` and ``RIVAL_ROT_DEG`` of an earlier
    kept one is that pose again (as rivals are listed once)."""
    kept: list[Array] = []
    for T in poses:
        if not any(_same_pose(T, o) for o in kept):
            kept.append(T)
    return len(kept)


def confirms(q: Query, T: Array, sig: tuple[float, float]) -> bool:
    """Whether a hypothesis resting on floor points only confirms the frame's prior (api.md §6
    "Floor points", oms/2.13): its position within min(the prior's position sigma, ``K_SIGMA`` ×
    its own position sigma ``sig``) of the prior's. False without a prior."""
    if q.prior is None:
        return False
    d = float(np.linalg.norm(T[:3, 3] - q.prior[:3, 3]))
    return d <= min(q.prior_sigma_pos_m, K_SIGMA * sig[0])


def floor_points(xyz: Array, floor: tuple[float, float] | None, point_sigma: Any = 0.0
                 ) -> NDArray[np.bool_]:
    """Which correspondences' map points are floor points (api.md §6 "Floor points", oms/2.13):
    within the floor band of the map floor ``floor`` (height, sigma), max(``FLOOR_BAND_MIN_M``,
    ``FLOOR_BAND_SIGMAS`` × hypot(the floor's sigma, the point's height sigma ``point_sigma``));
    none without a floor."""
    if floor is None:
        return np.zeros(len(xyz), bool)
    band = np.maximum(FLOOR_BAND_MIN_M, FLOOR_BAND_SIGMAS * np.hypot(floor[1], point_sigma))
    return np.asarray(np.abs(xyz[:, 2] - floor[0]) <= band, bool)


def _finish(q: Query, o: Outcome) -> Outcome:
    """A located outcome's prior agreement (true: ``choose`` keeps only poses within the
    combined conflict bound) and its ambiguity, the strongest rival."""
    o.consistent_with_prior = None if q.prior is None else True
    o.ambiguity = None if not o.rivals else {k: v for k, v in o.rivals[0].items()
                                             if k != "support"}
    return o


def plausible(h: Hypothesis, kfs: NDArray[np.int64], index: Index) -> bool:
    """Whether a solve can be the frame's pose: within ``PLAUSIBLE_NEAR_M`` of a keyframe and
    inside the keyframes' bounds grown by ``PLAUSIBLE_BOUNDS_M``, its inliers on
    ``PLAUSIBLE_KEYFRAMES`` keyframes (or twice ``MIN_INLIERS`` on one)."""
    C = np.array([k.centre for k in index.keyframes])
    c = h.T[:3, 3]
    if float(np.linalg.norm(C - c, axis=1).min()) > PLAUSIBLE_NEAR_M:
        return False
    if (c < C.min(0) - PLAUSIBLE_BOUNDS_M).any() or (c > C.max(0) + PLAUSIBLE_BOUNDS_M).any():
        return False
    per = np.bincount(kfs[h.mask], minlength=len(index.keyframes))
    return int((per >= MIN_PAIR_MATCHES).sum()) >= PLAUSIBLE_KEYFRAMES \
        or int(per.max()) >= 2 * MIN_INLIERS


def _with_votes(o: Outcome, base: Outcome) -> Outcome:
    """A turn fit's outcome with what the frame's points stage found: its votes, nearest
    keyframe and the hypotheses its depth refused (oms/2.17)."""
    o.votes, o.nearest = base.votes, base.nearest
    o.depth_refused = base.depth_refused
    return o


def _refine(h: Hypothesis, K: Array, uv: Array, xyz: Array, iq: NDArray[np.int64]) -> Array:
    """A hypothesis' pose refined (Levenberg-Marquardt) on its inliers, one per query keypoint."""
    import cv2

    sel = np.array(sorted(_first(h, iq).values()), np.int64)
    Rcw = h.T[:3, :3].T
    rvec0, _ = cv2.Rodrigues(Rcw)
    tvec0 = (-Rcw @ h.T[:3, 3]).reshape(3, 1)
    rvec, tvec = cv2.solvePnPRefineLM(np.ascontiguousarray(xyz[sel]),
                                      np.ascontiguousarray(uv[sel]), K, None, rvec0, tvec0)
    Rr = np.asarray(cv2.Rodrigues(rvec)[0], np.float64)
    T = np.eye(4)
    T[:3, :3] = Rr.T
    T[:3, 3] = -Rr.T @ np.asarray(tvec, np.float64).ravel()
    return T


def _whitened(T: Array, K: Array, uv: Array, xyz: Array, origin: Array, px: float,
              rel: float) -> Array:
    """(N, 2) residuals of correspondences in units of their sigmas: a map point is the
    keyframe's ray (from ``origin``, the keyframe's centre) at its depth, uncertain by ``rel`` of
    that distance along the ray; its projection is uncertain by ``px`` pixels and, along the image
    of that ray (the epipolar line), by the depth's share too."""
    q, z = project(T, K, xyz)
    r = q - uv
    e = xyz - origin
    dist = np.linalg.norm(e, axis=1)
    e = e / np.maximum(dist, 1e-9)[:, None]
    cam = (xyz - T[:3, 3]) @ T[:3, :3]
    dcam = e @ T[:3, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.column_stack([K[0, 0] * (dcam[:, 0] * cam[:, 2] - cam[:, 0] * dcam[:, 2]),
                             K[1, 1] * (dcam[:, 1] * cam[:, 2] - cam[:, 1] * dcam[:, 2])]) \
            / (cam[:, 2] ** 2)[:, None]
    jn = np.linalg.norm(j, axis=1)
    u = j / np.maximum(jn, 1e-12)[:, None]
    along = np.sum(r * u, axis=1)
    perp = r[:, 0] * u[:, 1] - r[:, 1] * u[:, 0]
    s_along = np.sqrt(px ** 2 + (rel * dist * jn) ** 2)
    out = np.column_stack([perp / px, along / s_along])
    out[~np.isfinite(out).all(axis=1) | (z <= 0)] = BEHIND_SIGMAS
    return out


def refine_keyframes(T0: Array, K: Array, uv: Array, xyz: Array, origin: Array, px: float,
                     rel: float = DEPTH_SIGMA_REL) -> tuple[Array, Array, float]:
    """The pose refined on every inlier correspondence of every matched keyframe (a query
    keypoint seen in several keyframes constrains it once per keyframe), each weighed by its own
    uncertainty (``_whitened``): across the epipolar line a correspondence is as precise as its
    pixels, along it as its keyframe's depth. Gauss-Newton with a Huber weight
    (``HUBER_SIGMAS``), ``REFINE_ITERATIONS`` steps. Returns (pose, 6x6 covariance of the
    rotation (rad) and centre (m), RMS whitened residual)."""
    R0, C0 = T0[:3, :3].copy(), T0[:3, 3].copy()

    def pose(p: Array) -> Array:
        T = np.eye(4)
        T[:3, :3] = _exp(p[:3]) @ R0
        T[:3, 3] = C0 + p[3:]
        return T

    p = np.zeros(6)
    eps = np.array([1e-6] * 3 + [1e-5] * 3)
    J = np.zeros((2 * len(uv), 6))
    w = np.ones(2 * len(uv))
    for _ in range(REFINE_ITERATIONS):
        r0 = _whitened(pose(p), K, uv, xyz, origin, px, rel).ravel()
        for i in range(6):
            e = np.zeros(6)
            e[i] = eps[i]
            J[:, i] = (_whitened(pose(p + e), K, uv, xyz, origin, px, rel).ravel()
                       - _whitened(pose(p - e), K, uv, xyz, origin, px, rel).ravel()) / (2 * eps[i])
        a = np.abs(r0)
        w = np.where(a <= HUBER_SIGMAS, 1.0, HUBER_SIGMAS / np.maximum(a, 1e-12))
        A = J.T @ (J * w[:, None])
        try:
            dp = -np.linalg.solve(A + 1e-9 * np.eye(6), J.T @ (w * r0))
        except np.linalg.LinAlgError:
            break
        p = p + dp
        if float(np.linalg.norm(dp[:3])) < 1e-7 and float(np.linalg.norm(dp[3:])) < 1e-6:
            break
    r = _whitened(pose(p), K, uv, xyz, origin, px, rel).ravel()
    ok = np.abs(r) <= HUBER_SIGMAS
    rms = math.sqrt(float(np.mean(r[ok] ** 2))) if ok.any() else math.inf
    try:
        cov = np.linalg.inv(J.T @ (J * w[:, None])) * max(rms, 1.0) ** 2
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), math.inf)
    return pose(p), cov, rms


def _refined(h: Hypothesis, hypothesis: Any, q: Query, uv: Array, xyz: Array, origin: Array,
             px: float) -> tuple[Hypothesis, Array | None]:
    """A hypothesis refined on all its inlier correspondences (``refine_keyframes``) and that
    refinement's covariance; the hypothesis as it was (None) when the refinement explains fewer
    query keypoints."""
    m = h.mask
    T, cov, _ = refine_keyframes(h.T, q.K, uv[m], xyz[m], origin[m],
                                 PIXEL_SIGMA * max(q.width, q.height) / 640.0)
    out = hypothesis(T)
    if out.inliers < h.inliers or not np.isfinite(cov).all():
        return h, None
    return out, cov


def _keyframe_sigmas(h: Hypothesis, kfs: NDArray[np.int64], index: Index) -> tuple[float, float]:
    """The RMS of the matched keyframes' own sigmas, weighted by the inliers on each: a pose is
    no better placed in the map than the keyframes it is measured against."""
    per = np.bincount(kfs[h.mask], minlength=len(index.keyframes)).astype(np.float64)
    if per.sum() <= 0:
        return 0.0, 0.0
    sp = np.array([k.sigma_pos_m for k in index.keyframes])
    sr = np.array([k.sigma_rot_deg for k in index.keyframes])
    return (math.sqrt(float(per @ sp ** 2 / per.sum())),
            math.sqrt(float(per @ sr ** 2 / per.sum())))


def _on_depth(h: Hypothesis, kfs: NDArray[np.int64], index: Index) -> bool:
    """Whether most of a hypothesis's inliers lie on keyframes with depth images."""
    per = np.bincount(kfs[h.mask], minlength=len(index.keyframes)).astype(np.float64)
    depth = np.array([k.depth for k in index.keyframes], np.float64)
    return bool(per.sum() > 0 and float(per @ depth) >= 0.5 * float(per.sum()))


def _sigmas(h: Hypothesis, q: Query, uv: Array, xyz: Array, iq: NDArray[np.int64],
            cov: Array | None, keyframes: tuple[float, float], depth: bool, srel: Array
            ) -> tuple[float, float]:
    """A hypothesis's own sigmas (``_fit``), calibrated from the images alone
    (``sigmas.calibrated``, the data kind of ``depth`` and trust class ``none``; api.md §6
    "Locate sigmas"), the position's with the reference depth's scale error (``srel`` per
    correspondence, ``reference_scale``), then the matched keyframes' own map sigmas
    (``keyframes``) in quadrature only while the deployment switch ``sigmas.locate_map_sigma``
    is on: never the spread of its rivals, never changed by the prior."""
    fit = _fit(h, q, uv, xyz, iq, cov)
    sp, sr = sigmas.calibrated(fit[0], fit[1], depth, None)
    sp = math.hypot(sp, reference_scale(h.T, xyz, srel, h.mask))
    if sigmas.locate_map_sigma():
        sp, sr = math.hypot(sp, keyframes[0]), math.hypot(sr, keyframes[1])
    return round(sp, 4), round(sr, 3)


def _fit(h: Hypothesis, q: Query, uv: Array, xyz: Array, iq: NDArray[np.int64],
         cov: Array | None) -> tuple[float, float]:
    """(m, deg): the fit's covariance (``cov`` of the refinement when given, else the
    reprojection one)."""
    if cov is not None:
        rot = math.degrees(math.sqrt(max(float(np.trace(cov[:3, :3])), 0.0)))
        pos = math.sqrt(max(float(np.trace(cov[3:, 3:])), 0.0))
    else:
        sel = np.array(sorted(_first(h, iq).values()), np.int64)
        pos, rot = covariance(h.T, q.K, uv[sel], xyz[sel])
    return pos, rot


def _rays(uv: NDArray[Any], K: Array) -> Array:
    from oh_my_slam.core.geometry import unproject_pixels

    x = unproject_pixels(uv[:, 0], uv[:, 1], np.ones(len(uv)), K)
    return np.asarray(x / np.linalg.norm(x, axis=1, keepdims=True), np.float64)


def _turn(q: Query, index: Index, iq: NDArray[np.int64], uv_k: NDArray[Any],
          kf_of: NDArray[np.int64]) -> Outcome | None:
    """The turn fit (see the module docstring), None when the keyframes it matches were not taken
    from one spot or the rotation is not confirmed."""
    used = np.unique(kf_of)
    w = np.array([int((kf_of == i).sum()) for i in used], np.float64)
    centres = np.array([index.keyframes[i].centre for i in used])
    centre = np.median(np.repeat(centres, w.astype(int), axis=0), axis=0)
    depth = [float(np.linalg.norm(index.keyframes[i].view_point() - index.keyframes[i].centre))
             for i in used]
    spread = float(np.max(np.linalg.norm(centres - centre, axis=1)))
    if spread > max(ONE_SPOT_M, ONE_SPOT_REL * float(np.median(depth))):
        return None
    a = _rays(q.uv[iq], q.K)
    b = np.concatenate([_rays(uv_k[kf_of == i], index.keyframes[i].K) @ index.keyframes[i].T[:3, :3].T
                        for i in used])
    a = np.concatenate([a[kf_of == i] for i in used])
    R, inl = turn_ransac(a, b)
    n = int(inl.sum())
    if n < MIN_INLIERS or n < TURN_MIN_SHARE * len(a):
        return None
    on_depth = bool(np.mean([index.keyframes[i].depth for i in used]) >= 0.5)
    # a rotation-only hypothesis takes the standpoint's position sigma (map.md §1), calibrated
    sp = sigmas.calibrated(math.hypot(spread, ONE_SPOT_REL * float(np.median(depth))), 0.0,
                           on_depth, None)[0]

    def pose(R: Array) -> Array:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = centre  # the keyframes' own centre, its height included (api.md §6)
        return T

    def rot_sigma(a: Array, b: Array, R: Array) -> float:
        ang = np.degrees(np.arccos(np.clip(np.sum((a @ R.T) * b, axis=1), -1.0, 1.0)))
        raw = math.sqrt(float(np.mean(ang ** 2)) + MIN_PX_SIGMA_DEG ** 2) * math.sqrt(2.0 / len(a))
        return sigmas.calibrated(0.0, raw, on_depth, None)[1]

    R = kabsch(a[inl], b[inl])
    # the hypotheses: this turn, and a second one on the rays it leaves (a twin view)
    hyps = [(pose(R), n, rot_sigma(a[inl], b[inl], R))]
    rest = ~inl
    if rest.sum() >= MIN_INLIERS:
        ar, br = a[rest], b[rest]
        R2, inl2 = turn_ransac(ar, br)
        n2 = int(inl2.sum())
        if n2 >= MIN_INLIERS:
            R2 = kabsch(ar[inl2], br[inl2])
            hyps.append((pose(R2), n2, rot_sigma(ar[inl2], br[inl2], R2)))
    # the position test uses the standpoint's sigma (map.md §1): its centre is the keyframes'
    zs = _ref_z_sigma(q, used, index)  # its references: the keyframes of the one spot
    k = choose(q, [h[0] for h in hyps], [h[1] for h in hyps], [(sp, h[2]) for h in hyps],
               [zs] * len(hyps))
    if k is None:
        return Outcome(reason="prior_conflict")
    T, nk, sr = hyps[k]
    ratio, rp = round(nk / len(a), 4), sp
    if ratio < LOW_RATIO:  # weak consensus (api.md §6): never millimetres, as for a point fit
        wp, wr = sigmas.weak_consensus()
        rp, sr = max(sp, wp), max(sr, wr)
    out = Outcome(T, round(rp, 4), round(sr, 3), ratio, nk, method="turn", height_sigma_m=zs)
    others = [h for j, h in enumerate(hyps) if j != k]
    out.rivals = rivals_of(T, [h[0] for h in others], [h[1] for h in others],
                           max(h[1] for h in hyps),
                           outside_prior(q, [h[0] for h in others], [(sp, h[2]) for h in others]))
    return _finish(q, out)


MIN_PX_SIGMA_DEG = 0.05


def nearest_view(q: Query, index: Index, k: int) -> tuple[Keyframe, float | None]:
    """The keyframe ``k`` and the signed turn (deg, CCW) from the frame's prior heading toward
    where that keyframe looks (the mean of its keypoints' points), seen from the prior's
    position; None without a prior (the frame's heading in the map is unknown)."""
    kf = index.keyframes[k]
    if q.prior is None:
        return kf, None
    target = kf.view_point() - q.prior[:3, 3]
    heading = math.degrees(math.atan2(target[1], target[0])) if np.hypot(*target[:2]) > 1e-6 \
        else yaw_deg(kf.T)
    return kf, round(wrap_deg(heading - yaw_deg(q.prior)), 2)
