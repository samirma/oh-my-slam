"""Geometric registration and incremental fusion (README "Geometric registration").

The images alone place a frame, against the stored keyframes and the depth they carry:

* **Map frame.** The first frame in canonical name order that is not too close (``_origin_of``)
  is the first camera: +z up along gravity, the origin at its centre or, with a sent camera
  height, on the floor below it, x along its view (map.md §1). A stored keyframe is never moved.
* **Order-independent.** An update registers its frames over the match graph of the job
  (map.md §2, ``_register_job``): in canonical name order, frames registered against the
  keyframes as they stand; one that registers becomes a reference at once, until a round
  registers none.
* **Placement** (``place``). A frame is matched (RootSIFT, ratio test) against the keyframes
  that look most like it and those near the last one added (``candidates_for``). Its matches
  lifted by their keyframe's depth give a pose by PnP; without enough of them, a rotation-only
  fit at the best-matched keyframe's centre. That pose is refined with every keyframe's depth
  scale as a parameter, guarded against repeated texture (its own depth, the floor), confirmed by
  the depth images, and accepted on ``ACCEPT_MIN_INLIERS`` inliers and ``ACCEPT_MIN_RATIO`` of the
  matches; the sent camera height is a z measurement of it (``with_height``). A frame no keyframe
  places is rejected ``no_overlap``: a multi-view engine's (``register_ma``).
* **Height gate** (map.md §2, ``height_consistent``). A frame whose camera height (its
  image-only pose's when the sent height was a z measurement of it, else its committed one)
  disagrees with the one sent beyond ``K_SIGMA`` × sqrt(height_sigma² + σ_z²) stays registered
  but gives no content (``Keyframe.height_ok``; ``height_inconsistent``).
* **Floor check** (map.md §2, ``floor_check``). A frame with a sent height whose own
  depth holds a floor plane at its committed pose: a depth image whose floor disagrees with the
  height beyond its bound gives no content; a monocular depth takes its own scale, H / h_f,
  in place of the map's, and none when that lies beyond ``MONO_FLOOR_BOUND_REL`` of ``k``
  (``Keyframe.floor_ok``; ``floor_inconsistent``; ``Keyframe.depth_scale``).
* **Static image content** (map.md §1, ``static_content``). Features fixed in the image across
  three frames of the job turned pairwise by more than ``STATIC_ROT_DEG`` are left out of
  matching.
* **Calibrated sigmas.** Every image pose's sigma is calibrated (``mapping.sigmas.calibrated``:
  its covariance with the image-registration noise floor of its references' depth kind) before it
  is weighed or reported.
* **too_close.** A frame whose median scene depth is below ``TOO_CLOSE_M`` and that has fewer
  than ``TOO_CLOSE_INLIERS`` image feature inliers (never depth correspondences: depth never
  overrides it) is rejected ``too_close`` (api.md §4).
* **duplicate.** One pass after the job's registration (``end_job``): a registered frame within
  ``duplicate_limits`` of a keyframe of the same camera (stored, or another frame the
  job registered, named before it in canonical order) is rejected ``duplicate``
  (``Placement.duplicate_of``; api.md §4).
* **Scale.** Keyframe depth is the frame's depth image when it has one (metric), else the
  monocular depth times the map's depth scale ``k``, from the camera heights above the floor
  seen in the monocular depth, else 1 (the monocular model's metres). Positions never move with
  ``k``: only the depth of the monocular keyframes added later, and of the stored ones as used
  for matching (each keyframe records the ``k`` it was fused with).
* **Incremental fusion.** Only the new keyframes are lifted into the map's voxel cloud
  (``Cloud``: a running mean per ``VOXEL_M`` voxel); nothing stored is fused again.

Everything lives under the mapper folder of the map's state: ``state.json`` (keyframes, scale
evidence) and ``kf/<id>.npz`` (features, their depth and the
retrieval descriptor), ``cloud.npz``."""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.core.constants import (
    DEPTH_POINT_SIGMA_REL,
    FLOOR_BAND_MIN_M,
    FLOOR_BAND_SIGMAS,
    FLOOR_SIGMA_DEFAULT_M,
    REGISTRATION_MIN,
    floor_band_m,
)
from oh_my_slam.core.geometry import project, unproject_pixels, voxel_keys
from oh_my_slam.core.images import filled, on_grid
from oh_my_slam.core.log import get_logger
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import sigmas

if TYPE_CHECKING:
    from oh_my_slam.mapping.anchored_objects import View

log = get_logger("oh_my_slam.mapping.anchored")

Array = NDArray[np.float64]

ENGINE = "anchored"
STATE_JSON = "state.json"
CLOUD_NPZ = "cloud.npz"
KF_DIR = "kf"
# the stored-to-stored pairs' two-view fits (``AnchoredMap.pair_cache``, map.md §1)
PAIRS_JSON = "stored_pairs.json"
KF_JPEG_QUALITY = 92

MAX_FEATURES = 4000
SIFT_CONTRAST = 0.01  # a quarter of OpenCV's default: simulated and indoor robot frames are low
# in texture (a few hundred features at the default)
ROOTSIFT_QUANT = 512.0
RATIO = 0.8  # Lowe's ratio test
MAX_CANDIDATES = 5
CANDIDATE_MAX_ANGLE_DEG = 100.0  # optical axes further apart share no view
CANDIDATE_MAX_DIST_M = 5.0
CANDIDATE_DIST_UNIT_M = 0.5  # candidate score = distance / unit + angle / unit
CANDIDATE_ANGLE_UNIT_DEG = 30.0
RECENT_CANDIDATES = 8  # without a descriptor: the most recent keyframes
NEAR_LAST = 3  # candidates near the last keyframe added
ACCEPT_MIN_INLIERS = 15  # a frame is registered on this many inliers...
ACCEPT_MIN_RATIO = 0.15  # ... and this share of its matches
REPROJ_PX = 3.0  # inlier threshold at 640 px width, scaled with the image width
REF_WIDTH = 640.0
EPIPOLAR_MIN_MATCHES = 30  # a pair with fewer epipolar inliers has no overlap (``epipolar``)
OVERLAP_GRID = 8  # map.md §1 "Overlap": cells per image side
MIN_INLIERS = REGISTRATION_MIN  # the registration minimum (api.md §6)
PIXEL_SIGMA = 1.0  # a match's pixel noise at 640 px width
DEPTH_NOISE_REL = 0.02  # a lifted point's own depth noise (the scale error is a parameter)
SENSOR_SCALE_SIGMA_REL = 0.03  # a depth image's scale, about its reference's scale
K_SIGMA = 3.0
SUPPORT_MIN = 0.25  # a hypothesis's inliers over the best one's: supported from this share
TOO_CLOSE_INLIERS = 300  # a frame this well registered is never rejected for distance alone
MIN_SIGMA_POS_M = 0.01
MIN_SIGMA_ROT_DEG = 0.1
IMAGE_SIGMA_POS_REL = 0.01  # of the median scene depth: depth bias the covariance does not see
REPORT_MIN_SIGMA_POS_M = 0.001  # floors of the reported sigmas
REPORT_MIN_SIGMA_ROT_DEG = 0.01
UNANCHORED_SIGMA_POS_M = 0.10  # a rotation-only pose: its centre is the keyframe's
SCALE_EVIDENCE_MIN = 3
SCALE_RANGE = (0.2, 5.0)
MAX_EVIDENCE = 500
DEPTH_SIGMA_REL = 0.01  # depth images, before their residuals (README "Geometric registration")
DEPTH_SENSOR_SIGMA_REL = 0.005  # a depth sensor's own scale error, which no residual shows
# the monocular model's metres against truth (map.md §1; README "Monocular scale
# sigma"): one sigma of ln(scale), a constant that no count of frames reduces (a scene's frames
# share the model's error)
MONOCULAR_SIGMA_REL = 0.65
MIN_SCALE_SIGMA_REL = 0.002
DEFAULT_HEIGHT_SIGMA_M = 0.02
MIN_DEPTH_M = 0.05
SAMPLE_SIDE = 64  # a depth agreement samples a grid of at most this side
SENSOR_DEPTH_TOL = 0.10  # relative depth agreement of depth images
MIN_OVERLAP = 0.10  # share of a frame's points a reference view's depth sees
MIN_AGREEMENT = 0.75  # share of those that agree
MIN_AGREEING = 40  # points
# map.md §1 "Measurable pair", §2 step 2: a relative pose of two frames carrying depth
# images is confirmed when, both ways, at least this share of one frame's depth points that the
# other's depth sees agree within ``SENSOR_DEPTH_TOL`` (and ``MIN_AGREEING`` of them). True
# poses agree at 1.00 on the tiled and the textured test rooms, a square tile lattice's false
# geometries 90 deg off at 0.59-0.78 (README "Depth confirmation")
DEPTH_CONFIRM_AGREEMENT = 0.90
EPIPOLAR_HYPOTHESES = 3  # sequential RANSAC hypotheses of a pair (``epipolar_hypotheses``)
# map.md §1 "Symmetric scenes": two depth-confirmed hypotheses of a pair, or candidate poses
# of a frame against one reference, whose rotations are at least this far apart make it ambiguous
# (a symmetric scene: depth agrees with both). Separate from the cycle rule's bound
# (``standpoint.CYCLE_MAX_DEG``): a hypothesis this far from another is a different geometry, not
# the same one measured twice (sequential RANSAC's leftovers of one geometry agree within a degree)
SYMMETRIC_MIN_DEG = 10.0
# map.md §1 "Translational twins": two depth-confirmed hypotheses (or candidate poses) whose
# rotations are within ``SYMMETRIC_MIN_DEG`` but whose positions are at least this far apart are
# twins (a plain wall and floor agree with a shifted pose): the two-view parallax separates them
# (``twin_pick``). Below it, two hypotheses are one geometry measured twice (sequential RANSAC's
# leftovers of one geometry lie within centimetres; a twin of the test room is 1-2 m away)
TWIN_MIN_M = 0.3
# the two-view parallax's noise (README "Translational twins"): a prediction matches the measured
# parallax within ``PARALLAX_K`` x (``PARALLAX_NOISE_PX`` + ``PARALLAX_NOISE_REL`` x measured)
PARALLAX_NOISE_PX = 1.0
PARALLAX_NOISE_REL = 0.25
PARALLAX_K = 2.0
PARALLAX_SIN_MIN = 0.3  # map.md §1 "Two-view parallax": the sine is floored at this
# map.md §1 "Symmetric scenes": the parallax separates two depth-confirmed hypotheses at
# least ``SYMMETRIC_MIN_DEG`` apart only when the measured parallax is plausible for the pair:
# not above the largest that the hypotheses predict times this margin (README "Symmetric
# scenes"). A false consensus of a repeating texture measured 437 px where the pair's lattice
# hypothesis, the largest prediction, gave 130 px
PARALLAX_PLAUSIBLE_MARGIN = 2.0
EDGE_REL = 0.06  # a depth sample whose 3x3 neighbourhood spans more than this is a depth edge
GN_ITERATIONS = 15
BEHIND_PX = 1e6  # the pixel of a point behind the camera (a residual Huber ignores)
HUBER_SIGMAS = 2.0
VOXEL_M = 0.02
FUSE_STRIDE = 2
HELD_CELL_PX = 4  # a single image's depth against the cloud (``_held_surface``)
HELD_VOXELS = 1.5  # nearer than this they share or touch a voxel
SPARSE_VOXELS = 4  # a multi-view surface's samples farther apart than this drop the stride
# map.md §3 "What a later observation does": a keyframe fused removes the cloud's voxels it sees
# through by more than this many sigmas of fusion's agreement tolerance (its depth's relative
# noise and the scale sigma at that depth, its position sigma), never fewer voxels than this
CARVE_SIGMAS = 3.0
CARVE_MIN_VOXELS = 3
SENSOR_DEPTH_REL = 0.01  # a depth image's relative noise (``anchored_objects``'s)
MONO_DEPTH_REL = 0.05  # monocular depth's, once brought onto the map
MULTI_VIEW_DEPTH_REL = 0.02  # a multi-view engine's between the placed views of one solve
FUSE_MAX_DEPTH_M = 6.0
# the depth image's valid range (api.md §4, README "Geometric registration"): only depth in
# [MIN_DEPTH_M, FUSE_MAX_DEPTH_M] metres is fused
DEPTH_VALID_RANGE_M = (MIN_DEPTH_M, FUSE_MAX_DEPTH_M)
# a multi-view engine's depth (``Keyframe.multi_view``) is fused to this many times its keyframe's
# median depth, from FUSE_MAX_DEPTH_M to this many metres: its keyframes agree as well far as
# near (on a street 1.1-1.9 % apart in the median, at 3 m and at 30-50 m), and 6 m, a depth
# camera's range, left out the facades across it: README "Fusion range"
MULTI_VIEW_MEDIANS = 2.5
MULTI_VIEW_MAX_DEPTH_M = 30.0
# of two multi-view depths of one surface, the one seen from less than this share of the other's
# distance is the cloud's (README "Fusion range"): their noise grows with the distance
CLOSER_VIEW = 0.7
# a far wall seen almost edge-on read this share of its distance too far, from this many metres;
# the share grows with the distance, as a triangulated depth's noise does. Up to it is depth error
# against a much closer view, not a change, where the surface is seen aslant: its
# ``surface_reach`` at least this many times its depth (60 degrees off its normal)
FAR_OVER_REL, FAR_OVER_M = 0.2, 30.0
ASLANT_REACH = 2.0
BLANK_PX, BLANK_RANGE = 9, 8  # a patch this wide with no more grey levels than this is blank;
BLANK_REL, BLANK_COLOUR = 0.2, 20.0  # how far behind, and how alike, the same surface is
SLOPE_PX = 5  # pixels a multi-view pose may be off at its depth grid (0.3 deg, 2 px each way)
FLOOR_BINS = 50
FLOOR_PEAK_SHARE = 0.25
FLOOR_MIN_POINTS = 200
FLOOR_SPREAD_M = 0.12  # floor_spread: the floor's points lie this near its level
FLOOR_PEAK_MIN = 20.0  # points per 1 % height bin for a horizontal surface
FLOOR_BAND_REL = 0.05  # points this near a peak's height take part in its plane
FLOOR_PLANE_TOL_REL = 0.02
FLOOR_TILT_DEG = 10.0
# a plane's extent (map.md §2 "a large horizontal plane"): its inliers' second principal spread
# (their second singular value over the root of their count, m) at least this share of its
# distance below the camera, and at least this many times their third (their thickness): a
# horizontal slice of a wall (one long axis, the other two its depth noise) is none
FLOOR_EXTENT_REL = 0.05
FLOOR_FLAT_RATIO = 8.0
FLOOR_RANSAC = 100
FLOOR_SAMPLE = 5000  # points a plane is fitted on (its support is counted on all of them)
# a frame's own floor plane holds at least this share of its points (``floor_planes``): on the
# client's 97 monocular keyframes the widest plane held 3-56 % where a floor was level within
# ``FLOOR_TILT_DEG``, and 0.4-0.7 % (slices of a floor tilted further) where none was
FLOOR_MIN_SHARE = 0.02
HEIGHT_VOTE_BIN = 0.03  # log scale: the frames' floor candidates vote in bins this wide
HEIGHT_VOTE_TOL = 0.15  # a frame's candidate this near the vote counts
DIRECTION_SECTORS = 4  # camera heights' scale compared between this many viewing directions
FLOOR_CANDIDATES = 8  # the most supported height peaks tried as planes
FLOOR_NEAR_M = 1.0  # the floor's spread is measured within this (horizontally) of a camera
MAP_FLOOR_SHARE = 0.5  # the map's floor planes hold this share of the best one's points
# without a camera height, the map's floor lies at most this far below the nearest large
# plane (``standing_floor``): between furniture, at most about 0.95 m above its floor, and a
# storey, at least about 2.7 m, for the monocular scale's error either way (README "The floor")
FURNITURE_STEP_M = 1.6
FLOOR_STAND_OUT = 1.5  # a plane of a later pass is this many times denser than its neighbours
# the up direction the gravity model gives of one image (deg, 1 sigma): medians of 0.9-2.1 deg
# around the walls' vertical over 200 images of a street and two rooms
GRAVITY_SIGMA_DEG = 2.0
GRAVITY_ROUNDS = 50  # of the geometric median's reweighting (``_gravity``)
LEVEL_MIN_DEG = 0.1  # a new map's floor plane levels it from this tilt
LEVEL_FITS = 8  # ... when as many samples of its points give it the same tilt
LEVEL_BAND_REL = 0.3  # ... fitted on the points this near its height (a tilted floor spreads)
TOO_CLOSE_M = 0.30  # median scene depth: the distance limit (as mapping.checks.TOO_CLOSE_M)
# a registered frame this near a keyframe of its camera is a duplicate (api.md §4):
# defaults, raised by the environment (README "Per-input status") up to, not reaching, the caps
DUPLICATE_POS_M = 0.02
DUPLICATE_ROT_DEG = 2.0
DUPLICATE_CAP_POS_M = 0.05
DUPLICATE_CAP_ROT_DEG = 5.0
DUPLICATE_POS_ENV = "OH_MY_SLAM_DUPLICATE_M"
DUPLICATE_ROT_ENV = "OH_MY_SLAM_DUPLICATE_DEG"
DUPLICATE_REMATCH = 0.90  # a pose duplicate's features re-matched in the keyframe (api.md §4)
MEASURABLE_INLIERS = 100  # map.md §1 "Measurable pair": at least this many inliers ...
MEASURABLE_OVERLAP = 0.10  # ... covering at least this share of the 8 x 8 cells
STATIC_PX = 2.0  # map.md §1 "Static image content": a feature fixed within this (px) ...
STATIC_FRAMES = 3  # ... across this many frames ...
STATIC_ROT_DEG = 5.0  # ... turned pairwise by more than this is left out of matching
STATIC_DESC = 0.25  # ... its RootSIFT descriptors this near (unit-norm L2)
STATIC_CELL_KEY = 1 << 20  # the spatial hash of keypoints (``near_pairs``): x cell × this + y
MIN_CAMERA_HEIGHT = 0.05
ALIGN_MIN_POINTS = 30  # a new monocular keyframe's depth is aligned on this many lifted points
ALIGN_RANGE = (0.5, 2.0)
# the depth scale's sigma that weighs PnP centres on monocular depth while nothing has measured
# the scale: the monocular model's metres are off by up to this between scenes
MONOCULAR_REGISTRATION_SIGMA_REL = 0.30  # raw monocular units: a camera this low tells no scale
# the floor check (map.md §2; README "Geometric registration"): a depth image's relative
# depth sigma at the floor (sigma_depth), and the relative bound on one monocular frame's own
# depth scale against the map's: its own constant (map.md §1), not a multiple of
# ``MONOCULAR_SIGMA_REL``
FLOOR_DEPTH_SIGMA_REL = 0.01
MONO_FLOOR_BOUND_REL = 0.30


# -- small geometry -------------------------------------------------------------------------------


def rot_deg(R: Array) -> float:
    """The angle of rotation ``R``, in degrees."""
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def exp_so3(w: Array) -> Array:
    out, _ = cv2.Rodrigues(np.asarray(w, np.float64).reshape(3, 1))
    return np.asarray(out, np.float64)


def kabsch(a: Array, b: Array) -> Array:
    """The rotation ``R`` minimising ``|R a_i - b_i|`` over rows."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt))) or 1.0])
    out: Array = U @ D @ Vt
    return out


def pose(R: Array, c: Array) -> Array:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = c
    return T


def pose_residual(A: Array, B: Array) -> tuple[float, float]:
    """Distance (m) and angle (deg) between two poses."""
    return (float(np.linalg.norm(A[:3, 3] - B[:3, 3])), rot_deg(A[:3, :3].T @ B[:3, :3]))


def _scaled_cov(cov: Array, sp: float, sr: float) -> Array:
    """An image pose's covariance (rotation vector in rad, centre) brought to the sigmas it is
    weighed or reported by: each block scaled so its mean per-axis variance is ``sr`` (deg) and
    ``sp`` squared, the shape (and the correlation of height and pitch) kept; isotropic where a
    block is degenerate."""
    r = math.radians(sr)
    tr, tp = float(np.trace(cov[:3, :3])), float(np.trace(cov[3:, 3:]))
    a = 3.0 * r ** 2 / tr if tr > 1e-18 else 0.0
    b = 3.0 * sp ** 2 / tp if tp > 1e-18 else 0.0
    out = np.zeros((6, 6))
    out[:3, :3] = cov[:3, :3] * a if a else np.eye(3) * r ** 2
    out[3:, 3:] = cov[3:, 3:] * b if b else np.eye(3) * sp ** 2
    if a and b:
        out[:3, 3:] = cov[:3, 3:] * math.sqrt(a * b)
        out[3:, :3] = out[:3, 3:].T
    return out


@dataclass
class Measure:
    """A Gaussian measurement of a pose about a base orientation and centre: the 6-vector (the
    map-frame rotation vector in rad, the centre offset in m) it measures, the information it is
    weighed by and its real covariance (for the reported sigmas), each 6 x 6."""

    x: Array
    info: Array
    cov: Array


def fuse_measures(R: Array, c: Array, ms: list[Measure]) -> tuple[Array, float, float]:
    """The information-weighted mean of measurements of one pose about ``R``, ``c``
    (``Measure``): its pose, and its position and rotation sigmas from the measurements' real
    covariances through the weights (the RMS over the axes: one per-axis sigma, as the inputs
    are). With two isotropic measurements the centre is their ``1/sigma²``-weighted mean, the
    rotation the geodesic interpolation by ``1/sigma_rot²``, and each sigma
    hypot(w·real_a, (1 − w)·real_b), w the share of the first."""
    info = sum((m.info for m in ms), np.zeros((6, 6)))
    P = np.linalg.pinv(info)
    x = P @ sum((m.info @ m.x for m in ms), np.zeros(6))
    C = sum(((P @ m.info) @ m.cov @ (P @ m.info).T for m in ms), np.zeros((6, 6)))
    sp = math.sqrt(max(float(np.trace(C[3:, 3:])) / 3.0, 0.0))
    sr = math.degrees(math.sqrt(max(float(np.trace(C[:3, :3])) / 3.0, 0.0)))
    return pose(exp_so3(x[:3]) @ R, c + x[3:]), sp, sr


def height_measure(c: Array, z: float, sigma: float) -> Measure:
    """The sent camera height as a measurement of the centre's z (map.md §2): the
    camera at ``z`` (the floor plus the height), weighted by its sigma."""
    x = np.zeros(6)
    x[5] = z - float(c[2])
    info = np.zeros((6, 6))
    info[5, 5] = 1.0 / sigma ** 2
    cov = np.zeros((6, 6))
    cov[5, 5] = sigma ** 2
    return Measure(x, info, cov)


def rays(K: Intrinsics, uv: NDArray[Any]) -> Array:
    """Camera rays with unit z of pixels ``uv`` (N x 2, pixel centres at integer + 0.5 as
    OpenCV's keypoints are at integers: OpenCV's convention)."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    return unproject_pixels(uv[:, 0], uv[:, 1], np.ones(len(uv)), K.K())


def unit(v: Array) -> Array:
    out: Array = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return out


def duplicate_limits() -> tuple[float, float]:
    """The pose duplicate's limits (api.md §4): ``DUPLICATE_POS_M`` and ``DUPLICATE_ROT_DEG``,
    or the values of ``DUPLICATE_POS_ENV`` and ``DUPLICATE_ROT_ENV``, which must be positive
    and below ``DUPLICATE_CAP_POS_M`` / ``DUPLICATE_CAP_ROT_DEG`` (a frame 0.05 m or 5° away is
    never a duplicate); ValueError otherwise."""
    out = []
    for env, default, cap in ((DUPLICATE_POS_ENV, DUPLICATE_POS_M, DUPLICATE_CAP_POS_M),
                              (DUPLICATE_ROT_ENV, DUPLICATE_ROT_DEG, DUPLICATE_CAP_ROT_DEG)):
        raw = os.environ.get(env, "").strip()
        v = float(raw) if raw else default
        if not 0.0 < v < cap:
            raise ValueError(f"{env}={raw!r}: expected a value in (0, {cap})")
        out.append(v)
    return out[0], out[1]


def first_camera(up_cam: Any, height_m: float | None = None) -> Array:
    """The pose of a map's first frame (map.md §1): +z up along the
    gravity it sees (``up_cam``, the up direction in its optical frame; level when unknown), +x
    its viewing direction on the horizontal plane; at the origin, or with a camera height
    ``height_m`` that far above it (the origin is then the floor below the camera)."""
    up = unit(np.asarray((0.0, -1.0, 0.0) if up_cam is None else up_cam, np.float64))
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up  # the optical axis on the horizontal plane
    x = unit(fwd)
    M = np.stack([x, np.cross(up, x), up])  # rows: the map's axes in the optical frame
    return pose(M, np.array([0.0, 0.0, height_m or 0.0]))


def floor_candidates(p: Array, share: float = 0.25, min_share: float = 0.0,
                     sampled: bool = False) -> list[float]:
    """The camera's heights above every strong horizontal plane below it, in its own points
    ``p`` (camera-centred, z up along gravity, unscaled), best supported first
    (``floor_planes``)."""
    return [h for h, _ in floor_planes(p, share, min_share, sampled)]


def floor_planes(p: Array, share: float = 0.25, min_share: float = 0.0, sampled: bool = False
                 ) -> list[tuple[float, Array]]:
    """The strong horizontal planes below the camera, in its own points ``p`` (camera-centred, z
    up along gravity, unscaled), best supported first, as (distance to the camera, unit normal
    with z up): the peaks of the points' log heights, each tried as a plane
    (``horizontal_plane``), kept when it holds ``share`` of the best one's points and
    ``min_share`` of all the points ``p``, a plane's points being all those that lie on it
    (``horizontal_plane``: never a sample's count, under which every plane with more points
    than the sample counted the same and a sliver passed for the floor). Which one is
    the floor is decided across frames (``ScaleState._height_votes``): fitted per frame, so a
    frame that sees a lower floor through a door or a counter offers it without moving the
    others. With ``sampled``, a plane's
    points for the share of the best one's are the inliers of the sample it was fitted on, as
    before the support was counted: the map's floor (``_floor_estimate``); its
    ``min_share`` is still counted on all its points (map.md §2: one definition of a large
    plane, at map level too)."""
    return [(d, nrm) for nrm, d, _, _, _ in _large_planes(p, share, min_share, sampled)]


def _large_planes(p: Array, share: float, min_share: float, sampled: bool
                  ) -> list[tuple[Array, float, int, float, int]]:
    """``floor_planes``, each as ``horizontal_plane`` gives it."""
    q = p[np.isfinite(p).all(axis=1) & (p[:, 2] < -MIN_CAMERA_HEIGHT)]
    if len(q) < FLOOR_MIN_POINTS:
        return []
    z = np.log(-q[:, 2])
    hist, edges = np.histogram(z, bins=max(3, int((z.max() - z.min()) / 0.01) + 1))
    smooth = np.convolve(hist, np.ones(3) / 3.0, mode="same")
    peaks = [i for i in range(len(smooth))
             if smooth[i] >= FLOOR_PEAK_MIN and smooth[i] == smooth[max(i - 2, 0):i + 3].max()]
    centres = (edges[:-1] + edges[1:]) / 2.0
    planes = [got for i in sorted(peaks, key=lambda j: -smooth[j])[:FLOOR_CANDIDATES]
              if (got := horizontal_plane(q, math.exp(centres[i]))) is not None]
    count = 4 if sampled else 2  # of the fit's sample, or of all the points
    least = share * max((g[count] for g in planes), default=0)
    return [g for g in sorted(planes, key=lambda g: -g[count])
            if g[count] >= least and g[2] >= min_share * len(p)]


def standing_floor(q: Array) -> float | None:
    """How far below the lowest camera (the origin of the points ``q``, z up) the surface the
    cameras' carrier stands on lies, on a map without a camera height (map.md §6): the lowest large
    horizontal plane at most ``FURNITURE_STEP_M`` below the nearest one (the room floor under a
    table, never a river below a square). The planes are looked for again among the points more than
    that step above the nearest one found, so that a far surface does not hide a nearer one by its
    number of points; what is left there is mostly walls, so such a plane counts only when it stands
    out (``_stands_out``). A plane's level says how it lies to the others and its points are at it,
    so each pass takes points away; its distance is the answer, as before. None without a plane."""
    found: list[tuple[float, float]] = []  # level, distance
    rest = q
    while planes := _large_planes(rest, MAP_FLOOR_SHARE, FLOOR_MIN_SHARE, sampled=True):
        found += [(lv, d) for nrm, d, _, lv, _ in planes
                  if rest is q or _stands_out(q, nrm, d, lv)]
        rest = rest[rest[:, 2] > FURNITURE_STEP_M - min(g[3] for g in planes)]
    nearest = min((lv for lv, _ in found), default=0.0)
    return max((d for lv, d in found if lv <= nearest + FURNITURE_STEP_M), default=None)


def _stands_out(q: Array, normal: Array, distance: float, level: float) -> bool:
    """Whether a plane is a surface and not a slice of walls: the layer of the points ``q`` about
    it, twice as thick as its fit's tolerance (an uneven ground's) and at least four voxels of
    the cloud (one voxel layer of a wall is denser than a gap between two), holds at least
    ``FLOOR_STAND_OUT`` times the points of the layer as thick just above it, and of the one just
    below. A wall goes on above or below any slice of it."""
    half = max(2.0 * FLOOR_PLANE_TOL_REL * level, 2.0 * VOXEL_M)
    r = (q @ normal + distance) / half
    on, above, below = (int(((r >= lo) & (r < lo + 2.0)).sum()) for lo in (-1.0, 1.0, -3.0))
    return on >= FLOOR_STAND_OUT * max(above, below)


def horizontal_plane(q: Array, h0: float, band: float = FLOOR_BAND_REL, seed: int = 0
                     ) -> tuple[Array, float, int, float, int] | None:
    """The plane (RANSAC, normal within ``FLOOR_TILT_DEG`` of vertical) among the points near
    height ``-h0``, or None: its unit normal (z up), fitted among the points
    within ``band`` of ``h0`` (relative; a sample of ``FLOOR_SAMPLE`` of them, by ``seed``), then
    its distance to the origin, its support (all the points of ``q`` within the fit's tolerance of
    the plane, wherever they lie along it: the slice near ``h0`` of a plane that tilts counts
    the whole plane), its level and last the fit's inliers among its sample. Its level: how far its
    inliers lie below z 0 on average (their centre's depth: the plane's height where it was seen, at
    the points' most common height ``h0``, whatever its tilt and wherever the origin is; never the
    height of other points that the plane, carried on, would cross). Only a large plane counts
    (map.md §2 "Floor check": a measurable floor plane): its inliers spread over two axes (the
    second singular value of their spread at least ``FLOOR_EXTENT_REL`` × ``h0`` and
    ``FLOOR_FLAT_RATIO`` times the third) and their own normal (the SVD's) within
    ``FLOOR_TILT_DEG`` of vertical; a horizontal slice of a wall is none."""
    near = q[np.abs(-q[:, 2] - h0) <= band * h0]
    if len(near) < FLOOR_MIN_POINTS // 2:
        return None
    rng = np.random.default_rng(seed)
    best: tuple[int, Array, float] | None = None
    tol = FLOOR_PLANE_TOL_REL * h0
    if len(near) > FLOOR_SAMPLE:
        near = near[rng.integers(0, len(near), FLOOR_SAMPLE)]
    for _ in range(FLOOR_RANSAC):
        a, b, c = near[rng.integers(0, len(near), 3)]
        nrm = np.cross(b - a, c - a)
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm = nrm / np.linalg.norm(nrm)
        if abs(nrm[2]) < math.cos(math.radians(FLOOR_TILT_DEG)):
            continue
        d = -float(nrm @ a)
        cnt = int((np.abs(near @ nrm + d) < tol).sum())
        if best is None or cnt > best[0]:
            best = (cnt, nrm, d)
    if best is None or best[0] < FLOOR_MIN_POINTS // 2:
        return None
    _, nrm, d = best
    inl = near[np.abs(near @ nrm + d) < tol]
    c0 = inl.mean(axis=0)
    _, sv, Vt = np.linalg.svd(inl - c0, full_matrices=False)
    nrm = Vt[2] * np.sign(Vt[2][2])
    if sv[1] / math.sqrt(len(inl)) < FLOOR_EXTENT_REL * h0 or sv[1] < FLOOR_FLAT_RATIO * sv[2] \
            or abs(nrm[2]) < math.cos(math.radians(FLOOR_TILT_DEG)):
        return None
    support = int((np.abs((q - c0) @ nrm) < tol).sum())
    return nrm, float(abs(nrm @ c0)), support, float(-c0[2]), len(inl)


def _near_standpoints(pts: Array, centres: Array) -> NDArray[np.bool_]:
    """The points of ``pts`` within ``FLOOR_NEAR_M`` horizontally of a camera centre of
    ``centres`` (none without one)."""
    out = np.zeros(len(pts), bool)
    for c in centres:
        out |= np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) <= FLOOR_NEAR_M
    return out


def kept_floor(prev: float | None, z: float | None, sigma: float) -> float | None:
    """A map's floor across updates (map.md §6 "Floor across updates"; every map
    and engine): the previous state's ``floor_z_m`` ``prev`` while the new estimate ``z`` lies
    within max(0.06 m, 3 × its ``floor_sigma_m`` ``sigma``) of it, else ``z``."""
    if z is None or prev is None or abs(z - prev) > floor_band_m(sigma):
        return z
    return prev


def floor_spread(z: NDArray[Any], floor: float) -> float:
    """``floor_sigma_m`` of a floor at ``floor`` among point heights ``z`` (map.md §6 "Floor
    sigma"): a robust standard deviation, 1.4826 × the median absolute deviation, of
    the heights of the floor's points (those within ``FLOOR_SPREAD_M`` of its level), not a
    half-width and not the uncertainty of their mean, so that the floor band of map.md §5-§6
    holds the floor's noise and drift; ``FLOOR_SIGMA_DEFAULT_M`` with fewer than
    ``FLOOR_MIN_POINTS`` such points. The points are the kept frames' (the floor check, map.md
    §2, keeps the others out of the cloud)."""
    z = np.asarray(z, np.float64)
    near = z[np.isfinite(z) & (np.abs(z - floor) <= FLOOR_SPREAD_M)]
    if near.size < FLOOR_MIN_POINTS:
        return FLOOR_SIGMA_DEFAULT_M
    return round(1.4826 * float(np.median(np.abs(near - np.median(near)))), 4)


def lowest_layer(z: NDArray[Any], below: float) -> float | None:
    """The floor among heights ``z`` (all lower than ``below``): the lowest of ``FLOOR_BINS``
    bins between their 1st percentile and ``below`` that holds ``FLOOR_PEAK_SHARE`` of the
    fullest, as the median of it and its neighbours. None with fewer than ``FLOOR_MIN_POINTS``."""
    z = np.asarray(z, np.float64)
    z = z[np.isfinite(z) & (z < below)]
    if z.size < FLOOR_MIN_POINTS:
        return None
    lo = float(np.percentile(z, 1))
    hist, edges = np.histogram(z, bins=FLOOR_BINS, range=(lo, below))
    i = int(np.argmax(hist >= FLOOR_PEAK_SHARE * hist.max()))
    near = z[(z >= edges[max(i - 1, 0)]) & (z <= edges[min(i + 2, FLOOR_BINS)])]
    return float(np.median(near))


# -- features -------------------------------------------------------------------------------------


@dataclass
class Features:
    kps: NDArray[np.float32]  # N x 2, pixels of the canonical image
    desc: NDArray[np.uint8]  # N x 128, RootSIFT quantised


def features(rgb: NDArray[np.uint8], ignore: NDArray[np.bool_] | None = None) -> Features:
    """SIFT keypoints and RootSIFT descriptors of a canonical image, none on ``ignore``, which
    is filled first (``core.images.filled``: no keypoint on the body's outline)."""
    gray = cv2.cvtColor(filled(rgb, ignore), cv2.COLOR_RGB2GRAY)
    mask = None if ignore is None else (~ignore).astype(np.uint8) * 255
    sift: Any = cv2.SIFT_create(nfeatures=MAX_FEATURES,  # type: ignore[attr-defined]
                                contrastThreshold=SIFT_CONTRAST)
    kps, desc = sift.detectAndCompute(gray, mask)
    if desc is None or not len(kps):
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    d = desc.astype(np.float32)
    d = np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-7))
    return Features(np.array([k.pt for k in kps], np.float32),
                    np.clip(np.round(d * ROOTSIFT_QUANT), 0, 255).astype(np.uint8))


def duplicate_among(camera_id: str, T: Array, feats: Features | None,
                    cands: list[tuple[str, str, Array, Callable[[], Features | None]]]
                    ) -> str | None:
    """The pose duplicate's test (api.md §4), shared by every engine and the dry run: the first
    candidate ``(name, camera_id, pose, its features)`` of camera ``camera_id`` within
    ``duplicate_limits`` of pose ``T`` whose image the frame's (``feats``) agrees with
    (``images_agree``); without ``feats``, the pose alone. None when there is none."""
    lim_m, lim_deg = duplicate_limits()
    for name, cid, U, theirs in cands:
        if cid != camera_id:
            continue
        dp, dr = pose_residual(U, T)
        if dp > lim_m or dr > lim_deg:
            continue
        if feats is not None:
            other = theirs()
            if other is None or not images_agree(feats, other):
                continue
        return name
    return None


def images_agree(a: Features, b: Features) -> bool:
    """Whether image ``a`` agrees with image ``b`` as a pose duplicate's must (api.md §4): at
    least ``DUPLICATE_REMATCH`` of its features re-matched (ratio test) in ``b``; no detection
    is run. A view whose scene changed re-matches less, so the later observation is registered
    and wins (map.md §3; README "Duplicates")."""
    if not len(a.kps):
        return False
    ia, _ = match(b.desc, a.desc)
    return len(ia) >= DUPLICATE_REMATCH * len(a.kps)


def match(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Ratio-test matches from ``a`` to ``b``, one per keypoint of ``b`` (the closest)."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a.astype(np.float32), b.astype(np.float32), k=2)
    best: dict[int, tuple[float, int]] = {}
    for m, n in knn:
        if m.distance < RATIO * n.distance:
            j = int(m.trainIdx)
            if j not in best or m.distance < best[j][0]:
                best[j] = (float(m.distance), int(m.queryIdx))
    ia = np.array([v[1] for v in best.values()], np.intp)
    ib = np.array(list(best.keys()), np.intp)
    return ia, ib


@dataclass
class Epipolar:
    """The epipolar inliers of two frames' matches (``epipolar``): their pixels and unit rays in
    each image, the essential matrix and the fit's threshold (normalised image units)."""

    ua: Array
    ub: Array
    ra: Array
    rb: Array
    E: Array
    thr: float


def epipolar(a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics) -> Epipolar | None:
    """Two frames' SIFT matches (``match``) that agree with some relative pose (essential matrix,
    RANSAC): None below ``EPIPOLAR_MIN_MATCHES``. The largest consensus: the first of
    ``epipolar_hypotheses``."""
    return next(epipolar_hypotheses(a, Ka, b, Kb, 1), None)


def epipolar_hypotheses(a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics,
                        k: int = EPIPOLAR_HYPOTHESES, then: int = EPIPOLAR_MIN_MATCHES
                        ) -> Iterator[Epipolar]:
    """Up to ``k`` sequential epipolar hypotheses of two frames' matches, lazily: the largest
    RANSAC consensus, then the largest among the matches the earlier ones left, while at least
    ``EPIPOLAR_MIN_MATCHES`` (after the first: ``then``) remain and agree. Repetitive or
    symmetric content (a square tile lattice) can make the largest one a false geometry (map.md
    §1 "Measurable pair")."""
    ib, ia = match(b.desc, a.desc)  # one per keypoint of a
    least = EPIPOLAR_MIN_MATCHES
    if len(ia) < least:
        return
    ua, ub = a.kps[ia].astype(np.float64), b.kps[ib].astype(np.float64)
    ra, rb = rays(Ka, ua), rays(Kb, ub)
    thr = REPROJ_PX * Ka.width / REF_WIDTH / Ka.fx
    left = np.arange(len(ia))
    for _ in range(k):
        if len(left) < least:
            return
        E, mask = cv2.findEssentialMat(ra[left, :2], rb[left, :2], np.eye(3), cv2.RANSAC, 0.999,
                                       thr)
        if E is None or mask is None or int(mask.sum()) < least:
            return
        inl = mask.ravel().astype(bool)
        i = left[inl]
        yield Epipolar(ua[i], ub[i], ra[i], rb[i], np.asarray(E[:3], np.float64), thr)
        left = left[~inl]
        least = then


def cell_share(uv: Array, K: Intrinsics) -> float:
    """The 8 x 8 inlier-cell coverage of an image (map.md §1 "Overlap"): the share of its
    ``OVERLAP_GRID`` x ``OVERLAP_GRID`` cells holding at least one of the pixels ``uv``."""
    cx = np.clip((uv[:, 0] / K.width * OVERLAP_GRID).astype(int), 0, OVERLAP_GRID - 1)
    cy = np.clip((uv[:, 1] / K.height * OVERLAP_GRID).astype(int), 0, OVERLAP_GRID - 1)
    return len(set(zip(cx.tolist(), cy.tolist(), strict=True))) / float(OVERLAP_GRID ** 2)


def edge_free(depth: NDArray[np.float32]) -> NDArray[np.bool_]:
    """Valid depth samples off depth edges (their 3x3 neighbourhood within ``EDGE_REL``)."""
    d = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    hi = cv2.dilate(d, k)
    lo = cv2.erode(np.where(d > 0, d, np.float32(1e9)).astype(np.float32), k)
    out: NDArray[np.bool_] = (d > 0) & (lo > 0) & (hi <= lo * (1.0 + EDGE_REL))
    return out


def _depth_span(depth: NDArray[np.float32], size: int | tuple[int, int]) -> NDArray[np.float32]:
    """The difference between the largest and the smallest depth of the ``size`` (a square's
    side, or rows and columns) pixels around each one (0 where any of them has none)."""
    k = np.ones(size if isinstance(size, tuple) else (size, size), np.uint8)
    d = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float32)
    lo = np.asarray(cv2.erode(d, k), np.float32)
    out: NDArray[np.float32] = np.where(lo > 0, np.asarray(cv2.dilate(d, k)) - lo, 0.0
                                        ).astype(np.float32)
    return out


def surface_reach(depth: NDArray[np.float32], K: Intrinsics) -> NDArray[np.float32]:
    """Per pixel, how far away its surface is for the detail the view has of it: the depth over
    the cosine of the angle between the surface's normal and the optical axis. A wall seen aslant
    counts as farther than one seen head-on from the same place."""
    across = (SLOPE_PX - 1) * depth / K.fx  # the window's width on the surface's plane
    tan = _depth_span(depth, SLOPE_PX) / np.maximum(across, 1e-6)
    out: NDArray[np.float32] = (depth * np.sqrt(1.0 + tan * tan)).astype(np.float32)
    return out


def _lattice(depth: NDArray[np.float32], K: Intrinsics, multi_view: bool) -> NDArray[np.bool_]:
    """The samples of a depth grid that are fused: every ``FUSE_STRIDE``-th column and row. Where
    a multi-view engine's surface would fall into dots at that (its samples more than
    ``SPARSE_VOXELS`` apart), every one: along both axes on a far surface, along the one the depth
    changes on where it is seen aslant, as the walls and the floor of a corridor are."""
    out = np.ones(depth.shape, bool)
    for axis, f in enumerate((K.fy, K.fx)):
        on = np.zeros(depth.shape, bool)
        on[(slice(None),) * axis + (slice(None, None, FUSE_STRIDE),)] = True
        if multi_view:
            window = (SLOPE_PX, 1) if axis == 0 else (1, SLOPE_PX)
            step = np.hypot(depth / f, _depth_span(depth, window) / (SLOPE_PX - 1))
            on |= FUSE_STRIDE * step > SPARSE_VOXELS * VOXEL_M
        out &= on
    return out


def fusion_range_m(depth: NDArray[np.float32]) -> float:
    """How far the depth grid of a multi-view engine is fused (metres): ``MULTI_VIEW_MEDIANS``
    times its median, within [``FUSE_MAX_DEPTH_M``, ``MULTI_VIEW_MAX_DEPTH_M``]."""
    v = depth[np.isfinite(depth) & (depth > 0)]
    return float(np.clip(MULTI_VIEW_MEDIANS * np.median(v), FUSE_MAX_DEPTH_M,
                         MULTI_VIEW_MAX_DEPTH_M)) if v.size else FUSE_MAX_DEPTH_M


def valid_depth(depth: NDArray[np.float32], max_m: float = FUSE_MAX_DEPTH_M
                ) -> NDArray[np.bool_]:
    """The finite samples of a depth grid from ``MIN_DEPTH_M`` to ``max_m`` (a depth image's
    ``DEPTH_VALID_RANGE_M`` by default)."""
    lo, hi = MIN_DEPTH_M, max_m
    out: NDArray[np.bool_] = np.isfinite(depth) & (depth >= lo) & (depth <= hi)
    return out


def sample_depth(depth: NDArray[np.float32], K_grid: Intrinsics, K: Intrinsics,
                 uv: NDArray[Any]) -> NDArray[np.float32]:
    """The depth grid's value at image pixels ``uv`` (nearest; NaN off the grid, invalid or on
    a depth edge)."""
    ok = edge_free(depth)
    g, _ = project(rays(K, uv), K_grid.K())
    u = np.round(g[:, 0]).astype(np.intp)
    v = np.round(g[:, 1]).astype(np.intp)
    h, w = depth.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full(len(uv), np.nan, np.float32)
    uu, vv = u[inside], v[inside]
    good = ok[vv, uu]
    vals = np.where(good, depth[vv, uu], np.nan).astype(np.float32)
    out[inside] = vals
    return out


# -- robust pose estimation -----------------------------------------------------------------------


@dataclass
class Solve:
    """A refined pose: rotation, centre, 6x6 covariance (rotation vector, centre) and the
    reprojection inliers."""

    R: Array
    c: Array
    cov: Array
    inliers: NDArray[np.bool_]

    @property
    def T(self) -> Array:
        return pose(self.R, self.c)

    def sigmas(self) -> tuple[float, float]:
        """Position (m) and rotation (deg) sigmas from the covariance, 3-D RMS (api.md §6
        "Sigma convention": σ² the trace of the block)."""
        sp = math.sqrt(max(float(np.trace(self.cov[3:, 3:])), 0.0))
        sr = math.degrees(math.sqrt(max(float(np.trace(self.cov[:3, :3])), 0.0)))
        return sp, sr


def _project(R: Array, c: Array, X: Array, K: Intrinsics, directions: bool) -> Array:
    """Pixels of world points (or directions) in the camera ``R``, ``c``; a point behind the
    camera lands far off the image."""
    uv, _ = project((X - (0.0 if directions else c)) @ R, K.K())  # camera frame: R^T (X - c)
    out: Array = np.nan_to_num(uv, nan=BEHIND_PX)
    return out


def pnp(X: Array, uv: Array, K: Intrinsics, thr_px: float, seed: int = 0
        ) -> tuple[Array, Array, NDArray[np.bool_]] | None:
    """RANSAC PnP: (R, c, inliers) of the camera seeing world points ``X`` at ``uv``."""
    if len(X) < 6:
        return None
    cv2.setRNGSeed(seed)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X.astype(np.float64), uv.astype(np.float64), K.K(), None, iterationsCount=1000,
        reprojectionError=float(thr_px), confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < 6:
        return None
    Rcw, _ = cv2.Rodrigues(rvec)
    R = Rcw.T
    c = -R @ tvec.ravel()
    mask = np.zeros(len(X), bool)
    mask[inl.ravel()] = True
    return np.asarray(R, np.float64), np.asarray(c, np.float64), mask


def rotation_ransac(d_world: Array, b_cam: Array, thr_rad: float, seed: int = 0,
                    iterations: int = 300) -> tuple[Array, NDArray[np.bool_]] | None:
    """RANSAC rotation ``R`` with ``R b_cam ≈ d_world`` (unit rows), from pairs."""
    n = len(d_world)
    if n < 3:
        return None
    rng = np.random.default_rng(seed)
    best: tuple[int, Array] | None = None
    cos_thr = math.cos(thr_rad)
    for _ in range(iterations):
        i, j = rng.choice(n, 2, replace=False)
        if float(np.dot(b_cam[i], b_cam[j])) > math.cos(math.radians(1.0)):
            continue
        R = kabsch(b_cam[[i, j]], d_world[[i, j]])
        cnt = int(((b_cam @ R.T * d_world).sum(1) > cos_thr).sum())
        if best is None or cnt > best[0]:
            best = (cnt, R)
    if best is None:
        return None
    R = best[1]
    for _ in range(3):
        inl = (b_cam @ R.T * d_world).sum(1) > cos_thr
        if inl.sum() < 3:
            return None
        R = kabsch(b_cam[inl], d_world[inl])
    inl = (b_cam @ R.T * d_world).sum(1) > cos_thr
    return R, inl


@dataclass
class Refs:
    """The reference keyframes of a frame's matches: centres, the sigma of each one's depth
    scale and its median depth."""

    c: Array  # n x 3
    scale_sigma: Array  # n
    median: Array  # n
    # each one's per-point relative depth noise (the floor points' height sigma, map.md §2): a
    # depth image's ``DEPTH_NOISE_REL``, else ``DEPTH_POINT_SIGMA_REL``; None: the latter for all
    point_sigma: Array | None = None
    # each one's lifting scale over its own floor-check scale (``AnchoredMap._floor_ratio``): its
    # lifted floor lies this many times its camera height below it; None: 1 for all
    floor_ratio: Array | None = None


def refine_pose(R0: Array, c0: Array, uv: Array, X: Array, d: Array, ref: NDArray[np.intp],
                refs: Refs, K: Intrinsics, *, fix_centre: bool = False) -> tuple[Solve, Array]:
    """The pose of a frame (stored poses fixed) on its matches to reference keyframes: a robust
    Gauss-Newton (Huber at 2 sigmas) over the rotation, the centre (unless ``fix_centre``) and
    one log depth scale per reference, with

    * a lifted point (``X`` finite) reprojected after its reference's depth scale; its noise is
      the pixel noise and its own depth noise times the parallax its reference's distance gives;
    * a match without depth reprojected as a direction (``d``), its noise grown by the full
      parallax of its reference's distance (exact for a camera turning in place);
    * each reference's depth scale held at 1 by its sigma (a depth image's, the monocular
      scale's), so one wrong depth scale moves the centre along its distance to that reference
      only as far as the other factors let it.

    Returns the solve (its covariance: rotation vector, centre) and the depth scales."""
    n_ref = len(refs.c)
    n_pose = 3 if fix_centre else 6
    n = n_pose + n_ref
    has = np.isfinite(X).all(axis=1)
    Xh = np.where(has[:, None], X, 0.0)
    f = math.sqrt(K.fx * K.fy)
    px = PIXEL_SIGMA * K.width / REF_WIDTH
    cr = refs.c[ref]

    def unpack(p: Array) -> tuple[Array, Array, Array]:
        R = exp_so3(p[:3]) @ R0
        c = c0 if fix_centre else c0 + p[3:6]
        return R, c, np.exp(p[n_pose:])

    def sigmas(c: Array) -> Array:
        b = np.linalg.norm(c - cr, axis=1) / refs.median[ref]
        return np.sqrt(px ** 2 + (f * b * np.where(has, DEPTH_NOISE_REL, 1.0)) ** 2)

    def obs(p: Array, sig: Array) -> Array:
        R, c, sc = unpack(p)
        Xs = cr + sc[ref][:, None] * (Xh - cr)
        pred = np.where(has[:, None], _project(R, c, Xs, K, False),
                        _project(R, c, d, K, True))
        return ((pred - uv) / sig[:, None]).ravel()

    def extra(p: Array) -> Array:
        out: Array = p[n_pose:] / refs.scale_sigma
        return out

    p = np.zeros(n)
    eps = 1e-6
    sig = sigmas(c0)
    w = np.ones(len(uv))
    J = np.zeros((2 * len(uv), n))
    Je = np.zeros((0, n))
    for _ in range(GN_ITERATIONS):
        sig = sigmas(unpack(p)[1])
        r = obs(p, sig)
        re = extra(p)
        e = np.hypot(r[0::2], r[1::2])
        w = np.where(e <= HUBER_SIGMAS, 1.0, HUBER_SIGMAS / np.maximum(e, 1e-12))
        J = np.zeros((len(r), n))
        Je = np.zeros((len(re), n))
        for k in range(n):
            q = p.copy()
            q[k] += eps
            J[:, k] = (obs(q, sig) - r) / eps
            Je[:, k] = (extra(q) - re) / eps
        W = np.repeat(w, 2)
        H = J.T @ (W[:, None] * J) + Je.T @ Je
        delta = -np.linalg.solve(H + 1e-9 * np.eye(n), J.T @ (W * r) + Je.T @ re)
        p = p + delta
        if float(np.abs(delta).max()) < 1e-9:
            break
    r = obs(p, sig)
    e = np.hypot(r[0::2], r[1::2])
    inl = e <= 3.0
    chi = float(np.mean(e[inl] ** 2) / 2.0) if inl.sum() > n else 1.0
    W = np.repeat(w, 2)
    H = J.T @ (W[:, None] * J) + Je.T @ Je
    cov = np.linalg.inv(H + 1e-9 * np.eye(n)) * max(chi, 1.0)
    cov6 = np.zeros((6, 6))
    cov6[:n_pose, :n_pose] = cov[:n_pose, :n_pose]
    R, c, sc = unpack(p)
    return Solve(R, c, cov6, inl), sc


# -- depth agreement ------------------------------------------------------------------------------


def backproject(depth: NDArray[np.float32], K: Array, side: int = SAMPLE_SIDE) -> Array:
    """Camera-frame points of a depth map (3x3 ``K`` of its grid), on a grid of at most
    ``side`` per axis."""
    h, w = depth.shape
    step = max(1, math.ceil(max(h, w) / side))
    vs, us = np.mgrid[step // 2:h:step, step // 2:w:step]
    z = depth[vs, us].astype(np.float64)
    ok = np.isfinite(z) & (z > MIN_DEPTH_M)
    z, us, vs = z[ok], us[ok], vs[ok]
    out: Array = unproject_pixels(us + 0.5, vs + 0.5, z, K)
    return out


@dataclass
class DepthRef:
    """A reference view of a depth agreement: a pose and a metric depth on its grid (3x3), and
    the engine's key of its view (the registration gate's ambiguous pairs, ``register_ma``)."""

    T: Array
    depth: NDArray[np.float32]
    K: Array
    key: str = ""


@dataclass
class Agreement:
    points: int
    agree: int
    conflict: int
    median_ratio: float = 1.0  # median ratio of the references' depth to the points' there

    @property
    def overlap(self) -> float:
        return (self.agree + self.conflict) / self.points if self.points else 0.0

    @property
    def agreement(self) -> float:
        n = self.agree + self.conflict
        return self.agree / n if n else 0.0

    @property
    def confirmed(self) -> bool:
        return (self.agree >= MIN_AGREEING and self.overlap >= MIN_OVERLAP
                and self.agreement >= MIN_AGREEMENT)


def agreement(points_cam: Array, T: Array, refs: list[DepthRef], tol: float) -> Agreement:
    """How the camera-frame points of a frame at pose ``T`` agree with the references' depth: a
    point agrees when some reference sees it within ``tol`` (relative) of its depth, and
    conflicts when references see it but none agrees (in front of their surface, or behind it:
    the small baselines of a robot's frames leave little to occlusion)."""
    n = len(points_cam)
    if not n or not refs:
        return Agreement(n, 0, 0)
    X = points_cam @ T[:3, :3].T + T[:3, 3]
    agree = np.zeros(n, bool)
    conflict = np.zeros(n, bool)
    best = np.full(n, np.inf)
    ratio = np.full(n, np.nan)
    for r in refs:
        Xr = (X - r.T[:3, 3]) @ r.T[:3, :3]
        z = Xr[:, 2]
        front = z > MIN_DEPTH_M
        uv, _ = project(np.where(front[:, None], Xr, 1.0), r.K)
        uv = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0))
        u, v = uv[:, 0].astype(np.int64), uv[:, 1].astype(np.int64)
        h, w = r.depth.shape
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.zeros(n)
        d[inside] = r.depth[v[inside], u[inside]]
        seen = inside & (d > MIN_DEPTH_M) & np.isfinite(d)
        rel = np.where(seen, (z - d) / np.where(seen, d, 1.0), 0.0)
        agree |= seen & (np.abs(rel) <= tol)
        conflict |= seen & (np.abs(rel) > tol)
        closer = seen & (np.abs(z - d) < best)
        ratio = np.where(closer, d / np.where(seen, z, 1.0), ratio)
        best = np.where(closer, np.abs(z - d), best)
    conflict &= ~agree
    seen_any = np.isfinite(best)
    if not seen_any.any():
        return Agreement(n, int(agree.sum()), int(conflict.sum()))
    return Agreement(n, int(agree.sum()), int(conflict.sum()),
                     float(np.median(ratio[seen_any])))


@dataclass(frozen=True)
class DepthCounts:
    """One way of a depth agreement (``depth_counts``): view ``p``'s depth points and how many
    of them view ``q`` sees agree, see through (a contradiction), occluded (behind its surface:
    they tell nothing) or outside (its image, its front or its depth range)."""

    points: int
    agree: int
    through: int
    occluded: int
    outside: int

    @property
    def ratio(self) -> float:
        """The agreeing share of those that agree or contradict (0 without any)."""
        n = self.agree + self.through
        return self.agree / n if n else 0.0

    @property
    def passes(self) -> bool:
        """This way of the depth confirmation (``depth_confirmed``)."""
        return self.agree >= MIN_AGREEING \
            and self.agree >= DEPTH_CONFIRM_AGREEMENT * (self.agree + self.through)

    def text(self) -> str:
        """For the service log: agree, through, occluded, outside, of points, the ratio."""
        return (f"agree {self.agree} through {self.through} occluded {self.occluded} outside "
                f"{self.outside} of {self.points} = {self.ratio:.3f}")


def depth_counts(p: DepthRef, q: DepthRef, tol: float, margin_m: float = 0.0) -> DepthCounts:
    """View ``p``'s depth points (``backproject``) at its pose, seen by view ``q`` (map.md §1
    "Depth agreement"): how many agree with ``q``'s depth within ``tol`` (relative, plus
    ``margin_m`` metres: the depth-consistency limit's committed sigmas, map.md §4) and how many
    lie in front of ``q``'s surface by more than that — ``q`` would see through them, a
    contradiction. A point behind ``q``'s surface is occluded there and tells nothing (the wide
    baselines of frames around an object); so does a point outside ``q``'s image, behind ``q``,
    or where ``q`` measures no depth inside ``DEPTH_VALID_RANGE_M`` (its depth range)."""
    X = backproject(p.depth, p.K) @ p.T[:3, :3].T + p.T[:3, 3]
    Xq = (X - q.T[:3, 3]) @ q.T[:3, :3]
    z = Xq[:, 2]
    front = z > MIN_DEPTH_M
    uv, _ = project(np.where(front[:, None], Xq, 1.0), q.K)
    uv = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0))
    u, v = uv[:, 0].astype(np.int64), uv[:, 1].astype(np.int64)
    h, w = q.depth.shape
    inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = np.zeros(len(z))
    d[inside] = q.depth[v[inside], u[inside]]
    lo, hi = DEPTH_VALID_RANGE_M
    seen = inside & np.isfinite(d) & (d >= lo) & (d <= hi)
    band = tol * d + margin_m
    agree = seen & (np.abs(z - d) <= band)
    through = seen & (z < d - band)
    occluded = seen & ~agree & ~through
    return DepthCounts(len(z), int(agree.sum()), int(through.sum()), int(occluded.sum()),
                       int((~seen).sum()))


def depth_check(a: DepthRef, b: DepthRef, tol: float = SENSOR_DEPTH_TOL
                ) -> tuple[bool, DepthCounts, DepthCounts]:
    """``depth_confirmed`` with both ways' counts (``depth_counts``, for the service log)."""
    ab, ba = depth_counts(a, b, tol), depth_counts(b, a, tol)
    return ab.passes and ba.passes, ab, ba


def depth_confirmed(a: DepthRef, b: DepthRef, tol: float = SENSOR_DEPTH_TOL) -> bool:
    """The depth confirmation of two views' relative pose (map.md §1 "Measurable pair", §2 step
    2): each view's depth points at its pose, seen by the other (``depth_counts``), agree within
    ``tol`` for at least ``DEPTH_CONFIRM_AGREEMENT`` of those that agree or that the other would
    see through (at least ``MIN_AGREEING`` agreeing), both ways. Every engine's candidate poses
    and the pairs' two-view fits take this one test."""
    return all(depth_counts(p, q, tol).passes for p, q in ((a, b), (b, a)))


# -- translational twins (map.md §1, §2 step 2) ----------------------------------------------


def predicted_parallax(ua: Array, Ka: Intrinsics, depth: NDArray[np.float32], K_grid: Intrinsics,
                       T_a_b: Array, focal: float) -> float | None:
    """The two-view parallax (map.md §1) a relative pose ``T_a_b`` (b's camera in a's, metric)
    predicts at a's pixels ``ua`` (the pair's epipolar inliers), lifted by a's depth (``depth``
    on the grid ``K_grid``): the median, over those points seen in front of b, of the
    rotation-only residual (the best rotation of the predicted rays, ``kabsch``) times
    ``focal`` (px) over max(sin of the ray's angle to the baseline, ``PARALLAX_SIN_MIN``) — the
    measured parallax's formula (``standpoint._fit``) on the rays the pose predicts. 0 for a
    pose without translation; None with fewer than three such points."""
    z = sample_depth(depth, K_grid, Ka, ua).astype(np.float64)
    ok = np.isfinite(z) & (z > MIN_DEPTH_M)
    P = rays(Ka, ua[ok]) * z[ok, None]
    R, t = T_a_b[:3, :3], T_a_b[:3, 3]
    xb = (P - t) @ R  # in b's camera: R^T (P - t)
    front = xb[:, 2] > MIN_DEPTH_M
    if int(front.sum()) < 3:
        return None
    if float(np.linalg.norm(t)) < 1e-9:
        return 0.0
    da, db = unit(P[front]), unit(xb[front])
    Q = kabsch(db, da)
    ang = np.arccos(np.clip(np.sum((db @ Q.T) * da, axis=1), -1.0, 1.0))
    sin = np.sqrt(np.clip(1.0 - (da @ unit(t)) ** 2, 0.0, 1.0))
    return float(np.median(ang * focal / np.maximum(sin, PARALLAX_SIN_MIN)))


def parallax_matches(predicted: float | None, measured: float) -> bool:
    """Whether a predicted two-view parallax matches the measured one within its noise
    (``PARALLAX_K`` x (``PARALLAX_NOISE_PX`` + ``PARALLAX_NOISE_REL`` x measured), README
    "Translational twins"); a pose that predicts none does not."""
    return predicted is not None and abs(predicted - measured) <= PARALLAX_K * (
        PARALLAX_NOISE_PX + PARALLAX_NOISE_REL * measured)


def twins(centres: list[Array]) -> bool:
    """Whether two of the positions lie at least ``TWIN_MIN_M`` apart (map.md §1 "Translational
    twins": the hypotheses share the rotation, their caller's test)."""
    return any(float(np.linalg.norm(p - q)) >= TWIN_MIN_M
               for k, p in enumerate(centres) for q in centres[k + 1:])


def one_position(picked: list[int], centres: list[Array]) -> int | None:
    """The first of ``picked`` when all of them lie within ``TWIN_MIN_M`` of it (one position),
    else None (twins remain, or nothing was picked)."""
    if not picked or twins([centres[k] for k in picked]):
        return None
    return picked[0]


def twin_pick(measured: float, predicted: list[float | None], centres: list[Array]
              ) -> int | None:
    """Translational twins separated by their parallax (map.md §1): the first hypothesis
    whose predicted two-view parallax matches the pair's measured one (``parallax_matches``),
    when those that match share one position (``one_position``); None when the parallax cannot
    separate them (none matches, or twins match alike): the pair is ambiguous."""
    return one_position([k for k, p in enumerate(predicted) if parallax_matches(p, measured)],
                        centres)


def one_geometry(picked: list[int], Rs: list[Array], centres: list[Array]) -> int | None:
    """The first of ``picked`` when all of them share its rotation (within
    ``SYMMETRIC_MIN_DEG``) and position (within ``TWIN_MIN_M``): one geometry; else None."""
    if not picked:
        return None
    k0 = picked[0]
    if any(rot_deg(Rs[k0].T @ Rs[k]) >= SYMMETRIC_MIN_DEG
           or float(np.linalg.norm(centres[k] - centres[k0])) >= TWIN_MIN_M for k in picked):
        return None
    return k0


def parallax_plausible(measured: float, predicted: list[float | None]) -> bool:
    """Whether a pair's measured two-view parallax is plausible for its hypotheses (map.md §1
    "Symmetric scenes"): not above the largest parallax they predict (each from its own
    baseline and the depths) times ``PARALLAX_PLAUSIBLE_MARGIN``; a measurement far above what
    the baselines and depths allow is a false consensus. False when none predicts one."""
    known = [p for p in predicted if p is not None]
    return bool(known) and measured <= PARALLAX_PLAUSIBLE_MARGIN * max(known)


def rotated_pick(measured: float, predicted: list[float | None], Rs: list[Array],
                 centres: list[Array]) -> int | None:
    """Hypotheses whose rotations lie ``SYMMETRIC_MIN_DEG`` or more apart, all depth-confirmed,
    separated by their parallax (map.md §1 "Symmetric scenes"): when the measured parallax
    is plausible (``parallax_plausible``), the first whose predicted parallax matches it
    (``parallax_matches``), when those that match are one geometry (``one_geometry``); None
    otherwise (implausible, none or distinct ones match): the pair is ambiguous."""
    if not parallax_plausible(measured, predicted):
        return None
    return one_geometry([k for k, p in enumerate(predicted) if parallax_matches(p, measured)],
                        Rs, centres)


def own_floor_plane(depth: NDArray[np.float32], K_grid: Intrinsics, R: Array,
                    expected: float | None, band_m: float) -> tuple[float, Array] | None:
    """A frame's own floor plane (map.md §2 "Floor check"), among the large horizontal planes
    below the camera in its depth levelled by its rotation ``R``: the planes that hold
    ``FLOOR_MIN_SHARE`` of the frame's points (``floor_planes``, their support counted on all
    of them; a sliver is none, however near the height it lies). With an ``expected`` camera
    height:

    * the one nearest it among those within ``band_m`` of it (``floor_band``: the sent
      height's sigma band, a monocular depth's scale bound): a robot on a worktop that also
      sees wider counters below takes the worktop;
    * when none is near, the widest whose height is plausible for it (the scale it implies
      within ``SCALE_RANGE``): a monocular depth's metres are the model's (0.3-3.5 x the truth
      on the client's low camera), so the floor is where the widest plane is, not at the sent
      height.

    Without an expected height, the lowest. As its distance to the camera and its unit normal
    (z up) in the levelled frame. None without one: no measurable floor plane."""
    from oh_my_slam.reconstruction.pointcloud import pixel_points

    ok = edge_free(depth)
    if not ok.any():
        return None
    pts, _ = pixel_points(depth, K_grid, ok)
    planes = floor_planes(pts @ R.T, 0.0, min_share=FLOOR_MIN_SHARE)  # best supported first
    if expected is None:
        return max(planes, key=lambda hn: hn[0], default=None)
    near = [hn for hn in planes if abs(hn[0] - expected) <= band_m]
    if near:
        return min(near, key=lambda hn: abs(hn[0] - expected))
    return next((hn for hn in planes
                 if SCALE_RANGE[0] <= expected / hn[0] <= SCALE_RANGE[1]), None)


def floor_band(kind: str, height_m: float, height_sigma_m: float | None,
               sigma_pos_m: float = 0.0) -> float:
    """How near its expected camera height ``height_m`` a frame's own floor plane is looked for
    before the widest one is taken (``own_floor_plane``): the floor check's bound, ``K_SIGMA``
    x sqrt(height_sigma² + (σ_depth H)² + σ_z²) (σ_depth ``FLOOR_DEPTH_SIGMA_REL``, σ_z =
    ``sigma_pos_m`` / √3; the height sigma defaults to ``DEFAULT_HEIGHT_SIGMA_M``); for a
    monocular depth (``kind`` not ``sensor``) at least the monocular scale bound,
    ``MONO_FLOOR_BOUND_REL`` x the height: a plane the frame could be judged on."""
    hs = height_sigma_m if height_sigma_m else DEFAULT_HEIGHT_SIGMA_M
    bound = K_SIGMA * math.sqrt(hs ** 2 + (FLOOR_DEPTH_SIGMA_REL * height_m) ** 2
                                + sigma_pos_m ** 2 / 3.0)
    return bound if kind == "sensor" else max(bound, MONO_FLOOR_BOUND_REL * height_m)


def own_floor(depth: NDArray[np.float32], K_grid: Intrinsics, R: Array, expected: float | None,
              band_m: float) -> float | None:
    """A frame's own camera height above its floor (map.md §2 "Floor check"): the distance of
    ``own_floor_plane``. None without a measurable floor plane."""
    got = own_floor_plane(depth, K_grid, R, expected, band_m)
    return None if got is None else got[0]


def floor_share(depth: NDArray[np.float32], K_grid: Intrinsics, R: Array, height: float,
                normal: Array) -> float:
    """The share of a frame's valid depth pixels (finite and positive: depth edges included) on
    its floor plane (``own_floor_plane``: ``height`` and ``normal``): their distance to the
    plane is within ``FLOOR_PLANE_TOL_REL`` × ``height``, the tolerance the plane was fitted
    with. 0 without a valid pixel."""
    from oh_my_slam.reconstruction.pointcloud import pixel_points

    ok = np.isfinite(depth) & (depth > 0)
    if not ok.any():
        return 0.0
    pts, _ = pixel_points(depth, K_grid, ok)
    near = np.abs((pts @ R.T) @ normal + height) < FLOOR_PLANE_TOL_REL * height
    return float(near.mean())


@dataclass
class FloorCheck:
    """A frame's floor check (``AnchoredMap.floor_check``): whether it keeps its content, the
    factor its depth takes (a monocular frame's own scale over the map's: 1 otherwise), the
    own depth scale it reports (``depth_scale``, raw depth to map metres; None when none was
    applied), and whether it was judged (False: a monocular frame whose own scale lies beyond
    the monocular scale bound, which keeps ``k`` and its pose but gives no content:
    ``floor_not_judged``)."""

    ok: bool = True
    factor: float = 1.0
    scale: float | None = None
    judged: bool = True


def floor_verdict(kind: str, height_m: float | None, height_sigma_m: float | None, T: Array,
                  sigma_pos_m: float, depth: NDArray[np.float32], K_grid: Intrinsics,
                  rel: float = 1.0) -> FloorCheck:
    """The floor check (map.md §2) of a frame's depth (map metres) at its committed
    pose ``T``: with a sent height H and a measurable floor plane in its own depth
    (``own_floor``) at height h_f,

    * a depth image (``kind`` sensor) whose |h_f − H| exceeds ``K_SIGMA`` × sqrt(height_sigma² +
      (σ_depth H)² + σ_z²) (σ_depth ``FLOOR_DEPTH_SIGMA_REL``, σ_z = ``sigma_pos_m`` / √3) gives
      no content;
    * a monocular depth takes its own scale, H / h_f times its depth (``FloorCheck.factor``;
      ``rel``: its depth's scale over the map's monocular scale ``k``), in place of the map's; an
      own scale more than ``MONO_FLOOR_BOUND_REL`` from ``k`` is not judged: the frame
      keeps ``k``, its pose and its registration, but its content is excluded
      (``FloorCheck.judged`` False, ``Keyframe.floor_withheld``).

    Not checked (kept as it is) without a height, a depth or such a plane; the height sigma
    defaults to ``DEFAULT_HEIGHT_SIGMA_M``. The caller decides whether the map has a floor."""
    if height_m is None or height_m <= 0 or kind == "none":
        return FloorCheck()
    h = own_floor(depth, K_grid, T[:3, :3], height_m,
                  floor_band(kind, height_m, height_sigma_m, sigma_pos_m))
    if h is None:
        return FloorCheck()
    if kind == "sensor":
        if abs(h - height_m) > floor_band(kind, height_m, height_sigma_m, sigma_pos_m):
            log.info("floor check: its own floor %.3f m below the camera, %.3f m sent", h,
                     height_m)
            return FloorCheck(False)
        return FloorCheck()
    factor = height_m / h
    if abs(rel * factor - 1.0) > MONO_FLOOR_BOUND_REL:
        log.info("floor check: its own depth scale %.3f times the map's: not judged, no content",
                 rel * factor)
        return FloorCheck(judged=False)
    return FloorCheck(True, factor, factor)


def depth_image(f: FrameIn) -> NDArray[np.float32] | None:
    """A frame's depth image (on its canonical pixels) with its ignored pixels holding none
    (map.md §2), or None without one."""
    if f.depth is None or not np.count_nonzero(f.depth > 0):
        return None
    m = on_grid(f.ignore, f.depth.shape)
    return f.depth.astype(np.float32) if m is None else np.where(m, 0.0, f.depth).astype(
        np.float32)


# -- the map ---------------------------------------------------------------------------------------


@dataclass
class Keyframe:
    id: str
    name: str
    camera_id: str
    K: Intrinsics
    T: Array
    sigma_pos_m: float
    sigma_rot_deg: float
    depth_kind: str  # "sensor", "mono" or "none"
    k_used: float = 1.0  # the map's depth scale when a mono keyframe was fused
    median_depth: float | None = None  # metres as fused
    method: str = "pnp"
    inliers: int = 0
    # its depth is a multi-view engine's (``register_ma``), solved together with other views' and
    # checked against theirs: fused as far as ``fusion_range_m`` says
    multi_view: bool = False
    # how far its committed position is from what its solve and the map agree on (m:
    # ``Placement.solve_m``, else its own position sigma)
    solve_m: float = 0.0
    # loaded or set while the update runs (kf/<id>.npz)
    feats: Features | None = None
    kdepth: NDArray[np.float32] | None = None  # depth of each keypoint as fused (NaN: none)
    descriptor: NDArray[np.float32] | None = None
    # set while the update runs, written with it: the depth grid as fused and the image
    grid: NDArray[np.float32] | None = None
    K_grid: Intrinsics | None = None
    rgb: NDArray[np.uint8] | None = None
    # its ignored pixels on the grid (map.md §2 "Ignored pixels"; kf/<id>.ignore.png), None: none
    ignore: NDArray[np.bool_] | None = None
    # its committed camera height agrees with the one sent (map.md §2 height gate): False
    # keeps it a reference but out of occupancy, heights and objects
    height_ok: bool = True
    # the camera height and its sigma sent with it
    height_m: float | None = None
    height_sigma_m: float | None = None
    # the floor check (map.md §2; ``floor_check``): False keeps it registered and a
    # reference but out of the cloud, occupancy, heights and objects. A monocular keyframe's
    # stored depth grid over its raw depth (``grid_scale``: the map's k and its alignment), and,
    # once the check gave it its own scale, the factor its grid takes for good for its content
    # (``floor_factor``, in place of the map's scale change; registration, depth confirmation
    # and scale evidence keep k: ``AnchoredMap._depth_factor``, map.md §2)
    floor_ok: bool = True
    grid_scale: float | None = None
    floor_factor: float | None = None
    # the floor check did not judge it: a monocular keyframe whose own scale lay beyond the
    # monocular scale bound keeps k and its pose, and is never rejected for it, but gives no
    # content, as a frame the check excluded (``floor_withheld``: ``floor_not_judged``, map.md
    # §2)
    floor_unjudged: bool = False
    # marked suspect by the depth-consistency limit (map.md §4: ``standpoint.depth_resolve``):
    # {"contradicted_by": [{name, agree_ratio_keyframe, agree_ratio_frame}]};
    # no reference and never paired again, its pose and content kept (``reference``)
    suspect: dict[str, Any] | None = None
    # its place in the map's order of addition (map.md §3 "Order of addition": later jobs after
    # earlier ones, a job's frames in request order), which the cloud is fused in whatever the
    # registration order (``AnchoredMap._order_added``)
    order: int = 0

    def reference(self) -> bool:
        """Whether it is a registration reference (map.md §2): not marked suspect by the
        depth-consistency limit."""
        return self.suspect is None

    def lifts(self) -> bool:
        """Whether its depth serves later frames (map.md §2 "A floor_not_judged keyframe as a
        reference"): keypoint depth for their lifting and alignment, depth confirmation, scale
        evidence. A keyframe the floor check did not judge stays a reference for image matching
        and pose, its features used without its depth."""
        return not self.floor_unjudged

    def floor_withheld(self) -> bool:
        """Whether the floor check keeps its content out (map.md §2): it excluded the frame
        (``floor_ok``; a depth image out of its bound), or did not judge it (``floor_unjudged``;
        a monocular frame beyond the monocular scale bound: no scale to place its depth with).
        Only the first lists it in ``floor_inconsistent``."""
        return not self.floor_ok or self.floor_unjudged

    def contributes(self) -> bool:
        """Whether it gives content (the cloud, occupancy, heights and objects): never a frame
        the height gate or the floor check failed or did not judge (``height_ok``,
        ``floor_withheld``, map.md §2)."""
        return self.height_ok and not self.floor_withheld()

    @property
    def depth_scale(self) -> float | None:
        """Its content's own depth scale (raw depth to map metres: ``depth_scale`` of its input
        status, api.md §4), the floor check's; None at the map's."""
        if self.floor_factor is None or self.grid_scale is None:
            return None
        return self.grid_scale * self.floor_factor

    @property
    def content_rel(self) -> float:
        """The relative noise of its content's depth: its depth kind's."""
        return SENSOR_DEPTH_REL if self.depth_kind == "sensor" else MONO_DEPTH_REL

    @property
    def own_scale_sigma(self) -> float | None:
        """The relative sigma of its own depth scale (``depth_scale``: the sent camera height
        over its floor's height, so the height's relative sigma, ``DEFAULT_HEIGHT_SIGMA_M`` when
        it carried none, at least ``MIN_SCALE_SIGMA_REL``), None without one."""
        if self.floor_factor is None or self.grid_scale is None or not self.height_m:
            return None
        return max((self.height_sigma_m or DEFAULT_HEIGHT_SIGMA_M) / self.height_m,
                   MIN_SCALE_SIGMA_REL)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "camera_id": self.camera_id,
                "K": self.K.to_dict(), "T": self.T.tolist(), "sigma_pos_m": self.sigma_pos_m,
                "sigma_rot_deg": self.sigma_rot_deg,
                "depth_kind": self.depth_kind, "k_used": self.k_used,
                "median_depth": self.median_depth, "method": self.method,
                "inliers": self.inliers, "height_ok": self.height_ok,
                "height_m": self.height_m, "height_sigma_m": self.height_sigma_m,
                "K_grid": None if self.K_grid is None else self.K_grid.to_dict(),
                "floor_ok": self.floor_ok, "grid_scale": self.grid_scale,
                "floor_factor": self.floor_factor, "floor_unjudged": self.floor_unjudged,
                "suspect": self.suspect, "solve_m": self.solve_m, "order": self.order,
                "multi_view": self.multi_view}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Keyframe:
        return Keyframe(**{
            **d, "K": Intrinsics.from_dict(d["K"]), "T": np.asarray(d["T"], np.float64),
            "K_grid": None if d["K_grid"] is None else Intrinsics.from_dict(d["K_grid"])})

    @property
    def centre(self) -> Array:
        out: Array = self.T[:3, 3]
        return out


@dataclass
class Cloud:
    """The fused cloud: per occupied ``VOXEL_M`` voxel the sum of its points, of their colours,
    their count, and the best view it had: the smallest distance and ``surface_reach`` of its
    samples (``near``, N x 2; 0: not known)."""

    keys: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))
    xyz: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 3)))
    rgb: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 3)))
    count: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))
    near: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 2), np.float32))

    def __post_init__(self) -> None:
        if len(self.near) != len(self.keys):  # not given
            self.near = np.zeros((len(self.keys), 2), np.float32)

    @staticmethod
    def _keys(p: NDArray[Any]) -> NDArray[np.int64]:
        q = voxel_keys(p, VOXEL_M) + (1 << 20)
        out: NDArray[np.int64] = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
        return out

    def add(self, xyz: NDArray[Any], rgb: NDArray[Any], near: Any = 0.0) -> None:
        """The samples ``xyz`` with their colours, seen as ``near`` says."""
        if not len(xyz):
            return
        keys = np.concatenate([self.keys, self._keys(xyz)])
        uk, inv = np.unique(keys, return_inverse=True)
        n = len(uk)
        sx = np.zeros((n, 3))
        sc = np.zeros((n, 3))
        cnt = np.zeros(n, np.int64)
        m = len(self.keys)
        np.add.at(sx, inv[:m], self.xyz)
        np.add.at(sc, inv[:m], self.rgb)
        np.add.at(cnt, inv[:m], self.count)
        np.add.at(sx, inv[m:], xyz)
        np.add.at(sc, inv[m:], rgb)
        np.add.at(cnt, inv[m:], 1)
        far = np.full((n, 2), np.inf, np.float32)
        np.minimum.at(far, inv[:m], self.near)
        np.minimum.at(far, inv[m:], np.broadcast_to(np.asarray(near, np.float32), (len(xyz), 2)))
        self.keys, self.xyz, self.rgb, self.count, self.near = uk, sx, sc, cnt, far

    def points(self) -> NDArray[np.float64]:
        out: NDArray[np.float64] = self.xyz / np.maximum(self.count, 1)[:, None]
        return out

    def rotated(self, R: Array, t: Array | None = None) -> Cloud:
        """The cloud turned by ``R`` about the origin, then moved by ``t``, its voxels binned
        again."""
        out = Cloud()
        if not len(self.keys):
            return out
        sx = self.xyz @ R.T
        if t is not None:
            sx = sx + self.count[:, None] * np.asarray(t, np.float64)
        uk, inv = np.unique(self._keys(sx / np.maximum(self.count, 1)[:, None]),
                            return_inverse=True)
        n = len(uk)
        out.keys, out.xyz = uk, np.zeros((n, 3))
        out.rgb, out.count = np.zeros((n, 3)), np.zeros(n, np.int64)
        np.add.at(out.xyz, inv, sx)
        np.add.at(out.rgb, inv, self.rgb)
        np.add.at(out.count, inv, self.count)
        out.near = np.full((n, 2), np.inf, np.float32)
        np.minimum.at(out.near, inv, self.near)
        return out

    def drop(self, mask: NDArray[np.bool_]) -> None:
        """Remove the voxels ``mask`` selects (a struck object's place seen through)."""
        keep = ~np.asarray(mask, bool)
        self.keys, self.xyz, self.rgb, self.count, self.near = (
            self.keys[keep], self.xyz[keep], self.rgb[keep], self.count[keep], self.near[keep])

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=self.keys, xyz=self.xyz, rgb=self.rgb.astype(np.float32),
                 count=self.count, near=self.near)
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> Cloud:
        if not path.exists():
            return Cloud()
        with np.load(path) as z:
            return Cloud(z["keys"], z["xyz"], z["rgb"].astype(np.float64), z["count"],
                         z["near"])


@dataclass
class ScaleState:
    """The depth scale ``k`` of monocular keyframes and its evidence."""

    k: float = 1.0
    source: str = "monocular"  # of k: "camera_height" or "monocular"
    sigma_rel: float = MONOCULAR_SIGMA_REL
    heights: list[list[float]] = field(default_factory=list)  # [given m / raw height, sigma rel]
    # the map-frame viewing yaw (deg) of each ``heights`` entry's camera (``direction_spread``)
    height_yaws: list[float] = field(default_factory=list)
    # per registered keyframe, the log of the factor bringing its own depth onto the map's
    # lifted points (``depth_alignment``): the residuals of its depth source, by depth kind
    depth_residuals: dict[str, list[float]] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> ScaleState:
        return ScaleState(**d)

    def residual_spread(self, kind: str) -> float | None:
        """The robust spread (1.4826 MAD) of a depth kind's residuals (``depth_residuals``),
        None with fewer than ``SCALE_EVIDENCE_MIN``."""
        r = np.asarray(self.depth_residuals.get(kind, []), np.float64)
        if len(r) < SCALE_EVIDENCE_MIN:
            return None
        return 1.4826 * float(np.median(np.abs(r - np.median(r))))

    def direction_spread(self) -> float:
        """How the camera heights' scale differs between viewing directions (map.md §1: the
        scale holds in every horizontal direction): each frame's log scale (``_height_votes``)
        binned by its viewing yaw in ``DIRECTION_SECTORS`` sectors, the standard deviation of
        the sectors' medians; 0 with fewer than two sectors."""
        lr, idx = self._height_votes()
        sectors: dict[int, list[float]] = {}
        for v, i in zip(lr.tolist(), idx, strict=True):
            sec = int(((self.height_yaws[i] + 180.0 / DIRECTION_SECTORS) % 360.0)
                      // (360.0 / DIRECTION_SECTORS))
            sectors.setdefault(sec, []).append(v)
        if len(sectors) < 2:
            return 0.0
        return float(np.std([np.median(v) for v in sectors.values()]))

    def _height_votes(self) -> tuple[Array, list[int]]:
        """Per frame, the log scale of its floor, and those frames' indices: each frame offers
        every strong horizontal plane below its camera (``heights``: [sigma_rel, scale per
        plane...]); the scale most frames agree on (the mode of all candidates,
        ``HEIGHT_VOTE_BIN`` wide) picks, in each frame, the candidate nearest it (within
        ``HEIGHT_VOTE_TOL``). A counter or a lower room seen through a door is one frame's
        plane, the floor every frame's."""
        cands = [np.log(np.asarray(h[1:], np.float64)) for h in self.heights]
        allc = np.concatenate(cands)
        bins = np.floor(allc / HEIGHT_VOTE_BIN)
        frames_per_bin: dict[float, int] = {}
        for c in cands:
            for b in set(np.floor(c / HEIGHT_VOTE_BIN).tolist()):
                for nb in (b - 1, b, b + 1):
                    frames_per_bin[nb] = frames_per_bin.get(nb, 0) + 1
        best = max(set(bins.tolist()), key=lambda b: (frames_per_bin[b], -b))
        mode = float(np.median(allc[np.abs(bins - best) <= 1]))
        idx = [i for i, c in enumerate(cands) if np.min(np.abs(c - mode)) <= HEIGHT_VOTE_TOL]
        out = np.array([float(cands[i][np.argmin(np.abs(cands[i] - mode))]) for i in idx])
        return out, idx

    def estimate(self) -> None:
        """``k`` from the camera heights (a scale the images measure), else held at 1."""
        if not self.heights:
            # the monocular model's metres: its error measured against truth, a constant (map.md
            # §1): its keyframes' alignment spread is part of it, and their count never shrinks it
            self.k, self.source, self.sigma_rel = 1.0, "monocular", MONOCULAR_SIGMA_REL
            return
        lr, idx = self._height_votes()
        # the sent heights' relative sigmas over the frames that anchor the scale (the
        # vote's), the floor of a camera_height sigma (map.md §1 "Scale")
        rel = np.array([self.heights[i][0] for i in idx])
        mad = 1.4826 * float(np.median(np.abs(lr - np.median(lr))))
        self.k = float(np.clip(np.exp(np.median(lr)), *SCALE_RANGE))
        self.source = "camera_height"
        # one sigma that holds in every horizontal direction: the spread between viewing
        # directions is not averaged away (README "Geometric registration"), and neither
        # is the sent heights' own sigma: a camera's height is one number sent with every
        # frame, so its error is common to them all and no count of frames reduces it; only
        # the frames' spread about their median is averaged
        self.sigma_rel = max(math.sqrt(float(np.median(rel)) ** 2 + mad ** 2 / len(lr)
                                       + self.direction_spread() ** 2),
                             MIN_SCALE_SIGMA_REL)


@dataclass
class FrameIn:
    """A new frame as the engine gets it (canonical pinhole)."""

    name: str
    camera_id: str
    rgb: NDArray[np.uint8]
    K: Intrinsics
    depth: NDArray[np.float32] | None = None  # depth image, metres (0: none)
    ignore: NDArray[np.bool_] | None = None
    height_m: float | None = None
    height_sigma_m: float | None = None
    # monocular depth (grid metres, K_grid, retrieval descriptor or None, up in camera or None),
    # waited for when needed
    mono: Callable[[], tuple[NDArray[np.float32], Intrinsics, Any, Any]] | None = None
    check_close: bool = False  # measure its scene distance on its monocular depth (too_close)
    # its features when measured already (``job_features``: static content left out over the
    # whole job); else measured by ``AnchoredMap._prepare``
    feats: Features | None = None


@dataclass
class Placement:
    name: str
    status: str  # registered, rejected
    reason: str | None = None
    T: Array | None = None
    sigma_pos_m: float | None = None
    sigma_rot_deg: float | None = None
    inliers: int = 0
    method: str | None = None  # origin, pnp, rotation, or the multi-view engine's name
    keyframe: str | None = None  # the keyframe id when registered
    # the lifted points it was registered on and their pixels
    lifted: tuple[Array, Array] | None = None
    align_T: Array | None = None  # the image-only pose the lifted points agree with
    # the committed pose against the image-only pose on the stored map: how far the update puts
    # the frame from where the map says it is (the new frames' displacement the gate checks)
    map_residual: tuple[float, float] | None = None
    image_sigmas: tuple[float, float] | None = None  # of ``align_T``
    scene_m: float | None = None  # its median scene depth, with reason too_close
    duplicate_of: str | None = None  # with reason duplicate: the frame it duplicates
    # its image-only pose is unconstrained in translation: two-view parallax below
    # ``standpoint.PARALLAX_MAX_PX`` against every reference it registers to (map.md §1)
    unconstrained: bool = False
    # the keyframes its pose depends on (its image pose's references, or the other engine's
    # anchors)
    refs: tuple[str, ...] = ()
    # the sent camera height was a z measurement of its pose (map.md §2): the height
    # gate then tests its image-only pose (``align_T``, ``image_sigmas``)
    height_term: bool = False
    # the share of its image pose's inliers that are floor points (map.md §2 "Texture-aliasing
    # guards": ``inlier_floor_share``); None without a points fit or a map floor
    inlier_floor_share: float | None = None
    # with reason depth_inconsistent (map.md §4): the frames it contradicts or whose
    # rejection its registration rested on (``depth_inconsistent_with``)
    depth_with: tuple[str, ...] = ()
    # its own sigmas before its references' were composed in (map.md §2 "Reference sigma"): the
    # gates comparing it with its own measurements take them
    own_sigmas: tuple[float, float] | None = None
    # a multi-view engine's: how far its committed position is from what its solve and the map
    # agree on (m: the solve's anchors' residual and what moved the frame since), None: another's
    solve_m: float | None = None

    def own_sigma_pos(self) -> float:
        """Its own position sigma (``own_sigmas``), else its committed one."""
        own = self.sigma_pos_m if self.own_sigmas is None else self.own_sigmas[0]
        assert own is not None
        return own


def _lifted(corr: _Corr, cands: list[Keyframe]) -> tuple[Array, Array]:
    """The lifted points of ``corr`` (and their pixels) that may serve as scale evidence: none
    from a keyframe the floor check did not judge (map.md §2: its depth lifts a pose
    only)."""
    lifts = np.array([k.lifts() for k in cands], bool)
    has = np.isfinite(corr.X).all(axis=1) & lifts[corr.kf]
    return corr.X[has], corr.uv[has]


def depth_alignment(T: Array, X: Array, uv: Array, depth: NDArray[np.float32],
                    K_grid: Intrinsics, K: Intrinsics) -> float | None:
    """The factor bringing a new keyframe's depth onto the map: the median ratio of the depth
    the map's lifted points ``X`` have in the camera ``T`` to the keyframe's own depth at their
    pixels ``uv``. None with fewer than ``ALIGN_MIN_POINTS`` or a factor outside
    ``ALIGN_RANGE`` (the depth and the pose disagree: kept as it is)."""
    if len(X) < ALIGN_MIN_POINTS:
        return None
    z_map = ((X - T[:3, 3]) @ T[:3, :3])[:, 2]
    z_own = sample_depth(depth, K_grid, K, uv).astype(np.float64)
    ok = np.isfinite(z_own) & (z_own > 0) & (z_map > 0)
    if ok.sum() < ALIGN_MIN_POINTS:
        return None
    a = float(np.median(z_map[ok] / z_own[ok]))
    return a if ALIGN_RANGE[0] <= a <= ALIGN_RANGE[1] else None


def depth_consistency(own: Array, predicted: Array, sigma_rel: Array, free_scale: bool = False
                      ) -> tuple[NDArray[np.bool_], bool]:
    """The depth-consistency guard of a points fit (map.md §2 "Texture-aliasing guards"),
    over its inliers: each inlier's own depth (the frame's, on its scale) against the
    depth its fitted pose predicts for its map point, r = ln(own / predicted), within
    ``K_SIGMA`` × hypot(``sigma_rel``, ``DEPTH_POINT_SIGMA_REL``) (``sigma_rel`` the root sum of
    squares of both depths' scale sigmas). Returns per inlier whether it stays one (an inlier
    missing either depth stays), and whether the fit as a whole is consistent: |median r| within
    the median bound once at least ``MIN_INLIERS`` inliers carry both depths. With
    ``free_scale`` (a monocular frame: its own depth scale is the floor check's to judge, map.md
    §2) r is taken about its median and the fit as a whole is not judged."""
    own = np.asarray(own, np.float64)
    pred = np.asarray(predicted, np.float64)
    with np.errstate(invalid="ignore"):
        both = np.isfinite(own) & np.isfinite(pred) & (own > 0) & (pred > 0)
    r = np.zeros(len(own))
    r[both] = np.log(own[both] / pred[both])
    if free_scale and both.any():
        r[both] -= float(np.median(r[both]))
    bound = K_SIGMA * np.hypot(np.broadcast_to(np.asarray(sigma_rel, np.float64), r.shape),
                               DEPTH_POINT_SIGMA_REL)
    keep = ~both | (np.abs(r) <= bound)
    whole = free_scale or int(both.sum()) < MIN_INLIERS \
        or abs(float(np.median(r[both]))) <= float(np.median(bound[both]))
    return keep, whole


def floor_points(X: Array, floor: tuple[float, float] | None, point_sigma: Any = 0.0
                 ) -> NDArray[np.bool_]:
    """Which map points ``X`` are floor points (map.md §2 "Texture-aliasing guards"):
    within the floor band of the map floor ``floor`` (height, sigma), max(``FLOOR_BAND_MIN_M``,
    ``FLOOR_BAND_SIGMAS`` × hypot(the floor's sigma, the point's own height sigma
    ``point_sigma``: its depth's scale sigma times its reference camera's height above the
    floor)); none without a floor or a point (a ray without depth)."""
    if floor is None:
        return np.zeros(len(X), bool)
    band = np.maximum(FLOOR_BAND_MIN_M, FLOOR_BAND_SIGMAS * np.hypot(floor[1], point_sigma))
    with np.errstate(invalid="ignore"):
        return np.isfinite(X).all(axis=1) & (np.abs(X[:, 2] - floor[0]) <= band)


def _sub_corr(corr: _Corr, keep: NDArray[np.bool_]) -> _Corr:
    """The correspondences ``keep`` of ``corr``."""
    return _Corr(corr.uv[keep], corr.X[keep], corr.d[keep], corr.kf[keep])


def _real_sigmas(s: Solve, refs: Refs) -> tuple[float, float]:
    """An image pose's sigmas as reported: its covariance (``Solve.sigmas``) and the depth bias
    the covariance does not see (``IMAGE_SIGMA_POS_REL`` of the references' median depth)."""
    sp, sr = s.sigmas()
    bias = IMAGE_SIGMA_POS_REL * float(np.median(refs.median))
    return max(math.hypot(sp, bias), REPORT_MIN_SIGMA_POS_M), max(sr, REPORT_MIN_SIGMA_ROT_DEG)


def _median(depth: NDArray[np.float32] | None) -> float | None:
    """The median of a depth image's valid (positive, finite) values, or None."""
    if depth is None:
        return None
    v = depth[np.isfinite(depth) & (depth > 0)]
    return float(np.median(v)) if v.size else None


def _displacement(T: Array, image_T: Array, rot_only: bool) -> tuple[float, float]:
    """The committed pose against the image-only pose (map.md §1): a rotation-only image pose
    has no translation of its own (its translation counts as 0)."""
    dp, dr = pose_residual(T, image_T)
    return (0.0 if rot_only else dp), dr


_Sub = tuple[Array, Array, Array, NDArray[np.intp]]  # a frame's correspondences: uv, X, d, kf


@dataclass
class _Corr:
    uv: Array  # new frame pixels
    X: Array  # world points (NaN rows: no depth)
    d: Array  # world directions from the reference keyframe's centre
    kf: NDArray[np.intp]  # index into the candidate list


@dataclass
class _Prep:
    """A job frame as registration needs it, measured once (``AnchoredMap._prepare``)."""

    feats: Features
    scene: float | None  # its median scene depth (too_close), or None
    close: bool
    descriptor: Any  # the retrieval descriptor (monocular inference), or None


@dataclass
class _ImagePose:
    """A frame's image-only pose (``AnchoredMap._image_pose``): its solve, inliers and their
    share of its correspondences, its method (``pnp`` or ``rotation``), the correspondences it
    was refined on with their references, all those it was fitted among, and its inliers' floor
    share (None: no points fit, or no map floor)."""

    solve: Solve
    inliers: int
    share: float
    method: str
    sub: _Sub
    refs: Refs
    corr: _Corr
    floor_share: float | None


def _with_refs(pl: Placement, sp_refs: float, sr_refs: float) -> Placement:
    """``pl`` with its references' sigmas (``sp_refs``, ``sr_refs``: their weighted root mean
    variance) composed in (map.md §2 "Reference sigma"): hypot(its sigma, theirs), position and
    rotation; its own kept (``Placement.own_sigmas``)."""
    assert pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
    pl.own_sigmas = (pl.sigma_pos_m, pl.sigma_rot_deg)
    pl.sigma_pos_m = round(math.hypot(pl.sigma_pos_m, sp_refs), 4)
    pl.sigma_rot_deg = round(math.hypot(pl.sigma_rot_deg, sr_refs), 3)
    return pl


def _order(frames: list[FrameIn], i: int) -> tuple[Any, ...]:
    """The canonical order of a job's frames (map.md §2: the outcome does not depend on the
    request order): by name in natural order (its digit runs as numbers: ``f2`` before
    ``f10``, so a capture's numbered frames go in capture order), then camera."""
    return natural_key(frames[i].name), frames[i].camera_id, i


def natural_key(name: str) -> tuple[tuple[tuple[int, int, str], ...], str]:
    """A name's natural order key: its digit runs as numbers (``f2`` before ``f10``), then the
    name itself, so two names alike as numbers (``f2``, ``f02``) still have one order whatever
    the request's (map.md §2 match graph, step 7)."""
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t)
                 for t in re.split(r"(\d+)", name) if t), name


def _edge_inliers(ref_of: NDArray[np.intp]) -> int:
    """The most inliers an image pose has with one reference (``ref_of``: each inlier's)."""
    return int(np.bincount(ref_of).max()) if len(ref_of) else 0


def _ref_ids(cands: list[Keyframe], ref_of: NDArray[np.intp]) -> tuple[str, ...]:
    """The ids of the candidates an image pose's inliers lie on (``ref_of``: each inlier's)."""
    return tuple(cands[int(j)].id for j in np.unique(ref_of))


def _pair_rotation(fa: FrameIn, a: Features, fb: FrameIn, b: Features) -> float | None:
    """Two job frames' relative rotation (deg), the rotation-only fit of their matched rays;
    None without enough matches."""
    ib, ia = match(b.desc, a.desc)
    if len(ia) < MIN_INLIERS:
        return None
    got = rotation_ransac(unit(rays(fb.K, b.kps[ib].astype(np.float64))),
                          unit(rays(fa.K, a.kps[ia].astype(np.float64))),
                          2.0 * REPROJ_PX * fa.K.width / REF_WIDTH / fa.K.fx)
    return None if got is None else rot_deg(got[0])


def near_pairs(a: NDArray[Any], b: NDArray[Any], r: float
               ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every pair (index in ``a``, index in ``b``) of image positions within ``r`` px, by a
    spatial hash of ``b`` on an ``r`` px grid (the 3 x 3 cells around each point of ``a``): the
    cost grows with the points and their near pairs, not with the product of their counts."""
    if not len(a) or not len(b):
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    cb = np.floor(np.asarray(b, np.float64) / r).astype(np.int64)
    kb = cb[:, 0] * STATIC_CELL_KEY + cb[:, 1]
    order = np.argsort(kb, kind="stable")
    sk = kb[order]
    ca = np.floor(np.asarray(a, np.float64) / r).astype(np.int64)
    got_a, got_b = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = (ca[:, 0] + dx) * STATIC_CELL_KEY + ca[:, 1] + dy
            lo, hi = np.searchsorted(sk, q, "left"), np.searchsorted(sk, q, "right")
            cnt = hi - lo
            total = int(cnt.sum())
            if not total:
                continue
            ia = np.repeat(np.arange(len(a)), cnt)
            offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            got_a.append(ia)
            got_b.append(order[np.repeat(lo, cnt) + offs])
    if not got_a:
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    ia, ib = np.concatenate(got_a), np.concatenate(got_b)
    d = np.linalg.norm(np.asarray(a, np.float64)[ia] - np.asarray(b, np.float64)[ib], axis=1)
    keep = d <= r
    return ia[keep].astype(np.intp), ib[keep].astype(np.intp)


def static_content(frames: list[FrameIn], prep: list[_Prep]) -> None:
    """Static image content out of matching (map.md §1 "Static image content"): a feature whose
    image position stays within ``STATIC_PX`` (and its descriptor within ``STATIC_DESC``) across
    at least ``STATIC_FRAMES`` frames of the job whose relative rotations exceed
    ``STATIC_ROT_DEG`` (pairwise) is removed from each of those frames' features — the robot's
    own shadow, a mark on the lens, a frame overlay. A job without such rotation keeps all its
    features."""
    n = len(frames)
    if n < STATIC_FRAMES:
        return
    rot: dict[tuple[int, int], float | None] = {}

    def turned(i: int, j: int) -> bool:
        # each pair measured once, its frames in canonical order: the direction of the ratio
        # test and of the fit does not follow the request's order (map.md §2 match graph, step 7)
        lo, hi = sorted((i, j), key=lambda x: _order(frames, x))
        key = (lo, hi)
        if key not in rot:
            rot[key] = _pair_rotation(frames[key[0]], prep[key[0]].feats, frames[key[1]],
                                      prep[key[1]].feats)
        r = rot[key]
        return r is not None and r > STATIC_ROT_DEG

    drop: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        a = prep[i].feats
        if not len(a.kps):
            continue
        # per keypoint of i: the frames holding a like keypoint within STATIC_PX
        hits: list[list[tuple[int, int]]] = [[] for _ in range(len(a.kps))]
        for j in range(n):
            b = prep[j].feats
            if j == i or not len(b.kps) or frames[j].K.width != frames[i].K.width:
                continue
            ka, kb = near_pairs(a.kps, b.kps, STATIC_PX)
            if not len(ka):
                continue
            dd = np.linalg.norm(a.desc[ka].astype(np.float32) - b.desc[kb].astype(np.float32),
                                axis=1) / ROOTSIFT_QUANT
            for p, q in zip(ka[dd <= STATIC_DESC].tolist(), kb[dd <= STATIC_DESC].tolist(),
                            strict=True):
                hits[p].append((j, q))
        for p, h in enumerate(hits):
            if len(h) + 1 < STATIC_FRAMES:
                continue
            # frames pairwise turned beyond STATIC_ROT_DEG (greedy, canonical order)
            group = [i]
            for j, _ in sorted(h, key=lambda t: _order(frames, t[0])):
                if all(turned(j, g) for g in group):
                    group.append(j)
            if len(group) >= STATIC_FRAMES:
                drop[i].add(p)
                for j, q in h:
                    if j in group:
                        drop[j].add(q)
    for i, d in enumerate(drop):
        if d:
            keep = np.array([k not in d for k in range(len(prep[i].feats.kps))], bool)
            f = prep[i].feats
            prep[i].feats = Features(f.kps[keep], f.desc[keep])
            log.info("%s: %d static features left out of matching", frames[i].name, len(d))


def job_features(frames: list[FrameIn]) -> list[Features]:
    """A whole job's features with its static image content left out (``static_content``, over
    every frame of the job, whichever engine registers it), each set on its ``FrameIn``."""
    prep = [_Prep(features(f.rgb, f.ignore), None, False, None) for f in frames]
    static_content(frames, prep)
    for f, p in zip(frames, prep, strict=True):
        f.feats = p.feats
    return [p.feats for p in prep]


class AnchoredMap:
    """An anchored map in its mapper folder (see the module docstring)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.keyframes: list[Keyframe] = []
        self.scale = ScaleState()
        self.next_id = 0
        self.cloud = Cloud()
        # the first frame's camera height (the origin is then the floor below it, map.md §1);
        # None without one
        self.origin_height_m: float | None = None
        self.timings: dict[str, float] = {}
        self._added: list[Keyframe] = []
        # a registered frame's placement as one standpoint with a keyframe when it shares one
        # (map.md §1; set by the update job: ``mapping.standpoint``)
        self.standpoint: Callable[[FrameIn, Features, Placement], Placement] | None = None
        # asked between the keyframes of a job's fusion (``end_job``, ``anchored_objects
        # .fuse_objects``): the job is cancelled, what is left is skipped (nothing is committed)
        self.stop: Callable[[], bool] = lambda: False
        # the job's registered frames their images contradict and the count of registered ones
        # (``standpoint.rotation_plan``; set by the update job), None: no repair; the frames
        # left out so far and the registrations it took (``plan_rotation_rerun``)
        self.rotation_plan: Callable[[list[Placement]], tuple[set[str], int] | None] \
            | None = None
        self.rotation_out: set[str] = set()
        self.rotation_runs = 0
        self.rotation_whole = False  # the repair gave the update up (``plan_rotation_rerun``)
        # the last update's frames the height gate kept out of content (map.md §2)
        self.height_inconsistent: list[str] = []
        # ... and those the floor check kept out (map.md §2: ``floor_check``)
        self.floor_inconsistent: list[str] = []
        # the running job's map floor (``begin_job``): the sent camera height's z measurement
        # is the floor plus that height (map.md §2); None without a floor convention. Its own
        # sigma (``floor_sigma_m``) and, for an observed plane on monocular depth, the map's
        # ``scale_sigma_rel`` (the height's share: ``_height_z``)
        self.floor_z: float | None = None
        self.floor_z_sigma = 0.0
        self.floor_z_rel = 0.0
        # the previous state's floor estimate (``floor_z_m``, ``state.json``): a map keeps
        # it within the floor band of its own estimate (map.md §6 "Floor across updates");
        # and the last estimate made (``floor``), which ``save`` records
        self.floor_prev: float | None = None
        self._last_floor: float | None = None
        # whether that estimate is the z 0 convention (the first frame's camera height) rather
        # than an observed plane (map.md §2: the scale term never applies to it)
        self._floor_convention = True
        # while an update runs: the keyframes whose fusion waits for its end (``_fuse_later``)
        self._defer: list[tuple[Keyframe, NDArray[np.uint8], NDArray[np.bool_] | None,
                                NDArray[np.float32], Intrinsics]] | None = None
        self._keep_s = 0.0  # the running update's seconds storing keyframes (its fusion)
        self._kf_lock = threading.Lock()
        # the keyframes stored before the running job (``begin_job``): the others are its own
        self._stored_ids: set[str] = set()
        # the keyframes the map held when loaded (the committed state's): ``save(final=True)``
        # keeps their files whatever the job did
        self._loaded_ids: set[str] = set()
        # the running job's placements by frame, candidates (all ``place`` reads of them,
        # ``_kf_state``) and depth scale; its frames as measured (``_preps``, by the
        # frames, the static-content pass and the depth scale); the arrays' content digests
        # (``_digest``). A second registration of the job (``reran``) keeps them all: each
        # entry is keyed by everything it depends on, so it is what a full re-run computes
        self._placed: dict[tuple[Any, ...], tuple[FrameIn, Placement]] = {}
        self._preps: dict[tuple[Any, ...], tuple[list[FrameIn], list[_Prep]]] = {}
        self._digests: dict[int, tuple[Any, bytes]] = {}
        # the running job (map.md §2 match graph): the frames that gave scale evidence; what a
        # second registration takes (``plan_rerun``): frames forced to a placement by name; the
        # duplicates it left out
        self._evidence_from: set[str] = set()
        self._exclude: dict[str, Placement] = {}
        self.reran: set[str] = set()
        # the running job's frames' places in its request, by name (set by the service when
        # several engines share the job, else by ``update``): the order of their fusion
        self.job_order: dict[str, int] = {}
        # the camera's up direction of the job's keyframes (camera frame), by id, from the
        # images of a new map (``_level``)
        self.ups: dict[str, Array] = {}
        self._pair_cache: dict[str, Any] | None = None
        # the running job's depth-consistency resolution (map.md §4;
        # ``plan_depth_rerun``): its rounds' ``quality.depth_pairs`` rows by pair, the frames it
        # rejected (name -> the frames named), the stored keyframes it marked suspect (id -> the
        # report's ``contradicted_by``) and those it unmarked, its re-runs, the count of frames
        # that registered with sensor depth in its first registration, and whether no consistent
        # part of the update remains (the hard limit)
        self.depth_rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.depth_rejected: dict[str, tuple[str, ...]] = {}
        self.depth_suspects: dict[str, list[dict[str, Any]]] = {}
        # the marks of a round that was not applied (the share crossed, or the run limit)
        self.depth_pending: dict[str, list[dict[str, Any]]] = {}
        self.depth_vetoed: set[str] = set()
        self.depth_runs = 0
        self.depth_first: int | None = None
        self.depth_whole = False

    @property
    def pair_cache(self) -> dict[str, Any]:
        """The stored-to-stored pairs' two-view fits (map.md §1 "Stored-to-stored pairs"),
        by keyframe and content (``standpoint.Pairs.stored``): kept with the map, so cached
        and reused while both keyframes are unchanged. Loaded once, saved with the map
        (``save``: only the pairs of keyframes it still holds)."""
        if self._pair_cache is None:
            p = self.root / PAIRS_JSON
            self._pair_cache = json.loads(p.read_text()) if p.exists() else {}
        return self._pair_cache

    # -- persistence ---------------------------------------------------------------------------

    @staticmethod
    def load(root: Path) -> AnchoredMap:
        m = AnchoredMap(root)
        d = json.loads((root / STATE_JSON).read_text())
        m.keyframes = [Keyframe.from_json(k) for k in d["keyframes"]]
        m._loaded_ids = {k.id for k in m.keyframes}
        m.scale = ScaleState.from_json(d["scale"])
        m.next_id = int(d["next_id"])
        m.origin_height_m = d["origin_height_m"]
        m.floor_prev = d["floor_z_m"]
        m.cloud = Cloud.load(root / CLOUD_NPZ)
        return m

    def save(self, final: bool = False) -> None:
        """The map on disk; the job's new keyframes get their files. With ``final`` (the job's
        last save), the files of keyframes this job wrote and then
        dropped (a duplicate, a rejected frame, an undone registration) are removed: the
        image of a rejected frame is not kept (map.md §2)."""
        (self.root / KF_DIR).mkdir(parents=True, exist_ok=True)
        for kf in self._added:
            assert kf.feats is not None and kf.kdepth is not None
            extra = {} if kf.descriptor is None else {"descriptor": kf.descriptor}
            np.savez(self.root / KF_DIR / f"{kf.id}.npz", kps=kf.feats.kps, desc=kf.feats.desc,
                     kdepth=kf.kdepth, **extra)
            assert kf.grid is not None and kf.rgb is not None
            np.save(self.root / KF_DIR / f"{kf.id}.depth.npy", kf.grid.astype(np.float16))
            ignore = self.root / KF_DIR / f"{kf.id}.ignore.png"
            if kf.ignore is not None:
                cv2.imwrite(str(ignore), kf.ignore.astype(np.uint8) * 255)
            else:  # an id a dropped keyframe of the job wrote before: not its mask
                ignore.unlink(missing_ok=True)
            cv2.imwrite(str(self.root / KF_DIR / f"{kf.id}.jpg"),
                        cv2.cvtColor(kf.rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, KF_JPEG_QUALITY])
        self._added = []
        if final:
            keep = self._loaded_ids | {k.id for k in self.keyframes}
            for p in (self.root / KF_DIR).iterdir():
                if p.name.split(".")[0] not in keep:
                    p.unlink()
        self.cloud.save(self.root / CLOUD_NPZ)
        # the map's floor estimate as its objects and grid took it (``floor``, map.md §6)
        floor = self._last_floor if self._last_floor is not None else self.floor()[0]
        atomic_write_json(self.root / STATE_JSON, {
            "engine": ENGINE, "keyframes": [k.to_json() for k in self.keyframes],
            "scale": self.scale.to_json(), "next_id": self.next_id,
            "origin_height_m": self.origin_height_m, "floor_z_m": floor})
        if self._pair_cache is not None:
            ids = {k.id for k in self.keyframes}
            atomic_write_json(self.root / PAIRS_JSON, {
                key: v for key, v in self._pair_cache.items()
                if all(side.split(":")[0] in ids for side in key.split("|"))})

    def image_path(self, kid: str) -> Path | None:
        """A keyframe's canonical image, or None."""
        p = self.root / KF_DIR / f"{kid}.jpg"
        return p if p.exists() else None

    def ignore_of(self, kid: str) -> NDArray[np.bool_] | None:
        """A keyframe's ignored pixels on its depth grid (map.md §2), None when it has none."""
        kf = self.keyframe(kid)
        if kf is not None and kf.ignore is not None:
            return kf.ignore
        p = self.root / KF_DIR / f"{kid}.ignore.png"
        got = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
        return None if got is None else got > 0

    def depth_of(self, kid: str, content: bool = False) -> NDArray[np.float32] | None:
        """A keyframe's depth grid in metres (0: none), at the map's depth scale now; with
        ``content``, as its content takes it (its own depth scale from the floor check:
        ``_depth_factor``)."""
        p = self.root / KF_DIR / f"{kid}.depth.npy"
        kf = next((k for k in self.keyframes if k.id == kid), None)
        if kf is None or not p.exists():
            return None
        return self._scaled(kf, np.load(p).astype(np.float32), content)

    def _scaled(self, k: Keyframe, grid: NDArray[np.float32], content: bool
                ) -> NDArray[np.float32]:
        """A keyframe's stored depth grid in metres now (``_depth_factor``); as its ``content``
        takes it, at the floor check's own scale when it gave one."""
        factor = k.floor_factor if content and k.floor_factor is not None \
            else self._depth_factor(k)
        return (grid * factor).astype(np.float32)

    def content_depth(self, kid: str) -> NDArray[np.float32] | None:
        """``depth_of`` as a keyframe's content takes it (the grid evidence, map.md §2)."""
        return self.depth_of(kid, True)

    def _load_kf(self, kf: Keyframe) -> None:
        """A stored keyframe's features, keypoint depths and descriptor, once. A dry run places
        its frames on several threads: they load under a lock and the features are set last
        (a thread that sees them sees the depths too)."""
        if kf.feats is not None:
            return
        with self._kf_lock:
            if kf.feats is not None:
                return
            p = self.root / KF_DIR / f"{kf.id}.npz"
            with np.load(p) as z:
                kf.descriptor = z["descriptor"] if "descriptor" in z.files else None
                kf.kdepth = z["kdepth"]
                kf.feats = Features(z["kps"], z["desc"])

    # -- summary -------------------------------------------------------------------------------

    def scale_summary(self) -> tuple[str, float]:
        """The map's ``scale_source`` and ``scale_sigma_rel`` (map.md §1): the depth images'
        once a keyframe carries one, else the depth scale's source (camera heights or the
        monocular model)."""
        if any(k.depth_kind == "sensor" for k in self.keyframes):
            # the depth images' residuals against the map (``ScaleState.depth_residuals``),
            # with the sensor's own scale error; the documented constant before enough of them
            spread = self.scale.residual_spread("sensor")
            return "depth", DEPTH_SIGMA_REL if spread is None else max(
                math.hypot(spread, DEPTH_SENSOR_SIGMA_REL), MIN_SCALE_SIGMA_REL)
        return self.scale.source, self.scale.sigma_rel

    def _estimate(self) -> None:
        """The map's monocular depth scale k from its evidence (``ScaleState.estimate``)."""
        self.scale.estimate()

    def begin_job(self) -> None:
        """A job starts: the keyframes stored now are the earlier jobs' (``_job_duplicates``);
        the job's caches and its lists of frames without content start empty."""
        self._stored_ids = {k.id for k in self.keyframes}
        self.height_inconsistent, self.floor_inconsistent = [], []
        if not self.reran:  # a second registration of the job keeps them
            self._placed, self._preps, self._digests = {}, {}, {}
            self.depth_rows, self.depth_rejected, self.depth_suspects = {}, {}, {}
            self.depth_pending = {}
            self.depth_vetoed, self.depth_runs, self.depth_first = set(), 0, None
            self.depth_whole = False
            self.rotation_out, self.rotation_runs, self.rotation_whole = set(), 0, False
        got = self.map_floor()
        self.floor_z, self.floor_z_sigma, self.floor_z_rel = (None, 0.0, 0.0) if got is None \
            else got
        self._last_floor = None  # the base state's: this job's is estimated anew

    def has_floor(self) -> bool:
        """Whether the map has a floor convention (map.md §1, §6): its first frame had a camera
        height."""
        return self.origin_height_m is not None

    def map_floor(self) -> tuple[float, float, float] | None:
        """The floor a job's sent heights measure the cameras' z from (map.md §2 "Sent height in
        registration"), its own sigma and the relative scale sigma it carries per metre of
        height: the base state's ``floor_z_m`` with its ``floor_sigma_m``, and, when that is an
        observed plane (not the convention's z 0, ``_floor_convention``) on monocular depth
        (``_mono_cloud``), the map's ``scale_sigma_rel`` per metre of height. On a first update
        the floor the camera height defines, z 0, sigma 0 (nothing measured it yet). None
        without a floor convention (a new map: decided by its origin, ``_height_z``)."""
        if not self.has_floor():
            return None
        z, sig = self.floor() if len(self.cloud.keys) else (None, 0.0)
        if z is None:
            return 0.0, 0.0, 0.0
        # an observed plane, even one at z 0 exactly, carries the scale term; the convention not
        rel = self.scale_summary()[1] if not self._floor_convention and self._mono_cloud() \
            else 0.0
        return z, sig, rel

    def _mono_cloud(self) -> bool:
        """Whether the map's cloud (its floor plane) is measured on monocular depth: more of its
        contributing keyframes are monocular than carry a depth image."""
        kinds = [k.depth_kind for k in self.keyframes if k.contributes()]
        return kinds.count("mono") > kinds.count("sensor")

    def _height_z(self, f: FrameIn) -> tuple[float, float] | None:
        """A frame's sent camera height as a z measurement (map.md §2): the map floor
        (``floor_z``; on a first update the floor its camera height defines, z 0) plus
        the height, weighted by hypot(``height_sigma_m``, the floor's own sigma), the floor's
        sigma ``floor_z_sigma`` and, for an observed plane on monocular depth, ``floor_z_rel``
        × the height (root sum of squares); None without a height and its sigma, or without a
        floor."""
        if f.height_m is None or f.height_sigma_m is None or f.height_m <= 0 \
                or f.height_sigma_m <= 0 or not self.has_floor():
            return None
        sigma = math.hypot(f.height_sigma_m, self.floor_z_sigma, self.floor_z_rel * f.height_m)
        return (self.floor_z or 0.0) + f.height_m, sigma

    def references(self) -> list[Keyframe]:
        """The registration references (``Keyframe.reference``), in the map's order."""
        return [k for k in self.keyframes if k.reference()]

    # -- registration --------------------------------------------------------------------------

    def _near(self, T: Array) -> list[Keyframe]:
        """The references that can share a view with a camera at ``T``, nearest first
        (``MAX_CANDIDATES`` at most)."""
        scored = []
        for k in self.references():
            d = float(np.linalg.norm(k.centre - T[:3, 3]))
            a = math.degrees(math.acos(max(-1.0, min(1.0, float(k.T[:3, 2] @ T[:3, 2])))))
            if d <= CANDIDATE_MAX_DIST_M and a <= CANDIDATE_MAX_ANGLE_DEG:
                scored.append((d / CANDIDATE_DIST_UNIT_M + a / CANDIDATE_ANGLE_UNIT_DEG, k))
        scored.sort(key=lambda s: s[0])
        return [k for _, k in scored[:MAX_CANDIDATES]]

    def _alike(self, descriptor: Any) -> list[Keyframe]:
        """The references whose images look most like the frame's by retrieval descriptor
        (``MAX_CANDIDATES`` at most); without descriptors, the ``RECENT_CANDIDATES`` most recent
        ones."""
        refs = self.references()
        if descriptor is not None:
            for k in refs:
                self._load_kf(k)
            with_desc = [k for k in refs if k.descriptor is not None]
            if with_desc:
                q = np.asarray(descriptor, np.float64).ravel()
                sims = [float(np.dot(q, np.asarray(k.descriptor, np.float64).ravel())
                              / (np.linalg.norm(q) * np.linalg.norm(k.descriptor) + 1e-12))
                        for k in with_desc]
                order = np.argsort(sims)[::-1][:MAX_CANDIDATES]
                return [with_desc[int(i)] for i in order]
        return refs[-RECENT_CANDIDATES:][::-1]

    def _correspondences(self, feats: Features, cands: list[Keyframe]) -> _Corr:
        """The ratio-test matches of the new frame's keypoints to the candidates', each lifted
        by its keyframe's depth."""
        uv, X, d, which = [], [], [], []
        seen = np.zeros(len(feats.kps), bool)
        for j, k in enumerate(cands):
            self._load_kf(k)
            assert k.feats is not None and k.kdepth is not None
            if not len(k.feats.kps):
                continue
            ray = rays(k.K, k.feats.kps)
            # every keyframe's depth lifts its matches for the pose, one the floor check did not
            # judge too, at the map's k: such a depth gives the pose no scale evidence
            # (``_lifted``), depth confirmation or content
            z = k.kdepth.astype(np.float64) * self._depth_factor(k)
            R, c = k.T[:3, :3], k.centre
            Xk = c + (ray * z[:, None]) @ R.T
            dk = unit(ray @ R.T)
            ia, ib = match(feats.desc, k.feats.desc)
            keep = ~seen[ia]
            ia, ib = ia[keep], ib[keep]
            if not len(ia):
                continue
            seen[ia] = True
            X.append(Xk[ib])
            d.append(dk[ib])
            uv.append(feats.kps[ia].astype(np.float64))
            which.append(np.full(len(ia), j, np.intp))
        if not uv:
            e = np.zeros((0, 3))
            return _Corr(np.zeros((0, 2)), e, e, np.zeros(0, np.intp))
        return _Corr(np.vstack(uv), np.vstack(X), np.vstack(d), np.concatenate(which))

    @staticmethod
    def _on_sensor(cands: list[Keyframe], which: NDArray[np.intp]) -> bool:
        """Whether most of the correspondences ``which`` (indices into ``cands``) lie on
        keyframes with depth images: the calibration's data kind (``mapping.sigmas``)."""
        if not len(which):
            return False
        sensor = np.array([k.depth_kind == "sensor" for k in cands], bool)
        return bool(sensor[which].mean() >= 0.5)

    def _depth_factor(self, k: Keyframe) -> float:
        """What a keyframe's stored depth is multiplied by now: the depth scale's change since
        it was fused (monocular keyframes only), for registration lifting, depth confirmation and
        scale evidence (its content takes the floor check's own scale: ``_scaled``)."""
        return self.scale.k / k.k_used if k.depth_kind == "mono" else 1.0

    @staticmethod
    def content_grid(k: Keyframe) -> NDArray[np.float32] | None:
        """A job keyframe's depth grid as its content takes it: at its own depth scale when the
        floor check gave it one (``Keyframe.floor_factor``), else as fused."""
        if k.grid is None or k.floor_factor is None:
            return k.grid
        return (k.grid * k.floor_factor).astype(np.float32)

    def _scale_sigma(self, k: Keyframe) -> float:
        """The sigma of a reference keyframe's depth scale: a depth image's, else the monocular
        scale's while something measured it, else ``MONOCULAR_REGISTRATION_SIGMA_REL``."""
        return self._kind_scale_sigma(k.depth_kind)

    def _refs(self, cands: list[Keyframe]) -> Refs:
        return Refs(np.array([k.centre for k in cands]),
                    np.array([self._scale_sigma(k) for k in cands]),
                    np.array([k.median_depth or 2.0 for k in cands]),
                    np.array([DEPTH_NOISE_REL if k.depth_kind == "sensor"
                              else DEPTH_POINT_SIGMA_REL for k in cands]),
                    np.array([self._floor_ratio(k) for k in cands]))

    def _floor_ratio(self, k: Keyframe) -> float:
        """How a reference keyframe's lifted depth (``_depth_factor``: the map's scale k) stands
        to its own floor-check scale (``Keyframe.floor_factor``, map.md §2), so where its lifted
        points put the floor (map.md §2 "Texture-aliasing guards"): 1 for a depth image or a
        keyframe without its own scale."""
        if k.depth_kind != "mono" or k.floor_factor is None:
            return 1.0
        return self._depth_factor(k) / k.floor_factor

    @staticmethod
    def _thr(K: Intrinsics) -> float:
        return REPROJ_PX * K.width / REF_WIDTH

    def _init(self, f: FrameIn, corr: _Corr, cands: list[Keyframe]
              ) -> tuple[Array, Array, NDArray[np.bool_], bool] | None:
        """A first pose and its inliers: PnP (RANSAC) on the lifted points; failing that, a
        rotation-only fit (RANSAC) at the best-matched keyframe's centre (a camera turning in
        place). Returns (R, c, inliers, rotation_only)."""
        has = np.isfinite(corr.X).all(axis=1)
        if has.sum() >= MIN_INLIERS:
            got = pnp(corr.X[has], corr.uv[has], f.K, 2.0 * self._thr(f.K))
            if got is not None and got[2].sum() >= MIN_INLIERS:
                inl = np.zeros(len(corr.uv), bool)
                inl[np.nonzero(has)[0][got[2]]] = True
                return got[0], got[1], inl, False
        centre = cands[int(np.bincount(corr.kf).argmax())].centre
        dirs = corr.d.copy()
        dirs[has] = unit(corr.X[has] - centre)
        dist = np.array([float(np.linalg.norm(cands[j].centre - centre)) for j in corr.kf])
        med = np.array([cands[j].median_depth or 2.0 for j in corr.kf])
        par = np.where(has, 0.1, 1.0) * dist / med
        got_r = rotation_ransac(dirs, unit(rays(f.K, corr.uv)),
                                2.0 * self._thr(f.K) / f.K.fx + float(np.median(par)))
        if got_r is None or got_r[1].sum() < MIN_INLIERS:
            return None
        return got_r[0], centre.copy(), got_r[1], True

    def candidates_for(self, descriptor: Any) -> list[Keyframe]:
        """The references a frame is matched against (``place``): those that look most like it,
        and, a robust guess for a camera that moves on from its last frame, those near the last
        one added (that pose does not guide the matching: a guess that loose matches
        anything)."""
        cands = self._alike(descriptor)
        near = self._near(self.keyframes[-1].T)
        return [*cands, *(k for k in near if all(k is not c for c in cands))][
            :MAX_CANDIDATES + NEAR_LAST]

    def _image_pose(self, f: FrameIn, feats: Features, corr: _Corr, cands: list[Keyframe]
                    ) -> _ImagePose | None:
        """A frame's image-only pose on its correspondences ``corr`` (``place``): the first pose
        (``_init``) refined, the texture-aliasing guards of a points fit (map.md §2:
        ``_depth_guard``, then the floor points: a fit with fewer than ``MIN_INLIERS`` off-floor
        inliers is fitted again on the off-floor correspondences alone, which hold no floor
        point), and the depth confirmation (``depth_confirms``). None: no image pose."""
        init = self._init(f, corr, cands) if len(corr.uv) >= MIN_INLIERS else None
        if init is None:
            return None
        R, c, inl, rot_only = init
        refs = self._refs(cands)
        sub = (corr.uv[inl], corr.X[inl], corr.d[inl], corr.kf[inl])
        s, _ = refine_pose(R, c, *sub, refs, f.K, fix_centre=rot_only)
        if int(s.inliers.sum()) < MIN_INLIERS:
            return None  # no pose (the guards below never refit a fit this small)
        if not rot_only:
            got = self._depth_guard(f, s, sub, refs)
            if got is None:
                return None
            s = got
            off, _ = self._floor_count(s, sub, refs)
            if off < MIN_INLIERS:
                # floor points never place a frame alone (map.md §2): the fit again without
                # them, their texture repeating across the floor
                keep = ~self._on_floor(corr.X, corr.kf, refs)
                log.info("%s: %d of %d inliers off the floor: fitted again on the %d off-floor "
                         "correspondences", f.name, off, int(s.inliers.sum()), int(keep.sum()))
                return self._image_pose(f, feats, _sub_corr(corr, keep), cands)
        n = int(s.inliers.sum())
        # a candidate pose the depth images do not confirm is no placement (map.md §2 step
        # 2): a lattice pose is never registered; a translational twin picked over it
        # replaces it
        gate = self.depth_confirms(f, s, sub[3][s.inliers], cands, corr, feats)
        if not gate:
            return None
        if gate[1] is not None:
            # a translational twin picked over it is a candidate only once it passes the guards
            # too (map.md §2); it is not fitted again off the floor
            twin = self._guarded(f, gate[0], gate[1], refs)
            if twin is None:
                return None
            s, sub, rot_only = twin, gate[1], False
            n = int(s.inliers.sum())
        if _edge_inliers(sub[3][s.inliers]) < MIN_INLIERS:
            # an edge joins the frame and one reference with the registration minimum of
            # inliers (map.md §2 match graph, step 1): inliers spread thinner over several
            # references are none
            log.info("%s: %d inliers, fewer than %d with any one reference: no edge", f.name, n,
                     MIN_INLIERS)
            return None
        share = None if rot_only else self._floor_count(s, sub, refs)[1]
        return _ImagePose(s, n, n / len(corr.uv), "rotation" if rot_only else "pnp", sub, refs,
                          corr, share)

    def _guarded(self, f: FrameIn, s: Solve, sub: _Sub, refs: Refs) -> Solve | None:
        """A points fit through both texture-aliasing guards (map.md §2): the depth guard
        (``_depth_guard``), then at least ``MIN_INLIERS`` off-floor inliers; None when it fails
        either."""
        got = self._depth_guard(f, s, sub, refs)
        if got is None or self._floor_count(got, sub, refs)[0] < MIN_INLIERS:
            return None
        return got

    def _floor(self) -> tuple[float, float] | None:
        """The running job's map floor and its sigma (``begin_job``: ``map_floor``), which
        defines its floor points (map.md §2); None without a map floor."""
        return None if self.floor_z is None else (self.floor_z, self.floor_z_sigma)

    def _on_floor(self, X: Array, ref: NDArray[np.intp], refs: Refs) -> NDArray[np.bool_]:
        """Which of the map points ``X`` (lifted from the references ``refs`` by index ``ref``)
        are floor points (``floor_points``): each point's height sigma its reference depth's
        relative sigma (its scale's and its per-point noise, ``Refs.point_sigma``) times that
        reference camera's height above the floor (a floor point's height error on a depth
        error)."""
        floor = self._floor()
        if floor is None:
            return np.zeros(len(X), bool)
        ratio = np.ones(len(ref)) if refs.floor_ratio is None else refs.floor_ratio[ref]
        cz = refs.c[ref, 2]
        h = np.abs(cz - floor[0]) * ratio
        point = DEPTH_POINT_SIGMA_REL if refs.point_sigma is None else refs.point_sigma[ref]
        # a scale nothing measured (the monocular model's metres) places no floor: only the
        # per-point noise then
        scale = refs.scale_sigma[ref] if self.scale.source != "monocular" else 0.0
        # the floor where each reference's lifted depth puts it
        lifted = X.copy()
        lifted[:, 2] -= cz + (floor[0] - cz) * ratio - floor[0]
        return floor_points(lifted, floor, np.hypot(scale, point) * h)

    def _floor_count(self, s: Solve, sub: _Sub, refs: Refs) -> tuple[int, float | None]:
        """A points fit's off-floor inliers (map.md §2) and its inliers' floor share
        (None without a map floor or inliers): every inlier is off the floor without one."""
        X = sub[1][s.inliers]
        on = self._on_floor(X, sub[3][s.inliers], refs)
        share = None if self._floor() is None or not len(X) else round(float(on.mean()), 4)
        return int((~on).sum()), share

    def _kind_scale_sigma(self, kind: str) -> float:
        """The relative sigma of a depth's scale by its kind: a depth image's
        ``SENSOR_SCALE_SIGMA_REL``; a monocular depth's, the map's ``scale_sigma_rel`` while a
        source other than the monocular model measured it (at least the former), else
        ``MONOCULAR_REGISTRATION_SIGMA_REL``."""
        if kind == "sensor":
            return SENSOR_SCALE_SIGMA_REL
        if self.scale.source == "monocular":
            return MONOCULAR_REGISTRATION_SIGMA_REL
        return max(self.scale.sigma_rel, SENSOR_SCALE_SIGMA_REL)

    def _own_depth(self, f: FrameIn) -> tuple[NDArray[np.float32], Intrinsics, str] | None:
        """A frame's own depth for the depth-consistency guard (map.md §2): its depth
        grid in metres at the map's scale, the grid's intrinsics and its depth kind: its depth
        image, else its monocular depth at the map's scale k. None without any."""
        own = depth_image(f)
        if own is not None:
            return own, f.K, "sensor"
        if f.mono is None:
            return None
        d, Kg, _, _ = f.mono()
        return (d * self.scale.k).astype(np.float32), Kg, "mono"

    def _depth_guard(self, f: FrameIn, s: Solve, sub: _Sub, refs: Refs) -> Solve | None:
        """The depth-consistency guard of a points fit ``s`` on ``sub`` (map.md §2,
        ``depth_consistency``): the fit with the inliers its own depth contradicts left out;
        None when the fit as a whole is inconsistent or left below ``MIN_INLIERS``. As it is
        when the frame has no depth of its own."""
        own = self._own_depth(f)
        if own is None:
            return s
        grid, Kg, kind = own
        sig_own = self._kind_scale_sigma(kind)
        uv, X, _, ref = sub
        idx = np.flatnonzero(s.inliers)
        z_own = sample_depth(grid, Kg, f.K, uv[idx]).astype(np.float64)
        z_pred = ((X[idx] - s.c) @ s.R)[:, 2]
        sig = np.hypot(sig_own, refs.scale_sigma[ref[idx]])
        # a monocular frame's own depth scale is free (the floor check judges it, map.md §2):
        # its depth's shape is tested, not its scale
        keep, whole = depth_consistency(z_own, z_pred, sig, kind == "mono")
        n = int(keep.sum())
        if not whole or n < MIN_INLIERS:
            log.info("%s: its own depth contradicts the fit (%d of %d inliers consistent%s): no "
                     "image pose", f.name, n, len(idx), "" if whole else ", median beyond bound")
            return None
        if n == len(idx):
            return s
        inl = s.inliers.copy()
        inl[idx[~keep]] = False
        return dataclasses.replace(s, inliers=inl)

    def place(self, f: FrameIn, feats: Features, cands: list[Keyframe]) -> Placement:
        """Place one new frame (the map has its origin) on its images against the references
        ``cands`` (``candidates_for``); does not add it."""
        corr = self._correspondences(feats, cands) if len(feats.kps) else None
        img = None if corr is None else self._image_pose(f, feats, corr, cands)
        # the images alone carry it: enough inliers, a fair share of its matches
        if img is None or img.inliers < ACCEPT_MIN_INLIERS or img.share < ACCEPT_MIN_RATIO:
            # its inliers are its image fit's, too few to carry it (api.md §4); in updates
            # few_features is only the checks' verdict
            return Placement(f.name, "rejected", "no_overlap",
                             inliers=0 if img is None else img.inliers,
                             inlier_floor_share=None if img is None else img.floor_share)
        s, which = img.solve, img.sub[3]
        rot_only = img.method == "rotation"
        rp, rr = sigmas.calibrated(*_real_sigmas(s, img.refs), self._on_sensor(cands, which))
        if rot_only:
            rp = max(rp, UNANCHORED_SIGMA_POS_M)
        # its committed pose is its image-only one (displacement 0) with the sent height's
        # z measurement (map.md §2) until a standpoint turns it (``standpoint``); its
        # displacement counts the rotation only when that pose is unconstrained in
        # translation (map.md §1)
        T, sp, sr, ht = self.with_height(f, s.T, s.cov, rp, rr)
        return self._composed(Placement(
            f.name, "registered", None, T, round(sp, 4), round(sr, 3), img.inliers, img.method,
            lifted=_lifted(img.corr, cands), align_T=s.T,
            map_residual=_displacement(T, s.T, rot_only),
            image_sigmas=(rp, rr) if ht else None, height_term=ht,
            refs=_ref_ids(cands, which[s.inliers]),
            unconstrained=not rot_only and self._unconstrained(f, feats, s, which, cands),
            inlier_floor_share=img.floor_share), cands, which[s.inliers])

    def _composed(self, pl: Placement, cands: list[Keyframe], ref_of: NDArray[np.intp]
                  ) -> Placement:
        """A registered image pose with its references' own sigmas composed in (map.md §2
        "Reference sigma"): hypot(its sigma, the root of its references' inlier-weighted mean
        variance), position and rotation; its own kept (``Placement.own_sigmas``)."""
        w = np.bincount(ref_of, minlength=len(cands)) / len(ref_of)
        return _with_refs(
            pl, math.sqrt(sum(float(x) * k.sigma_pos_m ** 2 for x, k in zip(w, cands, strict=True))),
            math.sqrt(sum(float(x) * k.sigma_rot_deg ** 2 for x, k in zip(w, cands, strict=True))))

    def composed_with_refs(self, pl: Placement) -> Placement:
        """A MapAnything placement with its references' own sigmas composed in (map.md §2
        "Reference sigma"), as ``_composed`` does for a points fit: its references
        are its call's anchors (``Placement.refs``), which weigh alike (MapAnything gives no
        feature inliers to weigh them by). Unchanged without a known reference."""
        ks = [k for r in pl.refs for k in [self.keyframe(r)] if k is not None]
        if not ks:
            return pl
        vp = float(np.mean([k.sigma_pos_m ** 2 for k in ks]))
        vr = float(np.mean([k.sigma_rot_deg ** 2 for k in ks]))
        return _with_refs(pl, math.sqrt(vp), math.sqrt(vr))

    def with_height(self, f: FrameIn, T: Array, cov: Array, sp: float, sr: float
                    ) -> tuple[Array, float, float, bool]:
        """A frame's image pose ``T`` (covariance ``cov``, the shape its calibrated sigmas
        ``sp``, ``sr`` scale; isotropic where it is none) with the sent camera height as a z
        measurement (map.md §2: ``_height_z``): the pose, its sigmas and whether the
        height was used (unchanged without one)."""
        hz = self._height_z(f)
        if hz is None:
            return T, sp, sr, False
        R, c = T[:3, :3], T[:3, 3]
        C = _scaled_cov(cov, sp, sr)
        out, fsp, fsr = fuse_measures(R, c, [Measure(np.zeros(6), np.linalg.pinv(C), C),
                                             height_measure(c, *hz)])
        return out, fsp, fsr, True

    def _unconstrained(self, f: FrameIn, feats: Features, s: Solve, ref_of: NDArray[np.intp],
                       cands: list[Keyframe]) -> bool:
        """Whether an image-only pose ``s`` is unconstrained in translation (map.md §1): its
        two-view parallax (``standpoint.two_view``) below ``standpoint.PARALLAX_MAX_PX`` against
        every reference it registers to (``MIN_INLIERS`` of its inliers on it). A reference whose
        pair cannot be fitted constrains it."""
        per = np.bincount(ref_of[s.inliers], minlength=len(cands))
        return self.unconstrained_against(f, feats, s.R, s.c,
                                          [cands[i] for i in np.flatnonzero(per >= MIN_INLIERS)])

    def unconstrained_against(self, f: FrameIn, feats: Features, R: Array, c: Array,
                              used: list[Keyframe | None]) -> bool:
        """Whether a frame's image-only pose (``R``, ``c``) is unconstrained in translation
        (map.md §1): its two-view parallax below ``standpoint.PARALLAX_MAX_PX`` against every
        reference it registers to (``used``; None: a reference that is no keyframe), at least
        one. A reference whose pair cannot be fitted constrains it."""
        from oh_my_slam.mapping import standpoint

        new = standpoint.View(f.name, f.K, feats, R, c)
        for k in used:
            if k is not None:
                self._load_kf(k)
            tv = None if k is None or k.feats is None else standpoint.two_view(
                new, standpoint.View(k.name, k.K, k.feats, k.T[:3, :3], k.centre, True))
            # (L5) which consensus decided it, per reference
            log.info("%s: translation test against %s: %s", f.name,
                     None if k is None else k.id, "no fit" if tv is None
                     else f"parallax {tv.parallax:.2f} px ({tv.inliers} inliers): "
                          f"{'unconstrained' if tv.unconstrained else 'constrained'}")
            if tv is None or not tv.unconstrained:
                return False
        return bool(used)

    def depth_confirms(self, f: FrameIn, s: Solve, ref_of: NDArray[np.intp],
                       cands: list[Keyframe], corr: _Corr, feats: Features
                       ) -> tuple[Solve, _Sub | None] | None:
        """The registration gate (map.md §1 "Measurable pair", §2 step 2, ``depth_check``) of a
        candidate pose ``s`` of a frame: the depth confirmation against the reference carrying a
        depth image that holds most of its inliers (``ref_of``, at least ``MIN_INLIERS``; ties
        to the lowest keyframe id), logged (L4: its agreement both ways and its distance to the
        reference). A reference against which another candidate pose of the frame at least
        ``SYMMETRIC_MIN_DEG`` away passes it too (``_ambiguous``, from the frame's
        correspondences ``corr``: map.md §1 "Symmetric scenes") places it in neither pose: the
        next such reference must confirm it, and with none left the pose is no placement.
        Another one sharing its rotation but ``TWIN_MIN_M`` or more away (translational twins)
        is separated by the parallax (``_separated``, with the frame's ``feats``); only when it
        separates none does that reference place it in neither. A pose a reference rejects is no
        placement. Returns the pose to place, ``(s, None)``, or a twin picked over it with the
        correspondences it was refined on; None: no placement. ``(s, None)`` when the frame or
        every such reference carries no depth image."""
        own = depth_image(f)
        if own is None:
            return s, None
        per = np.bincount(ref_of, minlength=len(cands))
        order = sorted((int(i) for i in np.flatnonzero(per >= MIN_INLIERS)
                        if cands[int(i)].depth_kind == "sensor" and cands[int(i)].lifts()),
                       key=lambda i: (-per[i], cands[i].id))
        refs = [(i, g) for i in order for g in [self._grid(cands[i])] if g is not None]
        T = s.T
        for i, ref in refs:
            k = cands[i]
            ok, ab, ba = depth_check(DepthRef(T, own, f.K.K()), ref)
            log.info("%s: image pose against %s (%d inliers on it) |dt| %.2f m: agreement "
                     "%d/%d/%d = %.3f, %d/%d/%d = %.3f: %s", f.name, k.id, per[i],
                     float(np.linalg.norm(T[:3, 3] - k.centre)), ab.agree, ab.through,
                     ab.occluded, ab.ratio, ba.agree, ba.through, ba.occluded, ba.ratio,
                     "confirmed" if ok else "fails")
            if not ok:
                return None
            # (only a pose the depth confirms asks whether another one would pass too)
            twin: list[Solve] = []
            turned: list[Solve] = []
            alt = self._ambiguous(f, T, own, corr, cands, i, ref, twin, turned)
            if alt is not None:
                # a symmetric scene (map.md §1, §2 step 2): the parallax, when plausible, picks
                # one; otherwise that reference places it in neither
                got = self._separated(f, s, turned, own, i, ref, corr, cands, feats,
                                      rotated=True)
                if got is None:
                    log.info("%s: against %s, candidate poses %.1f deg apart both pass the "
                             "depth confirmation (a symmetric scene) and the parallax does not "
                             "separate them: that reference places it in neither", f.name, k.id,
                             alt)
                    continue
                if got[1] is not None or not twin:
                    return got
            if not twin:
                return s, None
            got = self._separated(f, s, twin, own, i, ref, corr, cands, feats)
            if got is not None:
                return got
        return None if refs else (s, None)

    def _separated(self, f: FrameIn, s: Solve, alts: list[Solve], own: NDArray[np.float32],
                   j: int, ref: DepthRef, corr: _Corr, cands: list[Keyframe], feats: Features,
                   rotated: bool = False) -> tuple[Solve, _Sub | None] | None:
        """The frame's pose ``s`` and candidate poses ``alts``, all confirmed by reference
        ``cands[j]``'s depth, separated by the two-view parallax of the frame's pair with that
        reference (measured over the pair's matches, ``standpoint.two_view``, and predicted
        there by the frame's depth at each pose): translational twins, which share its rotation
        at least ``TWIN_MIN_M`` away (``twin_pick``; map.md §1, §2 step 2), or, ``rotated``,
        candidates ``SYMMETRIC_MIN_DEG`` or more from it (map.md §1 "Symmetric scenes":
        ``rotated_pick``, only when plausible). Returns ``(s, None)`` when it picks ``s``; a
        candidate it picks, refined on all the frame's correspondences, with them, when it stays
        that candidate (within ``TWIN_MIN_M`` and ``SYMMETRIC_MIN_DEG``, ``MIN_INLIERS``,
        confirmed by the reference); None when the parallax does not separate them (that
        reference places the frame in neither) or the candidate does not hold."""
        k = cands[j]
        poses = [s, *alts]
        centres = [p.c for p in poses]
        Rs = [p.R for p in poses]
        what = "candidate poses" if rotated else "translational twins"
        measured, preds = self._twin_parallax(f, feats, k, own, poses)
        pick = None if measured is None else (
            rotated_pick(measured, preds, Rs, centres) if rotated
            else twin_pick(measured, preds, centres))
        far = ", ".join((f"{rot_deg(s.R.T @ p.R):.1f} deg " if rotated else "")
                        + f"{float(np.linalg.norm(p.c - s.c)):.2f} m" for p in alts)
        if pick is None:
            if not rotated:
                log.info("%s: against %s, translational twins (%s away) pass the depth "
                         "confirmation and the parallax does not separate them: that reference "
                         "places it in neither", f.name, k.id, far)
            return None
        log.info("%s: against %s, %s (%s away): the parallax picks %s", f.name, k.id, what, far,
                 "its pose" if pick == 0 else
                 f"the {'candidate' if rotated else 'twin'} {far.split(', ')[pick - 1]} away")
        if pick == 0:
            return s, None
        t = poses[pick]
        sub = (corr.uv, corr.X, corr.d, corr.kf)
        r, _ = refine_pose(t.R, t.c, *sub, self._refs(cands), f.K)
        if int(r.inliers.sum()) < MIN_INLIERS or float(np.linalg.norm(r.c - t.c)) >= TWIN_MIN_M \
                or rot_deg(r.R.T @ t.R) >= SYMMETRIC_MIN_DEG \
                or not depth_confirmed(DepthRef(r.T, own, f.K.K()), ref):
            log.info("%s: the candidate picked does not hold on its correspondences: no "
                     "placement", f.name)
            return None
        return r, sub

    def _twin_parallax(self, f: FrameIn, feats: Features, k: Keyframe,
                       own: NDArray[np.float32], poses: list[Solve]
                       ) -> tuple[float | None, list[float | None]]:
        """The two-view parallax of a frame's pair with keyframe ``k`` (``standpoint.two_view``
        on their features, its largest consensus: map.md §1) and the one each candidate pose
        predicts at the pair's matches (``predicted_parallax``, the frame's depth ``own``); (None,
        []) without a fit."""
        from oh_my_slam.mapping import standpoint

        self._load_kf(k)
        assert k.feats is not None
        tv = standpoint.two_view(
            standpoint.View(f.name, f.K, feats, np.eye(3), np.zeros(3)),
            standpoint.View(k.name, k.K, k.feats, k.T[:3, :3], k.centre, True))
        if tv is None:
            return None, []
        assert tv.ua is not None
        focal = math.sqrt(f.K.fx * k.K.fx)
        return tv.parallax, [predicted_parallax(tv.ua, f.K, own, f.K,
                                                np.linalg.inv(p.T) @ k.T, focal) for p in poses]

    def _ambiguous(self, f: FrameIn, T: Array, own: NDArray[np.float32], corr: _Corr,
                   cands: list[Keyframe], j: int, ref: DepthRef, twin: list[Solve],
                   turned: list[Solve]) -> float | None:
        """Another candidate pose of a frame against reference ``cands[j]`` that passes the
        depth confirmation as its pose ``T`` does, at least ``SYMMETRIC_MIN_DEG`` from it (map.md
        §1 "Symmetric scenes", §2 step 2; the rule of ``standpoint.two_view`` on this engine's
        candidate poses): sequential PnP hypotheses (``pnp``, then ``refine_pose`` as the
        candidate) on the frame's lifted matches to that reference that the poses before left
        unexplained, up to ``EPIPOLAR_HYPOTHESES`` poses in all, each on at least
        ``MIN_INLIERS``. Returns the angle between the two (deg), or None. Those within
        ``SYMMETRIC_MIN_DEG`` but ``TWIN_MIN_M`` or more from ``T`` that pass it (translational
        twins) are added to ``twin``, every confirmed one ``SYMMETRIC_MIN_DEG`` or more away to
        ``turned`` (the parallax may separate them); the angle returned is the first one's."""
        mine = (corr.kf == j) & np.isfinite(corr.X).all(axis=1)
        uv, X, d = corr.uv[mine], corr.X[mine], corr.d[mine]
        thr = 2.0 * self._thr(f.K)
        left = np.linalg.norm(_project(T[:3, :3], T[:3, 3], X, f.K, False) - uv, axis=1) > thr
        refs = self._refs([cands[j]])
        first: float | None = None
        for _ in range(EPIPOLAR_HYPOTHESES - 1):
            if int(left.sum()) < MIN_INLIERS:
                return first
            idx = np.flatnonzero(left)
            got = pnp(X[idx], uv[idx], f.K, thr)
            if got is None or int(got[2].sum()) < MIN_INLIERS:
                return first
            inl = idx[got[2]]
            s, _ = refine_pose(got[0], got[1], uv[inl], X[inl], d[inl],
                               np.zeros(len(inl), np.intp), refs, f.K)
            deg = rot_deg(T[:3, :3].T @ s.R)
            far = float(np.linalg.norm(s.c - T[:3, 3])) >= TWIN_MIN_M
            if (deg >= SYMMETRIC_MIN_DEG or far) \
                    and depth_confirmed(DepthRef(s.T, own, f.K.K()), ref):
                if deg >= SYMMETRIC_MIN_DEG:
                    turned.append(s)
                    first = deg if first is None else first
                else:
                    twin.append(s)
            left[inl] = False
        return first

    # -- adding keyframes ----------------------------------------------------------------------

    def _keyframe_depth(self, f: FrameIn) -> tuple[NDArray[np.float32], Intrinsics, str, Any]:
        """The depth grid (metres as fused), its intrinsics, its kind and the descriptor."""
        own = depth_image(f)
        if own is not None:
            return own, f.K, "sensor", None
        if f.mono is None:
            return np.zeros((f.K.height, f.K.width), np.float32), f.K, "none", None
        d, Kg, desc, _ = f.mono()
        return (d * self.scale.k).astype(np.float32), Kg, "mono", desc

    def height_consistent(self, f: FrameIn, pl: Placement) -> bool:
        """The height gate (map.md §2) of a placed frame (``height_gate``): on its image-only
        pose and that pose's calibrated sigma when the sent height was a z measurement of it
        (``Placement.height_term``: the gate still measures a disagreement), else on its
        committed pose."""
        if pl.height_term and pl.align_T is not None and pl.image_sigmas is not None:
            return self.height_gate(f.height_m, f.height_sigma_m, pl.align_T, pl.image_sigmas[0])
        assert pl.T is not None
        return self.height_gate(f.height_m, f.height_sigma_m, pl.T, pl.own_sigma_pos())

    def height_gate(self, height_m: float | None, height_sigma_m: float | None,
                    T: Array, sigma_pos_m: float) -> bool:
        """The height gate (map.md §2): with ``height_above_floor_m`` and ``height_sigma_m``
        sent, whether the frame's camera height (its centre's z over the map floor,
        ``floor_z``) agrees with the one sent within ``K_SIGMA`` × sqrt(height_sigma² + σ_z²),
        σ_z = ``sigma_pos_m`` / √3 (its position sigma being 3-D RMS). True when nothing is sent
        or the map has no floor convention."""
        if height_m is None or height_sigma_m is None or not self.has_floor():
            return True
        sz = sigma_pos_m / math.sqrt(3.0)
        dz = float(T[2, 3]) - (self.floor_z or 0.0) - height_m
        return abs(dz) <= K_SIGMA * math.hypot(height_sigma_m, sz)

    def floor_check(self, kind: str, height_m: float | None, height_sigma_m: float | None,
                    T: Array, sigma_pos_m: float, depth: NDArray[np.float32], K_grid: Intrinsics,
                    raw_scale: float) -> FloorCheck:
        """The floor check (``floor_verdict``) of a keyframe's depth (map metres as it would be
        fused, ``raw_scale`` times its raw monocular depth) on a map with a floor convention: a
        monocular depth's own scale reported raw depth to map metres. The monocular scale bound
        is taken about the map's k."""
        if not self.has_floor():
            return FloorCheck()
        chk = floor_verdict(kind, height_m, height_sigma_m, T, sigma_pos_m, depth, K_grid,
                            raw_scale / self.scale.k)
        if chk.scale is not None:
            chk.scale = raw_scale * chk.factor
        return chk

    def floor_ratios(self) -> list[float]:
        """The job's frames' ratios H / h_f (``quality.scale_check``, api.md §4): each
        keyframe the job added (the pose duplicates it dropped are gone) with a sent camera
        height H, per frame or per camera, and a measurable floor plane of its own
        (``own_floor``, the floor check's rule: whether it judged the frame or not, even on a
        map without a floor convention), over its own floor height h_f in its raw depth: a depth
        image's sensor metres, a monocular depth's own metres (its stored grid over its
        ``grid_scale``), before any map scale or own depth scale. Call it before ``save``."""
        out: list[float] = []
        for k in self._added:
            if k.height_m is None or k.height_m <= 0 or k.depth_kind == "none":
                continue
            assert k.grid is not None and k.K_grid is not None  # a job keyframe keeps its grid
            raw = k.grid if k.depth_kind == "sensor" \
                else (k.grid / (k.grid_scale or k.k_used)).astype(np.float32)
            h = own_floor(raw, k.K_grid, k.T[:3, :3], k.height_m,
                          floor_band(k.depth_kind, k.height_m, k.height_sigma_m))
            if h is not None:
                out.append(k.height_m / h)
        return out

    def refine_scale(self, f: FrameIn, T: Array, sigma_pos_m: float, depth: NDArray[np.float32],
                     K_grid: Intrinsics, raw: float, align: float | None = None
                     ) -> tuple[NDArray[np.float32], float]:
        """A registered monocular frame's depth (``raw`` over its raw depth) as scale evidence:
        its alignment onto the map's lifted points (``align``) as the monocular residual, its
        camera height (``add_height_evidence``), then the map's scale re-estimated and the depth
        brought onto it. Returns the depth and ``raw`` at the new scale. A frame the floor check
        does not judge at that scale (``mono_unjudged``: its own depth scale lies beyond the
        monocular bound) is no scale evidence either, which follows its content's exclusion
        (map.md §2): what it recorded is taken back, and its depth is at the
        scale without it."""
        before, noted = copy.deepcopy(self.scale), set(self._evidence_from)
        if align is not None:
            self.scale.depth_residuals.setdefault("mono", []).append(math.log(align))
            del self.scale.depth_residuals["mono"][:-MAX_EVIDENCE]
            self._evidence_from.add(f.name)
        self.add_height_evidence(f, T, depth, K_grid)
        k = self.scale.k
        self._estimate()
        depth = (depth * (self.scale.k / k)).astype(np.float32)
        raw *= self.scale.k / k
        if self.mono_unjudged(f, T, sigma_pos_m, depth, K_grid, raw):
            k = self.scale.k
            self.scale, self._evidence_from = before, noted
            self._estimate()
            depth = (depth * (self.scale.k / k)).astype(np.float32)
            raw *= self.scale.k / k
        return depth, raw

    def mono_unjudged(self, f: FrameIn, T: Array, sigma_pos_m: float,
                      depth: NDArray[np.float32], K_grid: Intrinsics, raw_scale: float) -> bool:
        """Whether the floor check would not judge a monocular frame's depth (map metres as it
        would be fused, ``raw_scale`` over its raw depth): its own depth scale lies beyond the
        monocular scale bound (``floor_verdict``). Asked before its depth is recorded as scale
        evidence (``add_height_evidence``, the monocular residual): that depth is not scale
        evidence, following its content's exclusion (map.md §2)."""
        masked = self._ignored_off(f, depth)
        return not self.floor_check("mono", f.height_m, f.height_sigma_m, T, sigma_pos_m, masked,
                                    K_grid, raw_scale).judged

    @staticmethod
    def _ignored_off(f: FrameIn, depth: NDArray[np.float32]) -> NDArray[np.float32]:
        """A frame's depth without its ignored pixels (no depth point there: no cloud,
        occupancy, free space or floor)."""
        ignore = on_grid(f.ignore, depth.shape)
        if ignore is None:
            return depth
        return np.where(ignore, 0.0, depth).astype(np.float32)

    def add(self, f: FrameIn, feats: Features, pl: Placement, depth: NDArray[np.float32],
            K_grid: Intrinsics, kind: str, descriptor: Any, raw_scale: float | None = None,
            multi_view: bool = False) -> Keyframe:
        """Keep a registered frame as a keyframe and fuse it into the cloud. A frame the height
        gate fails (``height_consistent``) stays a reference but gives no content, and is
        listed in ``height_inconsistent``; so does one the floor check fails (``floor_check``,
        listed in ``floor_inconsistent``), and a monocular one it keeps takes its own depth
        scale (``raw_scale``: its ``depth`` over its raw monocular depth; the map's ``k`` by
        default). ``multi_view``: its depth is a multi-view engine's (``Keyframe.multi_view``).
        While an update runs, the fusion waits for its end (``update``: a frame
        registered there may still be dropped)."""
        assert pl.T is not None and pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None \
            and pl.method is not None
        kid = f"k{self.next_id:06d}"
        self.next_id += 1
        ignore = on_grid(f.ignore, depth.shape)
        depth = self._ignored_off(f, depth)
        raw = (self.scale.k if raw_scale is None else raw_scale) if kind == "mono" else 1.0
        chk = self.floor_check(kind, f.height_m, f.height_sigma_m, pl.T, pl.own_sigma_pos(),
                               depth, K_grid, raw)
        # its own depth scale (map.md §2) is its content's only: its cloud, grid evidence and
        # objects (``floor_factor``); its stored grid and keypoint depths stay at k
        content = depth if chk.scale is None else (depth * chk.factor).astype(np.float32)
        valid = depth[np.isfinite(depth) & (depth > 0)]
        kf = Keyframe(kid, f.name, f.camera_id, f.K, pl.T.copy(), pl.sigma_pos_m,
                      pl.sigma_rot_deg, kind, self.scale.k if kind == "mono" else 1.0,
                      float(np.median(valid)) if valid.size else None, pl.method, pl.inliers,
                      multi_view,
                      pl.own_sigma_pos() if pl.solve_m is None else pl.solve_m)
        kf.feats = feats
        kf.kdepth = sample_depth(depth, K_grid, f.K, feats.kps) if len(feats.kps) \
            else np.zeros(0, np.float32)
        kf.descriptor = None if descriptor is None else np.asarray(descriptor, np.float32)
        kf.grid, kf.K_grid, kf.rgb, kf.ignore = depth, K_grid, f.rgb, ignore
        kf.height_m, kf.height_sigma_m = f.height_m, f.height_sigma_m
        kf.height_ok = self.height_consistent(f, pl)
        if not kf.height_ok:
            self.height_inconsistent.append(f.name)
        if kind == "mono":
            kf.grid_scale = raw
            kf.floor_factor = None if chk.scale is None else chk.factor
        kf.floor_ok, kf.floor_unjudged = chk.ok, not chk.judged
        if not kf.floor_ok:
            self.floor_inconsistent.append(kf.name)
        self.keyframes.append(kf)
        self._added.append(kf)
        pl.keyframe = kid
        if kind != "none":
            self._fuse_later(kf, f.rgb, f.ignore, content, K_grid)
        return kf

    def _fuse_later(self, kf: Keyframe, image: NDArray[np.uint8],
                    ignore: NDArray[np.bool_] | None, depth: NDArray[np.float32],
                    K_grid: Intrinsics) -> None:
        """A keyframe's depth into the cloud when it carries content (``Keyframe.contributes``):
        now, or at the end of the running update (``_defer``)."""
        if self._defer is not None:
            self._defer.append((kf, image, ignore, depth, K_grid))
        elif kf.contributes():
            self._fuse(image, ignore, kf, depth, K_grid)

    def _fuse(self, image: NDArray[np.uint8], ignore: NDArray[np.bool_] | None, kf: Keyframe,
              depth: NDArray[np.float32], K_grid: Intrinsics) -> None:
        """A keyframe's depth into the cloud."""
        from oh_my_slam.reconstruction.pointcloud import pixel_points

        ok = self._fusible(kf, depth, ignore)
        # the later observation wins where it shows a change (map.md §3): what it sees through
        rgb = cv2.resize(image, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
        ok &= ~self._carve(kf, depth, K_grid, ok, rgb)
        if kf.depth_kind == "mono" and not kf.multi_view:
            ok &= ~self._held_surface(kf, depth, K_grid, ok)
        mask = ok & _lattice(depth, K_grid, kf.multi_view)
        if not mask.any():
            return
        pts, idx = pixel_points(depth, K_grid, mask)
        col = rgb.reshape(-1, 3)[idx].astype(np.float64)
        self.cloud.add(pts @ kf.T[:3, :3].T + kf.centre, col,
                       np.stack([pts[:, 2], surface_reach(depth, K_grid).reshape(-1)[idx]], 1))

    @staticmethod
    def _fusible(kf: Keyframe, depth: NDArray[np.float32], ignore: NDArray[np.bool_] | None
                 ) -> NDArray[np.bool_]:
        """The pixels of a keyframe's depth that may be fused: no edge, in range, not ignored."""
        ok = edge_free(depth) & valid_depth(
            depth, fusion_range_m(depth) if kf.multi_view else FUSE_MAX_DEPTH_M)
        if ignore is not None and ignore.any():
            ok &= cv2.resize(ignore.astype(np.uint8), (depth.shape[1], depth.shape[0]),
                             interpolation=cv2.INTER_NEAREST) == 0
        return ok

    def _held_surface(self, kf: Keyframe, depth: NDArray[np.float32], K_grid: Intrinsics,
                      ok: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """The pixels of a single image's depth whose surface the cloud already holds (map.md
        §3: views that agree within fusion's tolerance saw one surface). Its scale and its
        bends differ from image to image by several percent, within that tolerance but many
        voxels: added as they are, each view would draw the wall once more. Compared per cell of
        ``HELD_CELL_PX`` pixels with the cloud's nearest voxel there; samples within
        ``HELD_VOXELS`` of it are not among them: they average in the voxels (``Cloud.add``)."""
        if not len(self.cloud.keys):
            return np.zeros_like(ok)
        h, w = depth.shape
        X = (self.cloud.points() - kf.centre) @ kf.T[:3, :3]
        X = X[X[:, 2] > MIN_DEPTH_M]
        u = np.floor((K_grid.fx * X[:, 0] / X[:, 2] + K_grid.cx) / HELD_CELL_PX).astype(np.int64)
        v = np.floor((K_grid.fy * X[:, 1] / X[:, 2] + K_grid.cy) / HELD_CELL_PX).astype(np.int64)
        cw, ch = math.ceil(w / HELD_CELL_PX), math.ceil(h / HELD_CELL_PX)
        seen = (u >= 0) & (u < cw) & (v >= 0) & (v < ch)
        front = np.full((ch, cw), np.inf)
        np.minimum.at(front, (v[seen], u[seen]), X[seen, 2])
        cell = np.repeat(np.repeat(front, HELD_CELL_PX, 0), HELD_CELL_PX, 1)[:h, :w]
        margin = np.maximum(CARVE_SIGMAS * (kf.content_rel * depth + kf.sigma_pos_m),
                            CARVE_MIN_VOXELS * VOXEL_M)
        off = np.abs(cell - depth)
        out: NDArray[np.bool_] = ok & (off <= margin) & (off > HELD_VOXELS * VOXEL_M)
        return out

    def _carve(self, kf: Keyframe, depth: NDArray[np.float32], K_grid: Intrinsics,
               ok: NDArray[np.bool_], rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
        """A later observation's change against the cloud (map.md §3 "What a later observation
        does"): the voxels a keyframe about to be fused sees through — in front of the surface
        its depth measures along their ray (``ok`` pixels, the smallest depth of the 3 x 3
        around, so an edge never carves) by more than fusion's agreement tolerance,
        ``CARVE_SIGMAS`` × its depth's relative noise at that depth (the differential scale
        uncertainty between this view and the cloud: the map's common scale sigma cancels in a
        same-scale visibility comparison), plus its position sigma, and never less than
        ``CARVE_MIN_VOXELS`` voxels — are removed, so stale content never survives because it
        was once fused. Voxels it sees at its surface, behind it or not at all stay: agreeing
        samples are averaged by the voxels (``Cloud.add``), occluded ones are no evidence.

        A multi-view engine's depth is held to its views' measured spread
        (``MULTI_VIEW_DEPTH_REL``) plus how far its solve disagrees with the map
        (``Keyframe.solve_m``) in place of the position sigma. It also sees through beyond the
        range it is fused to (``fusion_range_m``): what crossed an empty street stands in front of a
        far background. Where its surface and the cloud's lie within that tolerance but are not one
        surface (``CARVE_MIN_VOXELS``), two views measured the same thing from different distances:
        the much closer one (``CLOSER_VIEW``) keeps it, so a wall does not stand twice; also
        where the later view, seeing its surface almost edge-on (``ASLANT_REACH``), reads up to
        ``FAR_OVER_REL`` too far at ``FAR_OVER_M``, less in proportion from closer.
        Whatever it sees through by more goes, however close the earlier view was. On a blank
        patch of the photo (``BLANK_PX``) a surface of its colour up to ``BLANK_REL`` behind is
        the same one too: the later view has it. Returns the keyframe's pixels that give way to a
        closer view's."""
        gives = np.zeros_like(ok)
        if not len(self.cloud.keys):
            return gives
        if kf.multi_view:
            ok = edge_free(depth) & (depth >= MIN_DEPTH_M)
        surf = np.asarray(cv2.erode(np.where(ok, depth, 0.0).astype(np.float32),
                                    np.ones((3, 3), np.uint8), borderValue=0.0), np.float32)
        X = (self.cloud.points() - kf.centre) @ kf.T[:3, :3]
        z = X[:, 2]
        front = z > MIN_DEPTH_M
        h, w = depth.shape
        u = np.full(len(z), -1, np.int64)
        v = np.full(len(z), -1, np.int64)
        u[front] = np.floor(K_grid.fx * X[front, 0] / z[front] + K_grid.cx).astype(np.int64)
        v[front] = np.floor(K_grid.fy * X[front, 1] / z[front] + K_grid.cy).astype(np.int64)
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.zeros(len(z), np.float32)
        d[inside] = surf[v[inside], u[inside]]
        rel, sp = kf.content_rel, kf.sigma_pos_m
        if kf.multi_view:
            # the depth's spread between the views of one solve, and that solve's own error
            # against the map: the sigma to the map's origin grows to metres along a walk, and
            # is shared by the views around
            rel, sp = MULTI_VIEW_DEPTH_REL, kf.solve_m
        margin = np.maximum(CARVE_SIGMAS * (rel * d + sp), CARVE_MIN_VOXELS * VOXEL_M)
        if kf.multi_view:  # the depth its surface spans over a few pixels: a wall seen aslant
            slope = _depth_span(depth, SLOPE_PX)
            margin[inside] += slope[v[inside], u[inside]]
        through = inside & (d > 0) & (d - z > margin)
        if kf.multi_view:
            mine = np.zeros(len(z), np.float32)
            mine[inside] = surface_reach(depth, K_grid)[v[inside], u[inside]]
            seen, reach = self.cloud.near.T
            twice = inside & (d > 0) & (np.abs(d - z) <= margin) \
                & (np.abs(d - z) > CARVE_MIN_VOXELS * VOXEL_M) & (reach > 0)
            # a wall 30 m off and almost edge-on reads a fifth too far: up to its share of that,
            # no view from much farther away cuts what a closer one measured
            over = FAR_OVER_REL * np.minimum(z / FAR_OVER_M, 1.0) * z
            coarse = through & (reach > 0) & (seen < CLOSER_VIEW * z) \
                & (d - z <= over) & (mine >= ASLANT_REACH * d)
            through &= ~coarse
            closer = coarse | twice & (reach < CLOSER_VIEW * mine)
            gives[v[closer], u[closer]] = True
            gives = cv2.dilate(gives.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fused = d <= fusion_range_m(depth)  # only where it puts its own surface
            through |= twice & fused & (mine < CLOSER_VIEW * reach)
        if kf.multi_view:
            # nothing on a blank patch tells its depth: the surface of its colour that an earlier
            # view put a little behind is the same one, and the later view has it
            blank = _depth_span(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) + np.float32(1),
                                BLANK_PX) <= BLANK_RANGE
            at = np.nonzero(inside & (d > 0) & (z - d > margin) & (z <= (1 + BLANK_REL) * d))[0]
            at = at[blank[v[at], u[at]]]
            colour = self.cloud.rgb[at] / self.cloud.count[at, None]
            at = at[np.abs(colour - rgb[v[at], u[at]]).max(axis=1) <= BLANK_COLOUR]
            through[at] = True
        if through.any():
            self.cloud.drop(through)
        return gives

    def depth_residual(self, f: FrameIn, T: Array, depth: NDArray[np.float32], K_grid: Intrinsics
                       ) -> None:
        """A depth image's scale against the map, recorded as its source's residual
        (``ScaleState.depth_residuals['sensor']``, map.md §2 ``scale_sigma_rel``) for a frame
        registered without lifted points (MapAnything): its depth at its committed pose ``T``
        against the keyframes' depth near it (``agreement``: the median ratio of their
        depth to its own where they see it), when at least ``ALIGN_MIN_POINTS`` are seen and the
        ratio lies in ``ALIGN_RANGE``."""
        refs = [r for k in self._near(T) if k.lifts()
                for r in [self._grid(k)] if r is not None]
        a = agreement(backproject(depth, K_grid.K()), T, refs, SENSOR_DEPTH_TOL)
        if a.agree + a.conflict < ALIGN_MIN_POINTS \
                or not ALIGN_RANGE[0] <= a.median_ratio <= ALIGN_RANGE[1]:
            return
        self.scale.depth_residuals.setdefault("sensor", []).append(math.log(a.median_ratio))
        del self.scale.depth_residuals["sensor"][:-MAX_EVIDENCE]
        self._evidence_from.add(f.name)

    def add_height_evidence(self, f: FrameIn, T: Array, depth: NDArray[np.float32],
                            K_grid: Intrinsics) -> None:
        """A monocular keyframe with a known camera height: the height over its raw floor."""
        if f.height_m is None or f.height_m <= 0:
            return
        from oh_my_slam.reconstruction.pointcloud import pixel_points

        ok = edge_free(depth)
        if not ok.any():
            return
        pts, _ = pixel_points(depth / self.scale.k, K_grid, ok)
        R = T[:3, :3]
        if f.mono is not None and f.mono()[3] is not None:
            # along its own gravity, not the chain of registrations
            R = first_camera(f.mono()[3])[:3, :3]
        planes = floor_candidates(pts @ R.T, 0.0, min_share=FLOOR_MIN_SHARE)
        if not planes:
            return
        sig = f.height_sigma_m if f.height_sigma_m else DEFAULT_HEIGHT_SIGMA_M
        fwd = T[:3, 2]
        yaw = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
        self.scale.heights = [*self.scale.heights,
                              [sig / f.height_m, *(f.height_m / h for h in planes)]
                              ][-MAX_EVIDENCE:]
        self.scale.height_yaws = [*self.scale.height_yaws, yaw][-MAX_EVIDENCE:]
        self._evidence_from.add(f.name)
        log.debug("%s: camera height %.3f m over planes %s (raw)", f.name, f.height_m, planes)

    # -- an update -----------------------------------------------------------------------------

    def update(self, frames: list[FrameIn], progress: Callable[[str], None] = log.info,
               static: bool = True, hold: bool = False, fuse: bool = True) -> list[Placement]:
        """Register and fuse ``frames`` into the map over the job's match graph (map.md §2,
        order-independent): ``_register_job``, again while the job plans a second registration
        (``plan_rerun``, ``plan_depth_rerun``, ``plan_rotation_rerun``), then the job ends
        (``end_job``: the pose-duplicate pass, the fusion of the keyframes once their statuses
        are final). With ``hold`` the job stays open for another engine's frames (MapAnything):
        its caller ends it with ``end_job`` (and plans a second registration itself). Without
        ``fuse`` (a dry run, api.md §4: its quality is predicted without fusion) the job ends
        without fusing its keyframes into the cloud."""
        t0 = time.perf_counter()
        new = not self.keyframes
        self.begin_job()
        for f in frames:
            self.job_order.setdefault(f.name, len(self.job_order))
        prep = self._prepared(frames, static)
        self._defer = self._defer or []  # what a held job's other engine registered stays
        snap = self._snapshot()
        self._keep_s = 0.0
        while True:
            pls = self._register_job(frames, prep, progress)
            if hold or not (self.plan_rerun(pls) or self.plan_depth_rerun(pls)
                            or self.plan_rotation_rerun(pls)):
                break
            self._restore(snap)
        fuse_s = self._keep_s
        if not hold:
            dups, end_s = self.end_job(pls, new, fuse)
            pls = [dups.get(pl.name, pl) for pl in pls]
            fuse_s += end_s
        total = time.perf_counter() - t0
        self.timings = {"register": round(total - fuse_s, 3), "fuse": round(fuse_s, 3),
                        "total": round(total, 3)}
        return pls

    def end_job(self, pls: list[Placement], new: bool, fuse: bool = True
                ) -> tuple[dict[str, Placement], float]:
        """The end of a job's registration (``update``; after the other engine's frames when it
        held the job open): the pose-duplicate pass (``_job_duplicates``), then the fusion of
        the keyframes left, in request order whatever order they registered in (``_order_added``:
        the later observation wins, map.md §3), the depth scale, and a new map levelled
        (``_level``, ``pls`` turned with it); the job's caches and its second-registration plan are
        dropped. Without ``fuse`` (a dry run) nothing is fused, so nothing is levelled by the
        cloud's floor either. Returns the duplicates' placements by frame name and the seconds of
        the fusion."""
        t = time.perf_counter()
        dups, gone = self._drop_duplicates(self._job_duplicates())
        pending, self._defer = self._defer or [], None
        self._order_added()
        for kf, image, ignore, depth, K_grid in sorted(
                pending if fuse else [], key=lambda e: e[0].order):
            if self.stop():
                break
            if kf.id not in gone and kf.contributes():
                self._fuse(image, ignore, kf, depth, K_grid)
        self._estimate()
        if fuse and new and self.levels() and self.keyframes:
            self._level([pl for pl in pls if pl.name not in dups])
        for pl in dups.values():
            pl.keyframe = None
        # the job's caches end with it
        self._placed, self._preps, self._digests = {}, {}, {}
        self._exclude, self._evidence_from, self.reran = {}, set(), set()
        self.job_order, self.ups = {}, {}
        return dups, time.perf_counter() - t

    def _order_added(self) -> None:
        """The job's new keyframes take their places in the order of addition: after every
        stored one, in request order (``job_order``)."""
        new = [k for k in self.keyframes if k.id not in self._stored_ids]
        start = max((k.order + 1 for k in self.keyframes if k.id in self._stored_ids), default=0)
        last = len(self.job_order)
        for i, k in enumerate(sorted(new, key=lambda k: self.job_order.get(k.name, last))):
            k.order = start + i

    def shown_after(self) -> Callable[[list[str], Array], NDArray[np.bool_]]:
        """What ``ObjectMap.carve`` asks: for each keyframe (its id), which cloud points one added
        after it shows too, by a sample of its depth within a voxel of them. They stay whatever
        the earlier one saw there: the later observation wins (map.md §3)."""
        from scipy.spatial import cKDTree

        from oh_my_slam.mapping.anchored_objects import Observer
        from oh_my_slam.reconstruction.pointcloud import pixel_points

        at = {k.id: k.order for k in self.keyframes}
        samples: dict[str, NDArray[np.float32]] = {}  # by keyframe, map frame

        def shown(kids: list[str], xyz: Array) -> NDArray[np.bool_]:
            last = np.full(len(xyz), -1)  # the place of the last keyframe that shows each point
            first = min((at[kid] for kid in kids), default=0)
            for k in self.keyframes if len(xyz) else ():
                if at[k.id] <= first or not k.contributes() or k.K_grid is None \
                        or not Observer(k.T, k.K, 0.0, 0.0).sees(xyz):
                    continue
                if k.id not in samples:
                    self._load_grid(k)
                    depth = self.content_grid(k)  # as fused
                    assert depth is not None
                    ok = self._fusible(k, depth, self.ignore_of(k.id))
                    pts, _ = pixel_points(depth, k.K_grid,
                                          ok & _lattice(depth, k.K_grid, k.multi_view))
                    samples[k.id] = (pts @ k.T[:3, :3].T + k.centre).astype(np.float32)
                near = samples[k.id]
                near = near[((near >= xyz.min(0) - VOXEL_M)
                             & (near <= xyz.max(0) + VOXEL_M)).all(axis=1)]
                there = np.isfinite(cKDTree(near).query(xyz, distance_upper_bound=VOXEL_M)[0])
                last[there] = np.maximum(last[there], at[k.id])
            return np.array([last > at[kid] for kid in kids]).reshape(len(kids), len(xyz))

        return shown

    def _job_duplicates(self) -> dict[str, Placement]:
        """The pose-duplicate pass (map.md §2 match graph, step 6; api.md §4): after the
        registration fixed point, every frame the job registered, in canonical name order,
        against the stored keyframes and the job's frames named before it that
        are not duplicates themselves (``duplicate_among``: the registered pose within
        ``duplicate_limits``, its image agreeing). Of a pair, the later-named frame is the
        duplicate: rejected ``duplicate`` naming the other (``keyframe``: its id). Nothing is
        changed (``_drop_duplicates``)."""
        def loaded(k: Keyframe) -> Features | None:
            self._load_kf(k)
            return k.feats

        def entry(k: Keyframe) -> tuple[str, str, Array, Callable[[], Features | None]]:
            return k.name, k.camera_id, k.T, functools.partial(loaded, k)

        cands = [entry(k) for k in self.keyframes if k.id in self._stored_ids and k.reference()]
        out: dict[str, Placement] = {}
        for k in sorted((k for k in self.keyframes if k.id not in self._stored_ids),
                        key=lambda k: (natural_key(k.name), k.camera_id)):
            dup = duplicate_among(k.camera_id, k.T, loaded(k), cands)
            if dup is None:
                cands.append(entry(k))
                continue
            out[k.name] = Placement(k.name, "rejected", "duplicate", inliers=k.inliers,
                                    duplicate_of=dup, keyframe=k.id)
            log.info("%s: a pose duplicate of %s", k.name, dup)
        return out

    def _drop_duplicates(self, dups: dict[str, Placement]
                         ) -> tuple[dict[str, Placement], set[str]]:
        """The pass's duplicates applied: their keyframes dropped (no content, no reference).
        Returns their placements by name and the keyframe ids whose fusion is dropped."""
        gone = {pl.keyframe for pl in dups.values() if pl.keyframe is not None}
        self.keyframes = [k for k in self.keyframes if k.id not in gone]
        self._added = [k for k in self._added if k.id not in gone]
        self.height_inconsistent = [n for n in self.height_inconsistent if n not in dups]
        self.floor_inconsistent = [n for n in self.floor_inconsistent if n not in dups]
        return dups, gone

    def _dup_effects(self, dups: dict[str, Placement], pls: list[Placement]) -> bool:
        """Whether a duplicate of the pass served the job (map.md §2 match graph, step 6): as a
        reference of another placement (``pls``: the job's, ``Placement.refs``) or as scale
        evidence (``_evidence_from``)."""
        return any(name in self._evidence_from
                   or any(d.keyframe in p.refs for p in pls if p.name != name)
                   for name, d in dups.items())

    def job_start(self) -> dict[str, Any]:
        """A held job as it starts: its fusion deferred to its end
        (``_fuse_later``), whichever engine adds a keyframe first, and the state a second
        registration starts again from (``job_restart``)."""
        self._defer = [] if self._defer is None else self._defer
        return self._snapshot()

    def job_restart(self, start: dict[str, Any]) -> None:
        """A held job back at ``start`` (``job_start``) for its second registration; the plan
        (``excluded``, ``reran``) stays."""
        self._restore(start)

    def excluded(self) -> dict[str, Placement]:
        """The frames a planned second registration forces to a placement, by name."""
        return self._exclude

    def plan_rerun(self, pls: list[Placement]) -> bool:
        """Whether the job registers once more (map.md §2 match graph, step 6): when a frame the
        pose-duplicate pass rejects served the job (``_dup_effects``), the second registration
        runs without the pass's duplicates (``_exclude``: their rejection). Once per job
        (``reran``: its ``duplicates``)."""
        if "duplicates" in self.reran:
            return False
        dups = self._job_duplicates()
        if not dups or not self._dup_effects(dups, pls):
            return False
        for name, d in dups.items():
            self._exclude[name] = Placement(name, "rejected", "duplicate", inliers=d.inliers,
                                            duplicate_of=d.duplicate_of)
        self.reran.add("duplicates")
        log.info("pose duplicates %s served the job: it registers once more without them",
                 sorted(dups))
        return True

    def job_stored(self) -> set[str]:
        """The keyframes stored before the running job: the map the depth-consistency limit
        judges new frames against (map.md §4)."""
        return {k.id for k in self.keyframes if k.id in self._stored_ids}

    def plan_rotation_rerun(self, pls: list[Placement]) -> bool:
        """Whether a job registers once more without the few frames whose
        rotation their images contradict (``rotation_plan``; map.md §4 "Repair"): they are
        ``rejected``, ``rotation_inconsistent``. At most ``ROTATION_RUNS`` times, and never more
        than ``ROTATION_MAX_SHARE`` of the registered frames and those left out so far: a round
        beyond either limit is not applied, and it or a failing median rejects the update
        (``rotation_whole``). The depth consistency decides first: an update it rejects whole is
        not repaired."""
        from oh_my_slam.mapping import standpoint

        if self.rotation_plan is None or self.depth_whole:
            return False
        got = self.rotation_plan(pls)
        if got is None:
            self.rotation_whole = True
            return False
        names, n = got
        if not names:
            return False
        out = self.rotation_out | names
        if self.rotation_runs >= standpoint.ROTATION_RUNS or \
                len(out) > standpoint.ROTATION_MAX_SHARE * (n + len(self.rotation_out)):
            self.rotation_whole = True
            return False
        by = {pl.name: pl for pl in pls}
        for name in names:
            self._exclude[name] = Placement(name, "rejected", "rotation_inconsistent",
                                            inliers=by[name].inliers)
        self.rotation_out = out
        self.rotation_runs += 1
        self.reran.add("rotation")
        log.info("the images contradict the rotation of %s (%d registered): the job registers "
                 "once more without them", sorted(names, key=natural_key), n)
        return True

    def plan_depth_rerun(self, pls: list[Placement]) -> bool:
        """Whether the job registers once more for its depth consistency (map.md §4
        "Resolution"): one round of ``standpoint.depth_plan`` over its placements
        ``pls`` at the registration fixed point. A round marks or unmarks stored keyframes
        suspect (``Keyframe.suspect``: no reference from the next registration on) and rejects
        new frames ``depth_inconsistent`` (``_exclude``); when it changed something, the job
        registers again, at most ``DEPTH_RESOLVE_RUNS`` times. The whole-update rejection
        (``depth_whole``) ends it: more than ``DEPTH_REJECT_MAX_SHARE`` of the job's frames
        registered in the first registration (any depth kind, ``depth_first``) rejected, for a
        contradiction or as dependents, or a decision pending when the run limit is reached. Such a
        round is not applied: its rows (``applied`` false) and marks (``depth_pending``) are
        reported as it decided them."""
        from oh_my_slam.mapping import standpoint

        if self.depth_whole:
            return False
        got = standpoint.depth_plan(self, pls)
        if got is None:
            return False
        rows, res, n = got
        if self.depth_first is None:
            self.depth_first = n
        if not (res.reject or res.mark or res.veto):
            self.depth_rows.update(rows)
            return False
        rejected = {**self.depth_rejected, **res.reject}
        crossed = len(rejected) > standpoint.DEPTH_REJECT_MAX_SHARE * self.depth_first
        if crossed or self.depth_runs >= standpoint.DEPTH_RESOLVE_RUNS:
            # no consistent part remains (a contradiction remains): the round is reported as it
            # decided, not applied
            kname = {k.id: k.name for k in self.keyframes}
            names = set(res.reject) | {kname[kid] for kid in res.mark}
            self.depth_rows.update({key: {**r, "applied": False} if r["outcome"] in (
                "frame_rejected", "keyframe_suspect") and set(key) & names else r
                for key, r in rows.items()})
            self.depth_pending = dict(res.mark)
            self.depth_whole = True
            log.info("depth consistency: %d of %d frames rejected, run %d: no consistent part "
                     "remains", len(rejected), self.depth_first, self.depth_runs)
            return False
        self.depth_rows.update(rows)
        for kid in res.veto:
            kf = self.keyframe(kid)
            assert kf is not None
            kf.suspect = None
            del self.depth_suspects[kid]
            self.depth_vetoed.add(kid)
        for kid, ev in res.mark.items():
            kf = self.keyframe(kid)
            assert kf is not None
            kf.suspect = {"contradicted_by": ev}
            self.depth_suspects[kid] = ev
        by = {pl.name: pl for pl in pls}
        for name, with_ in res.reject.items():
            self._exclude[name] = Placement(name, "rejected", "depth_inconsistent",
                                            inliers=by[name].inliers, depth_with=with_)
        self.depth_rejected = rejected
        self.depth_runs += 1
        self.reran.add("depth")
        log.info("depth consistency: rejects %s (%d of %d registered so far), marks %s suspect, "
                 "unmarks %s: it registers once more", sorted(res.reject), len(rejected),
                 self.depth_first, sorted(res.mark), sorted(res.veto))
        return True

    def _prepared(self, frames: list[FrameIn], static: bool) -> list[_Prep]:
        """The job's frames as registration needs them (``_prepare``), the static image
        content left out (``static_content``) unless the job's features left it out already
        (``job_features``): once per job for the same frames, static pass and depth scale (a
        second registration measures them as the first did, ``_preps``)."""
        key = (tuple(id(f) for f in frames), static, self.scale.k)
        got = self._preps.get(key)
        if got is None:
            prep = [self._prepare(f) for f in frames]
            if static:
                static_content(frames, prep)
            got = self._preps[key] = (list(frames), prep)  # the frames kept: their ids stay
        return got[1]

    def _digest(self, a: NDArray[Any] | None) -> bytes | None:
        """A content digest of an array of the job (None for none), once per array (a weak
        reference kept with it: an id another array reuses is digested again)."""
        if a is None:
            return None
        got = self._digests.get(id(a))
        if got is None or got[0]() is not a:
            got = self._digests[id(a)] = (weakref.ref(a), hashlib.blake2b(
                np.ascontiguousarray(a).tobytes(), digest_size=16).digest())
        return got[1]

    def _kf_state(self, k: Keyframe) -> tuple[Any, ...]:
        """All ``place`` reads of a candidate keyframe (``_place_cached``'s key): its identity,
        pose, its depth kind and scale, its features, keypoint depths and depth grid (by
        content), and its sigmas."""
        self._load_kf(k)
        self._load_grid(k)
        f = k.feats
        return (k.id, k.name, k.camera_id, json.dumps(k.K.to_dict(), sort_keys=True),
                k.T.tobytes(), k.depth_kind, k.k_used, k.median_depth,
                None if f is None else (self._digest(f.kps), self._digest(f.desc)),
                self._digest(k.kdepth), self._digest(k.grid),
                None if k.K_grid is None else json.dumps(k.K_grid.to_dict(), sort_keys=True),
                k.sigma_pos_m, k.sigma_rot_deg, k.floor_factor)

    def _prepare(self, f: FrameIn) -> _Prep:
        """A frame's features, its scene distance (depth image, else, for a suspicious frame,
        its monocular depth: too_close) and retrieval descriptor."""
        scene = _median(f.depth)
        mono = None
        if scene is None and f.mono is not None:
            mono = f.mono()
            if f.check_close:
                d = _median(mono[0])
                scene = None if d is None else d * self.scale.k
        feats = f.feats if f.feats is not None else features(f.rgb, f.ignore)
        return _Prep(feats, scene, scene is not None and scene < TOO_CLOSE_M,
                     None if mono is None else mono[2])

    def _snapshot(self) -> dict[str, Any]:
        """What registering a job changes in the map (``_restore``): the keyframes, the scale
        evidence, the origin's height and the job's records."""
        return {"keyframes": list(self.keyframes), "added": list(self._added),
                "next_id": self.next_id, "scale": copy.deepcopy(self.scale),
                "origin_height_m": self.origin_height_m,
                "height_inconsistent": list(self.height_inconsistent),
                "floor_inconsistent": list(self.floor_inconsistent),
                "defer": None if self._defer is None else list(self._defer),
                "evidence_from": set(self._evidence_from)}

    def _restore(self, snap: dict[str, Any]) -> None:
        self.keyframes, self._added = list(snap["keyframes"]), list(snap["added"])
        self.next_id, self.scale = snap["next_id"], copy.deepcopy(snap["scale"])
        self.origin_height_m = snap["origin_height_m"]
        self.height_inconsistent = list(snap["height_inconsistent"])
        self.floor_inconsistent = list(snap["floor_inconsistent"])
        self._defer = None if snap["defer"] is None else list(snap["defer"])
        self._evidence_from = set(snap["evidence_from"])

    def _keep(self, f: FrameIn, pr: _Prep, pl: Placement,
              progress: Callable[[str], None]) -> Keyframe:
        """Store a registered frame as a keyframe (``add``): its depth (a depth image; else its
        monocular depth brought onto the map's scale, its camera height refining that scale)
        and, for a depth image, its depth's residual against the map."""
        t = time.perf_counter()
        assert pl.T is not None
        depth, Kg, kind, desc = self._keyframe_depth(f)
        raw = self.scale.k  # a monocular depth over its raw depth (``add``)
        # the depth against the map's lifted points
        a = None if kind == "none" or pl.lifted is None else depth_alignment(
            pl.T if pl.align_T is None else pl.align_T, *pl.lifted, depth, Kg, f.K)
        if kind == "sensor" and a is not None:  # its source's residual
            self.scale.depth_residuals.setdefault("sensor", []).append(math.log(a))
            del self.scale.depth_residuals["sensor"][:-MAX_EVIDENCE]
            self._evidence_from.add(f.name)
        if kind == "mono":
            # its own scale brought onto the map's (the monocular model's metres vary from
            # frame to frame), on the points lifted at the map's current scale
            if a is not None:
                depth = (depth * a).astype(np.float32)
                raw *= a
            depth, raw = self.refine_scale(f, pl.T, pl.own_sigma_pos(), depth, Kg, raw, a)
        kf = self.add(f, pr.feats, pl, depth, Kg, kind, desc, raw)
        progress(f"{f.name}: {pl.status} ({pl.method}, {pl.inliers} inliers)")
        self._keep_s += time.perf_counter() - t
        return kf

    def _register_job(self, frames: list[FrameIn], prep: list[_Prep],
                      progress: Callable[[str], None]) -> list[Placement]:
        """One registration of the job over its match graph (map.md §2), the frames a plan left
        out (``_exclude``) rejected as given:

        1. on an empty map, the origin (``_origin_of``);
        2. rounds (``_rounds``): every frame not yet registered is placed against the
           keyframes as they stand, and one that registers becomes a reference;
        3. what never registered keeps its last placement, rejected.

        The result depends on the frames, not their request order (canonical order wherever an
        order matters). The pose duplicates are decided after it, once (``end_job``)."""
        out = {i: copy.copy(self._exclude[f.name]) for i, f in enumerate(frames)
               if f.name in self._exclude}
        pending = sorted((i for i in range(len(frames)) if i not in out),
                         key=lambda i: _order(frames, i))
        if not self.keyframes:
            self._origin_of(frames, prep, pending, out, progress)
        self._rounds(frames, prep, pending, out, progress)
        return [out[i] for i in range(len(frames))]

    def _origin_of(self, frames: list[FrameIn], prep: list[_Prep], pending: list[int],
                   out: dict[int, Placement], progress: Callable[[str], None]) -> None:
        """The origin of an empty map (``_register_job`` step 1), taken out of ``pending``: the
        first frame in canonical name order (map.md §1, §2) that is not too close; the ones
        before it are rejected ``too_close`` (an origin has no inliers)."""
        while pending:
            i = pending.pop(0)
            if prep[i].close:
                out[i] = Placement(frames[i].name, "rejected", "too_close",
                                   scene_m=prep[i].scene)
                continue
            out[i] = self._origin(frames[i])
            self._keep(frames[i], prep[i], out[i], progress)
            return

    def _rounds(self, frames: list[FrameIn], prep: list[_Prep], pending: list[int],
                out: dict[int, Placement], progress: Callable[[str], None]) -> None:
        """Rounds over the match graph (``_register_job`` step 2) until one registers nothing:
        in canonical order, each frame of ``pending`` is placed against the keyframes as they
        stand (again only when its candidates changed since its last placement), joining a
        standpoint, the distance limit applied; one that registers becomes a reference at once
        (``_keep``). A frame that fails in one round is placed again in the next against what
        registered since: the fixed point does not depend on the request order."""
        seen: dict[int, tuple[str, ...]] = {}
        grown = True
        while grown:
            grown = False
            for i in list(pending):
                f, pr = frames[i], prep[i]
                cands = self.candidates_for(pr.descriptor)
                ids = tuple(k.id for k in cands)
                if seen.get(i) == ids:
                    continue  # nothing new to match: as it was
                seen[i] = ids
                pl = self._place_cached(i, f, pr, cands)
                if pl.status == "registered" and self.standpoint is not None:
                    pl = self.standpoint(f, pr.feats, pl)
                # the 300-inlier exemption counts image feature inliers only (api.md §4)
                if pr.close and pl.inliers < TOO_CLOSE_INLIERS:
                    pl = Placement(f.name, "rejected", "too_close", inliers=pl.inliers,
                                   scene_m=pr.scene)
                out[i] = pl
                if pl.status == "registered":
                    pending.remove(i)
                    self._keep(f, pr, pl, progress)
                    grown = True

    def _place_cached(self, i: int, f: FrameIn, pr: _Prep, cands: list[Keyframe]) -> Placement:
        """``place`` of job frame ``i``, once per candidate set (all it reads of them,
        ``_kf_state``) and map depth scale (its factor, source and sigma: the lifted points,
        sigmas and scale evidence depend on it): a second registration that finds both as before
        reuses it. A copy each time (its fields are reassigned, never changed in place, by the
        steps after)."""
        key = (i, id(f), id(pr.feats), tuple(self._kf_state(k) for k in cands),
               (self.scale.k, self.scale.source, self.scale.sigma_rel))
        got = self._placed.get(key)
        if got is None or got[0] is not f:  # (the frame kept with it: its id stays its own)
            got = self._placed[key] = (f, self.place(f, pr.feats, cands))
        return copy.copy(got[1])

    def keyframe(self, kid: str) -> Keyframe | None:
        """The keyframe of id ``kid``, or None."""
        return next((k for k in self.keyframes if k.id == kid), None)

    def _origin(self, f: FrameIn) -> Placement:
        """The first frame of a map, which fixes the map frame (``first_camera``, map.md §1)."""
        self.origin_height_m = f.height_m if f.height_m is not None and f.height_m > 0 else None
        T = first_camera(None if f.mono is None else f.mono()[3], self.origin_height_m)
        return Placement(f.name, "registered", None, T, MIN_SIGMA_POS_M, MIN_SIGMA_ROT_DEG, 0,
                         "origin")

    def levels(self) -> bool:
        """Whether the running job may still level the map: a new one (map.md §1); a stored map
        is never turned."""
        return not self._stored_ids

    def _gravity(self) -> tuple[Array, float]:
        """The up direction of a new map from every image's gravity (``ups``, each
        turned by its keyframe's pose; the origin's is +z: ``first_camera``): their geometric
        median, which a few wrong ones do not move, and how far (deg) a plane may tilt from it
        and still be the floor: ``FLOOR_TILT_DEG`` for one image, else the images' own error
        (``GRAVITY_SIGMA_DEG``) over the root of their number, at three sigma."""
        u = np.array([[0.0, 0.0, 1.0]] + [k.T[:3, :3] @ unit(self.ups[k.id])
                                         for k in self.keyframes if k.id in self.ups])
        g = unit(np.median(u, axis=0))
        for _ in range(GRAVITY_ROUNDS):
            w = 1.0 / np.maximum(np.linalg.norm(u - g, axis=1), 1e-3)
            g = unit(w @ u)
        n = len(u)
        return g, FLOOR_TILT_DEG if n == 1 else 3.0 * GRAVITY_SIGMA_DEG / math.sqrt(n)

    def _level(self, pls: list[Placement]) -> None:
        """A new map's up from gravity and the floor plane (map.md §1): the
        first-camera rule levelled it by the origin frame's gravity alone; every image's
        gravity (``_gravity``) says how far that is off, and the large horizontal plane below
        the cameras that holds the most points (``floor_candidates``, with ``FLOOR_MIN_SHARE``
        of the cloud's points) refines it when its normal agrees with them: a street climbs, and
        a plane fitted on a desk or on a bent floor leans. A plane whose tilt depends on which
        of its points are sampled (``LEVEL_FITS``) by more than the gravity's own sigma refines
        nothing. The whole map turns about the origin
        camera's centre (it stays straight above the origin) by the rotation bringing that up
        onto +z, then about +z so its viewing direction stays +x on the horizontal plane.
        Nothing turns when it tilts by less than ``LEVEL_MIN_DEG``."""
        n, tol = self._gravity()
        pts = self.cloud.points()
        centres = np.array([k.centre for k in self.keyframes])
        below = float(centres[:, 2].min())
        q = pts - np.array([0.0, 0.0, below])
        planes = floor_candidates(q, MAP_FLOOR_SHARE, min_share=FLOOR_MIN_SHARE, sampled=True)
        under = q[np.isfinite(q).all(axis=1) & (q[:, 2] < -MIN_CAMERA_HEIGHT)]
        fits = [horizontal_plane(under, planes[0], LEVEL_BAND_REL, seed)
                for seed in range(LEVEL_FITS)] if planes else []
        ups = [f[0] for f in fits if f is not None]
        by = "its images' gravity"
        if ups and float(ups[0] @ n) >= math.cos(math.radians(tol)) \
                and min(float(u @ ups[0]) for u in ups) >= math.cos(math.radians(tol / 3.0)):
            n, by = ups[0], "its floor plane"
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
        if tilt < LEVEL_MIN_DEG:
            return
        axis = unit(np.cross(n, [0.0, 0.0, 1.0]))
        R = exp_so3(axis * math.radians(tilt))
        fwd = R @ self.keyframes[0].T[:3, 2]
        yaw = math.atan2(float(fwd[1]), float(fwd[0]))
        R = exp_so3(np.array([0.0, 0.0, -yaw])) @ R
        c0 = self.keyframes[0].centre.copy()
        M = pose(R, c0 - R @ c0)
        for k in self.keyframes:
            k.T = M @ k.T
        for pl in pls:
            pl.T = None if pl.T is None else M @ pl.T
            pl.align_T = None if pl.align_T is None else M @ pl.align_T
        self.cloud = self.cloud.rotated(R, M[:3, 3])
        log.info("levelled the map by %s (%.2f deg)", by, tilt)

    def sensor_depth(self, k: Keyframe) -> tuple[NDArray[np.float32], Intrinsics] | None:
        """A keyframe's depth image (``depth_kind`` sensor) at the map's depth scale now, on its
        grid, with the grid's intrinsics; None for a monocular or depth-less keyframe."""
        if k.depth_kind != "sensor" or k.K_grid is None:
            return None
        ref = self._grid(k)
        return None if ref is None else (ref.depth, k.K_grid)

    def _load_grid(self, k: Keyframe) -> None:
        """A keyframe's depth grid as fused (``kf/<id>.depth.npy``), loaded once."""
        if k.grid is None and k.K_grid is not None:
            p = self.root / KF_DIR / f"{k.id}.depth.npy"
            if p.exists():
                k.grid = np.load(p).astype(np.float32)

    def _grid(self, k: Keyframe, content: bool = False) -> DepthRef | None:
        """A keyframe's depth grid at the map's depth scale now (as its ``content`` takes it:
        ``_scaled``), as a depth reference."""
        self._load_grid(k)
        if k.grid is None or k.K_grid is None:
            return None
        return DepthRef(k.T, self._scaled(k, k.grid, content), k.K_grid.K())

    def witness(self, kid: str) -> View | None:
        """A stored keyframe with its depth, to see through a place with
        (``anchored_objects.seen_through``) or to judge an object on (``judge``); None when the
        map no longer has it."""
        from oh_my_slam.mapping.anchored_objects import JUDGE_MAX_DEPTH_M, witness

        k = self.keyframe(kid)
        ref = None if k is None else self._grid(k, content=True)
        if k is None or ref is None or k.K_grid is None:
            return None
        shape = (ref.depth.shape[0], ref.depth.shape[1])
        return dataclasses.replace(witness(kid, k.T, k.K_grid, ref.depth),
                       ignore=on_grid(self.ignore_of(kid), shape), depth_rel=k.content_rel,
                       range_m=fusion_range_m(ref.depth) if k.multi_view else JUDGE_MAX_DEPTH_M)

    def floor(self) -> tuple[float | None, float]:
        """The map's one floor estimate (map.md §5-§6): its height and the spread of the
        floor's points about it (``floor_spread``), which the objects and the grid both use: the
        estimate of the rules below (``_floor_estimate``), or the previous state's
        ``floor_z_m`` (``floor_prev``) while the estimate lies within max(0.06 m, 3 × its own
        ``floor_sigma_m``) of it (map.md §6 "Floor across updates"). The estimate is kept for
        ``save``."""
        z, sig = self._floor_estimate()
        kept = kept_floor(self.floor_prev, z, sig)
        if kept != z:
            assert kept is not None
            z, sig = kept, floor_spread(self._floor_points()[:, 2], kept)
            self._floor_convention = kept == 0.0  # the previous state's z 0
        self._last_floor = z
        return z, sig

    def _floor_estimate(self) -> tuple[float | None, float]:
        """A map's floor estimate by the rules of map.md §6, before the previous state's
        is kept (``floor``). The floor is the surface the robot stands on, among the large
        horizontal planes of the cloud below every camera (``floor_candidates``):

        * the first frame had a camera height: z 0 (the floor that height defines, map.md §1),
          refined to the observed plane nearest it when that lies within
          ``FLOOR_BAND_SIGMAS`` of its own points' spread (``floor_sigma_m``);
        * otherwise the lowest at most ``FURNITURE_STEP_M`` below the nearest
          (``standing_floor``); without a plane, the lowest dense layer.

        The planes are those holding ``MAP_FLOOR_SHARE`` of the best one's sampled points, at
        their distance below the lowest camera, and (map.md §2: one definition of a large plane)
        ``FLOOR_MIN_SHARE`` of all the cloud's points."""
        pts = self.cloud.points()
        centres = np.array([k.centre for k in self.keyframes]).reshape(-1, 3)
        below = float(centres[:, 2].min()) if len(centres) else 0.0
        floor = None
        # the heights of the points under the robot, which the floor's spread is taken over
        # (map.md §6 "Floor sigma")
        spread = self._floor_points()[:, 2]
        self._floor_convention = False
        if self.origin_height_m is not None:
            floor = 0.0
            self._floor_convention = True
            if len(pts):
                # the observed plane nearest the height's floor, accepted within
                # FLOOR_BAND_SIGMAS of its own points' spread (map.md §6)
                planes = [below - h for h in floor_candidates(
                    pts - np.array([0.0, 0.0, below]), MAP_FLOOR_SHARE,
                    min_share=FLOOR_MIN_SHARE, sampled=True)]
                if planes:
                    z = min(planes, key=abs)
                    if abs(z) <= FLOOR_BAND_SIGMAS * floor_spread(spread, z):
                        floor, self._floor_convention = z, False
        elif len(pts):
            h = standing_floor(pts - np.array([0.0, 0.0, below]))
            floor = lowest_layer(pts[:, 2], below) if h is None else below - h
        if floor is None:
            return None, FLOOR_SIGMA_DEFAULT_M
        return floor, floor_spread(spread, floor)

    def _floor_points(self) -> NDArray[np.float64]:
        """The cloud's points the floor's spread is taken on (``floor_spread``, map.md §6
        "Floor sigma"): those under the robot, within ``FLOOR_NEAR_M`` of a camera (the floor's
        points, not walls or counters away from it that lie within ``FLOOR_SPREAD_M`` of its
        height)."""
        pts = self.cloud.points()
        centres = np.array([k.centre for k in self.keyframes]).reshape(-1, 3)
        return pts[_near_standpoints(pts, centres)]

    def bounds(self) -> NDArray[np.float64]:
        """The points bounding the map: its cloud's (never a camera's: map.md §2)."""
        return self.cloud.points()

    def floor_and_bounds(self) -> tuple[float | None, NDArray[np.float64]]:
        """The floor height (``floor``) and the points bounding the map (``bounds``)."""
        return self.floor()[0], self.bounds()
