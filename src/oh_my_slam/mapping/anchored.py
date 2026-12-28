"""Prior-first registration and incremental fusion (the *anchored* map; README "Prior-first
registration").

A map whose first update carries camera pose priors (``metric`` or ``drifting``) is kept here,
in the priors' frame, and never re-posed:

* **Map frame.** The origin frame is placed at its prior: the priors' frame is the map frame.
* **Match graph** (map.md §2, ``AnchoredMap._register_job``). A job's registration does not
  depend on its frames' request order: wherever an order matters the frames go in canonical
  order (``natural_key`` of their names, then camera). Rounds place every frame not yet
  registered against the confirmed keyframes as they stand; one that registers (an edge: at
  least ``MIN_INLIERS`` image inliers and its fitted pose passing the prior checks) is a
  reference at once; a frame that fails is placed again in the next round. A component the
  confirmed map does not reach is seeded at the prior of one of its frames without an image
  pose, kept only when another frame registers through it. A frame that ends the job kept is
  never a reference; keyframes are fused into the cloud once the statuses are final.
* **Drift estimate** (map.md §1, ``_fit_drift``). Within a job every drifting prior is predicted
  from the estimate in force when the job starts; after it the estimate is fitted robustly over
  the job's drifting-prior frames with an image pose, a large change needing three frames and
  half the job, and a frame it leaves out is rejected ``prior_conflict``; a changed estimate
  registers the job again under it.
* **Place first.** Every frame is first placed by its prior — a metric prior as given, a
  drifting one through the drift estimate (``Drift``) with sigmas that grow with the travel
  since the last frame the images confirmed — then refined against the confirmed keyframes
  nearest to that pose (by prior pose, else by retrieval descriptor):
  * SIFT matches against those keyframes, each match lifted to 3-D by the keyframe's depth;
  * PnP (RANSAC) on the lifted points and a robust Gauss-Newton refinement, the stored poses
    held fixed. PnP comes first even for a camera turning in place: the lifted points fix its
    rotation, and a wrong depth scale moves only its centre (along its distance to the
    keyframes). Without enough lifted points, a rotation-only fit at the prior's centre, when
    that is within ``ROTATION_FALLBACK_M`` of a keyframe (without a prior: at the best-matched
    keyframe's centre);
  * the image pose, the prior and the sent camera height are combined by their sigmas
    (``fuse_measures``: the prior's pitch and roll by its ``sigma_tilt_deg`` when given; the
    height a z measurement above the map floor, map.md §2 oms/2.4). Each frame so
    placed is a fixed reference for the frames placed after it in the same update.
* **Origin.** The map frame is the priors' frame. While the map has no image-confirmed
  keyframe, the first frame with a prior in canonical order that passes the checks and is not
  too close is placed at its prior and registered (``origin``); one before it that fails them is
  kept at its prior (it still lies in the map frame, api.md §4). Without any prior, the first frame is the origin
  (``first_camera``): with a camera height, the origin is the floor below it (map.md §1).
* **Kept at prior.** A frame with a prior that its images do not confirm (no image pose, an
  image pose too loose, an image pose beyond the conflict bound without strong support, an image
  that failed the checks: ``FrameIn.unconfirmed``, or a frame too close) is ``kept_at_prior``
  (api.md §4): at its prior as placed (metric as given; drifting through the odometry's
  correction) with the prior's own sigmas (drifting: grown by the drift), prior residual 0, and
  ``Placement.detail`` saying why (``no_image_pose``, ``loose_image_pose``,
  ``conflict_unsupported``; none for a failed check). A frame without an image pose is kept
  whatever its depth says: depth never places a frame. It is stored with its features, image, depth and reason, but it is never a reference for later
  frames nor scale evidence (map.md §2): only image-confirmed frames are (``Keyframe.usable``).
  Nor is it fused into the cloud, but for the too-close exception (api.md §4,
  ``Keyframe.contributes``): kept only for ``too_close``, with a metric prior and a depth image,
  its depth inside ``DEPTH_VALID_RANGE_M`` is fused at its prior pose.
* **Re-registration.** After each round, when the job has registered new frames that overlap a
  stored
  ``kept_at_prior`` keyframe (the overlap of map.md §1 with the kept frame as the reference:
  ``REREGISTER_OVERLAP`` of its image's 8 x 8 cells holding an epipolar inlier, ``coverage``),
  that keyframe is placed again against the confirmed map (``reregister``) by its images only,
  never its depth (a frame kept for a failed check too); confirmed, its pose leaves
  ``kept_at_prior`` and it is fused (``reregistered``: name and displacement); otherwise it stays
  kept with its reason. Confirmed, it is a reference for the job's later rounds.
* **Height gate** (map.md §2, ``height_consistent``). A frame whose camera height (its
  image-only pose's when the sent height was a z measurement of it, else its committed one)
  disagrees with the one sent beyond ``K_SIGMA`` × sqrt(height_sigma² + σ_z²) stays registered
  but gives no content (``Keyframe.height_ok``; ``height_inconsistent``).
* **Floor check** (map.md §2, oms/2.4, ``floor_check``). A frame with a sent height whose own
  depth holds a floor plane at its committed pose: a depth image whose floor disagrees with the
  height beyond its bound gives no content; a monocular depth takes its own scale, H / h_f,
  in place of the map's, and none when that lies beyond ``MONO_FLOOR_BOUND_REL`` of ``k``
  (``Keyframe.floor_ok``; ``floor_inconsistent``; ``Keyframe.depth_scale``).
* **Static image content** (map.md §1, ``static_content``). Features fixed in the image across
  three frames of the job turned pairwise by more than ``STATIC_ROT_DEG`` are left out of
  matching.
* **prior_conflict.** Only when a strongly supported image pose lies beyond the combined bound
  ``K_SIGMA`` × sqrt(σ_prior² + σ_image²) of the prior (position and rotation separately; σ_image
  its image-only calibrated sigma, ``mapping.sigmas``; σ_prior drift-grown for a drifting prior)
  and no image hypothesis of support >= ``SUPPORT_MIN`` lies within that bound (``_near_prior``);
  a supported hypothesis near the prior registers the frame instead. A frame whose image failed
  a check is kept at its prior before any of this (api.md §4: the check wins).
* **Calibrated sigmas.** Every image pose's sigma is calibrated (``mapping.sigmas.calibrated``:
  its covariance with the image-registration noise floor of its data kind, the references'
  depth kind and the prior's trust) before it is weighed or reported.
* **too_close.** A frame whose median scene depth is below ``TOO_CLOSE_M`` and that has fewer
  than ``TOO_CLOSE_INLIERS`` image feature inliers (never depth correspondences: depth never
  overrides it) is too close (api.md §4): rejected ``too_close`` without a
  prior, kept at its prior with a prior (reason: the check its image failed, else
  ``too_close``).
* **duplicate.** One pass after the job's registration (``end_job``): a registered frame within
  ``duplicate_limits`` of a confirmed keyframe of the same camera (stored, or another frame the
  job registered, named before it in canonical order) is rejected ``duplicate``
  (``Placement.duplicate_of``; api.md §4).
* **Priors against images.** Between two registered frames of the update that overlap by at
  least ``OVERLAP_MIN``, the disagreement of the images' relative rotation with the priors' is
  measured (``prior_disagreement_deg``); beyond ``K_SIGMA`` of the priors' combined rotation
  sigmas the frame registered later (canonical order, rounds) has its rotation corrected from
  the images (map.md §1).
* **Scale.** Keyframe depth is the frame's depth image when it has one (metric), else the
  monocular depth times the map's depth scale ``k``. ``k`` comes from the metric priors once
  their centres span ``PRIOR_SPAN_M``: the scale that best brings the image-only PnP positions
  (relative to their reference keyframe) onto the priors' (a similarity of the map's positions
  to the priors); before that from camera heights above the floor seen in the monocular depth;
  else 1 (the monocular model's metres). Positions never move with ``k``: only the depth of the
  monocular keyframes added later, and of the stored ones as used for matching (each keyframe
  records the ``k`` it was fused with).
* **Incremental fusion.** Only the new keyframes are lifted into the map's voxel cloud
  (``Cloud``: a running mean per ``VOXEL_M`` voxel); nothing stored is fused again.

Everything lives under the mapper folder of the map's state: ``state.json`` (keyframes, scale
evidence, odometry correction) and ``kf/<id>.npz`` (features, their depth and the
retrieval descriptor), ``cloud.npz``."""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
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
from oh_my_slam.mapping import body as bl
from oh_my_slam.mapping import sigmas
from oh_my_slam.mapping.anchor import prior_sigmas

if TYPE_CHECKING:
    from oh_my_slam.mapping.anchored_objects import Struck, View

log = get_logger("oh_my_slam.mapping.anchored")

Array = NDArray[np.float64]

ENGINE = "anchored"
STATE_JSON = "state.json"
CLOUD_NPZ = "cloud.npz"
KF_DIR = "kf"
# the stored-to-stored pairs' two-view fits (``AnchoredMap.pair_cache``, map.md §1, P27)
PAIRS_JSON = "stored_pairs.json"
KF_JPEG_QUALITY = 92

MAX_FEATURES = 4000
SIFT_CONTRAST = 0.01  # a quarter of OpenCV's default: simulated and indoor robot frames are low
# in texture (a few hundred features at the default)
ROOTSIFT_QUANT = 512.0
RATIO = 0.8  # Lowe's ratio test
GUIDED_RATIO = 0.9  # the ratio test among the keypoints near a match's predicted pixel
GUIDED_MIN_PX = 6.0  # the predicted pixel's search radius: at least this
GUIDED_MAX_PX = 80.0  # ... at most this
GUIDED_CHUNK = 65536  # descriptor pairs compared at once
GUIDED_ENOUGH = 300  # a keyframe with this many ratio-test matches needs no guided matching
MAX_CANDIDATES = 5
CANDIDATE_MAX_ANGLE_DEG = 100.0  # optical axes further apart share no view
CANDIDATE_MAX_DIST_M = 5.0
CANDIDATE_DIST_UNIT_M = 0.5  # candidate score = distance / unit + angle / unit
CANDIDATE_ANGLE_UNIT_DEG = 30.0
RECENT_CANDIDATES = 8  # without prior or descriptor: the most recent keyframes
RECENT_GUIDED = 3  # without prior: candidates near the last confirmed keyframe added
NO_PRIOR_MIN_INLIERS = 15  # a frame without prior is registered on this many inliers...
NO_PRIOR_MIN_RATIO = 0.15  # ... and this share of its matches
ROTATION_FALLBACK_M = 0.20  # PnP failed: rotation-only still tried up to this distance
ROTATION_FALLBACK_REL = 0.25  # ... or this share of the keyframe's median depth
REPROJ_PX = 3.0  # inlier threshold at 640 px width, scaled with the image width
REF_WIDTH = 640.0
EPIPOLAR_MIN_MATCHES = 30  # a pair with fewer epipolar inliers has no overlap (``epipolar``)
OVERLAP_GRID = 8  # map.md §1 "Overlap": cells per image side
MIN_INLIERS = REGISTRATION_MIN  # the registration minimum (api.md §6)
PIXEL_SIGMA = 1.0  # a match's pixel noise at 640 px width
DEPTH_NOISE_REL = 0.02  # a lifted point's own depth noise (the scale error is a parameter)
SENSOR_SCALE_SIGMA_REL = 0.03  # a depth image's scale, as a prior of its reference's scale
CONFIRM_SIGMA_POS_M = 0.10  # an image pose confirms a frame only this well determined (or
# within twice the prior's sigma)
CONFIRM_SIGMA_ROT_DEG = 2.0
# a rotation-only image pose more than this many of a metric prior's rotation sigmas from it
# confirms the frame only on a depth confirmation with at least this many agreeing points both
# ways (map.md §2, oms/2.19): fewer is a thin overlap (smoke_777f678 _0012 on near clutter, 5.2
# deg off on 57/114 agreeing points; README "Contradiction support")
ROTATION_PRIOR_K = 2.0
ROTATION_CONFIRM_MIN = 200
METRIC_IMAGE_SIGMA_POS_M = 0.05  # an image pose weighed against a metric prior: at least this
METRIC_IMAGE_SIGMA_ROT_DEG = 1.0
K_SIGMA = 3.0
SUPPORT_MIN = 0.25  # a hypothesis's inliers over the best one's: supported from this share
TOO_CLOSE_INLIERS = 300  # a frame this well registered is never rejected for distance alone
OVERLAP_MIN = 0.5  # frames overlapping this much compare their relative rotation to the priors'
# ... not matched only when neither sees any of the other's matched points, at their committed
# poses or at their priors, in its image widened by this share of its size on every side (a
# cost limit with a margin far beyond any rotation error the check exists to catch)
OVERLAP_VIEW_PAD = 1.0
MIN_SIGMA_POS_M = 0.01
MIN_SIGMA_ROT_DEG = 0.1
IMAGE_SIGMA_POS_REL = 0.01  # of the median scene depth: depth bias the covariance does not see
IMAGE_SIGMA_ROT_MIN_DEG = 0.2
REPORT_MIN_SIGMA_POS_M = 0.001  # floors of the reported sigmas
REPORT_MIN_SIGMA_ROT_DEG = 0.01
UNANCHORED_SIGMA_POS_M = 0.10  # rotation-only without a prior: the centre is the keyframe's
# a drift estimate's sigma grows by this share of the distance from its supporting frames
DRIFT_POS_REL = 0.10
DRIFT_ROT_DEG_PER_M = 2.0  # ... and this much per metre of it in rotation
ODO_SCALE_MIN_TRAVEL_M = 0.2
ODO_SCALE_RANGE = (0.5, 2.0)
PRIOR_SPAN_M = 0.3  # metric priors fix the scale once their centres span this
# map.md §1 "Prior scale" (oms/2.18): the priors' one scale, judged once a trust's priors span
# this, on at least this many agreeing depth-image baselines (more than half of them), the
# agreement 3 x max(their robust spread, a baseline's own noise) in ln scale
PRIOR_SCALE_SPAN_M = 0.5
PRIOR_SCALE_MIN = 5
PRIOR_SCALE_NOISE_REL = 0.02
REPLACE_MIN_M = 0.01  # a re-placement's correction below this is not applied
EVIDENCE_SCALE_SIGMA = 1.0  # reference scales left free when a metric prior measures them
FIXED_SCALE_SIGMA = 1e-6  # ... and held when one reference's depth measures an image baseline
SCALE_EVIDENCE_MIN_M = 0.1  # a PnP baseline shorter than this tells little about the scale
SCALE_EVIDENCE_MIN = 3
SCALE_RANGE = (0.2, 5.0)
MAX_EVIDENCE = 500
DEPTH_SIGMA_REL = 0.01  # depth images, before their residuals (README "Prior-first registration")
DEPTH_SENSOR_SIGMA_REL = 0.005  # a depth sensor's own scale error, which no residual shows
# the monocular model's metres against truth (map.md §1, oms/2.12; README "Monocular scale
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
# map.md §1 "Measurable pair", §2 step 2 (P20): a relative pose of two frames carrying depth
# images is confirmed when, both ways, at least this share of one frame's depth points that the
# other's depth sees agree within ``SENSOR_DEPTH_TOL`` (and ``MIN_AGREEING`` of them). True
# poses agree at 1.00 on the tiled and the textured test rooms, a square tile lattice's false
# geometries 90 deg off at 0.59-0.78 (README "Depth confirmation")
DEPTH_CONFIRM_AGREEMENT = 0.90
EPIPOLAR_HYPOTHESES = 3  # sequential RANSAC hypotheses of a pair (``epipolar_hypotheses``)
# map.md §1 "Symmetric scenes" (P24): two depth-confirmed hypotheses of a pair, or candidate poses
# of a frame against one reference, whose rotations are at least this far apart make it ambiguous
# (a symmetric scene: depth agrees with both). Separate from the cycle rule's bound
# (``standpoint.CYCLE_MAX_DEG``): a hypothesis this far from another is a different geometry, not
# the same one measured twice (sequential RANSAC's leftovers of one geometry agree within a degree)
SYMMETRIC_MIN_DEG = 10.0
# map.md §1 "Translational twins" (P28): two depth-confirmed hypotheses (or candidate poses) whose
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
# map.md §1 "Symmetric scenes" (P30): the parallax separates two depth-confirmed hypotheses at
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
# the depth image's valid range (api.md §4, README "Prior-first registration"): only depth in
# [MIN_DEPTH_M, FUSE_MAX_DEPTH_M] metres is fused, a frame kept too close with a metric prior's too
DEPTH_VALID_RANGE_M = (MIN_DEPTH_M, FUSE_MAX_DEPTH_M)
# a multi-view engine's depth (``Keyframe.multi_view``) is fused to this many times its keyframe's
# median depth, from FUSE_MAX_DEPTH_M to this many metres: its keyframes agree as well far as near (on a street 1.1-1.9 % apart in the
# median, at 3 m and at 30-50 m), and 6 m, a depth camera's range, left out the facades across
# it: README "Fusion range"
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
# where priors fixed the frame, the map's floor is looked for among the cloud's points within this
# (horizontally) of an image-confirmed camera: the surface the robot stands on, never a lower one
# seen only past its edge (map.md §6, ``AnchoredMap._floor_estimate``)
FLOOR_NEAR_M = 1.0
MAP_FLOOR_SHARE = 0.5  # a camera-only map's planes hold this share of the best one's points
# without priors or a camera height, the map's floor lies at most this far below the nearest large
# plane (``standing_floor``): between furniture, at most about 0.95 m above its floor, and a
# storey, at least about 2.7 m, for the monocular scale's error either way (README "The floor")
FURNITURE_STEP_M = 1.6
FLOOR_STAND_OUT = 1.5  # a plane of a later pass is this many times denser than its neighbours
# the up direction the gravity model gives of one image (deg, 1 sigma): medians of 0.9-2.1 deg
# around the walls' vertical over 200 images of a street and two rooms
GRAVITY_SIGMA_DEG = 2.0
GRAVITY_ROUNDS = 50  # of the geometric median's reweighting (``_gravity``)
LEVEL_MIN_DEG = 0.1  # a camera-only map's floor plane levels it from this tilt
LEVEL_FITS = 8  # ... when as many samples of its points give it the same tilt
LEVEL_BAND_REL = 0.3  # ... fitted on the points this near its height (a tilted floor spreads)
TOO_CLOSE_M = 0.30  # median scene depth: the distance limit (as mapping.checks.TOO_CLOSE_M)
# a registered frame this near a confirmed keyframe of its camera is a duplicate (api.md §4):
# defaults, raised by the environment (README "Per-input status") up to, not reaching, the caps
DUPLICATE_POS_M = 0.02
DUPLICATE_ROT_DEG = 2.0
DUPLICATE_CAP_POS_M = 0.05
DUPLICATE_CAP_ROT_DEG = 5.0
DUPLICATE_POS_ENV = "OH_MY_SLAM_DUPLICATE_M"
DUPLICATE_ROT_ENV = "OH_MY_SLAM_DUPLICATE_DEG"
DUPLICATE_REMATCH = 0.90  # a pose duplicate's features re-matched in the keyframe (api.md §4)
FAILED_CHECKS = ("plain", "blur", "few_features", "too_close")  # api.md §4, in that order
CONFLICT_DETAIL = "conflict_unsupported"  # api.md §4 ``detail``: an image pose against the prior
LOOSE_DETAIL = "loose_image_pose"  # ... and one too loose to confirm it
REREGISTER_OVERLAP = 0.10  # a new frame sees this share of a kept keyframe's view: placed again
# the match graph (map.md §2): an edge needs the registration minimum of inliers (MIN_INLIERS)
DRIFT_PASSES = 6  # passes before the last: a job re-tested under its drift fit's decision
DRIFT_MIN_SUPPORT = 3  # map.md §1 "Drift estimate": a first estimate or a large change needs
# min(this, n) supporting frames, n the job's frames that can support it, ...
DRIFT_SUPPORT_SHARE = 0.5  # ... and this share of those frames
DRIFT_NEVER_ALONE = 2  # ... and never one frame alone
# the placements at a prior without an independent image-only pose (the origin, a component
# seed): never in the drift fit, its confirmations or its supporting frames (map.md §1)
PRIOR_PLACED = ("origin", "prior")
# map.md §1 "No correction from one view" (oms/2.13; README "Texture-aliasing guards"): an image
# pose moves its drifting prior by more than the prior's own sigma only when this many
# independent views (priors this far apart, or looking this far apart) agree on the correction;
# the views it holds are kept with the map for later jobs, the newest this many
DRIFT_AGREE_MIN = 3
DRIFT_INDEPENDENT_M = 0.5
DRIFT_INDEPENDENT_DEG = 10.0
DRIFT_PENDING_MAX = 20
# ... unless one view rests on MEASURABLE_INLIERS off-floor inliers with no rival fit farther than
# these among its matches (``AnchoredMap._rival_fit``; locate's rival distances, api.md §6)
RIVAL_POS_M = 0.10
RIVAL_ROT_DEG = 5.0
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
# the floor check (map.md §2, oms/2.4; README "Prior-first registration"): a depth image's relative
# depth sigma at the floor (sigma_depth), and the relative bound on one monocular frame's own
# depth scale against the map's: its own constant (map.md §1, oms/2.12), not a multiple of
# ``MONOCULAR_SIGMA_REL``
FLOOR_DEPTH_SIGMA_REL = 0.01
MONO_FLOOR_BOUND_REL = 0.30
# uncovered_cells: how far a keyframe's measured scale is vouched for around its triangulated
# points, of the image's width (README "Keyframe depth scale", What it covers), on this many cells
COVER_REL = 0.05
COVER_COLS = 40
# a keyframe's own depth scale by motion stereo (map.md §1 "Keyframe depth scale", oms/2.14):
# neighbours whose priors' optical axes lie at most this far apart, and the floor of a drifting
# pair's relative translation sigma (a walking robot's odometry over a short move)
KEYFRAME_PAIR_MAX_DEG = 60.0
KEYFRAME_BASELINE_SIGMA_MIN_M = 0.03
KEYFRAME_PAIR_MAX_GAP = 4  # ... and at most this many keyframes of its camera apart in addition order


def recorded_scale_sigma(source: str, sigma: float) -> float:
    """A recorded ``scale_sigma_rel`` as it holds now: a ``monocular`` one is the measured
    constant ``MONOCULAR_SIGMA_REL`` (map.md §1, oms/2.12), also where a map's state
    recorded the nominal one before; any other as recorded."""
    return MONOCULAR_SIGMA_REL if source == "monocular" else float(sigma)


# -- small geometry -------------------------------------------------------------------------------


def rot_deg(R: Array) -> float:
    """The angle of rotation ``R``, in degrees."""
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def exp_so3(w: Array) -> Array:
    out, _ = cv2.Rodrigues(np.asarray(w, np.float64).reshape(3, 1))
    return np.asarray(out, np.float64)


def log_so3(R: Array) -> Array:
    out, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    return np.asarray(out, np.float64).ravel()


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


def _scaled_cov(cov: Array, sp: float, sr: float, centre: bool) -> Array:
    """An image pose's covariance (rotation vector in rad, centre) brought to the sigmas it is
    weighed or reported by: each block scaled so its mean per-axis variance is ``sr`` (deg) and
    ``sp`` squared, the shape (and the correlation of height and pitch) kept; isotropic where a
    block is degenerate. Without ``centre`` (a rotation-only pose) the centre block is
    unmeasured (zero)."""
    out = np.zeros((6, 6))
    r = math.radians(sr)
    tr = float(np.trace(cov[:3, :3]))
    a = 3.0 * r ** 2 / tr if tr > 1e-18 else 0.0
    out[:3, :3] = cov[:3, :3] * a if a else np.eye(3) * r ** 2
    if centre:
        tp = float(np.trace(cov[3:, 3:]))
        b = 3.0 * sp ** 2 / tp if tp > 1e-18 else 0.0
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


def prior_measure(R: Array, c: Array, P: Array, sp: float, sr: float, st: float | None,
                  real: tuple[float, float, float | None]) -> Measure:
    """A pose prior ``P`` as a measurement about ``R``, ``c`` (``fuse_measures``): weighed by
    ``sp`` and per axis by ``sigmas.rotation_axes`` (``sr``; pitch and roll by ``st``, its
    ``sigma_tilt_deg``, when given: map.md §1); its real covariance from ``real`` (position,
    rotation, tilt sigmas)."""
    w = np.radians(sigmas.rotation_axes(sr, st))
    v = np.radians(sigmas.rotation_axes(real[1], real[2]))
    x = np.concatenate([log_so3(P[:3, :3] @ R.T), P[:3, 3] - c])
    return Measure(x, np.diag(np.concatenate([1.0 / w ** 2, np.full(3, 1.0 / sp ** 2)])),
                   np.diag(np.concatenate([v ** 2, np.full(3, real[0] ** 2)])))


def height_measure(c: Array, z: float, sigma: float) -> Measure:
    """The sent camera height as a measurement of the centre's z (map.md §2, oms/2.4): the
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
    """The pose of a camera-only map's first frame (map.md §1, without priors): +z up along the
    gravity it sees (``up_cam``, the up direction in its optical frame; level when unknown), +x
    its viewing direction on the horizontal plane; at the origin, or with a camera height
    ``height_m`` that far above it (the origin is then the floor below the camera)."""
    up = unit(np.asarray((0.0, -1.0, 0.0) if up_cam is None else up_cam, np.float64))
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up  # the optical axis on the horizontal plane
    x = unit(fwd)
    M = np.stack([x, np.cross(up, x), up])  # rows: the map's axes in the optical frame
    return pose(M, np.array([0.0, 0.0, height_m or 0.0]))


def floor_candidates(p: Array, share: float = 0.25, level: bool = False,
                     min_share: float = 0.0, sampled: bool = False) -> list[float]:
    """The camera's heights above every strong horizontal plane below it, in its own points
    ``p`` (camera-centred, z up along gravity, unscaled), best supported first
    (``floor_planes``). With ``level``, each plane's own level below z 0 instead (the mean depth
    of its points below it): the height of a plane among points that are not centred on a
    camera, as a map's cloud (``AnchoredMap._floor_estimate``)."""
    return [h for h, _ in floor_planes(p, share, level, min_share, sampled)]


def floor_planes(p: Array, share: float = 0.25, level: bool = False, min_share: float = 0.0,
                 sampled: bool = False) -> list[tuple[float, Array]]:
    """The strong horizontal planes below the camera, in its own points ``p`` (camera-centred, z
    up along gravity, unscaled), best supported first, as (distance to the camera, unit normal
    with z up): the peaks of the points' log heights, each tried as a plane
    (``horizontal_plane``), kept when it holds ``share`` of the best one's points and
    ``min_share`` of all the points ``p``, a plane's points being all those that lie on it
    (``horizontal_plane``: never a sample's count, under which every plane with more points
    than the sample counted the same and a sliver passed for the floor). Which one is
    the floor is decided across frames (``ScaleState._height_votes``): fitted per frame, so a
    frame that sees a lower floor through a door or a counter offers it without moving the
    others. With ``level``, each plane's level below z 0 (``horizontal_plane``) instead of its
    distance to the origin: a plane is never exactly level (a monocular depth's bend, a
    rotation's error), and its distance to an origin that its points do not surround is the
    height it would have there, not the height of what was seen. With ``sampled``, a plane's
    points for the share of the best one's are the inliers of the sample it was fitted on, as
    before the support was counted: the floor of a camera-only map (``_floor_estimate``); its
    ``min_share`` is still counted on all its points (map.md §2: one definition of a large
    plane, at map level too)."""
    return [(lv if level else d, nrm)
            for nrm, d, _, lv, _ in _large_planes(p, share, min_share, sampled)]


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
    cameras' carrier stands on lies, on a map with neither priors nor a camera height (map.md
    §6): the lowest large horizontal plane at most ``FURNITURE_STEP_M`` below the nearest one (the
    room floor under a table, never a river below a square). The planes are looked for again
    among the points more than that step above the nearest one found, so that a far surface does
    not hide a nearer one by its number of points; what is left there is mostly walls, so such a
    plane counts only when it stands out (``_stands_out``). A plane's level says how it lies to
    the others and its points are at it, so each pass takes points away; its distance is the
    answer, as before. None without a plane."""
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
    within ``band`` of ``h0`` (relative; a sample of ``FLOOR_SAMPLE`` of them, by ``seed``), then its
    distance to the origin, its support (all the points of ``q`` within the fit's tolerance of
    the plane, wherever they lie along it: the slice near ``h0`` of a plane that tilts counts
    the whole plane), its level and last the fit's inliers among its sample. Its level: how far its inliers lie below z 0 on
    average (their centre's depth: the plane's height where it was seen, at the points' most
    common height ``h0``, whatever its tilt and wherever the origin is; never the height of
    other points that the plane, carried on, would cross). A plane is a large one only (map.md
    §2 "Floor check": a
    measurable floor plane): its inliers spread over two axes (the second singular value of
    their spread at least ``FLOOR_EXTENT_REL`` × ``h0`` and ``FLOOR_FLAT_RATIO`` times the
    third) and their own normal (the SVD's) within ``FLOOR_TILT_DEG`` of vertical; a horizontal
    slice of a wall is none (P26)."""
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
    """A map's floor across updates (map.md §6 "Floor across updates", oms/2.5; every map
    and engine): the previous state's ``floor_z_m`` ``prev`` while the new estimate ``z`` lies
    within max(0.06 m, 3 × its ``floor_sigma_m`` ``sigma``) of it, else ``z``."""
    if z is None or prev is None or abs(z - prev) > floor_band_m(sigma):
        return z
    return prev


def floor_spread(z: NDArray[Any], floor: float) -> float:
    """``floor_sigma_m`` of a floor at ``floor`` among point heights ``z`` (map.md §6 "Floor
    sigma", oms/2.4): a robust standard deviation, 1.4826 × the median absolute deviation, of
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


def reanchor_hit(T: Array, P: Array, sigma_prior: tuple[float, float],
                 sigma_image: tuple[float, float], sigma_tilt: float | None,
                 placed: tuple[Array, float, float]) -> bool:
    """Whether a frame is a hit of the unsignalled re-anchor test (map.md §1 "Odometry epochs",
    oms/2.18; every engine): its points-fit image pose ``T`` lies within the conflict bound of
    its drifting prior as sent (``P``, ``sigma_prior``) and beyond that of the prior as placed
    through the drift estimate (``placed``: its pose and drift-grown sigmas); the prior's tilt by
    its tilt sigma (map.md §1 "Prior rotation sigma")."""
    T0, sp, sr = placed
    return not sigmas.conflicts(*pose_residual(T, P), sigma_prior, sigma_image,
                                tilt=sigmas.tilt_of(T[:3, :3], P[:3, :3], sigma_tilt)) \
        and sigmas.conflicts(*pose_residual(T, T0), (sp, sr), sigma_image,
                             tilt=sigmas.tilt_of(T[:3, :3], T0[:3, :3], sigma_tilt))


def reanchored(hits: list[bool], able: int) -> bool:
    """Whether a job's ``hits`` (``reanchor_hit``) show an unsignalled re-anchor (map.md §1
    "Odometry epochs"): at least ``DRIFT_MIN_SUPPORT``, and more than half of the job's ``able``
    frames that can support a drift estimate."""
    return sum(hits) >= DRIFT_MIN_SUPPORT and 2 * sum(hits) > able


def images_agree(a: Features, b: Features) -> bool:
    """Whether image ``a`` agrees with image ``b`` as a pose duplicate's must (api.md §4): at
    least ``DUPLICATE_REMATCH`` of its features re-matched (ratio test) in ``b``; no detection
    is run. A view whose scene changed re-matches less, so the later observation is registered
    and wins (map.md §3; README "Pose duplicates")."""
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


def epipolar(a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics,
             min_matches: int = EPIPOLAR_MIN_MATCHES) -> Epipolar | None:
    """Two frames' SIFT matches (``match``) that agree with some relative pose (essential matrix,
    RANSAC): None below ``min_matches`` (``EPIPOLAR_MIN_MATCHES``; re-registration's
    eligibility asks the registration minimum, ``MIN_INLIERS``). The largest consensus: the
    first of ``epipolar_hypotheses``."""
    return next(epipolar_hypotheses(a, Ka, b, Kb, 1, min_matches), None)


def epipolar_hypotheses(a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics,
                        k: int = EPIPOLAR_HYPOTHESES, min_matches: int = EPIPOLAR_MIN_MATCHES,
                        then: int | None = None) -> Iterator[Epipolar]:
    """Up to ``k`` sequential epipolar hypotheses of two frames' matches, lazily: the largest
    RANSAC consensus, then the largest among the matches the earlier ones left, while at least
    ``min_matches`` (after the first: ``then``, when given) remain and agree. Repetitive or
    symmetric content (a square tile lattice) can make the largest one a false geometry (map.md
    §1 "Measurable pair")."""
    ib, ia = match(b.desc, a.desc)  # one per keypoint of a
    if len(ia) < min_matches:
        return
    ua, ub = a.kps[ia].astype(np.float64), b.kps[ib].astype(np.float64)
    ra, rb = rays(Ka, ua), rays(Kb, ub)
    thr = REPROJ_PX * Ka.width / REF_WIDTH / Ka.fx
    left = np.arange(len(ia))
    for _ in range(k):
        if len(left) < min_matches:
            return
        E, mask = cv2.findEssentialMat(ra[left, :2], rb[left, :2], np.eye(3), cv2.RANSAC, 0.999,
                                       thr)
        if E is None or mask is None or int(mask.sum()) < min_matches:
            return
        inl = mask.ravel().astype(bool)
        i = left[inl]
        yield Epipolar(ua[i], ub[i], ra[i], rb[i], np.asarray(E[:3], np.float64), thr)
        left = left[~inl]
        min_matches = min_matches if then is None else then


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
    reprojection inliers; once the depth confirmation passed it (``depth_confirms``), the fewer
    agreeing points of its two directions (None: not depth-confirmed)."""

    R: Array
    c: Array
    cov: Array
    inliers: NDArray[np.bool_]
    rms_px: float
    confirmed: int | None = None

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


def guided_match(new: Features, ref: Features, predicted: Array, radius: Array
                 ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Matches of ``ref``'s keypoints, each looked for only among ``new``'s keypoints within
    ``radius`` px of its ``predicted`` pixel in the new frame (by the prior), with a ratio test
    among those: the low-texture frames of a robot give too few matches that pass the ratio
    test against the whole image. One match per new keypoint (the closest)."""
    from scipy.spatial import cKDTree

    ok = np.isfinite(predicted).all(axis=1)
    empty = np.zeros(0, np.intp), np.zeros(0, np.intp)
    if len(new.kps) < 2 or not ok.any():
        return empty
    jb = np.nonzero(ok)[0]
    near = cKDTree(new.kps).query_ball_point(predicted[jb], radius[jb])
    lens = np.fromiter((len(x) for x in near), np.intp, len(near))
    if not lens.sum():
        return empty
    ii = np.fromiter(itertools.chain.from_iterable(near), np.intp, int(lens.sum()))
    jj = np.repeat(jb, lens)
    a = new.desc.astype(np.float32)
    b = ref.desc.astype(np.float32)
    d = np.empty(len(ii), np.float32)
    for s in range(0, len(ii), GUIDED_CHUNK):
        e = s + GUIDED_CHUNK
        d[s:e] = np.linalg.norm(a[ii[s:e]] - b[jj[s:e]], axis=1)
    o = np.lexsort((d, jj))  # by reference keypoint, then distance
    ii, jj, d = ii[o], jj[o], d[o]
    first = np.nonzero(np.r_[True, jj[1:] != jj[:-1]])[0]
    count = np.diff(np.r_[first, len(jj)])
    d1 = d[first]
    d2 = np.where(count > 1, d[np.minimum(first + 1, len(d) - 1)], np.inf)
    keep = d1 < GUIDED_RATIO * d2
    i1, j1, d1 = ii[first][keep], jj[first][keep], d1[keep]
    if not len(i1):
        return empty
    o = np.lexsort((j1, d1, i1))  # one per new keypoint: the closest (the first on ties)
    i1, j1 = i1[o], j1[o]
    one = np.r_[True, i1[1:] != i1[:-1]]
    return i1[one].astype(np.intp), j1[one].astype(np.intp)


@dataclass
class Refs:
    """The reference keyframes of a frame's matches: centres, the sigma of each one's depth
    scale and its median depth."""

    c: Array  # n x 3
    scale_sigma: Array  # n
    median: Array  # n
    # each one's per-point relative depth noise (the floor points' height sigma, map.md §2,
    # oms/2.13): a depth image's ``DEPTH_NOISE_REL``, else ``DEPTH_POINT_SIGMA_REL``; None: the
    # latter for all
    point_sigma: Array | None = None
    # each one's lifting scale over its own floor-check scale (``AnchoredMap._floor_ratio``): its
    # lifted floor lies this many times its camera height below it; None: 1 for all
    floor_ratio: Array | None = None


def refine_pose(R0: Array, c0: Array, uv: Array, X: Array, d: Array, ref: NDArray[np.intp],
                refs: Refs, K: Intrinsics, *, prior: tuple[Array, float, float] | None = None,
                prior_tilt: float | None = None, fix_centre: bool = False
                ) -> tuple[Solve, Array]:
    """The pose of a frame (stored poses fixed) on its matches to reference keyframes: a robust
    Gauss-Newton (Huber at 2 sigmas) over the rotation, the centre (unless ``fix_centre``) and
    one log depth scale per reference, with

    * a lifted point (``X`` finite) reprojected after its reference's depth scale; its noise is
      the pixel noise and its own depth noise times the parallax its reference's distance gives;
    * a match without depth reprojected as a direction (``d``), its noise grown by the full
      parallax of its reference's distance (exact for a camera turning in place);
    * each reference's depth scale held at 1 by its sigma (a depth image's, the monocular
      scale's), so one wrong depth scale moves the centre along its distance to that reference
      only as far as the other factors let it;
    * the pose prior (``prior``: T, sigma_pos_m, sigma_rot_deg) when given, its pitch and
      roll by its tilt sigma (``prior_tilt``, map.md §1 "Prior rotation sigma") when it has one.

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
        R, c, _ = unpack(p)
        out = [p[n_pose:] / refs.scale_sigma]
        if prior is not None:
            T, sp, sr = prior
            # a map-frame rotation vector: x, y the tilt, z the yaw (``sigmas.rotation_axes``)
            st = sr if prior_tilt is None else prior_tilt
            out.append(log_so3(R @ T[:3, :3].T) / np.radians([st, st, sr]))
            out.append((c - T[:3, 3]) / sp)
        return np.concatenate(out)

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
    rms = float(np.sqrt(np.mean((e[inl] * px) ** 2))) if inl.any() else float("inf")
    return Solve(R, c, cov6, inl, rms), sc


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
    of them view ``q`` sees agree, see through (a contradiction), occluded (behind its surface, or
    at a silhouette left out: they tell nothing)
    or outside (its image, its front or its depth range)."""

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


def _silhouette(depth: NDArray[np.float32], u: NDArray[np.int64], v: NDArray[np.int64], z: Array,
                d: Array, tol: float, margin_m: float) -> NDArray[np.bool_]:
    """Whether each point (its pixel ``u``, ``v`` in a view's ``depth``, depth ``d`` there; its
    own depth ``z`` in that view) lies at a silhouette (map.md §4 "Depth consistency"): one of
    the eight adjacent pixels has a valid depth nearer than ``d`` by more than ``d``'s tolerance
    (``tol`` x depth + ``margin_m``) and agrees with ``z`` under its own."""
    h, w = depth.shape
    lo, hi = DEPTH_VALID_RANGE_M
    out = np.zeros(len(z), bool)
    for dv, du in itertools.product((-1, 0, 1), repeat=2):
        nu, nv = u + du, v + dv
        ok = ((dv, du) != (0, 0)) & (nu >= 0) & (nu < w) & (nv >= 0) & (nv < h)
        n = np.zeros(len(z))
        n[ok] = depth[nv[ok], nu[ok]]
        ok &= np.isfinite(n) & (n >= lo) & (n <= hi)
        out |= ok & (n < d - (tol * d + margin_m)) & (np.abs(z - n) <= tol * n + margin_m)
    return out


def depth_counts(p: DepthRef, q: DepthRef, tol: float, margin_m: float = 0.0,
                 silhouettes: bool = False) -> DepthCounts:
    """View ``p``'s depth points (``backproject``) at its pose, seen by view ``q`` (map.md §1
    "Depth agreement"): how many agree with ``q``'s depth within ``tol`` (relative, plus
    ``margin_m`` metres: the depth-consistency limit's committed sigmas, map.md §4) and how many
    lie in front of ``q``'s surface by more than that — ``q`` would see through them, a
    contradiction. A point behind ``q``'s surface is occluded there and tells nothing (the wide
    baselines of frames around an object); so does a point outside ``q``'s image, behind ``q``,
    or where ``q`` measures no depth inside ``DEPTH_VALID_RANGE_M`` (its depth range). With
    ``silhouettes``, a would-be contradiction at a silhouette of ``q``'s depth
    (``_silhouette``) tells nothing either: a rotation error within the sigma moves the point
    across the edge."""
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
    if silhouettes:
        at = np.flatnonzero(through)
        through[at] = ~_silhouette(q.depth, u[at], v[at], z[at], d[at], tol, margin_m)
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


# -- translational twins (map.md §1, §2 step 2; P28) ----------------------------------------------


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
    """Translational twins separated by their parallax (map.md §1, P28): the first hypothesis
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
    "Symmetric scenes", P30): not above the largest parallax they predict (each from its own
    baseline and the depths) times ``PARALLAX_PLAUSIBLE_MARGIN``; a measurement far above what
    the baselines and depths allow is a false consensus. False when none predicts one."""
    known = [p for p in predicted if p is not None]
    return bool(known) and measured <= PARALLAX_PLAUSIBLE_MARGIN * max(known)


def rotated_pick(measured: float, predicted: list[float | None], Rs: list[Array],
                 centres: list[Array]) -> int | None:
    """Hypotheses whose rotations lie ``SYMMETRIC_MIN_DEG`` or more apart, all depth-confirmed,
    separated by their parallax (map.md §1 "Symmetric scenes", P30): when the measured parallax
    is plausible (``parallax_plausible``), the first whose predicted parallax matches it
    (``parallax_matches``), when those that match are one geometry (``one_geometry``); None
    otherwise (implausible, none or distinct ones match): the pair is ambiguous."""
    if not parallax_plausible(measured, predicted):
        return None
    return one_geometry([k for k, p in enumerate(predicted) if parallax_matches(p, measured)],
                        Rs, centres)


def prior_geometry(Rs: list[Array], centres: list[Array], prior_c: Array, sigma_m: float
                   ) -> int | None:
    """Candidate poses decided by a prior sent for the frame (map.md §2 step 2: first, within
    ``K_SIGMA`` x its position sigma, P30: also for rotated candidates): the first whose position
    lies that near the prior's centre, when those that do are one geometry (``one_geometry``);
    None otherwise (the parallax decides)."""
    near = [k for k, c in enumerate(centres)
            if float(np.linalg.norm(c - prior_c)) <= K_SIGMA * sigma_m]
    return one_geometry(near, Rs, centres)


def prior_pick(centres: list[Array], prior_c: Array, sigma_m: float) -> int | None:
    """Translational twins decided by a prior sent for the frame (map.md §2 step 2: first,
    within its sigma): the first candidate whose position lies within ``K_SIGMA`` x the prior's
    position sigma of the prior's centre, when those that do share one position; None
    otherwise (the parallax decides)."""
    near = [k for k, c in enumerate(centres)
            if float(np.linalg.norm(c - prior_c)) <= K_SIGMA * sigma_m]
    return one_position(near, centres)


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
    ``floor_not_judged``, oms/2.5, P29b)."""

    ok: bool = True
    factor: float = 1.0
    scale: float | None = None
    judged: bool = True


def floor_verdict(kind: str, height_m: float | None, height_sigma_m: float | None, T: Array,
                  sigma_pos_m: float, depth: NDArray[np.float32], K_grid: Intrinsics,
                  rel: float = 1.0) -> FloorCheck:
    """The floor check (map.md §2, oms/2.4) of a frame's depth (map metres) at its committed
    pose ``T``: with a sent height H and a measurable floor plane in its own depth
    (``own_floor``) at height h_f,

    * a depth image (``kind`` sensor) whose |h_f − H| exceeds ``K_SIGMA`` × sqrt(height_sigma² +
      (σ_depth H)² + σ_z²) (σ_depth ``FLOOR_DEPTH_SIGMA_REL``, σ_z = ``sigma_pos_m`` / √3) gives
      no content;
    * a monocular depth takes its own scale, H / h_f times its depth (``FloorCheck.factor``;
      ``rel``: its depth's scale over the map's monocular scale ``k``), in place of the map's; an
      own scale more than ``MONO_FLOOR_BOUND_REL`` from ``k`` is not judged (oms/2.5): the frame
      keeps ``k``, its pose and its registration, but its content is excluded
      (``FloorCheck.judged`` False, ``Keyframe.floor_withheld``, P29b).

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


def uncovered_cells(uv: Array, vouch: NDArray[np.bool_], K: Intrinsics) -> str | None:
    """The cells of an image (``COVER_COLS`` across, square; packed bits in hex, ``cells_mask``)
    whose centres' nearest point of ``uv`` (pixels of ``K``) lies farther than ``COVER_REL`` of
    its width or does not ``vouch`` for the scale; None when there is none."""
    from scipy.spatial import cKDTree

    rows = max(1, round(COVER_COLS * K.height / K.width))
    y, x = np.mgrid[0:rows, 0:COVER_COLS]
    at = np.stack([(x + 0.5) * K.width / COVER_COLS, (y + 0.5) * K.height / rows], axis=-1)
    d, j = cKDTree(uv).query(at.reshape(-1, 2))
    out = (d > COVER_REL * K.width) | ~vouch[j]
    return np.packbits(out).tobytes().hex() if out.any() else None


def cells_mask(cells: str, shape: tuple[int, int]) -> NDArray[np.bool_]:
    """``uncovered_cells`` as a mask of an image of ``shape`` (rows, columns)."""
    h, w = shape
    rows = max(1, round(COVER_COLS * h / w))
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(cells), np.uint8), count=rows * COVER_COLS)
    grid = bits.reshape(rows, COVER_COLS).astype(bool)
    return np.asarray(grid[np.arange(h) * rows // h][:, np.arange(w) * COVER_COLS // w])


@dataclass
class Keyframe:
    id: str
    name: str
    camera_id: str
    K: Intrinsics
    T: Array
    sigma_pos_m: float
    sigma_rot_deg: float
    state: str  # "fused" (confirmed by the images, or the origin) or "provisional" (kept at
    # its prior: the images did not confirm it)
    prior: dict[str, Any] | None  # {"trust", "T", "sigma_pos_m", "sigma_rot_deg"}
    depth_kind: str  # "sensor", "mono" or "none"
    k_used: float = 1.0  # the map's depth scale when a mono keyframe was fused
    median_depth: float | None = None  # metres as fused
    method: str = "prior"
    inliers: int = 0
    # its depth is a multi-view engine's (``register_ma``), solved together with other views' and
    # checked against theirs: fused as far as ``fusion_range_m`` says
    multi_view: bool = False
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
    # kept at its prior: the reason (the check its image failed, too_close, no_overlap ...)
    reason: str | None = None
    # its committed camera height agrees with the one sent (map.md §2 height gate): False
    # keeps it a reference but out of occupancy, heights and objects
    height_ok: bool = True
    # the camera height and its sigma sent with it (the height gate, again on re-registration)
    height_m: float | None = None
    height_sigma_m: float | None = None
    # in a seeded component (map.md §2 match graph, step 2): the seed keyframe's id and its
    # prior's sigmas, the floor of every placement that depends on the component until it
    # links to a confirmed keyframe outside it (``AnchoredMap._seed_floor``)
    seed: str | None = None
    seed_sigma: tuple[float, float] | None = None
    # the floor check (map.md §2, oms/2.4; ``floor_check``): False keeps it registered and a
    # reference but out of the cloud, occupancy, heights and objects. A monocular keyframe's
    # stored depth grid over its raw depth (``grid_scale``: the map's k and its alignment), and,
    # once the check gave it its own scale, the factor its grid takes for good for its content
    # (``floor_factor``, in place of the map's scale change; registration, depth confirmation
    # and scale evidence keep k: ``AnchoredMap._depth_factor``, map.md §2)
    floor_ok: bool = True
    grid_scale: float | None = None
    floor_factor: float | None = None
    # the fallback of a keyframe the floor check did not apply to (no sent height, floor plane or
    # map floor; map.md §1 "Keyframe depth scale", What it decides): its confident measured scale
    # over its stored grid's, which its content takes in place of the map's, and that scale's
    # relative sigma. Selected only by the job that adds or re-registers it
    # (``AnchoredMap._measure_scales``): a later measurement (``stereo_scale``) changes neither
    content_factor: float | None = None
    content_sigma: float | None = None
    # where that scale is not vouched for (``uncovered_cells``: it differs strongly from k, and no
    # triangulated point of its pairs lies near): cells of its image that give no content
    content_out: str | None = None
    # the floor check did not judge it: a monocular keyframe whose own scale lay beyond the
    # monocular scale bound keeps k and its pose, and is never rejected for it, but gives no
    # content, as a frame the check excluded (``floor_withheld``: ``floor_not_judged``, map.md
    # §2, oms/2.5, P29b)
    floor_unjudged: bool = False
    # kept at a prior its image pose conflicts with (``detail`` ``conflict_unsupported``,
    # whatever its reason, api.md §4, P30b/P30c): no content, no free-by-rule cells, no
    # too-close exception, until a later job's images confirm it
    conflict: bool = False
    # kept with a loose image pose (``detail`` ``loose_image_pose``, whatever else it failed,
    # api.md §4): not kept only because it is too close, so no too-close exception
    loose: bool = False
    # its own monocular depth scale measured by motion stereo against neighbour keyframes (map.md
    # §1 "Keyframe depth scale", oms/2.14; ``AnchoredMap._measure_scales``): raw depth to map
    # metres, its relative sigma and the neighbours' names; None: not measured
    stereo_scale: float | None = None
    stereo_sigma: float | None = None
    stereo_pairs: list[str] | None = None
    # the floor check judged it only about its measured scale (``AnchoredMap._measure_scales``):
    # its content is given at its floor-check scale, while its depth serves later frames as an
    # unjudged keyframe's does (``lifts``)
    stereo_judged: bool = False
    # its body record (oms/2.15, map.md §1 "Body links": ``mapping.body.Body.to_json``) and the
    # neighbours of its measured scale whose baseline was a body link path
    body: dict[str, Any] | None = None
    stereo_links: list[str] | None = None
    # marked suspect by the depth-consistency limit (map.md §4, oms/2.16: ``standpoint
    # .depth_resolve``): {"contradicted_by": [{name, agree_ratio_keyframe, agree_ratio_frame}]};
    # no reference and never paired again, its pose and content kept (``reference``)
    suspect: dict[str, Any] | None = None
    # oms/2.18 (map.md §1 "Prior scale", Re-placement): how its committed position rests on its
    # prior, {"lever": [x, y, z], "scale": the scale its prior was placed with, "share": the
    # prior's share of its position, "ref": its main reference's id or None}; None for a
    # keyframe stored before oms/2.18 (never re-placed). And, while a job runs, its own
    # position sigma before its references' were composed in (``Placement.own_sigmas``)
    placed: dict[str, Any] | None = None
    own_sp: float | None = None
    # its place in the map's order of addition (map.md §3 "Order of addition": later jobs after
    # earlier ones, a job's frames in request order), which the cloud is fused in whatever the
    # registration order (``AnchoredMap._addition``); None for one stored before it was kept
    order: int | None = None

    def reference(self) -> bool:
        """Whether it is a registration reference (map.md §2): image-confirmed (``usable``) and
        not marked suspect by the depth-consistency limit (oms/2.16)."""
        return self.usable() and self.suspect is None

    def link_measured(self) -> bool:
        """Whether its measured scale rests on body-link pairs only (map.md §1 "Keyframe depth
        scale", oms/2.15: scale evidence)."""
        return bool(self.stereo_pairs) and set(self.stereo_pairs or []) <= set(
            self.stereo_links or [])

    def confident_scale(self) -> float | None:
        """Its measured scale when confident (map.md §1 "Keyframe depth scale", oms/2.14): its
        sigma lies below the monocular scale bound (``MONO_FLOOR_BOUND_REL``); None otherwise."""
        if self.depth_kind != "mono" or self.stereo_scale is None or self.stereo_sigma is None \
                or self.stereo_sigma >= MONO_FLOOR_BOUND_REL:
            return None
        return self.stereo_scale

    def lifts(self) -> bool:
        """Whether its depth serves later frames (map.md §2 "A floor_not_judged keyframe as a
        reference", oms/2.6 P30d): keypoint depth for their lifting and alignment, depth
        confirmation, scale evidence. A keyframe the floor check did not judge stays a reference
        for image matching and pose, its features used without its depth."""
        return not self.floor_unjudged and not self.stereo_judged

    def floor_withheld(self) -> bool:
        """Whether the floor check keeps its content out (map.md §2): it excluded the frame
        (``floor_ok``; a depth image out of its bound), or did not judge it (``floor_unjudged``;
        a monocular frame beyond the monocular scale bound: no scale to place its depth with).
        Only the first lists it in ``floor_inconsistent``."""
        return not self.floor_ok or self.floor_unjudged

    @property
    def depth_scale(self) -> float | None:
        """Its content's own depth scale (raw depth to map metres: ``depth_scale`` of its input
        status, api.md §4): the floor check's, else the applied measured one; None at the map's."""
        if self.own_factor is None or self.grid_scale is None:
            return None
        return self.grid_scale * self.own_factor

    @property
    def own_factor(self) -> float | None:
        """What its stored depth grid is multiplied by for its content (cloud, grid evidence,
        objects) in place of the map's scale change: the floor check's factor, else the applied
        measured scale's (map.md §1 "Keyframe depth scale"); None without an own scale."""
        return self.content_factor if self.floor_factor is None else self.floor_factor

    @property
    def content_rel(self) -> float:
        """The relative noise of its content's depth: its depth kind's, and with the applied
        measured scale (``content_factor``) that scale's sigma (map.md §1: its ``sigma_rel`` is
        its content's scale uncertainty)."""
        if self.depth_kind == "sensor":
            return SENSOR_DEPTH_REL
        if self.floor_factor is None and self.content_factor is not None:
            return math.hypot(MONO_DEPTH_REL, self.content_sigma or 0.0)
        return MONO_DEPTH_REL

    @property
    def own_scale_sigma(self) -> float | None:
        """The relative sigma of its own depth scale (``depth_scale``: the sent camera height
        over its floor's height, so the height's relative sigma, ``DEFAULT_HEIGHT_SIGMA_M`` when
        it carried none, at least ``MIN_SCALE_SIGMA_REL``), None without one: an applied measured
        scale is its content's only, never locate's (map.md §1 "Keyframe depth scale")."""
        if self.floor_factor is None or self.grid_scale is None or not self.height_m:
            return None
        return max((self.height_sigma_m or DEFAULT_HEIGHT_SIGMA_M) / self.height_m,
                   MIN_SCALE_SIGMA_REL)

    def floor_state(self) -> tuple[Any, ...]:
        """What the floor check and its content's own scale recorded (``set_floor_state``)."""
        return (self.floor_ok, self.grid_scale, self.floor_factor, self.floor_unjudged,
                self.content_factor, self.content_sigma, self.content_out)

    def set_floor_state(self, state: tuple[Any, ...]) -> None:
        (self.floor_ok, self.grid_scale, self.floor_factor, self.floor_unjudged,
         self.content_factor, self.content_sigma, self.content_out) = state

    def content_of(self, grid: NDArray[np.float32]) -> NDArray[np.float32]:
        """Its stored depth grid as its content takes it with its own scale (``own_factor``; as
        stored without one): 0 where that scale is not vouched for (``content_out``)."""
        out = (grid * np.float32(self.own_factor or 1.0)).astype(np.float32)
        withheld = self.withheld((out.shape[0], out.shape[1]))
        if withheld is not None:
            out[withheld] = 0.0
        return out

    def withheld(self, shape: tuple[int, int]) -> NDArray[np.bool_] | None:
        """Where its image (at ``shape``) gives no content (``content_out``); None: nowhere."""
        if self.content_out is None or self.floor_factor is not None:
            return None
        return cells_mask(self.content_out, shape)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "camera_id": self.camera_id,
                "K": self.K.to_dict(), "T": self.T.tolist(), "sigma_pos_m": self.sigma_pos_m,
                "sigma_rot_deg": self.sigma_rot_deg, "state": self.state, "prior": self.prior,
                "depth_kind": self.depth_kind, "k_used": self.k_used,
                "median_depth": self.median_depth, "method": self.method,
                "inliers": self.inliers, "reason": self.reason, "height_ok": self.height_ok,
                "height_m": self.height_m, "height_sigma_m": self.height_sigma_m,
                "seed": self.seed,
                "seed_sigma": None if self.seed_sigma is None else list(self.seed_sigma),
                "K_grid": None if self.K_grid is None else self.K_grid.to_dict(),
                "floor_ok": self.floor_ok, "grid_scale": self.grid_scale,
                "floor_factor": self.floor_factor, "floor_unjudged": self.floor_unjudged,
                "content_factor": self.content_factor, "content_sigma": self.content_sigma,
                "content_out": self.content_out,
                "conflict": self.conflict, "loose": self.loose,
                "stereo_scale": self.stereo_scale,
                "stereo_sigma": self.stereo_sigma, "stereo_pairs": self.stereo_pairs,
                "stereo_judged": self.stereo_judged, "body": self.body,
                "stereo_links": self.stereo_links, "suspect": self.suspect,
                "placed": self.placed, "order": self.order, "multi_view": self.multi_view}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Keyframe:
        return Keyframe(d["id"], d["name"], d["camera_id"], Intrinsics.from_dict(d["K"]),
                        np.asarray(d["T"], np.float64), float(d["sigma_pos_m"]),
                        float(d["sigma_rot_deg"]), d["state"], d["prior"], d["depth_kind"],
                        float(d["k_used"]), d["median_depth"], d["method"], int(d["inliers"]),
                        K_grid=None if d.get("K_grid") is None
                        else Intrinsics.from_dict(d["K_grid"]), reason=d.get("reason"),
                        height_ok=bool(d.get("height_ok", True)), height_m=d.get("height_m"),
                        height_sigma_m=d.get("height_sigma_m"), seed=d.get("seed"),
                        seed_sigma=None if d.get("seed_sigma") is None
                        else (float(d["seed_sigma"][0]), float(d["seed_sigma"][1])),
                        floor_ok=bool(d.get("floor_ok", True)),
                        grid_scale=d.get("grid_scale"), floor_factor=d.get("floor_factor"),
                        floor_unjudged=bool(d.get("floor_unjudged", False)),
                        content_factor=d.get("content_factor"),
                        content_sigma=d.get("content_sigma"),
                        content_out=d.get("content_out"),
                        conflict=bool(d.get("conflict", False)),
                        loose=bool(d.get("loose", False)),
                        stereo_scale=d.get("stereo_scale"), stereo_sigma=d.get("stereo_sigma"),
                        stereo_pairs=d.get("stereo_pairs"),
                        stereo_judged=bool(d.get("stereo_judged", False)),
                        body=d.get("body"), stereo_links=d.get("stereo_links"),
                        suspect=d.get("suspect"), placed=d.get("placed"),
                        order=d.get("order"), multi_view=bool(d.get("multi_view", False)))

    @property
    def centre(self) -> Array:
        out: Array = self.T[:3, 3]
        return out

    def usable(self) -> bool:
        """A reference for later frames, and scale evidence: confirmed by the images. A
        keyframe kept at its prior is neither (map.md §2)."""
        return self.state == "fused"

    def contributes(self) -> bool:
        """Depth content for the cloud, occupancy and heights (never scale evidence nor a
        reference): confirmed by the images, or the too-close exception (api.md §4) with a depth
        image (its depth inside ``DEPTH_VALID_RANGE_M``, at the prior pose: depth points come
        only from a depth image); never a frame the height gate or the floor check failed or did
        not judge (``height_ok``, ``floor_withheld``, map.md §2)."""
        return self.detects() and (self.usable() or self.depth_kind == "sensor")

    def too_close_exception(self) -> bool:
        """Kept at its prior only because it is ``too_close``, with a ``metric`` prior and no
        conflict with it (api.md §4 "Too-close exception", P30c: ``conflict``)."""
        return self.state != "fused" and self.reason == "too_close" and not self.conflict \
            and not self.loose and self.prior is not None and self.prior["trust"] == "metric"

    def detects(self) -> bool:
        """Content for objects and ``detection_votes``: confirmed by the images, or the too-close
        exception whatever its depth (without a depth image its detections are placed on its
        monocular depth at the prior pose, as any monocular detection: api.md §4); never a frame
        the height gate or the floor check failed or did not judge."""
        return self.height_ok and not self.floor_withheld() and (self.usable() or (
            self.too_close_exception() and self.depth_kind != "none"))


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
        if len(self.near) != len(self.keys):  # a cloud stored without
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
                         z["near"] if "near" in z.files else np.zeros((0, 2), np.float32))


@dataclass
class Drift:
    """The latest correction of the drifting odometry: the last keyframe the images confirmed
    with a drifting prior (its map pose and its prior), the odometry's scale, and the prior
    centres of the frames that supported the estimate (``support``): its sigma grows with the
    distance from them (map.md §1 "Drift-grown sigma", P16). Travel since the client's last fix
    is the client's part: drifting priors carry sigmas grown with it."""

    ref_T: Array | None = None
    ref_prior: Array | None = None
    odo_scale: float = 1.0
    evidence: list[list[float]] = field(default_factory=list)  # [odometry m, map m]
    # its fit sigma: the fitted estimate's own at its supporting frames (position m, rotation deg;
    # ``_drift_sigma``): the base its sigma grows from away from them (``predict``)
    fit_sigma: tuple[float, float] = (0.0, 0.0)
    # the prior centres (odometry frame) of the frames that supported it: the fit's inliers and
    # every drifting frame the images confirmed since (``confirm``)
    support: list[list[float]] = field(default_factory=list)
    # the supporting frames the running job confirmed (``confirm``): they join the support only
    # from the commit of the job that registered them, never within their own job (map.md
    # §1 "Supporting frames", P19), so ``predict`` leaves them out until the next job starts
    # (``AnchoredMap.begin_job``); never written (``to_json``: the committed support has them)
    fresh: list[list[float]] = field(default_factory=list)
    # the views the one-view rule held in earlier jobs (map.md §1 "No correction from one view",
    # oms/2.13), the newest ``DRIFT_PENDING_MAX``: a later correction they agree on is allowed
    pending: list[DriftView] = field(default_factory=list)
    # the odometry epoch its drifting priors belong to (map.md §1 "Odometry epochs", oms/2.18):
    # a frame of another epoch restarts it
    epoch: int = 0
    # its closing sigma (map.md §1 "Closing a job"), in the map at its reference (position m,
    # rotation deg), and the reference prior's as sent; None: a state written before them
    sigma: tuple[float, float] | None = None
    sent: tuple[float, float] = (0.0, 0.0)
    # the job's frames it was fitted from (``_fit_obs``): closing the job does not count them
    # again; never written
    made: set[str] = field(default_factory=set)

    def to_json(self) -> dict[str, Any]:
        return {"ref_T": None if self.ref_T is None else self.ref_T.tolist(),
                "ref_prior": None if self.ref_prior is None else self.ref_prior.tolist(),
                "odo_scale": self.odo_scale, "evidence": self.evidence,
                "fit_sigma": list(self.fit_sigma), "support": self.support,
                "pending": [v.to_json() for v in self.pending], "epoch": self.epoch,
                "sigma": None if self.sigma is None else list(self.sigma),
                "sent": list(self.sent)}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Drift:
        out = Drift(None if d["ref_T"] is None else np.asarray(d["ref_T"], np.float64),
                    None if d["ref_prior"] is None else np.asarray(d["ref_prior"], np.float64),
                    float(d["odo_scale"]), [list(e) for e in d["evidence"]],
                    tuple(d.get("fit_sigma", (0.0, 0.0))),  # type: ignore[arg-type]
                    [list(c) for c in d.get("support", [])])
        out.pending = [DriftView.from_json(v) for v in d.get("pending", [])]
        out.epoch = int(d.get("epoch", 0))
        if d.get("sigma") is not None:
            out.sigma = (float(d["sigma"][0]), float(d["sigma"][1]))
            out.sent = (float(d["sent"][0]), float(d["sent"][1]))
        return out

    def sigma_since(self, P: Array, sent: tuple[float, float]) -> tuple[float, float]:
        """What the odometry may have drifted (m, deg) from the reference to a later prior ``P``
        sent with the sigmas ``sent`` (map.md §1 "Closing a job"): the growth of the client's own
        sigmas, and the drift-grown rates over the distance between the two priors."""
        assert self.ref_prior is not None
        d = float(np.linalg.norm(P[:3, 3] - self.ref_prior[:3, 3]))
        gp, gr = (math.sqrt(max(0.0, s ** 2 - r ** 2)) for s, r in zip(sent, self.sent,
                                                                     strict=True))
        return math.hypot(gp, DRIFT_POS_REL * d), math.hypot(gr, DRIFT_ROT_DEG_PER_M * d)

    def predict(self, P: Array, sigma_pos: float, sigma_rot: float,
                sigma_tilt: float | None = None) -> tuple[Array, float, float]:
        """The map pose and drift-grown sigmas of a drifting prior ``P`` (map.md §1, P16):
        through the latest correction; the sigmas ``drift_grown`` from its supporting frames
        (a state written before they were kept: its reference). Without an estimate (the
        identity), the prior as sent with its sigmas. With a tilt sigma (``sigma_tilt_deg``,
        map.md §1 "Prior rotation sigma"), the prior's own pitch and roll (gravity) weigh
        against the correction's by that sigma and the drift-grown rotation sigma
        (``level_toward``): the drift moves its yaw, not its gravity."""
        if self.ref_T is None or self.ref_prior is None:
            return P.copy(), sigma_pos, sigma_rot
        D = np.linalg.inv(self.ref_prior) @ P
        D[:3, 3] *= self.odo_scale
        support = [c for c in self.support if c not in self.fresh]
        sp, sr = drift_grown(sigma_pos, sigma_rot, P, self.fit_sigma,
                             support or [self.ref_prior[:3, 3].tolist()])
        T = self.ref_T @ D
        if sigma_tilt is not None:
            T[:3, :3] = level_toward(T[:3, :3], P[:3, :3], sr ** 2 / (sr ** 2 + sigma_tilt ** 2))
        return T, sp, sr

    def evidence_scale(self) -> float:
        """The odometry scale its own evidence fits (``confirm``'s least squares of map on
        odometry baselines, clipped to ``ODO_SCALE_RANGE``), 1 without evidence."""
        if not self.evidence:
            return 1.0
        odo_m = np.array([e[0] for e in self.evidence])
        map_m = np.array([e[1] for e in self.evidence])
        return float(np.clip((odo_m * map_m).sum() / (odo_m ** 2).sum(), *ODO_SCALE_RANGE))

    def confirm(self, T: Array, P: Array, fixed: float | None = None) -> None:
        """A drifting frame the images placed at ``T``: the new reference, odometry scale
        evidence against the previous one, and a supporting frame. Its reference pose is then
        the job's weighted fit (``AnchoredMap._close_drift``: never the last committed pose
        alone, map.md §1 "Drift estimate", oms/2.5). A ``fixed`` odometry scale (the prior
        scale in force, map.md §1 "Prior scale", oms/2.18) replaces the evidence's."""
        if self.ref_T is not None and self.ref_prior is not None:
            odo = float(np.linalg.norm(P[:3, 3] - self.ref_prior[:3, 3]))
            moved = float(np.linalg.norm(T[:3, 3] - self.ref_T[:3, 3]))
            if odo >= ODO_SCALE_MIN_TRAVEL_M:
                self.evidence = [*self.evidence, [odo, moved]][-MAX_EVIDENCE:]
                self.odo_scale = self.evidence_scale()
        if fixed is not None:
            self.odo_scale = fixed
        self.ref_T, self.ref_prior = T.copy(), P.copy()
        c = P[:3, 3].tolist()
        if c not in self.support:  # no count bound (SI-19): each supporting frame once
            self.support = [*self.support, c]
            self.fresh = [*self.fresh, c]  # ... from the commit on (P19)


def level_toward(R: Array, G: Array, gain: float) -> Array:
    """``R`` with its pitch and roll moved toward ``G``'s by ``gain`` (0: ``R``, 1: ``G``'s tilt
    at ``R``'s yaw): ``G`` turned about the map's +z onto ``R``'s yaw (``sigmas.yaw_tilt``'s
    turn), then the geodesic share ``gain`` of the way from ``R`` to it."""
    M = G @ R.T
    psi = math.atan2(float(M[0, 1] - M[1, 0]), float(M[0, 0] + M[1, 1]))
    target = exp_so3(np.array([0.0, 0.0, psi])) @ G
    out: Array = exp_so3(log_so3(target @ R.T) * gain) @ R
    return out


def drift_grown(sigma_pos: float, sigma_rot: float, P: Array, fit_sigma: tuple[float, float],
                support: list[list[float]]) -> tuple[float, float]:
    """A drifting prior ``P``'s drift-grown sigmas (map.md §1 "Drift-grown sigma", P16; every
    engine): the root sum of squares of the prior's (``sigma_pos``, ``sigma_rot``) and the drift
    estimate's own at that pose, which is its fit's sigma (``fit_sigma``) and its extrapolation
    away from the frames that supported it (``support``, their prior centres): ``DRIFT_POS_REL``
    × the distance from ``P``'s prior position to the nearest in position, ``DRIFT_ROT_DEG_PER_M``
    per metre of it in rotation."""
    c = P[:3, 3]
    d = min((float(np.linalg.norm(c - np.asarray(q, np.float64))) for q in support),
            default=0.0)
    return (math.hypot(sigma_pos, fit_sigma[0], DRIFT_POS_REL * d),
            math.hypot(sigma_rot, fit_sigma[1], DRIFT_ROT_DEG_PER_M * d))


def prior_epoch(prior: dict[str, Any] | None) -> int:
    """A prior's odometry epoch (map.md §1 "Odometry epochs", oms/2.18): 0 when not sent."""
    return 0 if prior is None else int(prior.get("odometry_epoch") or 0)


def prior_scale_estimate(evidence: list[list[float]], span: float
                         ) -> tuple[float, float] | None:
    """The prior scale's estimate (map.md §1 "Prior scale", oms/2.18) on the depth-image
    baselines ``evidence`` ([prior m, image m, ...]) when the priors span ``span``: with r = ln
    (image / prior), the baselines within 3 × max(1.4826 MAD, ``PRIOR_SCALE_NOISE_REL``) of the
    median agree; with at least ``PRIOR_SCALE_MIN`` agreeing, more than half, from at least
    ``DRIFT_AGREE_MIN`` frames (an entry's frame: its prior position, entries [2:4]; an entry
    without one counts as its own frame), and a span of at least ``PRIOR_SCALE_SPAN_M``, the
    agreeing baselines' least-squares ratio and its relative sigma (their robust spread,
    floored at the noise, over the root of their count); else None."""
    ev = [e for e in evidence if e[0] >= SCALE_EVIDENCE_MIN_M and e[1] > 1e-6]
    if span < PRIOR_SCALE_SPAN_M or len(ev) < PRIOR_SCALE_MIN:
        return None
    b_p = np.array([e[0] for e in ev])
    b_i = np.array([e[1] for e in ev])
    r = np.log(b_i / b_p)
    med = float(np.median(r))
    tol = K_SIGMA * max(1.4826 * float(np.median(np.abs(r - med))), PRIOR_SCALE_NOISE_REL)
    keep = np.abs(r - med) <= tol
    n = int(keep.sum())
    frames = {tuple(round(x, 3) for x in e[2:4]) if len(e) >= 4 else ("own", i)
              for i, (e, k) in enumerate(zip(ev, keep, strict=True)) if k}
    if n < PRIOR_SCALE_MIN or 2 * n <= len(ev) or len(frames) < DRIFT_AGREE_MIN:
        return None
    s = float((b_p[keep] * b_i[keep]).sum() / (b_p[keep] ** 2).sum())
    rk = r[keep]
    spread = 1.4826 * float(np.median(np.abs(rk - np.median(rk))))
    return float(np.clip(s, *SCALE_RANGE)), max(spread, PRIOR_SCALE_NOISE_REL) / math.sqrt(n)


@dataclass
class PriorScale:
    """The map's one prior scale (map.md §1 "Prior scale", oms/2.18): ``value`` the scale in
    force when ``applied``, else the latest estimate (1 without one), ``sigma`` its relative
    sigma (None without an estimate), ``count`` the baselines recorded."""

    value: float = 1.0
    sigma: float | None = None
    applied: bool = False
    count: int = 0

    @property
    def in_force(self) -> float:
        return self.value if self.applied else 1.0

    def to_json(self) -> dict[str, Any]:
        return {"value": self.value, "sigma": self.sigma, "applied": self.applied,
                "count": self.count}

    @staticmethod
    def from_json(d: dict[str, Any] | None) -> PriorScale:
        if d is None:
            return PriorScale()
        return PriorScale(float(d["value"]), d["sigma"], bool(d["applied"]), int(d["count"]))

    def decide(self, est: tuple[float, float] | None) -> PriorScale:
        """The scale after an estimate ``est`` (value, sigma): the significant estimate (|ln s|
        beyond 2 × hypot(its sigma, ``SENSOR_SCALE_SIGMA_REL``)), else 1, in force once it
        would move the one in force by more than 2 × its sigma in ln scale; without an estimate
        the one in force stays."""
        if est is None:
            return PriorScale(self.value, self.sigma, self.applied, self.count)
        s, sig = est
        target = s if abs(math.log(s)) > 2.0 * math.hypot(sig, SENSOR_SCALE_SIGMA_REL) else 1.0
        cur = self.in_force
        now = target if abs(math.log(target / cur)) > 2.0 * sig else cur
        return PriorScale(now if now != 1.0 else s, sig, now != 1.0, self.count)


@dataclass
class ScaleState:
    """The depth scale ``k`` of monocular keyframes and its evidence."""

    k: float = 1.0
    source: str = "monocular"  # of k: "priors", "camera_height", "baseline", "monocular"
    sigma_rel: float = MONOCULAR_SIGMA_REL
    # PnP baselines against metric priors: [prior baseline (m), raw image baseline, ...]
    priors: list[list[float]] = field(default_factory=list)
    heights: list[list[float]] = field(default_factory=list)  # [given m / raw height, sigma rel]
    # PnP baselines against drifting priors: [odometry baseline (m), raw image baseline]
    odometry: list[list[float]] = field(default_factory=list)
    # the map-frame viewing yaw (deg) of each ``heights`` entry's camera (``direction_spread``)
    height_yaws: list[float] = field(default_factory=list)
    # per registered keyframe, the log of the factor bringing its own depth onto the map's
    # lifted points (``depth_alignment``): the residuals of its depth source, by depth kind
    depth_residuals: dict[str, list[float]] = field(default_factory=dict)
    # oms/2.15: the link-measured keyframe scales [scale, sigma_rel] (map.md §1 "Scale", item
    # 3), and whether they may enter k (not on a map whose scale comes from metric priors or
    # depth images: ``AnchoredMap._links_allowed``)
    links: list[list[float]] = field(default_factory=list)
    links_ok: bool = False

    def to_json(self) -> dict[str, Any]:
        return {"k": self.k, "source": self.source, "sigma_rel": self.sigma_rel,
                "priors": self.priors, "heights": self.heights, "odometry": self.odometry,
                "height_yaws": self.height_yaws, "depth_residuals": self.depth_residuals,
                "links": self.links, "links_ok": self.links_ok}

    @staticmethod
    def from_json(d: dict[str, Any]) -> ScaleState:
        # a monocular sigma is the measured constant, also in a state an earlier one wrote
        return ScaleState(float(d["k"]), d["source"],
                          recorded_scale_sigma(d["source"], d["sigma_rel"]),
                          [list(e) for e in d["priors"]], [list(e) for e in d["heights"]],
                          [list(e) for e in d["odometry"]],
                          [float(y) for y in d.get("height_yaws", [])],
                          {k: [float(x) for x in v]
                           for k, v in d.get("depth_residuals", {}).items()},
                          [list(e) for e in d.get("links", [])], bool(d.get("links_ok", False)))

    def link_votes(self) -> tuple[float, float] | None:
        """The link-measured keyframe scales as one vote for k (map.md §1 "Scale", item 3,
        oms/2.15): at least ``LINK_SCALE_MIN`` of them, more than half within
        ``KEYFRAME_AGREE_K`` of their own sigmas of their lower weighted median in ln scale; their
        inverse-variance mean in ln scale, its sigma the larger of their weighted spread over the
        root of their count and the median of their sigmas (a mount's error is common to every
        baseline of the camera). None otherwise, or while they may not enter k."""
        from oh_my_slam.mapping.motion import KEYFRAME_AGREE_K

        if not self.links_ok or len(self.links) < bl.LINK_SCALE_MIN:
            return None
        ls = np.log(np.array([e[0] for e in self.links], np.float64))
        sg = np.array([e[1] for e in self.links], np.float64)
        w = 1.0 / sg ** 2
        order = np.argsort(ls)
        cum = np.cumsum(w[order])
        med = float(ls[order][int(np.searchsorted(cum, 0.5 * cum[-1]))])
        keep = np.abs(ls - med) <= KEYFRAME_AGREE_K * sg
        n = int(keep.sum())
        if 2 * n <= len(ls) or n < bl.LINK_SCALE_MIN:
            return None
        lk, sk, wk = ls[keep], sg[keep], w[keep]
        mean = float((wk * lk).sum() / wk.sum())
        spread = math.sqrt(float((wk * (lk - mean) ** 2).sum() / wk.sum()))
        return math.exp(mean), max(spread / math.sqrt(n), float(np.median(sk)))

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
        the sectors' medians; 0 with fewer than two sectors (or yaws not recorded)."""
        if len(self.height_yaws) != len(self.heights):
            return 0.0
        lr, idx = self._height_votes(True)
        sectors: dict[int, list[float]] = {}
        for v, i in zip(lr.tolist(), idx, strict=True):
            sec = int(((self.height_yaws[i] + 180.0 / DIRECTION_SECTORS) % 360.0)
                      // (360.0 / DIRECTION_SECTORS))
            sectors.setdefault(sec, []).append(v)
        if len(sectors) < 2:
            return 0.0
        return float(np.std([np.median(v) for v in sectors.values()]))

    def _height_votes(self, with_index: bool = False) -> Any:
        """Per frame, the log scale of its floor: each frame offers every strong horizontal
        plane below its camera (``heights``: [sigma_rel, scale per plane...]); the scale most
        frames agree on (the mode of all candidates, ``HEIGHT_VOTE_BIN`` wide) picks, in each
        frame, the candidate nearest it (within ``HEIGHT_VOTE_TOL``). A counter or a lower room
        seen through a door is one frame's plane, the floor every frame's."""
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
        return (out, idx) if with_index else out

    @staticmethod
    def _baselines(evidence: list[list[float]], span: float) -> tuple[float, float] | None:
        """The least-squares scale of prior baselines on raw image baselines and the robust
        spread of their log ratios over the root of their count, when the priors span
        ``PRIOR_SPAN_M`` and ``SCALE_EVIDENCE_MIN`` baselines are long enough."""
        ev = [e for e in evidence if e[0] >= SCALE_EVIDENCE_MIN_M and e[1] > 1e-6]
        if span < PRIOR_SPAN_M or len(ev) < SCALE_EVIDENCE_MIN:
            return None
        b_p = np.array([e[0] for e in ev])
        b_i = np.array([e[1] for e in ev])
        k = float((b_p * b_i).sum() / (b_i ** 2).sum())
        r = np.log(b_p / (k * b_i))
        mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        return float(np.clip(k, *SCALE_RANGE)), mad / math.sqrt(len(ev))

    def estimate(self, prior_span: float, odometry_span: float = 0.0) -> None:
        """``k`` from the evidence: camera heights (a scale the images measure, independent of
        the priors), else metric priors (once their span allows), else drifting priors (their
        relative motion is metric within the odometry's drift: ``DRIFT_POS_REL`` at best,
        reported as ``priors``), else held at 1."""
        lv = self.link_votes()
        if self.heights:
            lr, idx = self._height_votes(with_index=True)
            # the sent heights' relative sigmas over the frames that anchor the scale (the
            # vote's), the floor of a camera_height sigma (map.md §1 "Scale")
            rel = np.array([self.heights[i][0] for i in idx])
            mad = 1.4826 * float(np.median(np.abs(lr - np.median(lr))))
            self.k = float(np.clip(np.exp(np.median(lr)), *SCALE_RANGE))
            self.source = "camera_height"
            # one sigma that holds in every horizontal direction: the spread between viewing
            # directions is not averaged away (README "Prior-first registration"), and neither
            # is the sent heights' own sigma: a camera's height is one number sent with every
            # frame, so its error is common to them all and no count of frames reduces it; only
            # the frames' spread about their median is averaged
            self.sigma_rel = max(math.sqrt(float(np.median(rel)) ** 2 + mad ** 2 / len(lr)
                                           + self.direction_spread() ** 2),
                                 MIN_SCALE_SIGMA_REL)
            if lv is not None:
                # pooled with the link-measured scales by inverse variance (oms/2.15), never an
                # override; ``baseline`` when the links weigh more
                wh, wl = 1.0 / self.sigma_rel ** 2, 1.0 / lv[1] ** 2
                lk = (wh * math.log(self.k) + wl * math.log(lv[0])) / (wh + wl)
                self.k = float(np.clip(math.exp(lk), *SCALE_RANGE))
                self.sigma_rel = max(1.0 / math.sqrt(wh + wl), MIN_SCALE_SIGMA_REL)
                self.source = "baseline" if wl > wh else "camera_height"
                if self.source == "camera_height":
                    # never below the sent heights' common sigma (map.md §1 "Scale")
                    self.sigma_rel = max(self.sigma_rel, float(np.median(rel)))
            return
        if lv is not None:
            self.k, self.source = float(np.clip(lv[0], *SCALE_RANGE)), "baseline"
            self.sigma_rel = max(lv[1], MIN_SCALE_SIGMA_REL)
            return
        got = self._baselines(self.priors, prior_span)
        if got is not None:
            self.k, self.source = got[0], "priors"
            self.sigma_rel = max(got[1], MIN_SCALE_SIGMA_REL)
            return
        got = self._baselines(self.odometry, odometry_span)
        if got is not None:
            self.k, self.source = got[0], "priors"
            self.sigma_rel = max(got[1], DRIFT_POS_REL)
            return
        # the monocular model's metres: its error measured against truth, a constant (map.md
        # §1, oms/2.12): its keyframes' alignment spread is part of it, and their count never
        # shrinks it
        self.k, self.source = 1.0, "monocular"
        self.sigma_rel = MONOCULAR_SIGMA_REL


@dataclass
class FrameIn:
    """A new frame as the engine gets it (canonical pinhole)."""

    name: str
    camera_id: str
    rgb: NDArray[np.uint8]
    K: Intrinsics
    prior: dict[str, Any] | None = None  # the request's Prior (trust metric or drifting)
    depth: NDArray[np.float32] | None = None  # depth image, metres (0: none)
    ignore: NDArray[np.bool_] | None = None
    height_m: float | None = None
    height_sigma_m: float | None = None
    features_count: int = 0  # the checks' count (for the reason of an unplaced frame)
    # monocular depth (grid metres, K_grid, retrieval descriptor or None, up in camera or None),
    # waited for when needed
    mono: Callable[[], tuple[NDArray[np.float32], Intrinsics, Any, Any]] | None = None
    check_close: bool = False  # measure its scene distance on its monocular depth (too_close)
    # the check that its image failed (plain, blur, few_features): a frame with a prior is then
    # kept at it unless its depth image places it (api.md §4)
    unconfirmed: str | None = None
    # its features when measured already (``job_features``: static content left out over the
    # whole job); else measured by ``AnchoredMap._prepare``
    feats: Features | None = None
    # a stored keyframe placed again (``AnchoredMap._place_again``): its stored depth grid at the
    # map's scale, the grid's intrinsics and its depth kind, for the depth-consistency guard
    # only (map.md §2, oms/2.13: it never confirms the frame)
    own_depth: tuple[NDArray[np.float32], Intrinsics, str] | None = None
    # its body record (oms/2.15, map.md §1 "Body links": ``mapping.body.Body``), None: none
    body: bl.Body | None = None


@dataclass
class Placement:
    name: str
    status: str  # registered, kept_at_prior, rejected
    reason: str | None = None
    T: Array | None = None
    sigma_pos_m: float | None = None
    sigma_rot_deg: float | None = None
    inliers: int = 0
    method: str | None = None  # origin, prior, pnp, rotation
    prior_residual: tuple[float, float] | None = None
    keyframe: str | None = None  # the keyframe id when kept
    # the lifted points it was registered on and their pixels
    lifted: tuple[Array, Array] | None = None
    align_T: Array | None = None  # the image-only pose the lifted points agree with
    # the committed pose against the image-only pose on the stored map: how far the update puts
    # the frame from where the map says it is (the new frames' displacement the gate checks)
    map_residual: tuple[float, float] | None = None
    image_sigmas: tuple[float, float] | None = None  # of ``align_T`` (a conflict's image pose)
    scene_m: float | None = None  # its median scene depth, with reason too_close
    prior_ref: Array | None = None  # the prior as placed, which ``prior_residual`` is against
    duplicate_of: str | None = None  # with reason duplicate: the frame it duplicates
    # its image-only pose is unconstrained in translation: two-view parallax below
    # ``standpoint.PARALLAX_MAX_PX`` against every reference it registers to (map.md §1)
    unconstrained: bool = False
    # with reason no_overlap, why its images did not confirm it (api.md §4 ``detail``):
    # no_image_pose, loose_image_pose or conflict_unsupported; None otherwise
    detail: str | None = None
    has_prior: bool = False  # its displacement is against the prior (map.md §1)
    # the scale evidence of its image pose, recorded only once the job keeps it registered
    evidence: Callable[[], None] | None = None
    # its image-only pose's best 8 x 8 cell coverage of its image by the inliers on one
    # reference (``ref_share``): with ``inliers`` (over all its references), whether that pose
    # can support a drift estimate (``_can_support``); 0 without an image-only pose
    inlier_share: float = 0.0
    # the keyframes its pose depends on (its image pose's references, or the other engine's
    # anchors): a seeded component's sigma floor (``AnchoredMap._seed_floor``)
    refs: tuple[str, ...] = ()
    # its image-only pose meets the measurable-pair threshold with one reference
    # (``measurable_pose``): when it fails the prior checks, the images confirm the conflict
    # (rejected ``prior_conflict``), else it is kept ``conflict_unsupported`` (api.md §4, P16)
    measurable: bool = False
    # the sent camera height was a z measurement of its pose (map.md §2, oms/2.4): the height
    # gate then tests its image-only pose (``align_T``, ``image_sigmas``)
    height_term: bool = False
    # the share of its image pose's inliers that are floor points (map.md §2 "Texture-aliasing
    # guards", oms/2.13: ``inlier_floor_share``); None without a points fit or a map floor
    inlier_floor_share: float | None = None
    # its image pose's matches hold a second fit of comparable support elsewhere (``_rival_fit``;
    # map.md §1 "No correction from one view", oms/2.13): it then never moves the drift alone
    rival: bool = False
    # its body link's report (oms/2.15, api.md §4 ``body_link``), None: no ``body.motion``
    link: dict[str, Any] | None = None
    # with reason depth_inconsistent (oms/2.16, map.md §4): the frames it contradicts or whose
    # rejection its registration rested on (``depth_inconsistent_with``)
    depth_with: tuple[str, ...] = ()
    # oms/2.18 (map.md §1 "Prior scale", Re-placement; §2 "Reference sigma"): the prior's share
    # of its committed position and rotation (1 at its prior, 0 without one), the reference
    # holding most of its inliers (a linked pose's partner), and its own sigmas before its
    # references' were composed in (the gates comparing it with its own measurements)
    prior_share: tuple[float, float] = (0.0, 0.0)
    main_ref: str | None = None
    own_sigmas: tuple[float, float] | None = None
    # its image pose's references' own sigma in the map (m, deg: the root of their inlier-weighted
    # mean variance), None when unknown: how well the map holds what the pose is measured against
    # (map.md §1 "Closing a job")
    ref_sigmas: tuple[float, float] | None = None
    # whose error its references share: the seed of the component its main reference lies in, or
    # that reference itself when images tie it to the origin
    ref_group: str | None = None
    # a frame kept at its prior (method ``prior``) with an image-only pose (``align_T``): that
    # pose's method, pnp or rotation (``image_method``)
    kept_image_method: str | None = None
    # a multi-view engine's: how far its committed position is from what its solve and the map
    # agree on (m: the solve's anchors' residual and what moved the frame since), None: another's
    solve_m: float | None = None

    def own_sigma_pos(self) -> float | None:
        """Its own position sigma (``own_sigmas``), else its committed one."""
        return self.sigma_pos_m if self.own_sigmas is None else self.own_sigmas[0]

    def image_method(self) -> str | None:
        """The method of its image-only pose: a kept frame's (``kept_image_method``), else its
        own."""
        return self.kept_image_method or self.method


def prior_share(sp: float, s_img: float) -> float:
    """A prior's weight in a fusion with an image pose: 1 / σ_prior² over 1 / σ_prior² + 1 /
    σ_image² (map.md §1 "Prior scale", Re-placement)."""
    wp, wi = 1.0 / max(sp, 1e-9) ** 2, 1.0 / max(s_img, 1e-9) ** 2
    return wp / (wp + wi)


def _lifted(corr: _Corr, cands: list[Keyframe]) -> tuple[Array, Array]:
    """The lifted points of ``corr`` (and their pixels) that may serve as scale evidence: none
    from a keyframe the floor check did not judge (map.md §2, P30d: its depth lifts a pose
    only, oms/2.13)."""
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
    """The depth-consistency guard of a points fit (map.md §2 "Texture-aliasing guards",
    oms/2.13), over its inliers: each inlier's own depth (the frame's, on its scale) against the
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
    """Which map points ``X`` are floor points (map.md §2 "Texture-aliasing guards", oms/2.13):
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


def _given_sigmas(p: dict[str, Any]) -> tuple[float, float]:
    """A prior's sigmas as the robot gave them (defaults without), for the reported sigmas."""
    sp, sr = prior_sigmas(p)
    return max(sp, REPORT_MIN_SIGMA_POS_M), max(sr, REPORT_MIN_SIGMA_ROT_DEG)


def _prior_sigmas(p: dict[str, Any]) -> tuple[float, float]:
    sp, sr = prior_sigmas(p)
    return max(sp, MIN_SIGMA_POS_M), max(sr, MIN_SIGMA_ROT_DEG)


def _tilt_sigma(p: dict[str, Any] | None) -> float | None:
    """A prior's ``sigma_tilt_deg`` (map.md §1 "Prior rotation sigma", oms/2.4), floored as its
    rotation sigma; None without one."""
    return sigmas.tilt_sigma(p, MIN_SIGMA_ROT_DEG)


def _median(depth: NDArray[np.float32] | None) -> float | None:
    """The median of a depth image's valid (positive, finite) values, or None."""
    if depth is None:
        return None
    v = depth[np.isfinite(depth) & (depth > 0)]
    return float(np.median(v)) if v.size else None


def _kept(f: FrameIn, T0: Array, sp0: float, sr0: float, reason: str, n: int,
          scene_m: float | None = None, detail: str | None = None) -> Placement:
    """A frame kept at its prior as placed (api.md §4): ``T0`` with the prior's sigmas (as
    given, a drifting prior's grown by the drift: ``AnchoredMap.kept_at``), residual 0."""
    return Placement(f.name, "kept_at_prior", reason, T0.copy(), round(sp0, 4), round(sr0, 3), n,
                     "prior", (0.0, 0.0), scene_m=scene_m, detail=detail, has_prior=True,
                     prior_share=(1.0, 1.0))


def _displacement(T: Array, image_T: Array, rot_only: bool) -> tuple[float, float]:
    """The committed pose against the image-only pose (map.md §1): a rotation-only image pose
    has no translation of its own (its translation counts as 0)."""
    dp, dr = pose_residual(T, image_T)
    return (0.0 if rot_only else dp), dr


def view_overlap(X: Array, T: Array, K: Intrinsics, pad: float = 0.0) -> float:
    """The share of the world points ``X`` (those one frame saw) in front of the camera ``T``
    and inside its image (widened by ``pad`` of its width and height on every side): how much
    of the first frame's view the second one shares."""
    if not len(X):
        return 0.0
    pc = (X - T[:3, 3]) @ T[:3, :3]
    front = pc[:, 2] > MIN_DEPTH_M
    if not front.any():
        return 0.0
    uv, _ = project(pc[front], K.K())
    pw, ph = pad * K.width, pad * K.height
    inside = (uv[:, 0] >= -pw) & (uv[:, 0] < K.width + pw) & (uv[:, 1] >= -ph) \
        & (uv[:, 1] < K.height + ph)
    return float(inside.sum()) / len(X)


def _may_overlap(Xa: Array, Ta: Array, Pa: Array, Ka: Intrinsics,
                 Xb: Array, Tb: Array, Pb: Array, Kb: Intrinsics) -> bool:
    """Whether two frames may share a view (``_against_priors``' cost limit): some point either
    matched (``Xa``, ``Xb``, at the committed poses ``Ta``, ``Tb``) is seen by the other, in its
    image widened by ``OVERLAP_VIEW_PAD``, at the committed poses or at the priors ``Pa``,
    ``Pb`` (the priors' rotations, the matched points moved with them)."""
    for A, B in ((Ta, Tb), (Pa, Pb)):
        xa = Xa if A is Ta else (Xa - Ta[:3, 3]) @ Ta[:3, :3] @ A[:3, :3].T + A[:3, 3]
        xb = Xb if B is Tb else (Xb - Tb[:3, 3]) @ Tb[:3, :3] @ B[:3, :3].T + B[:3, 3]
        if view_overlap(xa, B, Kb, OVERLAP_VIEW_PAD) > 0 or view_overlap(xb, A, Ka,
                                                                         OVERLAP_VIEW_PAD) > 0:
            return True
    return False


_Sub = tuple[Array, Array, Array, NDArray[np.intp]]  # a frame's correspondences: uv, X, d, kf


@dataclass
class _Corr:
    uv: Array  # new frame pixels
    X: Array  # world points (NaN rows: no depth)
    d: Array  # world directions from the reference keyframe's centre
    kf: NDArray[np.intp]  # index into the candidate list


@dataclass
class _Link:
    """A frame's body link as ``AnchoredMap._linked`` found it: its report (api.md §4
    ``body_link``), the link's raw pose (the ``from`` keyframe's pose composed with the link,
    and its sigmas; None unless both mounts are fresh and ``from`` is confirmed), the linked
    pose of a linked edge (refined on the images) with its inliers, whether they meet the
    measurable-pair threshold, the ``from`` keyframe's id, and whether the images contradict
    the link."""

    row: dict[str, Any]
    raw: tuple[Array, float, float] | None = None
    pose: tuple[Array, float, float] | None = None
    n: int = 0
    measurable: bool = False
    ref: str | None = None
    inconsistent: bool = False
    partner: tuple[float, float] = (0.0, 0.0)  # the ``from`` keyframe's sigmas

    def absolute(self) -> tuple[Array, float, float] | None:
        """The linked pose (else the raw one) with the ``from`` keyframe's sigmas composed in
        (root sum of squares): a kept frame's pose, and a placement without a prior."""
        if self.pose is None:
            return self.raw
        T, sp, sr = self.pose
        return T, math.hypot(self.partner[0], sp), math.hypot(self.partner[1], sr)


@dataclass
class _Prep:
    """A job frame as registration needs it, measured once (``AnchoredMap._prepare``)."""

    feats: Features
    scene: float | None  # its median scene depth (too_close), or None
    close: bool
    descriptor: Any  # the retrieval descriptor (monocular inference), or None


def _beyond_rotation(Ra: Array, Rb: Array, k: float, sigma_rot: float,
                     sigma_tilt: float | None) -> bool:
    """Whether two orientations lie more than ``k`` times a prior's rotation sigma apart (map.md
    §1 "Prior rotation sigma"): the whole rotation against ``sigma_rot``; with a tilt sigma its
    yaw against ``sigma_rot`` and its tilt (pitch and roll) against ``sigma_tilt``."""
    if sigma_tilt is None:
        return rot_deg(Ra.T @ Rb) > k * sigma_rot
    yaw, tl = sigmas.yaw_tilt(Ra, Rb)
    return yaw > k * sigma_rot or tl > k * sigma_tilt


@dataclass
class _PairTurn:
    """What one overlapping earlier frame says of a frame's rotation (``_against_priors``): the
    turn (map-frame rotation vector, rad) from its committed orientation to the one the pair's
    images give from the earlier frame's committed one, that orientation's sigma without the
    frame's own image noise (deg), and whether the priors disagree with the pair by more than
    their sigmas and the images' together explain."""

    turn: Array
    sigma_deg: float
    outlier: bool


def _with_refs(pl: Placement, sp_refs: float, sr_refs: float) -> Placement:
    """``pl`` with its references' sigmas (``sp_refs``, ``sr_refs``: an image pose's references'
    inlier-weighted root mean variance, a linked pose's partner's) composed in (map.md §2
    "Reference sigma", oms/2.18): hypot(its sigma, (1 − the prior's share) × theirs), position
    and rotation; its own kept (``Placement.own_sigmas``)."""
    assert pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
    pl.own_sigmas = (pl.sigma_pos_m, pl.sigma_rot_deg)
    ap, ar = pl.prior_share
    pl.sigma_pos_m = round(math.hypot(pl.sigma_pos_m, (1.0 - ap) * sp_refs), 4)
    pl.sigma_rot_deg = round(math.hypot(pl.sigma_rot_deg, (1.0 - ar) * sr_refs), 3)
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


@dataclass
class _DriftObs:
    """A drifting-prior frame's own image pose, for the drift fit (``AnchoredMap._fit_drift``)."""

    index: int
    name: str
    T: Array  # its independent image-only pose (an origin or a seed at its prior has none)
    P: Array  # its prior as sent (odometry frame)
    sigma_prior: tuple[float, float]
    sigma_image: tuple[float, float]
    rotation_only: bool
    pl: Placement
    sigma_tilt: float | None = None  # its prior's ``sigma_tilt_deg`` (map.md §1)

    def refs(self) -> tuple[float, float]:
        """The sigma of the references its image-only pose is measured against (0: unknown)."""
        return self.pl.ref_sigmas or (0.0, 0.0)

    def in_map(self) -> tuple[float, float]:
        """The sigma of its image-only pose in the map: its own and its references'."""
        (ip, ir), (rp, rr) = self.sigma_image, self.refs()
        return math.hypot(ip, rp), math.hypot(ir, rr)


@dataclass
class DriftView:
    """A drifting-prior frame's image-only pose as the one-view rule weighs it (map.md §1 "No
    correction from one view", oms/2.13): its name, image-only pose, prior as sent, image-only
    sigmas (m, deg) and whether it is rotation-only; kept with the map when the rule held it
    (``Drift.pending``)."""

    name: str
    T: Array
    P: Array
    sigma_image: tuple[float, float]
    rotation_only: bool

    @staticmethod
    def of(o: _DriftObs) -> DriftView:
        return DriftView(o.name, o.T.copy(), o.P.copy(), o.sigma_image, o.rotation_only)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "T": self.T.tolist(), "P": self.P.tolist(),
                "sigma_image": list(self.sigma_image), "rotation_only": self.rotation_only}

    @staticmethod
    def from_json(d: dict[str, Any]) -> DriftView:
        return DriftView(d["name"], np.asarray(d["T"], np.float64), np.asarray(d["P"], np.float64),
                         (float(d["sigma_image"][0]), float(d["sigma_image"][1])),
                         bool(d["rotation_only"]))


def _correction(d: Drift, o: _DriftObs) -> float | None:
    """How far a frame's image-only pose moves its prior's position from where the estimate
    ``d`` places it, when beyond the prior's own position sigma as sent (map.md §1 "No correction
    from one view", oms/2.13): the image-only pose's position residual against the prior as
    placed, weighed as the registration fuses them (the image's share σ_placed² / (σ_placed² +
    σ_image²), σ_placed the drift-grown sigma). The move in metres; None within it, and for a
    rotation-only pose (its centre is the prior's). Repeated texture aliases where a camera is;
    a rotation the images measure is the conflict bound's and the fit's to judge, as before."""
    if o.rotation_only:
        return None
    T, sp, _ = d.predict(o.P, *o.sigma_prior, o.sigma_tilt)
    dp = pose_residual(o.T, T)[0] * sp ** 2 / (sp ** 2 + o.sigma_image[0] ** 2)
    return dp if dp > o.sigma_prior[0] else None


def _agreeing(v: DriftView, pool: list[DriftView], odo_scale: float) -> list[DriftView]:
    """The views of ``pool`` (``v`` among them) that agree on the correction ``v`` implies
    (map.md §1, oms/2.13): the estimate referenced at ``v`` (its image-only pose at its prior,
    the odometry scale ``odo_scale``) predicts each one's image-only pose within ``K_SIGMA`` ×
    hypot(both image sigmas, the drift-grown rate over their priors' distance), position (unless
    either is rotation-only) and rotation separately. ``v`` first."""
    trial = Drift(v.T, v.P, odo_scale)
    out = [v]
    for w in pool:
        if w.name == v.name:
            continue
        T = trial.predict(w.P, 0.0, 0.0)[0]
        dp, dr = pose_residual(w.T, T)
        d = float(np.linalg.norm(w.P[:3, 3] - v.P[:3, 3]))
        tp = K_SIGMA * math.hypot(v.sigma_image[0], w.sigma_image[0], DRIFT_POS_REL * d)
        tr = K_SIGMA * math.hypot(v.sigma_image[1], w.sigma_image[1], DRIFT_ROT_DEG_PER_M * d)
        if dr <= tr and (v.rotation_only or w.rotation_only or dp <= tp):
            out.append(w)
    return out


def _independent(views: list[DriftView]) -> list[DriftView]:
    """The independent views among ``views`` (map.md §1, oms/2.13), in their order: each counts
    when its prior lies at least ``DRIFT_INDEPENDENT_M`` from, or looks at least
    ``DRIFT_INDEPENDENT_DEG`` away from, every view counted before it."""
    out: list[DriftView] = []
    for v in views:
        if all(float(np.linalg.norm(v.P[:3, 3] - c.P[:3, 3])) >= DRIFT_INDEPENDENT_M
               or math.degrees(math.acos(max(-1.0, min(1.0, float(v.P[:3, 2] @ c.P[:3, 2])))))
               >= DRIFT_INDEPENDENT_DEG for c in out):
            out.append(v)
    return out


def _drift_inliers(d: Drift, obs: list[_DriftObs]) -> set[int]:
    """The observations a drift estimate predicts within the combined bound (api.md §4, the
    drift-grown prior sigma and the image-only sigma; a rotation-only pose, the rotation)."""
    out = set()
    for o in obs:
        T, sp, sr = d.predict(o.P, *o.sigma_prior, o.sigma_tilt)
        dp, dr = pose_residual(o.T, T)
        if not sigmas.conflicts(dp, dr, (sp, sr), o.sigma_image, position=not o.rotation_only,
                                tilt=sigmas.tilt_of(o.T[:3, :3], T[:3, :3], o.sigma_tilt)):
            out.add(o.index)
    return out


def _drift_outliers(d: Drift, obs: list[_DriftObs], inliers: set[int]) -> dict[int, Placement]:
    """The observations a drift estimate leaves out (map.md §1 "Drift estimate"), its residual
    against its prior through that estimate: rejected ``prior_conflict`` when its image-only
    pose meets the measurable-pair threshold (``Placement.measurable``), else kept at its prior
    through that estimate, ``conflict_unsupported`` (api.md §4, P16). Each keeps its image-only
    pose, its references' sigma and its overlap (``inlier_share``): it still counts, and can
    support, in the next fit (``_can_support``)."""
    out = {}
    for o in obs:
        if o.index in inliers:
            continue
        T, sp, sr = d.predict(o.P, *o.sigma_prior, o.sigma_tilt)
        if o.pl.measurable:
            out[o.index] = Placement(o.name, "rejected", "prior_conflict", None, None, None,
                                     o.pl.inliers, o.pl.image_method(), pose_residual(o.T, T),
                                     align_T=o.T.copy(), image_sigmas=o.sigma_image,
                                     has_prior=True, prior_ref=T,
                                     inlier_share=o.pl.inlier_share, measurable=True,
                                     inlier_floor_share=o.pl.inlier_floor_share, rival=o.pl.rival,
                                     ref_sigmas=o.pl.ref_sigmas, ref_group=o.pl.ref_group)
        else:
            out[o.index] = Placement(o.name, "kept_at_prior", "no_overlap", T.copy(),
                                     round(sp, 4),
                                     round(sigmas.axes_rms(sr, o.sigma_tilt), 3),
                                     o.pl.inliers, "prior",
                                     (0.0, 0.0), align_T=o.T.copy(),
                                     image_sigmas=o.sigma_image, has_prior=True,
                                     detail="conflict_unsupported",
                                     inlier_share=o.pl.inlier_share,
                                     inlier_floor_share=o.pl.inlier_floor_share,
                                     rival=o.pl.rival, kept_image_method=o.pl.image_method(),
                                     ref_sigmas=o.pl.ref_sigmas, ref_group=o.pl.ref_group)
    return out


def _refined_drift(trial: Drift, obs: list[_DriftObs], refs: bool = False) -> Drift:
    """A trial drift estimate refined over its inliers ``obs`` (map.md §1 "Drift estimate",
    oms/2.5): its reference pose as the weighted mean of the reference poses each inlier implies
    (its image-only pose back through its odometry from the reference prior, weighed by its
    calibrated sigma: ``1/σ_image²``, a rotation-only pose's centre not at all) and of those its
    prior as sent implies (the identity correction, ``1/σ_prior²`` per frame by the prior's own
    sigma), so a correction the priors' sigmas do not allow is not made; rotations by their
    weighted chordal mean, a prior's yaw by its rotation sigma and its pitch and roll by its
    tilt sigma when it has one (``sigmas.axis_weights``, map.md §1 "Prior rotation sigma").
    With ``refs`` an image-only pose counts its references' sigma too (``_closed_drift``)."""
    assert trial.ref_prior is not None
    Rs, wr, cs, wp = [], [], [], []
    for o in obs:
        D = np.linalg.inv(trial.ref_prior) @ o.P
        D[:3, 3] *= trial.odo_scale
        for T, (sp, sr), st, centre in (
                (o.T, o.in_map() if refs else o.sigma_image, None, not o.rotation_only),
                (o.P, o.sigma_prior, o.sigma_tilt, True)):
            R = T[:3, :3] @ D[:3, :3].T
            Rs.append(R)
            w = 1.0 / max(sr, MIN_SIGMA_ROT_DEG) ** 2
            wr.append(sigmas.axis_weights(
                w, w if st is None else 1.0 / max(st, MIN_SIGMA_ROT_DEG) ** 2))
            if centre:
                cs.append(T[:3, 3] - R @ D[:3, 3])
                wp.append(1.0 / max(sp, MIN_SIGMA_POS_M) ** 2)
    U, _, Vt = np.linalg.svd(np.einsum("ijk,ikl->jl", np.asarray(wr), np.asarray(Rs)))
    R = U @ np.diag([1.0, 1.0, float(np.linalg.det(U @ Vt))]) @ Vt
    c = np.average(np.asarray(cs), axis=0, weights=np.asarray(wp))
    return Drift(pose(R, c), trial.ref_prior.copy(), trial.odo_scale, epoch=trial.epoch)


def _closed_drift(new: Drift, used: Drift, obs: list[_DriftObs]) -> None:
    """The estimate ``new`` (its reference at the job's last confirmed prior, sent with the
    sigmas ``new.sent``) after the job registered under ``used``, ``obs`` its registered
    observations ``used`` was not itself fitted from (map.md §1 "Closing a job"): the weighted
    mean of the reference poses the observations imply and of the one the estimate in force
    predicts (weights: ``_apart``). A prior's pitch and roll (gravity) weigh by its tilt sigma
    when it has one. An estimate of unknown sigma (a state written before it was kept) has its
    fit's, or the prior's as sent when no fit made it. Without an estimate in force, the fit
    against the priors as sent (``_refined_drift``)."""
    assert new.ref_prior is not None
    if used.ref_T is None:
        new.ref_T = _refined_drift(new, obs, refs=True).ref_T
        new.sigma = _first_sigma(obs)
        return
    if used.sigma is None:
        (fp, fr), (sp, sr) = used.fit_sigma, new.sent
        used = replace(used, sigma=(fp or sp, fr or sr), sent=new.sent)
    assert used.sigma is not None
    grown = used.sigma_since(new.ref_prior, new.sent)
    E = used.predict(new.ref_prior, 0.0, 0.0)[0]
    w_held, w_rot, sr = _apart(used.sigma[1], grown[1], MIN_SIGMA_ROT_DEG,
                               [(o.sigma_image[1], o.refs()[1], o.pl.ref_group) for o in obs])
    M = w_held * E[:3, :3]
    back = []
    for o, w in zip(obs, w_rot, strict=True):
        D = np.linalg.inv(new.ref_prior) @ o.P
        D[:3, 3] *= new.odo_scale
        back.append(D)
        M = M + w * o.T[:3, :3] @ D[:3, :3].T
        if o.sigma_tilt is not None:
            M = M + sigmas.axis_weights(0.0, 1.0 / max(o.sigma_tilt, MIN_SIGMA_ROT_DEG) ** 2) \
                @ o.P[:3, :3] @ D[:3, :3].T
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1.0, 1.0, float(np.linalg.det(U @ Vt))]) @ Vt
    at = [(o, D) for o, D in zip(obs, back, strict=True) if not o.rotation_only]
    w_held, w_pos, sp = _apart(used.sigma[0], grown[0], MIN_SIGMA_POS_M,
                               [(o.sigma_image[0], o.refs()[0], o.pl.ref_group) for o, _ in at])
    c = np.average(np.asarray([E[:3, 3], *(o.T[:3, 3] - R @ D[:3, 3] for o, D in at)]), axis=0,
                   weights=np.asarray([w_held, *w_pos]))
    new.ref_T = pose(R, c)
    new.sigma = (sp, sr)


def _apart(held: float, grown: float, floor: float, seen: list[tuple[float, float, str | None]]
           ) -> tuple[float, list[float], float]:
    """The weights of ``_closed_drift`` on one axis: the estimate in force has the sigma ``held``
    at its reference and ``grown`` since, each view of ``seen`` its image's sigma, its
    references' and their group (``Placement.ref_group``). Returns the estimate's
    weight, the views' and the sigma of their mean. The smallest variance of the references and
    the estimate is common to all (the map placed the references through that estimate or its
    forebears) and weighs against none; the rest of a group's is common to its views, which
    together count as one: more of them average their images' error, never their group's."""
    shared = min([held, *(ref for _, ref, _ in seen)]) ** 2
    w_held = 1.0 / max(held ** 2 - shared + grown ** 2, floor ** 2)
    own = [1.0 / max(img, floor) ** 2 for img, _, _ in seen]
    ws = [0.0] * len(seen)
    for g in {g for _, _, g in seen}:
        at = [i for i, v in enumerate(seen) if v[2] == g]
        n = sum(own[i] for i in at)
        ref = sum(own[i] * seen[i][1] ** 2 for i in at) / n
        for i in at:
            ws[i] = own[i] / n / (ref - shared + 1.0 / n)
    return w_held, ws, math.sqrt(shared + 1.0 / (w_held + sum(ws)))


def _first_sigma(obs: list[_DriftObs]) -> tuple[float, float]:
    """A drift estimate's closing sigma (m, deg) when ``obs`` alone made it: the smallest of their
    sigmas in the map (hypot(image, references)) and of their priors', which they share."""
    return (min(min([o.sigma_prior[0]] + ([] if o.rotation_only else [o.in_map()[0]]))
                for o in obs),
            min(min(o.sigma_prior[1], o.in_map()[1]) for o in obs))


def _drift_sigma(obs: list[_DriftObs]) -> tuple[float, float]:
    """A fitted drift estimate's own sigma (position, rotation): the RMS of its inliers' combined
    prior and image sigmas over the root of their count."""
    sp = [math.hypot(o.sigma_prior[0], o.sigma_image[0]) for o in obs]
    sr = [math.hypot(o.sigma_prior[1], o.sigma_image[1]) for o in obs]
    n = math.sqrt(len(obs))
    return (math.sqrt(float(np.mean(np.square(sp)))) / n,
            math.sqrt(float(np.mean(np.square(sr)))) / n)


def _can_support(pl: Placement) -> bool:
    """Whether a frame can support a drift estimate (map.md §1, P13): an image-only pose (an
    origin or a seed has none: ``inlier_share`` 0) with at least ``MEASURABLE_INLIERS`` inliers
    against confirmed keyframes, counted across all its references, and an 8 x 8 overlap of at
    least ``MEASURABLE_OVERLAP`` with at least one of them (``ref_share``), even when it
    conflicts under the current estimate, whatever its final status."""
    return pl.inliers >= MEASURABLE_INLIERS and pl.inlier_share >= MEASURABLE_OVERLAP


def measurable_pose(uv: Array, ref_of: NDArray[np.intp], K: Intrinsics | Sequence[Intrinsics]
                    ) -> bool:
    """Whether an image-only pose meets the measurable-pair threshold (api.md §4, map.md §2 match
    graph step 3, P16): on at least one confirmed or registered reference, at least
    ``MEASURABLE_INLIERS`` of its inliers covering at least ``MEASURABLE_OVERLAP`` of the
    reference image's 8 x 8 cells (``uv``: the inliers' pixels in their reference's image,
    ``ref_of``: each inlier's reference, ``K``: each reference's intrinsics, ``ref_pixels``)."""
    return any(int((ref_of == j).sum()) >= MEASURABLE_INLIERS
               and cell_share(uv[ref_of == j], _intrinsics_of(K, j)) >= MEASURABLE_OVERLAP
               for j in np.unique(ref_of))


def _on_refs(sub: tuple[Array, Array, Array, NDArray[np.intp]], inl: NDArray[np.bool_],
             cands: list[Keyframe]) -> tuple[Array, NDArray[np.intp], list[Intrinsics]]:
    """A fit's inliers ``inl`` of correspondences ``sub`` as the overlap checks take them:
    their pixels in their reference's image (``ref_pixels``), their references, the
    candidates' intrinsics."""
    return (ref_pixels(sub[2][inl], sub[3][inl], cands), sub[3][inl], [k.K for k in cands])


def _intrinsics_of(K: Intrinsics | Sequence[Intrinsics], j: Any) -> Intrinsics:
    """Reference ``j``'s intrinsics: ``K`` itself when one for all."""
    return K if isinstance(K, Intrinsics) else K[int(j)]


def ref_pixels(d: Array, ref_of: NDArray[np.intp], cands: list[Keyframe]) -> Array:
    """The pixels of correspondences in their reference keyframe's image (map.md §1 "Overlap":
    a check that names a reference takes its image's coverage), from their world directions
    from the reference's centre ``d`` (``_Corr.d``: the reference keypoint's ray turned into
    the map frame), ``ref_of`` indexing ``cands``."""
    out = np.zeros((len(d), 2))
    for j in np.unique(ref_of):
        k, sel = cands[int(j)], ref_of == j
        v = d[sel] @ k.T[:3, :3]  # the ray in the reference's optical frame
        out[sel] = (v / v[:, 2:3]) @ k.K.K()[:2].T
    return out


def kf_detail(pl: Placement | None) -> str | None:
    """A kept placement's ``detail`` (``AnchoredMap.retry_kept``: a stored kept job frame's is
    ``no_image_pose``)."""
    return "no_image_pose" if pl is None else pl.detail


def _edge_inliers(ref_of: NDArray[np.intp]) -> int:
    """The most inliers an image pose has with one reference (``ref_of``: each inlier's)."""
    return int(np.bincount(ref_of).max()) if len(ref_of) else 0


def _ref_ids(cands: list[Keyframe], ref_of: NDArray[np.intp]) -> tuple[str, ...]:
    """The ids of the candidates an image pose's inliers lie on (``ref_of``: each inlier's)."""
    return tuple(cands[int(j)].id for j in np.unique(ref_of))


def ref_share(uv: Array, ref_of: NDArray[np.intp], K: Intrinsics | Sequence[Intrinsics]
              ) -> float:
    """The best 8 x 8 cell coverage (``cell_share``) of a reference image by the inliers on it
    (``uv``: their pixels in their reference's image, ``ref_of``: each inlier's reference, ``K``:
    each reference's intrinsics): the overlap with that reference."""
    if not len(uv):
        return 0.0
    return max(cell_share(uv[ref_of == j], _intrinsics_of(K, j)) for j in np.unique(ref_of))


def _pair_rotation(fa: FrameIn, a: Features, fb: FrameIn, b: Features) -> float | None:
    """Two job frames' relative rotation (deg): their priors' when both have one, else the
    rotation-only fit of their matched rays; None without enough matches."""
    if fa.prior is not None and fb.prior is not None:
        Ra = np.asarray(fa.prior["T_map_cam"], np.float64)[:3, :3]
        Rb = np.asarray(fb.prior["T_map_cam"], np.float64)[:3, :3]
        return rot_deg(Ra.T @ Rb)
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


def _seen_later(cleared: Sequence[Struck], at: dict[str, int], kid: str) -> list[Struck]:
    """The ``cleared`` places (``AnchoredMap._cleared``) as the keyframes added after ``kid`` saw
    them, by each one's place in the order of addition (``at``)."""
    return [replace(s, witnesses=[w for w in s.witnesses if at[w.kid] > at[kid]])
            for s in cleared]


class AnchoredMap:
    """An anchored map in its mapper folder (see the module docstring)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.keyframes: list[Keyframe] = []
        self.scale = ScaleState()
        self.drift = Drift()
        self.next_id = 0
        self.cloud = Cloud()
        self.created_with: str | None = None  # the trust of the origin's prior
        self.origin_c: Array | None = None  # the origin's prior centre (metric bias pivot)
        # the prior scale's depth-image baselines (map.md §1 "Prior scale", oms/2.18): [prior
        # m, image m], each of one trust and one odometry epoch; the scale they decided, the
        # origin prior's odometry epoch (the metric scale's), the last job's re-placed keyframes
        # ({"name", "keyframe", "displacement_m"}) and whether it restarted the drift estimate
        # for a new odometry epoch ("signalled") or an unsignalled re-anchor ("detected")
        self.bias: list[list[float]] = []
        self.pscale = PriorScale()
        self.origin_epoch = 0
        self.replaced: list[dict[str, Any]] = []
        self.reanchored: str | None = None
        # the last update's largest disagreement of the images' relative rotation with the
        # priors' between overlapping frames (``_against_priors``)
        self.prior_disagreement_deg = 0.0
        # a camera-only map whose first frame had a camera height: that height (the origin is
        # the floor below that frame, map.md §1); None otherwise
        self.origin_height_m: float | None = None
        # the last update's stored kept_at_prior keyframes its images confirmed (``reregister``):
        # {"name", "keyframe", "displacement_m", "displacement_deg"}
        self.reregistered: list[dict[str, Any]] = []
        self.timings: dict[str, float] = {}
        self._added: list[Keyframe] = []
        # a frame without a prior, registered: its placement as one standpoint with a confirmed
        # keyframe when it shares one (map.md §1; set by the update job: ``mapping.standpoint``)
        self.standpoint: Callable[[FrameIn, Features, Placement], Placement] | None = None
        # asked between the keyframes of a job's fusion (``end_job``, ``anchored_objects
        # .fuse_objects``): the job is cancelled, what is left is skipped (nothing is committed)
        self.stop: Callable[[], bool] = lambda: False
        # in a job without priors: the registered frames their images contradict and the count of
        # registered ones (``standpoint.rotation_plan``), None: none, or no such job; the frames
        # left out so far and the registrations it took (``plan_rotation_rerun``)
        self.rotation_plan: Callable[[list[Placement]], tuple[set[str], int] | None] \
            | None = None
        self.rotation_out: set[str] = set()
        self.rotation_runs = 0
        self.rotation_whole = False  # the repair gave the update up (``plan_rotation_rerun``)
        # the last update's frames the height gate kept out of content (map.md §2)
        self.height_inconsistent: list[str] = []
        # ... and those the floor check kept out (map.md §2, oms/2.4: ``floor_check``)
        self.floor_inconsistent: list[str] = []
        # the running job's map floor (``begin_job``): the sent camera height's z measurement
        # is the floor plus that height (map.md §2); None without a floor convention. Its own
        # sigma (0 under the z 0 convention of a map whose frame priors fixed, else
        # ``floor_sigma_m``) and, for an observed plane on monocular depth, the map's
        # ``scale_sigma_rel`` (the height's share: ``_height_z``)
        self.floor_z: float | None = None
        self.floor_z_sigma = 0.0
        self.floor_z_rel = 0.0
        # the previous state's floor estimate (``floor_z_m``, ``state.json``): a map keeps
        # it within the floor band of its own estimate (map.md §6 "Floor across updates",
        # oms/2.5); and the last estimate made (``floor``), which ``save`` records
        self.floor_prev: float | None = None
        self._last_floor: float | None = None
        # whether that estimate is the z 0 convention (priors, or the first frame's camera
        # height) rather than an observed plane (map.md §2: the scale term never applies to it)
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
        # the running job's epipolar fits by pair of feature sets (``_epipolar``): a job's
        # features never change, so its rounds and drift passes fit each pair once; its
        # placements (``_placed``) by frame, prediction, candidates (all ``place`` reads of
        # them, ``_kf_state``) and depth scale; its frames as measured (``_preps``, by the
        # frames, the static-content pass and the depth scale); the arrays' content digests
        # (``_digest``). A second registration of the job (``reran``) keeps them all: each
        # entry is keyed by everything it depends on, so it is what a full re-run computes
        self._epi: dict[tuple[int, int, int], tuple[Features, Features, Epipolar | None]] = {}
        self._placed: dict[tuple[Any, ...], tuple[FrameIn, Placement]] = {}
        self._preps: dict[tuple[Any, ...], tuple[list[FrameIn], list[_Prep]]] = {}
        self._digests: dict[int, tuple[Any, bytes]] = {}
        # the running job (map.md §2 match graph, step 6): the frames that gave scale evidence,
        # the new keyframes each re-registration rested on (by re-registered id) and its
        # keyframe's state before it (``_rereg_state``, to undo it), its frames with a prior
        # registered so far (``_mine``, ``_against_priors``) and the drift estimate it
        # registered under (``_job_used``); what a second registration takes (``plan_rerun``,
        # ``plan_drift_rerun``): frames forced to a placement by name, stored kept keyframes
        # not to re-register, the drift estimate to start from; whether it ran, and whether a
        # cross-engine retry gave a drifting frame an image pose (``retry_kept``)
        self._evidence_from: set[str] = set()
        self._rereg_by: dict[str, set[str]] = {}
        self._rereg_state: dict[str, tuple[Any, ...]] = {}
        self._mine: list[tuple[FrameIn, Placement, Features]] = []
        self._job_used: Drift | None = None
        # the estimate the last registration placed the job's frames with (``_job_used`` as it
        # ended; kept after ``end_job``): ``quality.drift_correction`` (``drift_moves``)
        self.placed_drift: Drift | None = None
        self._exclude: dict[str, Placement] = {}
        self._no_rereg: set[str] = set()
        self._start_drift: Drift | None = None
        # the estimate a held job's first registration closed from (``close_job``)
        self._close_base: Drift | None = None
        self.reran: set[str] = set()
        self._retried_drifting = False
        # the running job's body records by frame name (oms/2.15, map.md §1 "Body links"): the
        # stored keyframes' and the job's frames'
        self._bodies: dict[str, bl.Body] = {}
        # the body records of every frame of the running job's request, rejected by the checks
        # or of the other engine included (set by the service: map.md §1 "Body links", paths)
        self.job_bodies: dict[str, bl.Body] = {}
        # the priors of every frame of the running job's request, rejected by the input checks
        # included (set by the service): the epochs a job's priors name (``_new_epoch``)
        self.job_priors: list[dict[str, Any]] = []
        # the running job's frames' places in its request, by name (set by the service when
        # several engines share the job, else by ``update``): the order of their fusion
        self.job_order: dict[str, int] = {}
        # the camera's up direction of the job's keyframes (camera frame), by id, from the
        # images of a new camera-only map (``_level``)
        self.ups: dict[str, Array] = {}
        # the running job's one-view rule (map.md §1, oms/2.13; ``_one_view_rule``): the views it
        # held (kept by ``_close_drift``), their names (still observations in the next pass) and
        # its report (held, the views agreeing on the largest correction, those consumed)
        self._held: list[DriftView] = []
        self._held_names: set[str] = set()
        self._rule: tuple[bool, list[str], list[str]] = (False, [], [])
        self._pair_cache: dict[str, Any] | None = None
        # the running job's depth-consistency resolution (map.md §4, oms/2.16;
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
        """The stored-to-stored pairs' two-view fits (map.md §1 "Stored-to-stored pairs", P27),
        by keyframe and content (``standpoint.Pairs.stored``): kept with the map, so cached
        and reused while both keyframes are unchanged. Loaded once, saved with the map
        (``save``: only the pairs of keyframes it still holds)."""
        if self._pair_cache is None:
            p = self.root / PAIRS_JSON
            self._pair_cache = json.loads(p.read_text()) if p.exists() else {}
        return self._pair_cache

    # -- persistence ---------------------------------------------------------------------------

    @staticmethod
    def priors_only(root: Path) -> AnchoredMap | None:
        """What places a prior in a stored map (``place_prior``: locate, api.md §6, oms/2.18):
        its drift estimate, prior scale and origin, without its keyframes or cloud; None
        without an anchored map there."""
        p = root / STATE_JSON
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        if d.get("engine") != ENGINE:
            return None
        m = AnchoredMap(root)
        m.drift = Drift.from_json(d["drift"])
        m.pscale = PriorScale.from_json(d.get("prior_scale"))
        m.origin_c = None if d["origin_c"] is None else np.asarray(d["origin_c"], np.float64)
        m.origin_epoch = int(d.get("origin_epoch", 0))
        return m

    def place_prior(self, p: dict[str, Any]) -> tuple[Array, float, float] | None:
        """A request ``Prior`` as placed and its sigmas (``_predict``): a drifting one through
        the drift estimate with its drift-grown sigmas, either trust under the prior scale."""
        return self._predict(FrameIn("", "", np.zeros((1, 1, 3), np.uint8),
                                     Intrinsics(1.0, 1.0, 0.0, 0.0, 1, 1), p))

    @staticmethod
    def load(root: Path) -> AnchoredMap:
        m = AnchoredMap(root)
        d = json.loads((root / STATE_JSON).read_text())
        m.keyframes = [Keyframe.from_json(k) for k in d["keyframes"]]
        m._loaded_ids = {k.id for k in m.keyframes}
        m.scale = ScaleState.from_json(d["scale"])
        m.drift = Drift.from_json(d["drift"])
        m.next_id = int(d["next_id"])
        m.created_with = d["created_with"]
        m.origin_c = None if d["origin_c"] is None else np.asarray(d["origin_c"], np.float64)
        m.bias = [list(e) for e in d["bias"]]
        m.pscale = PriorScale.from_json(d.get("prior_scale"))
        m.origin_epoch = int(d.get("origin_epoch", 0))
        m.origin_height_m = d.get("origin_height_m")
        m.floor_prev = d.get("floor_z_m")
        m.cloud = Cloud.load(root / CLOUD_NPZ)
        return m

    def save(self, final: bool = False) -> None:
        """The map on disk; the job's new keyframes get their files. With ``final`` (the job's
        last save, ``service.prior_first``), the files of keyframes this job wrote and then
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
            "scale": self.scale.to_json(), "drift": self.drift.to_json(),
            "next_id": self.next_id, "created_with": self.created_with,
            "origin_c": None if self.origin_c is None else self.origin_c.tolist(),
            "bias": self.bias, "origin_height_m": self.origin_height_m, "floor_z_m": floor,
            "prior_scale": self.pscale.to_json(), "origin_epoch": self.origin_epoch})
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
        takes it, without what its own scale does not vouch for (``Keyframe.content_of``)."""
        if content and k.own_factor is not None:
            return k.content_of(grid)
        return (grid * self._depth_factor(k)).astype(np.float32)

    def content_depth(self, kid: str) -> NDArray[np.float32] | None:
        """``depth_of`` as a keyframe's content takes it (the grid evidence, map.md §2)."""
        return self.depth_of(kid, True)

    def _load_kf(self, kf: Keyframe) -> None:
        """A stored keyframe's features, keypoint depths and descriptor, once. A dry run places
        its frames on several threads: they load under a lock and the features are set last
        (a thread that sees them sees the depths too). A keyframe stored without them keeps
        none (``_correspondences`` skips it)."""
        if kf.feats is not None:
            return
        with self._kf_lock:
            if kf.feats is not None:
                return
            p = self.root / KF_DIR / f"{kf.id}.npz"
            if not p.exists():
                return
            with np.load(p) as z:
                if not {"kps", "desc", "kdepth"} <= set(z.files):
                    return
                kf.descriptor = z["descriptor"] if "descriptor" in z.files else None
                kf.kdepth = z["kdepth"]
                kf.feats = Features(z["kps"], z["desc"])

    # -- summary -------------------------------------------------------------------------------

    def confirmed(self) -> list[Keyframe]:
        """The image-confirmed keyframes: the only scale evidence and references (map.md §2)."""
        return [k for k in self.keyframes if k.usable()]

    def prior_span(self, trust: str = "metric") -> float:
        """The largest distance between two priors of that trust of the map's image-confirmed
        keyframes."""
        c = np.array([np.asarray(k.prior["T"])[:3, 3] for k in self.confirmed()
                      if k.prior is not None and k.prior["trust"] == trust])
        if len(c) < 2:
            return 0.0
        return float(np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2).max())

    def scale_summary(self) -> tuple[str, float]:
        """The map's ``scale_source`` and ``scale_sigma_rel``, from its image-confirmed
        keyframes only (map.md §1): their metric priors once they span ``PRIOR_SPAN_M``
        (positions are theirs), else depth images, else the depth scale's source (camera
        heights or the monocular model)."""
        span = self.prior_span()
        if span >= PRIOR_SPAN_M and not self.pscale.applied:
            # the metric priors' residuals against the committed positions of the confirmed
            # keyframes (their RMS), at least their stated sigma over the root of their count
            ms = [k for k in self.confirmed() if k.prior is not None
                  and k.prior["trust"] == "metric"]
            sp = float(np.median([_prior_sigmas(k.prior)[0] for k in ms]))
            res = np.array([float(np.linalg.norm(k.centre - np.asarray(k.prior["T"])[:3, 3]))  # type: ignore[index]
                            for k in ms])
            rms = math.sqrt(float(np.mean(res ** 2)))
            return "priors", max(math.sqrt(2.0) * max(rms, sp / math.sqrt(len(ms))) / span,
                                 MIN_SCALE_SIGMA_REL)
        if any(k.depth_kind == "sensor" for k in self.confirmed()):
            # the depth images' residuals against the map (``ScaleState.depth_residuals``),
            # with the sensor's own scale error; the documented constant before enough of them
            spread = self.scale.residual_spread("sensor")
            return "depth", DEPTH_SIGMA_REL if spread is None else max(
                math.hypot(spread, DEPTH_SENSOR_SIGMA_REL), MIN_SCALE_SIGMA_REL)
        return self.scale.source, self.scale.sigma_rel

    def _estimate(self) -> None:
        """The map's monocular depth scale k from its evidence (``ScaleState.estimate``), the
        link vote allowed or not as the map stands now (``_links_allowed``): a map whose scale
        becomes the metric priors' within a job stops pooling it at once (oms/2.15)."""
        self.scale.links_ok = self._links_allowed()
        self.scale.estimate(self.prior_span(), self.prior_span("drifting"))

    def _links_allowed(self) -> bool:
        """Whether link-measured scales may enter k (oms/2.15): never on a map whose scale
        comes from metric priors or depth images (``scale_summary``)."""
        return not (self.prior_span() >= PRIOR_SPAN_M and not self.pscale.applied) \
            and not any(k.depth_kind == "sensor" for k in self.confirmed())

    def begin_job(self) -> None:
        """A job starts: the keyframes stored now are the earlier jobs' (``_job_duplicates``);
        the job's caches start empty."""
        self._stored_ids = {k.id for k in self.keyframes}
        if not self.reran:  # a second registration of the job keeps them (``_epi``)
            self._epi, self._placed, self._preps, self._digests = {}, {}, {}, {}
            self.depth_rows, self.depth_rejected, self.depth_suspects = {}, {}, {}
            self.depth_pending = {}
            self.depth_vetoed, self.depth_runs, self.depth_first = set(), 0, None
            self.depth_whole = False
            self.rotation_out, self.rotation_runs, self.rotation_whole = set(), 0, False
        self.drift.fresh = []  # an earlier job's confirmations are committed: they support now
        self._held, self._held_names, self._rule = [], set(), (False, [], [])
        got = self.map_floor()
        self.floor_z, self.floor_z_sigma, self.floor_z_rel = (None, 0.0, 0.0) if got is None \
            else got
        self._last_floor = None  # the base state's: this job's is estimated anew

    def has_floor(self) -> bool:
        """Whether the map has a floor convention (map.md §1, §6): priors fixed its frame, or a
        camera-only map's first frame had a camera height."""
        return self.created_with in ("metric", "drifting") or self.origin_height_m is not None

    def map_floor(self) -> tuple[float, float, float] | None:
        """The floor a job's sent heights measure the cameras' z from (map.md §2 "Sent height in
        registration", oms/2.5), its own sigma and the relative scale sigma it carries per metre
        of height: z 0 when priors fixed the map frame, unless the base state's floor estimate
        (``floor``) is the observed plane beyond the floor band of z 0 (map.md §6), sigma 0;
        else the base state's ``floor_z_m`` with its ``floor_sigma_m``, and, when that is an
        observed plane (not the convention's z 0, ``_floor_convention``) on monocular depth (``_mono_cloud``), the
        map's ``scale_sigma_rel`` per metre of height. On a first update the floor the priors
        or the camera height define, z 0, sigma 0 (nothing measured it yet). None without a
        floor convention (a new map: decided by its origin, ``_height_z``)."""
        if not self.has_floor():
            return None
        z, sig = self.floor() if len(self.cloud.keys) else (None, 0.0)
        if z is None or (z == 0.0 and self.created_with in ("metric", "drifting")):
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
        """A frame's sent camera height as a z measurement (map.md §2, oms/2.5): the map floor
        (``floor_z``; on a first update the floor its priors or camera height define, z 0) plus
        the height, weighted by hypot(``height_sigma_m``, the floor's own sigma), the floor's
        sigma ``floor_z_sigma`` and, for an observed plane on monocular depth, ``floor_z_rel``
        × the height (root sum of squares); None without a height and its sigma, or without a
        floor."""
        if f.height_m is None or f.height_sigma_m is None or f.height_m <= 0 \
                or f.height_sigma_m <= 0 or not self.has_floor():
            return None
        sigma = math.hypot(f.height_sigma_m, self.floor_z_sigma, self.floor_z_rel * f.height_m)
        return (self.floor_z or 0.0) + f.height_m, sigma

    def _epipolar(self, a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics,
                  min_matches: int = EPIPOLAR_MIN_MATCHES) -> Epipolar | None:
        """``epipolar``, each pair of feature sets fitted once per job (the sets are kept with
        the fit, so their ids stay theirs)."""
        key = (id(a), id(b), min_matches)
        got = self._epi.get(key)
        if got is None:
            got = (a, b, epipolar(a, Ka, b, Kb, min_matches))
            self._epi[key] = got
        return got[2]

    def _coverage(self, a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics
                  ) -> tuple[float, float]:
        """``coverage`` through the job's fits (``_epipolar``)."""
        e = self._epipolar(a, Ka, b, Kb)
        return (0.0, 0.0) if e is None else (cell_share(e.ua, Ka), cell_share(e.ub, Kb))

    # -- registration --------------------------------------------------------------------------

    def _predict(self, f: FrameIn) -> tuple[Array, float, float] | None:
        """A frame's prior as placed (map.md §1 "Prior scale", "Drift estimate"): a ``metric``
        prior under the prior scale in force (``scaled``), a ``drifting`` one through the drift
        estimate (whose odometry scale the prior scale is while one is in force), as a metric
        one without an estimate; a ``drifting`` prior of another odometry epoch than the
        estimate's as sent (oms/2.18)."""
        p = f.prior
        if p is None or p["trust"] not in ("metric", "drifting"):
            return None
        P = np.asarray(p["T_map_cam"], np.float64)
        sp, sr = _prior_sigmas(p)
        if p["trust"] == "drifting" and self.drift.ref_T is not None:
            if prior_epoch(p) != self.drift.epoch:
                return P.copy(), sp, sr
            return self.drift.predict(P, sp, sr, _tilt_sigma(p))
        return self.scaled(P, prior_epoch(p)), sp, sr

    def scaled(self, P: Array, epoch: int) -> Array:
        """A prior placed under the prior scale in force (map.md §1 "Prior scale"): its
        horizontal position scaled about the origin's prior centre, its prior of the origin's
        odometry epoch only; as sent otherwise."""
        s = self.pscale.in_force
        if s == 1.0 or self.origin_c is None or epoch != self.origin_epoch:
            return P.copy()
        out = P.copy()
        out[:2, 3] = self.origin_c[:2] + s * (P[:2, 3] - self.origin_c[:2])
        return out

    def lever(self, prior: dict[str, Any]) -> tuple[Array, float]:
        """A prior's lever and the scale it is placed with (map.md §1 "Prior scale",
        Re-placement): the offset the scale multiplies in its placement (a metric prior's
        horizontal offset from the origin's prior centre; a drifting prior's odometry offset
        from the drift estimate's reference, turned into the map frame) and that scale. A
        keyframe's prior (``Keyframe.prior``)."""
        P = np.asarray(prior["T"], np.float64)
        epoch = prior_epoch(prior)
        d = self.drift
        if prior["trust"] == "drifting" and d.ref_T is not None:
            if epoch != d.epoch:
                return np.zeros(3), 1.0
            assert d.ref_prior is not None
            D = np.linalg.inv(d.ref_prior) @ P
            return d.ref_T[:3, :3] @ D[:3, 3], d.odo_scale
        if self.origin_c is None or epoch != self.origin_epoch:
            return np.zeros(3), 1.0
        lv = P[:3, 3] - self.origin_c
        lv[2] = 0.0
        return lv, self.pscale.in_force

    def drift_moves(self, priors: list[dict[str, Any]]) -> tuple[list[tuple[float, float]],
                                                                  float]:
        """The drift estimate the job's frames were placed with (``placed_drift``, after any
        change the job accepted; before a job, the map's), at the job's ``drifting`` priors ``priors``:
        per prior, the distance and angle between it as sent and as placed (``Drift.predict``),
        and the estimate's odometry scale (1 for the identity): ``quality.drift_correction``
        (map.md §4, oms/2.5)."""
        est = self.placed_drift or self.drift
        out = []
        for p in priors:
            P = np.asarray(p["T_map_cam"], np.float64)
            sp, sr = _prior_sigmas(p)
            if est.ref_T is None:
                # the identity: placed as a metric prior, under the prior scale in force
                # (map.md §1 "Prior scale", oms/2.18)
                out.append(pose_residual(P, self.scaled(P, prior_epoch(p))))
                continue
            if prior_epoch(p) != est.epoch:
                # another odometry epoch's prior: placed as sent (``_predict``, oms/2.18)
                out.append((0.0, 0.0))
                continue
            out.append(pose_residual(P, est.predict(P, sp, sr, _tilt_sigma(p))[0]))
        return out, est.odo_scale if est.ref_T is not None else self.pscale.in_force

    def drift_rule(self) -> dict[str, Any]:
        """The one-view rule's report of the last job (map.md §1 "No correction from one view",
        oms/2.13): ``held`` and ``agreeing_frames`` of ``quality.drift_correction``."""
        return {"held": self._rule[0], "agreeing_frames": list(self._rule[1])}

    def estimate_prior_scale(self) -> bool:
        """The prior scale at a job's end (map.md §1 "Prior scale"): estimated on the map's
        depth-image baselines (``prior_scale_estimate``) and decided (``PriorScale.decide``);
        while one is in force the drift estimate's odometry scale is it. Returns whether the
        scale in force changed."""
        span = max(self.prior_span(), self.prior_span("drifting"))
        before, was = self.pscale.in_force, self.pscale.applied
        self.pscale = self.pscale.decide(prior_scale_estimate(self.bias, span))
        self.pscale.count = sum(e[0] >= SCALE_EVIDENCE_MIN_M for e in self.bias)
        if self.pscale.applied:
            self.drift.odo_scale = self.pscale.value
        elif was:  # no longer applied: the drift estimate's own evidence fit, else 1
            self.drift.odo_scale = self.drift.evidence_scale()
        return self.pscale.in_force != before

    def fixed_odo(self) -> float | None:
        """The drift estimate's odometry scale while a prior scale is in force, else None."""
        return self.pscale.value if self.pscale.applied else None

    def _candidates(self, f: FrameIn, T0: Array | None, descriptor: Any) -> list[Keyframe]:
        usable = [k for k in self.keyframes if k.reference()]
        if T0 is not None:
            scored = []
            for k in usable:
                d = float(np.linalg.norm(k.centre - T0[:3, 3]))
                a = math.degrees(math.acos(max(-1.0, min(1.0, float(k.T[:3, 2] @ T0[:3, 2])))))
                if d <= CANDIDATE_MAX_DIST_M and a <= CANDIDATE_MAX_ANGLE_DEG:
                    scored.append((d / CANDIDATE_DIST_UNIT_M + a / CANDIDATE_ANGLE_UNIT_DEG, k))
            scored.sort(key=lambda s: s[0])
            return [k for _, k in scored[:MAX_CANDIDATES]]
        if descriptor is not None:
            for k in usable:
                self._load_kf(k)
            with_desc = [k for k in usable if k.descriptor is not None]
            if with_desc:
                q = np.asarray(descriptor, np.float64).ravel()
                sims = [float(np.dot(q, np.asarray(k.descriptor, np.float64).ravel())
                              / (np.linalg.norm(q) * np.linalg.norm(k.descriptor) + 1e-12))
                        for k in with_desc]
                order = np.argsort(sims)[::-1][:MAX_CANDIDATES]
                return [with_desc[int(i)] for i in order]
        return usable[-RECENT_CANDIDATES:][::-1]

    def _correspondences(self, feats: Features, cands: list[Keyframe],
                         pred: tuple[Array, float, float] | None = None,
                         K: Intrinsics | None = None) -> _Corr:
        """Matches of the new frame's keypoints to the candidates', each lifted by its
        keyframe's depth: ratio-test matches, and with a predicted pose (``pred``) the matches
        guided by it (``guided_match``), within its sigmas' reach in pixels."""
        uv, X, d, which = [], [], [], []
        seen = np.zeros(len(feats.kps), bool)
        for j, k in enumerate(cands):
            self._load_kf(k)
            if k.feats is None or k.kdepth is None or len(k.kdepth) != len(k.feats.kps) \
                    or not len(k.feats.kps):
                continue  # a keyframe without features or keypoint depths: no reference
            ray = rays(k.K, k.feats.kps)
            # every keyframe's depth lifts its matches for the pose (oms/2.13), one the floor
            # check did not judge too, at the map's k: such a depth gives the pose no scale
            # evidence (``_lifted``, ``_register``), depth confirmation or content (P30d)
            z = k.kdepth.astype(np.float64) * self._depth_factor(k)
            R, c = k.T[:3, :3], k.centre
            Xk = c + (ray * z[:, None]) @ R.T
            dk = unit(ray @ R.T)
            ia, ib = match(feats.desc, k.feats.desc)
            if pred is not None and K is not None and len(ia) < GUIDED_ENOUGH:
                T0, sp0, sr0 = pred
                Kn = K
                kf_has = np.isfinite(Xk).all(axis=1)
                P = np.where(kf_has[:, None],
                             _project(T0[:3, :3], T0[:3, 3], np.where(kf_has[:, None], Xk, 0.0),
                                      Kn, False),
                             _project(T0[:3, :3], T0[:3, 3], dk, Kn, True))
                P[np.abs(P) >= BEHIND_PX / 2] = np.nan
                zc = np.where(kf_has, ((np.where(kf_has[:, None], Xk, 0.0) - T0[:3, 3])
                                       @ T0[:3, :3])[:, 2], np.inf)
                fpx = Kn.fx
                base = float(np.linalg.norm(c - T0[:3, 3]))
                rad = (K_SIGMA * fpx * (math.radians(sr0) + np.where(
                    np.isfinite(zc) & (zc > 0.05), sp0 / np.maximum(zc, 0.05),
                    base / (k.median_depth or 2.0))) + GUIDED_MIN_PX)
                ga, gb = guided_match(feats, k.feats, P, np.clip(rad, GUIDED_MIN_PX,
                                                                 GUIDED_MAX_PX))
                known = set(ia.tolist())
                extra = np.array([i not in known for i in ga.tolist()], bool)
                ia = np.concatenate([ia, ga[extra]]) if extra.size else ia
                ib = np.concatenate([ib, gb[extra]]) if extra.size else ib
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

    def _depth_factor(self, k: Keyframe, content: bool = False) -> float:
        """What a keyframe's stored depth is multiplied by now: the depth scale's change since
        it was fused (monocular keyframes only), for registration lifting, depth confirmation and
        scale evidence; for its ``content`` (cloud, grid evidence, objects), once it has its own
        scale (``Keyframe.own_factor``: the floor check's, map.md §2, or its measured one, §1),
        that scale's factor for good."""
        if content and k.own_factor is not None:
            return k.own_factor
        return self.scale.k / k.k_used if k.depth_kind == "mono" else 1.0

    @staticmethod
    def content_grid(k: Keyframe) -> NDArray[np.float32] | None:
        """A job keyframe's depth grid as its content takes it: its own depth scale when it has
        one (``Keyframe.own_factor``), else as fused."""
        if k.grid is None or k.own_factor is None:
            return k.grid
        return k.content_of(k.grid)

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
        points put the floor (map.md §2 "Texture-aliasing guards", oms/2.13): 1 for a depth image
        or a keyframe without its own scale, and for one judged only about its measured scale
        (``stereo_judged``, oms/2.14: it registers as an unjudged one, without a floor ratio)."""
        if k.depth_kind != "mono" or k.floor_factor is None or k.floor_factor <= 0 \
                or k.stereo_judged:
            # a keyframe judged about its measured scale (oms/2.14) registers as an unjudged
            # one: its floor-check scale is its content's only
            return 1.0
        return self._depth_factor(k) / k.floor_factor

    @staticmethod
    def _thr(K: Intrinsics) -> float:
        return REPROJ_PX * K.width / REF_WIDTH

    def _init(self, f: FrameIn, corr: _Corr, cands: list[Keyframe], T0: Array | None
              ) -> tuple[Array, Array, NDArray[np.bool_], bool] | None:
        """A first pose and its inliers: PnP (RANSAC) on the lifted points; failing that, a
        rotation-only fit (RANSAC) at the prior's centre when that is within
        ``ROTATION_FALLBACK_M`` or ``ROTATION_FALLBACK_REL`` of the median depth of a keyframe,
        or without a prior at the best-matched keyframe's centre (a camera turning in place).
        Returns (R, c, inliers, rotation_only)."""
        has = np.isfinite(corr.X).all(axis=1)
        if has.sum() >= MIN_INLIERS:
            got = pnp(corr.X[has], corr.uv[has], f.K, 2.0 * self._thr(f.K))
            if got is not None and got[2].sum() >= MIN_INLIERS:
                inl = np.zeros(len(corr.uv), bool)
                inl[np.nonzero(has)[0][got[2]]] = True
                return got[0], got[1], inl, False
        if T0 is not None:
            near = [float(np.linalg.norm(k.centre - T0[:3, 3])) for k in cands]
            j = int(np.argmin(near))
            if near[j] > max(ROTATION_FALLBACK_M,
                             ROTATION_FALLBACK_REL * (cands[j].median_depth or 2.0)):
                return None
            centre = T0[:3, 3]
        else:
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

    def kept_at(self, f: FrameIn, reason: str, n: int, scene_m: float | None = None,
                detail: str | None = None, pred: tuple[Array, float, float] | None = None
                ) -> Placement:
        """A frame with a prior kept at it (api.md §4 "Kept at prior"): at its prior as placed
        (``pred``, else its prediction: a metric prior as given, a drifting one through the
        drift estimate), with the prior's own sigmas (the trust defaults without; a drifting
        prior's grown by the drift estimate's uncertainty)."""
        assert f.prior is not None
        T0 = (pred or self._predict(f))[0]  # type: ignore[index]
        if reason in FAILED_CHECKS and detail not in (CONFLICT_DETAIL, LOOSE_DETAIL):
            # kept for a failed check: no detail but a conflict, or a loose image pose, which
            # it keeps whatever else it fails (api.md §4)
            detail = None
        if f.prior["trust"] == "metric":
            # the prior's own sigmas, as sent (api.md §4 "Kept at prior": no floor)
            gp, gr = prior_sigmas(f.prior)
            gt = sigmas.tilt_sigma(f.prior)
        else:
            gp, gr = _given_sigmas(f.prior)
            gt = _tilt_sigma(f.prior)
        # a drifting prior of another odometry epoch than the estimate's: as sent, with its own
        # sigmas (map.md §1 "Odometry epochs", oms/2.18)
        if f.prior["trust"] == "drifting" and prior_epoch(f.prior) == self.drift.epoch:
            _, gp, gr = self.drift.predict(np.asarray(f.prior["T_map_cam"], np.float64), gp, gr)
        # its pitch and roll by its tilt sigma (map.md §1): one rotation sigma over the axes
        return _kept(f, T0, gp, sigmas.axes_rms(gr, gt), reason, n, scene_m, detail)

    def candidates_for(self, f: FrameIn, descriptor: Any,
                       pred: tuple[Array, float, float] | None) -> list[Keyframe]:
        """The confirmed keyframes a frame is matched against (``place``): nearest its prior
        as placed, else by retrieval descriptor; without a prior, also those near the last
        confirmed keyframe."""
        cands = self._candidates(f, None if pred is None else pred[0], descriptor)
        if pred is None:
            # without a prior, a camera-only robot is near its last confirmed frame: the
            # keyframes near that pose join the candidates. Its
            # pose does not guide the matching: a guess that loose matches anything.
            last = self.confirmed()[-1]  # placed only once the map has a confirmed keyframe
            near = self._candidates(f, last.T, None)
            cands = cands + [k for k in near if all(k is not c for c in cands)]
            cands = cands[:MAX_CANDIDATES + RECENT_GUIDED]
        return cands

    def place(self, f: FrameIn, feats: Features, descriptor: Any,
              predicted: tuple[Array, float, float] | None = None,
              cands: list[Keyframe] | None = None) -> Placement:
        """Place one new frame (the map has its origin) against the confirmed keyframes
        ``cands`` (``candidates_for`` without); does not add it. ``predicted`` replaces the
        prior's prediction (a stored kept keyframe placed again: its pose as kept). Its scale
        evidence is left in ``Placement.evidence``, recorded only when the job keeps it."""
        pred = self._predict(f) if predicted is None else predicted
        if cands is None:
            cands = self.candidates_for(f, descriptor, pred)
        return self._place(f, feats, cands, pred)

    def _image_pose(self, f: FrameIn, feats: Features, corr: _Corr, cands: list[Keyframe],
                    T0: Array | None, sp0: float, sr0: float = 0.0, fallback: bool = True
                    ) -> tuple[tuple[Any, ...], _Corr, float | None] | None:
        """A frame's image-only pose on its correspondences ``corr`` (``place``): the first pose
        (``_init``) refined, the texture-aliasing guards of a points fit (map.md §2, oms/2.13:
        ``_depth_guard``, then the floor points: a fit with fewer than ``MIN_INLIERS`` off-floor
        inliers is fitted again on the off-floor correspondences alone, which hold no floor point;
        when that gives no pose, on the correspondences consistent with the prior as placed
        (``_prior_matches``, ``fallback``), where a floor fit stands only by confirming the prior:
        repeated texture elsewhere outvoting the frame's own surroundings), and
        the depth confirmation (``depth_confirms``). Returns the image pose (``(s, n, share,
        method, spi, sri, sub, refs)``), the correspondences it was fitted on and its inliers'
        floor share (None: no points fit, or no map floor); None: no image pose."""
        init = self._init(f, corr, cands, T0) if len(corr.uv) >= MIN_INLIERS else None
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
            if off < MIN_INLIERS and not self._confirms_prior(f, s, sub, refs, cands, T0, sp0):
                # floor points never move a pose alone (map.md §2, oms/2.13): the fit again
                # without them, their texture repeating across the floor; a floor fit within
                # the prior's own sigma only confirms it
                keep = ~self._on_floor(corr.X, corr.kf, refs)
                log.info("%s: %d of %d inliers off the floor: fitted again on the %d off-floor "
                         "correspondences", f.name, off, int(s.inliers.sum()), int(keep.sum()))
                alt = self._image_pose(f, feats, _sub_corr(corr, keep), cands, T0, sp0, sr0,
                                       False)
                if alt is None and fallback and T0 is not None:
                    near = self._prior_matches(f, corr, T0, sp0, sr0)
                    log.info("%s: no off-floor pose: fitted again on the %d correspondences "
                             "consistent with its prior", f.name, int(near.sum()))
                    alt = self._image_pose(f, feats, _sub_corr(corr, near), cands, T0, sp0,
                                           sr0, False)
                return alt
        n = int(s.inliers.sum())
        # a candidate pose the depth images do not confirm is no placement (map.md §2 step
        # 2): a lattice pose is never registered; a translational twin picked over it
        # replaces it (P28)
        gate = self.depth_confirms(f, s, sub[3][s.inliers], cands, corr, feats,
                                   None if T0 is None else (T0[:3, 3], sp0))
        if not gate:
            return None
        if gate[1] is not None:
            # a translational twin picked over it is a candidate only once it passes the guards
            # too (map.md §2, oms/2.13); it is not fitted again off the floor
            twin = self._guarded(f, gate[0], gate[1], refs, cands, (T0, sp0))
            if twin is None:
                return None
            s, sub, rot_only = twin, gate[1], False
            n = int(s.inliers.sum())
        else:
            s = gate[0]  # with its confirmation's agreeing count
        if _edge_inliers(sub[3][s.inliers]) < MIN_INLIERS:
            # an edge joins the frame and one reference with the registration minimum of
            # inliers (map.md §2 match graph, step 1): inliers spread thinner over several
            # references are none
            log.info("%s: %d inliers, fewer than %d with any one reference: no edge", f.name, n,
                     MIN_INLIERS)
            return None
        spi, sri = s.sigmas()
        spi = max(spi, MIN_SIGMA_POS_M)
        sri = max(sri, IMAGE_SIGMA_ROT_MIN_DEG)
        if rot_only:
            spi = sp0 if T0 is not None else UNANCHORED_SIGMA_POS_M
        share = None if rot_only else self._floor_count(s, sub, refs)[1]
        return ((s, n, n / len(corr.uv), "rotation" if rot_only else "pnp", spi, sri, sub,
                 refs), corr, share)

    def _guarded(self, f: FrameIn, s: Solve, sub: tuple[Array, Array, Array, NDArray[np.intp]],
                 refs: Refs, cands: list[Keyframe], pred: tuple[Array | None, float]
                 ) -> Solve | None:
        """A points fit through both texture-aliasing guards (map.md §2, oms/2.13): the depth
        guard (``_depth_guard``), then at least ``MIN_INLIERS`` off-floor inliers unless it lies
        within the prior's own sigma (``pred``: the prior as placed and its sigmas,
        ``_confirms_prior``); None when it fails either (no off-floor refit: the caller's)."""
        got = self._depth_guard(f, s, sub, refs)
        if got is None or (self._floor_count(got, sub, refs)[0] < MIN_INLIERS
                           and not self._confirms_prior(f, got, sub, refs, cands, *pred)):
            return None
        return got

    def _confirms_prior(self, f: FrameIn, s: Solve,
                        sub: tuple[Array, Array, Array, NDArray[np.intp]], refs: Refs,
                        cands: list[Keyframe], T0: Array | None, sp0: float) -> bool:
        """Whether a fit resting on floor points only confirms the prior (map.md §2, oms/2.13):
        its position lies within min(the prior's position sigma as placed ``sp0``, ``K_SIGMA`` ×
        its own calibrated image-only position sigma) of the prior as placed ``T0``. Such a fit
        agrees with where the prior puts the camera within the images' own noise; a repeating
        floor could equally match it a period away, so it may refine a pose, never relocate it.
        Its rotation is the conflict bound's to judge. False without a prior."""
        if T0 is None:
            return False
        assert f.prior is not None
        ci = sigmas.calibrated(*_real_sigmas(s, refs), self._on_sensor(cands, sub[3]),
                               f.prior["trust"])
        return float(np.linalg.norm(s.c - T0[:3, 3])) <= min(sp0, K_SIGMA * ci[0])

    def _prior_matches(self, f: FrameIn, corr: _Corr, T0: Array, sp0: float, sr0: float
                       ) -> NDArray[np.bool_]:
        """The lifted correspondences that reproject at the prior as placed (``T0``, sigmas
        ``sp0``, ``sr0``) within ``K_SIGMA`` of its sigmas' reach (as the guided matching)."""
        has = np.isfinite(corr.X).all(axis=1)
        Xh = np.where(has[:, None], corr.X, 0.0)
        z = ((Xh - T0[:3, 3]) @ T0[:3, :3])[:, 2]
        P = _project(T0[:3, :3], T0[:3, 3], Xh, f.K, False)
        reach = K_SIGMA * f.K.fx * (math.radians(sr0) + sp0 / np.maximum(z, MIN_DEPTH_M)) \
            + 2.0 * self._thr(f.K)
        out: NDArray[np.bool_] = has & (z > MIN_DEPTH_M) & (
            np.linalg.norm(P - corr.uv, axis=1) <= reach)
        return out

    def _near_fit(self, f: FrameIn, corr: _Corr, sel: NDArray[np.bool_], refs: Refs, T0: Array
                  ) -> tuple[Solve, tuple[Array, Array, Array, NDArray[np.intp]]] | None:
        """``_near_prior``'s fit on the correspondences ``sel``, from the prior as placed ``T0``,
        through the depth guard (map.md §2, oms/2.13); None when the guard leaves no fit."""
        sub = (corr.uv[sel], corr.X[sel], corr.d[sel], corr.kf[sel])
        s, _ = refine_pose(T0[:3, :3].copy(), T0[:3, 3].copy(), *sub, refs, f.K)
        got = self._depth_guard(f, s, sub, refs)
        return None if got is None else (got, sub)

    def _rival_fit(self, f: FrameIn, corr: _Corr, s: Solve) -> bool:
        """Whether a points fit ``s`` meets a rival among its correspondences ``corr`` (map.md §1
        "No correction from one view", oms/2.13): the lifted matches it leaves unexplained hold
        a second PnP fit with at least ``SUPPORT_MIN`` of its inliers (and ``MIN_INLIERS``)
        farther than ``RIVAL_POS_M`` or ``RIVAL_ROT_DEG`` from it, as locate's ambiguity."""
        has = np.isfinite(corr.X).all(axis=1)
        Xh = np.where(has[:, None], corr.X, 0.0)
        err = np.linalg.norm(_project(s.R, s.c, Xh, f.K, False) - corr.uv, axis=1)
        rest = has & (err > 2.0 * self._thr(f.K))
        need = max(MIN_INLIERS, SUPPORT_MIN * int(s.inliers.sum()))
        if rest.sum() < need:
            return False
        got = pnp(corr.X[rest], corr.uv[rest], f.K, 2.0 * self._thr(f.K))
        if got is None or got[2].sum() < need:
            return False
        dp, dr = pose_residual(pose(got[0], got[1]), s.T)
        return dp > RIVAL_POS_M or dr > RIVAL_ROT_DEG

    def _floor(self) -> tuple[float, float] | None:
        """The running job's map floor and its sigma (``begin_job``: ``map_floor``), which
        defines its floor points (map.md §2, oms/2.13); None without a map floor."""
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

    def _floor_count(self, s: Solve, sub: tuple[Array, Array, Array, NDArray[np.intp]],
                     refs: Refs) -> tuple[int, float | None]:
        """A points fit's off-floor inliers (map.md §2, oms/2.13) and its inliers' floor share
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
        """A frame's own depth for the depth-consistency guard (map.md §2, oms/2.13): its depth
        grid in metres at the map's scale, the grid's intrinsics and its depth kind: a stored
        keyframe placed again, its stored depth (``FrameIn.own_depth``); else its depth image;
        else its monocular depth at the map's scale k. None without any."""
        if f.own_depth is not None:
            return f.own_depth
        own = depth_image(f)
        if own is not None:
            return own, f.K, "sensor"
        if f.mono is None:
            return None
        d, Kg, _, _ = f.mono()
        return (d * self.scale.k).astype(np.float32), Kg, "mono"

    def _depth_guard(self, f: FrameIn, s: Solve, sub: tuple[Array, Array, Array, NDArray[np.intp]],
                     refs: Refs) -> Solve | None:
        """The depth-consistency guard of a points fit ``s`` on ``sub`` (map.md §2, oms/2.13,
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

    def _place(self, f: FrameIn, feats: Features, cands: list[Keyframe],
               pred: tuple[Array, float, float] | None) -> Placement:
        """``place``'s placement against ``cands``, from the prediction ``pred``, with the
        frame's body link (``_linked``, ``_finish_link``; oms/2.15)."""
        ln = self._linked(f, feats)
        pl = self._place_images(f, feats, cands, pred, ln)
        return pl if ln is None else self._finish_link(pl, ln)

    def _place_images(self, f: FrameIn, feats: Features, cands: list[Keyframe],
                      pred: tuple[Array, float, float] | None, ln: _Link | None) -> Placement:
        """``_place`` on the images: a linked edge (``ln.pose``) places the frame unless its
        points fit agrees with the linked pose (map.md §2 step 2): a points fit beyond that
        bound, or a rotation-only fit, is no placement."""
        T0, sp0, sr0 = (None, 0.0, 0.0) if pred is None else pred
        # an unplaced frame is no_overlap: in updates few_features is only the checks' verdict
        # (api.md §4, held in ``FrameIn.unconfirmed``)
        reason = "no_overlap"
        corr = self._correspondences(feats, cands, pred, f.K) if cands and len(feats.kps) \
            else None
        img = None
        floor_share: float | None = None
        rival = False
        if corr is not None:
            got = self._image_pose(f, feats, corr, cands, T0, sp0, sr0)
            if got is not None:
                img, corr, floor_share = got
                rival = img[3] == "pnp" and self._rival_fit(f, corr, img[0])
        if ln is not None and ln.pose is not None and (
                img is None or img[3] != "pnp" or self._link_conflict(img, ln)):
            if img is not None:
                log.info("%s: its %s fit is no placement beside its linked pose", f.name, img[3])
            return self._place_linked(f, ln, pred)
        held = ln is not None and ln.pose is not None  # its points fit within the bound
        if T0 is None:
            # without a prior, the images alone must carry it: more inliers, a fair share;
            # beside a held link the linked edge confirmed it (oms/2.15)
            if img is None or (not held and (img[1] < NO_PRIOR_MIN_INLIERS
                                             or img[2] < NO_PRIOR_MIN_RATIO)):
                # its inliers are its image fit's, too few to carry it (api.md §4)
                return Placement(f.name, "rejected", reason, inliers=0 if img is None else img[1],
                                 inlier_floor_share=floor_share)
            s, n, _, method, spi, sri, sub, refs = img
            rp, rr = sigmas.calibrated(*_real_sigmas(s, refs), self._on_sensor(cands, sub[3]),
                                       None)
            if method == "rotation":
                rp = max(rp, UNANCHORED_SIGMA_POS_M)
            # its committed pose is its image-only one (displacement 0) with the sent height's
            # z measurement (map.md §2) until a standpoint turns it (``standpoint``); its
            # displacement counts the rotation only when that pose is unconstrained in
            # translation (map.md §1)
            T, fsp, fsr, ht = self.with_height(f, s.T, s.cov, rp, rr)
            return self._composed(Placement(f.name, "registered", None, T, round(fsp, 4), round(fsr, 3), n,
                             method, lifted=_lifted(corr, cands),  # type: ignore[arg-type]
                             align_T=s.T,
                             map_residual=_displacement(T, s.T, method == "rotation"),
                             image_sigmas=(rp, rr) if ht else None, height_term=ht,
                             refs=_ref_ids(cands, sub[3][s.inliers]),
                             inlier_share=ref_share(*_on_refs(sub, s.inliers, cands)),
                             unconstrained=method != "rotation" and self._unconstrained(
                                 f, feats, s, sub[3], cands), inlier_floor_share=floor_share,
                             rival=rival), cands, sub[3][s.inliers])
        assert f.prior is not None
        # the prior as placed, which its residuals are against for every status (api.md §4)
        ref = T0

        if f.unconfirmed is not None:
            # its image failed a check: the prior holds it, and depth agreement alone never
            # confirms it (api.md §4); an image pose conflicting with the prior shows in its
            # detail and withholds all its content (P30c)
            # (P30c); a loose image pose shows as such whatever else it fails. Its inliers and
            # its floor share are its image pose's (api.md §4)
            if img is None:
                return self.kept_at(f, f.unconfirmed, 0, pred=pred)
            tested = self._image_conflict(f, img, cands, T0, sp0, sr0)
            kept = self.kept_at(f, f.unconfirmed, img[1], pred=pred,
                                detail=LOOSE_DETAIL if tested is None
                                else CONFLICT_DETAIL if tested[3] else None)
            kept.inlier_floor_share = floor_share
            return kept
        if img is None:
            # no edge (map.md §2 match graph): the images give no pose
            return self.kept_at(f, reason, 0, detail="no_image_pose", pred=pred)
        s, n, _, method, spi, sri, sub, refs = img
        rot_only = method == "rotation"
        tested = self._image_conflict(f, img, cands, T0, sp0, sr0)
        if held and (tested is None or (tested[3] and not measurable_pose(
                *_on_refs(sub, s.inliers, cands)))):
            # loose or an unsupported conflict beside a held link: the linked pose decides
            assert ln is not None
            return self._place_linked(f, ln, pred)
        if tested is None:
            kept = self.kept_at(f, reason, n, detail="loose_image_pose", pred=pred)
            kept.inlier_floor_share, kept.rival = floor_share, rival
            return kept
        dp, dr, ci, conflict = tested
        share = ref_share(*_on_refs(sub, s.inliers, cands))
        measurable = measurable_pose(*_on_refs(sub, s.inliers, cands))
        if conflict:
            # beyond the combined bound (api.md §4, P16): the images confirm the conflict only
            # when its image-only pose meets the measurable-pair threshold, and no supported
            # hypothesis lies near the prior; else it is kept, its image-only pose (which may
            # still support a drift estimate: ``_can_support``) with it
            if not measurable:
                kept = self.kept_at(f, "no_overlap", n, detail="conflict_unsupported",
                                    pred=pred)
                kept.align_T, kept.image_sigmas, kept.inlier_share = s.T, ci, share
                kept.kept_image_method = method
                kept.inlier_floor_share, kept.rival = floor_share, rival
                self._measured_on(kept, cands, sub[3][s.inliers])
                return kept
            assert corr is not None
            hyp = None if rot_only else self._near_prior(f, corr, cands, T0, sp0, sr0, n)
            if hyp is None:
                pl = Placement(f.name, "rejected", "prior_conflict", None, None, None, n,
                               method, (dp, dr), align_T=s.T, image_sigmas=ci, has_prior=True,
                               prior_ref=ref, inlier_share=share, measurable=True,
                               inlier_floor_share=floor_share, rival=rival)
                self._measured_on(pl, cands, sub[3][s.inliers])
                return pl
            s, n, sub, refs = hyp
            floor_share = self._floor_count(s, sub, refs)[1]
            rival = True  # a hypothesis near the prior: a stronger one lay elsewhere
            spi, sri = s.sigmas()
            spi, sri = max(spi, MIN_SIGMA_POS_M), max(sri, IMAGE_SIGMA_ROT_MIN_DEG)
        assert corr is not None
        pl = self._register(f, s, n, method, spi, sri, sub, refs, corr, cands,
                            (T0, sp0, sr0), ref)
        # (a frame with a prior: its displacement is against the prior, never unconstrained)
        pl.inlier_share = ref_share(*_on_refs(sub, s.inliers, cands))
        pl.measurable = measurable_pose(*_on_refs(sub, s.inliers, cands))
        pl.refs = _ref_ids(cands, sub[3][s.inliers])
        pl.inlier_floor_share, pl.rival = floor_share, rival
        return self._composed(pl, cands, sub[3][s.inliers])

    def _composed(self, pl: Placement, cands: list[Keyframe], ref_of: NDArray[np.intp]
                  ) -> Placement:
        """A registered image pose with its references' own sigmas composed in (map.md §2
        "Reference sigma", oms/2.18): hypot(its sigma, (1 − the prior's share) × the root of its
        references' inlier-weighted mean variance), position and rotation; its own kept
        (``Placement.own_sigmas``). A pose whose references all lie in a seeded component is
        left to the seed floor (``_seed_floor``). Its main reference is set."""
        refs = self._measured_on(pl, cands, ref_of)
        pl.main_ref = max(refs, key=lambda r: r[1])[0].id
        if all(k.seed is not None and k.seed_sigma is not None for k, _ in refs):
            return pl
        return _with_refs(pl, math.sqrt(sum(w * k.sigma_pos_m ** 2 for k, w in refs)),
                          math.sqrt(sum(w * k.sigma_rot_deg ** 2 for k, w in refs)))

    def _measured_on(self, pl: Placement, cands: list[Keyframe], ref_of: NDArray[np.intp]
                     ) -> list[tuple[Keyframe, float]]:
        """Records on a placement with an image pose, whatever its status, how well the map holds
        that pose's references and whose error they share (``Placement.ref_sigmas``,
        ``ref_group``; map.md §1 "Closing a job"); its own sigmas stay. Returns the references,
        each with its share of the inliers (``ref_of``: each inlier's candidate)."""
        n = np.bincount(ref_of, minlength=len(cands)).astype(np.float64)
        refs = [(k, float(w)) for k, w in zip(cands, n / n.sum(), strict=True) if w > 0]
        main = max(refs, key=lambda r: r[1])[0]
        pl.ref_group = main.seed or main.id
        pl.ref_sigmas = (math.sqrt(sum(w * k.sigma_pos_m ** 2 for k, w in refs)),
                         math.sqrt(sum(w * self._yaw_sigma(k) ** 2 for k, w in refs)))
        return refs

    def _yaw_sigma(self, k: Keyframe) -> float:
        """A keyframe's yaw sigma in the map (deg). Its committed one is the RMS over the axes
        (``sigmas.axes_rms``): in a component seeded at a prior with a tilt sigma, the seed's
        share is the yaw sigma that RMS came from. The first tilt sigma of the component stands
        in for that of a seed dropped as a duplicate."""
        if k.seed is None or k.seed_sigma is None:
            return k.sigma_rot_deg
        seed = self.keyframe(k.seed)
        group = [m for m in self.keyframes if m.seed == k.seed] if seed is None else [seed]
        tilt = next((t for m in group for t in [_tilt_sigma(m.prior)] if t is not None), None)
        if tilt is None:
            return k.sigma_rot_deg
        rms = k.seed_sigma[1] ** 2
        return math.sqrt(max(rms, 3.0 * rms - 2.0 * tilt ** 2)
                         + max(0.0, k.sigma_rot_deg ** 2 - rms))

    def composed_with_refs(self, pl: Placement) -> Placement:
        """A MapAnything placement with its references' own sigmas composed in (map.md §2
        "Reference sigma", oms/2.18), as ``_composed`` does for a points fit: its references
        are its call's anchors (``Placement.refs``), which weigh alike (MapAnything gives no
        feature inliers to weigh them by). Unchanged without a known reference, or when they
        all lie in a seeded component (left to the seed floor, ``_seed_floor``)."""
        ks = [k for r in pl.refs for k in [self.keyframe(r)] if k is not None]
        if all(k.seed is not None and k.seed_sigma is not None for k in ks):
            return pl  # also without a known reference
        vp = float(np.mean([k.sigma_pos_m ** 2 for k in ks]))
        vr = float(np.mean([k.sigma_rot_deg ** 2 for k in ks]))
        return _with_refs(pl, math.sqrt(vp), math.sqrt(vr))

    def _image_conflict(self, f: FrameIn, img: Any, cands: list[Keyframe], T0: Array,
                        sp0: float, sr0: float
                        ) -> tuple[float, float, tuple[float, float], bool] | None:
        """A frame's image-only pose (``img``, ``place``'s) against its prior as placed
        (``T0``, sigmas ``sp0``, ``sr0``; api.md §4 "Choosing a status"): None when the pose is
        too loose to confirm it (``loose_image_pose``: rotation sigma above
        ``CONFIRM_SIGMA_ROT_DEG``, or position sigma above max(``CONFIRM_SIGMA_POS_M``, 2 x the
        prior's)); else its residual (m, deg), its calibrated image-only sigmas (σ_hypothesis;
        a rotation-only pose takes the standpoint's position sigma: its centre is the prior's)
        and whether it lies beyond the combined conflict bound. A rotation-only pose more than
        ``ROTATION_PRIOR_K`` x a metric prior's rotation sigma from it whose depth confirmation
        agreed on fewer than ``ROTATION_CONFIRM_MIN`` points (one way) is too loose as well
        (map.md §2, oms/2.19): a thin overlap does not outweigh a metric heading."""
        assert f.prior is not None
        s, _, _, method, spi, sri, sub, refs = img
        rot_only = method == "rotation"
        if sri > CONFIRM_SIGMA_ROT_DEG or (not rot_only and spi > max(CONFIRM_SIGMA_POS_M,
                                                                       2.0 * sp0)):
            return None
        dp, dr = pose_residual(s.T, T0)
        if (rot_only and f.prior["trust"] == "metric" and s.confirmed is not None
                and s.confirmed < ROTATION_CONFIRM_MIN
                and _beyond_rotation(s.R, T0[:3, :3], ROTATION_PRIOR_K, sr0,
                                     _tilt_sigma(f.prior))):
            log.info("%s: its rotation-only pose lies %.1f deg from its metric prior on %d "
                     "agreeing depth points: too loose to confirm it", f.name, dr, s.confirmed)
            return None
        ci = sigmas.calibrated(*_real_sigmas(s, refs), self._on_sensor(cands, sub[3]),
                               f.prior["trust"])
        if rot_only:
            ci = (spi, ci[1])
        conflict = sigmas.conflicts(dp, dr, (sp0, sr0), ci, position=not rot_only,
                                    tilt=sigmas.tilt_of(s.R, T0[:3, :3], _tilt_sigma(f.prior)))
        return dp, dr, ci, conflict

    # -- body links (oms/2.15: map.md §1 "Body links", §2 "Match graph", linked edge) ---------

    def set_bodies(self, frames: list[FrameIn]) -> None:
        """The job's body records by frame name: the stored keyframes' (any status), then the
        job's frames' (map.md §1 "Body links", paths)."""
        self._bodies = {k.name: bl.Body.from_json(k.body) for k in self.keyframes
                        if k.body is not None}
        self._bodies.update(self.job_bodies)
        self._bodies.update({f.name: f.body for f in frames if f.body is not None})

    def _named(self, name: str) -> Keyframe | None:
        """The keyframe of a frame name (the latest), None without one."""
        got = [k for k in self.keyframes if k.name == name]
        return got[-1] if got else None

    def _link_key(self, f: FrameIn) -> tuple[Any, ...]:
        """What a frame's linked edge reads of its ``from`` frame (``_rounds``,
        ``_place_cached``): its keyframe's identity, pose and sigmas once it is confirmed."""
        if f.body is None or f.body.motion is None:
            return ()
        k = self._named(f.body.motion.source_name)
        if k is None or not k.reference():
            return ()
        return k.id, k.T.tobytes(), k.sigma_pos_m, k.sigma_rot_deg

    def link_report(self, b: bl.Body | None
                    ) -> tuple[dict[str, Any] | None, bl.CameraLink | None, Keyframe | None]:
        """A frame's body link before any matching (api.md §4 ``body_link``): its report (its
        reason ``no_match`` until a linked edge holds), the link's camera relative pose (both
        mounts fresh, ``from`` known) and the ``from`` frame's keyframe when it is confirmed;
        (None, None, None) without ``body.motion``."""
        if b is None or b.motion is None:
            return None, None, None
        frm = b.motion.source_name
        row: dict[str, Any] = {"from": frm, "state": "unused", "reason": None,
                               "baseline_m": None, "sigma_m": None, "rotation_deg": None,
                               "rotation_residual_deg": None}
        fb, k = self._bodies.get(frm), self._named(frm)
        if fb is None or fb.mount is None:
            row["reason"] = "from_unknown" if fb is None and k is None else "from_no_mount"
            return row, None, None
        if b.mount is None or not b.mount.fresh:
            row["reason"] = "stale_mount"
            return row, None, None
        if not fb.mount.fresh:
            row["reason"] = "from_stale_mount"
            return row, None, None
        if "none" in (b.motion.yaw_source, b.motion.translation_source) and not fb.standing:
            row["reason"] = "from_moving"  # a body that did not move: both frames standing
            return row, None, None
        link = bl.camera_link(fb.mount, b.mount, bl.compose([bl.Step(b.motion, False)]))
        row.update(baseline_m=round(link.baseline_m, 5), sigma_m=round(link.sigma_t, 5),
                   rotation_deg=round(link.rotation_deg, 3))
        if k is None or not k.reference():
            # never chained from a kept frame, nor a suspect one (oms/2.16)
            row["reason"] = "from_unconfirmed"
            return row, link, None
        row["reason"] = "no_match"
        return row, link, k

    def _linked(self, f: FrameIn, feats: Features) -> _Link | None:
        """A frame's linked edge (map.md §2 "Match graph", step 1): its relative pose to its
        confirmed ``from`` frame refined on their matches with the link as the prior, its
        length kept (``mapping.motion.pair``, frame analysis' refinement), holding with at least
        ``MIN_INLIERS`` inliers and a refined rotation within ``K_SIGMA`` × hypot(the link's
        rotation sigma, the refinement's) of the link's (else ``inconsistent``); the linked pose
        is the ``from`` keyframe's pose composed with it. Without matches, the link alone (its
        raw pose: a kept frame's pose, decision of oms/2.15). None without ``body.motion``."""
        from oh_my_slam.mapping import motion

        row, link, k = self.link_report(f.body)
        if row is None:
            return None
        out = _Link(row)
        if link is None or k is None:
            return out
        out.raw = (k.T @ link.T, math.hypot(k.sigma_pos_m, link.sigma_t),
                   math.hypot(k.sigma_rot_deg, link.sigma_rot_deg))
        self._load_kf(k)
        if k.feats is None or not len(feats.kps) or not len(k.feats.kps):
            return out
        p = motion.pair(0, k.feats, feats, f.K,
                        motion.Other(np.zeros((0, 0, 3), np.uint8), None, link.T, link.sigma_t,
                                     link.sigma_rot_deg))
        if p.T_refined is None or p.inliers < MIN_INLIERS:
            return out
        res = rot_deg(p.T_refined[:3, :3] @ link.T[:3, :3].T)
        post = p.sigma_rot_deg_post or 0.0
        row["rotation_residual_deg"] = round(res, 3)
        if res > K_SIGMA * math.hypot(link.sigma_rot_deg, post):
            row["reason"], out.inconsistent = "inconsistent", True
            log.info("%s: body link from %s inconsistent with the images (%.2f deg)", f.name,
                     k.name, res)
            return out
        row["state"], row["reason"] = "used", None
        # its sigmas are relative to its partner, as an image pose's are to its references:
        # the link's and the refinement's, floored as an image pose's
        out.pose = (k.T @ p.T_refined, max(link.sigma_t, MIN_SIGMA_POS_M),
                    max(post, IMAGE_SIGMA_ROT_MIN_DEG))
        uv = (p.ra @ k.K.K().T)[:, :2]
        out.n, out.ref, out.partner = p.inliers, k.id, (k.sigma_pos_m, k.sigma_rot_deg)
        out.measurable = p.inliers >= MEASURABLE_INLIERS \
            and cell_share(uv, k.K) >= MEASURABLE_OVERLAP
        return out

    @staticmethod
    def _link_conflict(img: Any, ln: _Link) -> bool:
        """Whether a points fit (``img``) lies beyond the conflict bound of the linked pose
        (map.md §2 step 2: it is then no placement)."""
        assert ln.pose is not None
        T, sp, sr = ln.pose
        dp, dr = pose_residual(img[0].T, T)
        return sigmas.conflicts(dp, dr, (sp, sr), (img[4], img[5]))

    def _place_linked(self, f: FrameIn, ln: _Link, pred: tuple[Array, float, float] | None
                      ) -> Placement:
        """A frame placed by its linked edge (map.md §2 step 2, a linked pose): without a prior
        registered there (with its sent height); with one, through the prior checks with the
        linked pose as its hypothesis (loose, conflicting: kept or rejected as an image pose
        would be), else fused with the prior and the height as ``_register`` fuses an image
        pose. Never an image-only pose for the drift estimate (method ``linked``)."""
        assert ln.pose is not None and ln.ref is not None
        T_L, spL, srL = ln.pose
        refs = (ln.ref,)
        if pred is None:
            # its partner's sigma composed in (``_Link.absolute``), unless the partner lies in a
            # seeded component, whose seed floor it takes instead (``_seed_floor``, map.md §2)
            got = ln.pose if self._seeded(ln.ref) else ln.absolute()
            assert got is not None
            T, fsp, fsr, ht = self.with_height(f, T_L, np.zeros((6, 6)), got[1], got[2])
            return Placement(f.name, "registered", None, T, round(fsp, 4), round(fsr, 3), ln.n,
                             "linked", align_T=T_L, map_residual=_displacement(T, T_L, False),
                             image_sigmas=(spL, srL) if ht else None, height_term=ht, refs=refs,
                             measurable=ln.measurable, main_ref=ln.ref)
        assert f.prior is not None
        T0, sp0, sr0 = pred
        dp, dr = pose_residual(T_L, T0)
        st0 = _tilt_sigma(f.prior)
        conflict = sigmas.conflicts(dp, dr, (sp0, sr0), (spL, srL),
                                    tilt=sigmas.tilt_of(T_L[:3, :3], T0[:3, :3], st0))
        loose = srL > CONFIRM_SIGMA_ROT_DEG or spL > max(CONFIRM_SIGMA_POS_M, 2.0 * sp0)
        if f.unconfirmed is not None:
            # a failed check keeps its reason; a loose linked pose shows as such whatever else
            # it fails, else a conflict (api.md §4)
            return self.kept_at(f, f.unconfirmed, 0, pred=pred,
                                detail=LOOSE_DETAIL if loose
                                else CONFLICT_DETAIL if conflict else None)
        ref = T0
        if loose:
            return self.kept_at(f, "no_overlap", ln.n, detail=LOOSE_DETAIL, pred=pred)
        if conflict:
            if not ln.measurable:
                kept = self.kept_at(f, "no_overlap", ln.n, detail=CONFLICT_DETAIL, pred=pred)
                kept.align_T, kept.image_sigmas = T_L, (spL, srL)
                kept.kept_image_method = "linked"
                return kept
            return Placement(f.name, "rejected", "prior_conflict", None, None, None, ln.n,
                             "linked", (dp, dr), align_T=T_L, image_sigmas=(spL, srL),
                             has_prior=True, prior_ref=ref, measurable=True, refs=refs)
        metric = f.prior["trust"] == "metric"
        gp, gr = _given_sigmas(f.prior) if metric else (sp0, sr0)
        gt = None if st0 is None else max(st0, REPORT_MIN_SIGMA_ROT_DEG)
        C = _scaled_cov(np.zeros((6, 6)), spL, srL, True)
        R_L, c_L = T_L[:3, :3], T_L[:3, 3]
        ms = [Measure(np.zeros(6), np.linalg.pinv(C), C),
              prior_measure(R_L, c_L, T0, sp0, sr0, st0, (gp, gr, gt))]
        hz = self._height_z(f)
        if hz is not None:
            ms.append(height_measure(c_L, *hz))
        T, fsp, fsr = fuse_measures(R_L, c_L, ms)
        pl = Placement(f.name, "registered", None, T,
                       round(max(fsp, REPORT_MIN_SIGMA_POS_M), 4),
                       round(max(fsr, REPORT_MIN_SIGMA_ROT_DEG), 3), ln.n, "linked",
                       pose_residual(T, ref), align_T=T_L,
                       map_residual=_displacement(T, T_L, False), prior_ref=ref,
                       image_sigmas=(spL, srL), has_prior=True, height_term=hz is not None,
                       refs=refs, measurable=ln.measurable,
                       prior_share=(prior_share(sp0, spL), prior_share(sr0, srL)),
                       main_ref=ln.ref)
        # the link's sigmas are relative to its partner: its own sigma composed in, as an image
        # pose's references' are (map.md §2 "Reference sigma"), unless the partner lies in a
        # seeded component, whose seed floor it takes instead (``_seed_floor``)
        if self._seeded(ln.ref):
            return pl
        return _with_refs(pl, *ln.partner)

    def _seeded(self, kid: str) -> bool:
        """Whether keyframe ``kid`` lies in a seeded component (its sigma floor, ``_seed_floor``)."""
        k = self.keyframe(kid)
        return k is not None and k.seed is not None and k.seed_sigma is not None

    @staticmethod
    def _finish_link(pl: Placement, ln: _Link) -> Placement:
        """A placement with its link's report; a frame kept at its prior with a usable link to a
        confirmed frame (not ``inconsistent``) is kept at the linked pose instead, with its
        composed sigmas (oms/2.15; residual 0 against it)."""
        row = dict(ln.row)
        got = ln.absolute()
        if pl.status == "kept_at_prior" and not ln.inconsistent and got is not None:
            T, sp, sr = got
            pl.T, pl.sigma_pos_m, pl.sigma_rot_deg = T.copy(), round(sp, 4), round(sr, 3)
            pl.prior_residual = (0.0, 0.0)
            pl.prior_share, pl.main_ref, pl.prior_ref = (0.0, 0.0), ln.ref, T.copy()
            row["state"], row["reason"] = "used", None
        pl.link = row
        return pl

    def with_height(self, f: FrameIn, T: Array, cov: Array, sp: float, sr: float
                    ) -> tuple[Array, float, float, bool]:
        """A frame's image pose ``T`` (covariance ``cov``, the shape its calibrated sigmas
        ``sp``, ``sr`` scale; isotropic where it is none) with the sent camera height as a z
        measurement (map.md §2, oms/2.4: ``_height_z``): the pose, its sigmas and whether the
        height was used (unchanged without one)."""
        hz = self._height_z(f)
        if hz is None:
            return T, sp, sr, False
        R, c = T[:3, :3], T[:3, 3]
        C = _scaled_cov(cov, sp, sr, True)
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

    def _near_prior(self, f: FrameIn, corr: _Corr, cands: list[Keyframe], T0: Array,
                    sp0: float, sr0: float, best: int
                    ) -> tuple[Solve, int, tuple[Array, Array, Array, NDArray[np.intp]], Refs] | None:
        """An image hypothesis near the prior (api.md §4 "Choosing a status"): the lifted
        matches that reproject at the prior within ``K_SIGMA`` of its sigmas' reach (as the
        guided matching), refined on their own; it counts when its inliers are at least
        ``SUPPORT_MIN`` of the best hypothesis's ``best`` (and ``MIN_INLIERS``) and its pose
        lies within the combined conflict bound (``sigmas.conflicts``, its own calibrated
        sigmas). None otherwise."""
        near = self._prior_matches(f, corr, T0, sp0, sr0)
        need = max(MIN_INLIERS, SUPPORT_MIN * best)
        if near.sum() < need:
            return None
        refs = self._refs(cands)
        # the texture-aliasing guards of any points fit (map.md §2, oms/2.13): fewer than
        # MIN_INLIERS off-floor inliers is fitted again without the floor points, as ``_image_pose``
        got = self._near_fit(f, corr, near, refs, T0)
        if got is not None and self._floor_count(got[0], got[1], refs)[0] < MIN_INLIERS \
                and not self._confirms_prior(f, got[0], got[1], refs, cands, T0, sp0):
            near = near & ~self._on_floor(corr.X, corr.kf, refs)
            got = self._near_fit(f, corr, near, refs, T0) if near.sum() >= need else None
        if got is None:
            return None
        s, sub = got
        n = int(s.inliers.sum())
        dp, dr = pose_residual(s.T, T0)
        trust = None if f.prior is None else f.prior["trust"]
        ci = sigmas.calibrated(*_real_sigmas(s, refs), self._on_sensor(cands, sub[3]), trust)
        if n < need or sigmas.conflicts(dp, dr, (sp0, sr0), ci,
                                        tilt=sigmas.tilt_of(s.R, T0[:3, :3],
                                                            _tilt_sigma(f.prior))):
            return None
        # (the prior decides translational twins first: one it cannot separate the parallax may)
        gate = self.depth_confirms(f, s, sub[3][s.inliers], cands, corr, None, (T0[:3, 3], sp0))
        if not gate:
            return None
        if gate[1] is not None:
            twin = self._guarded(f, gate[0], gate[1], refs, cands, (T0, sp0))  # guarded too
            if twin is None:
                return None
            s, sub = twin, gate[1]
            n = int(s.inliers.sum())
        return s, n, sub, refs

    def depth_confirms(self, f: FrameIn, s: Solve, ref_of: NDArray[np.intp],
                       cands: list[Keyframe], corr: _Corr | None = None,
                       feats: Features | None = None, prior: tuple[Array, float] | None = None
                       ) -> tuple[Solve, _Sub | None] | None:
        """The registration gate (map.md §1 "Measurable pair", §2 step 2, ``depth_check``) of a
        candidate pose ``s`` of a frame: the depth confirmation against the reference carrying a
        depth image that holds most of its inliers (``ref_of``, at least ``MIN_INLIERS``; ties
        to the lowest keyframe id), logged (L4: its agreement both ways and its distance to the
        reference). A reference against which another candidate pose of the frame at least
        ``SYMMETRIC_MIN_DEG`` away passes it too (``_ambiguous``, from the frame's
        correspondences ``corr``: map.md §1 "Symmetric scenes") places it in neither pose: the
        next such reference must confirm it, and with none left the pose is no placement.
        Another one sharing its rotation but ``TWIN_MIN_M`` or more away (translational twins,
        P28) is separated first by the frame's prior (``prior``: its centre and position sigma)
        and else by the parallax (``_twin``, with the frame's ``feats``); only when nothing
        separates them does that reference place it in neither. A pose a reference rejects is no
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
            s = dataclasses.replace(s, confirmed=min(ab.agree, ba.agree))
            if corr is None:
                return s, None
            # (only a pose the depth confirms asks whether another one would pass too)
            twin: list[Solve] = []
            turned: list[Solve] = []
            alt = self._ambiguous(f, T, own, corr, cands, i, ref, twin, turned)
            if alt is not None:
                # a symmetric scene (map.md §1, §2 step 2, P30): the prior, else the parallax
                # when plausible, picks one; otherwise that reference places it in neither
                got = self._separated(f, s, turned, own, i, ref, corr, cands, feats, prior,
                                      rotated=True) if turned else None
                if got is None:
                    log.info("%s: against %s, candidate poses %.1f deg apart both pass the "
                             "depth confirmation (a symmetric scene) and nothing separates "
                             "them: that reference places it in neither", f.name, k.id, alt)
                    continue
                if got[1] is not None or not twin:
                    return got
            if not twin:
                return s, None
            got = self._twin(f, s, twin, own, i, ref, corr, cands, feats, prior)
            if got is not None:
                return got
        return None if refs else (s, None)

    def _twin(self, f: FrameIn, s: Solve, alts: list[Solve], own: NDArray[np.float32], j: int,
              ref: DepthRef, corr: _Corr, cands: list[Keyframe], feats: Features | None,
              prior: tuple[Array, float] | None) -> tuple[Solve, _Sub | None] | None:
        """Translational twins against reference ``cands[j]`` (map.md §1, §2 step 2, P28): the
        frame's pose ``s`` and candidate poses ``alts`` that share its rotation at least
        ``TWIN_MIN_M`` away, all confirmed by that reference's depth. A prior sent for the frame
        decides first (``prior_pick``: within ``K_SIGMA`` of its position sigma), else the
        two-view parallax of the frame's pair with that reference (``twin_pick``: measured over
        the pair's matches, ``standpoint.two_view``, and predicted there by the frame's depth at
        each pose). Returns ``(s, None)`` when it picks ``s``; a twin it picks, refined on all the
        frame's correspondences, with them, when it stays that twin (within ``TWIN_MIN_M`` and
        ``SYMMETRIC_MIN_DEG``, ``MIN_INLIERS``, confirmed by the reference); None when nothing
        separates them (that reference places the frame in neither) or the twin does not hold."""
        return self._separated(f, s, alts, own, j, ref, corr, cands, feats, prior)

    def _separated(self, f: FrameIn, s: Solve, alts: list[Solve], own: NDArray[np.float32],
                   j: int, ref: DepthRef, corr: _Corr, cands: list[Keyframe],
                   feats: Features | None, prior: tuple[Array, float] | None,
                   rotated: bool = False) -> tuple[Solve, _Sub | None] | None:
        """``_twin``'s rule for the frame's pose ``s`` and the confirmed candidates ``alts``
        against reference ``cands[j]``: translational twins (``twin_pick``), or, ``rotated``,
        candidates ``SYMMETRIC_MIN_DEG`` or more from it (map.md §1 "Symmetric scenes", P30:
        ``rotated_pick``, the parallax only when plausible). A prior sent for the frame decides
        first, within ``K_SIGMA`` x its position sigma (``prior_pick``; ``prior_geometry`` for
        rotated ones). The candidate picked over ``s`` is refined on all the frame's
        correspondences and must stay that candidate."""
        k = cands[j]
        poses = [s, *alts]
        centres = [p.c for p in poses]
        Rs = [p.R for p in poses]
        what = "candidate poses" if rotated else "translational twins"
        pick = None if prior is None else (prior_geometry(Rs, centres, *prior) if rotated
                                           else prior_pick(centres, *prior))
        how = "the prior"
        if pick is None:
            how = "the parallax"
            measured, preds = self._twin_parallax(f, feats, k, own, poses)
            pick = None if measured is None else (
                rotated_pick(measured, preds, Rs, centres) if rotated
                else twin_pick(measured, preds, centres))
        far = ", ".join((f"{rot_deg(s.R.T @ p.R):.1f} deg " if rotated else "")
                        + f"{float(np.linalg.norm(p.c - s.c)):.2f} m" for p in alts)
        if pick is None:
            if not rotated:
                log.info("%s: against %s, translational twins (%s away) pass the depth "
                         "confirmation and nothing separates them: that reference places it "
                         "in neither", f.name, k.id, far)
            return None
        log.info("%s: against %s, %s (%s away): %s picks %s", f.name, k.id, what, far, how,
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

    def _twin_parallax(self, f: FrameIn, feats: Features | None, k: Keyframe,
                       own: NDArray[np.float32], poses: list[Solve]
                       ) -> tuple[float | None, list[float | None]]:
        """The two-view parallax of a frame's pair with keyframe ``k`` (``standpoint.two_view``
        on their features, its largest consensus: map.md §1) and the one each candidate pose
        predicts at the pair's matches (``predicted_parallax``, the frame's depth ``own``); (None,
        []) without features or a fit."""
        from oh_my_slam.mapping import standpoint

        self._load_kf(k)
        if feats is None or k.feats is None:
            return None, []
        tv = standpoint.two_view(
            standpoint.View(f.name, f.K, feats, np.eye(3), np.zeros(3)),
            standpoint.View(k.name, k.K, k.feats, k.T[:3, :3], k.centre, True))
        if tv is None or tv.ua is None:
            return None, []
        focal = math.sqrt(f.K.fx * k.K.fx)
        return tv.parallax, [predicted_parallax(tv.ua, f.K, own, f.K,
                                                np.linalg.inv(p.T) @ k.T, focal) for p in poses]

    def _ambiguous(self, f: FrameIn, T: Array, own: NDArray[np.float32], corr: _Corr,
                   cands: list[Keyframe], j: int, ref: DepthRef,
                   twin: list[Solve] | None = None, turned: list[Solve] | None = None
                   ) -> float | None:
        """Another candidate pose of a frame against reference ``cands[j]`` that passes the
        depth confirmation as its pose ``T`` does, at least ``SYMMETRIC_MIN_DEG`` from it (map.md
        §1 "Symmetric scenes", §2 step 2; the rule of ``standpoint.two_view`` on this engine's
        candidate poses): sequential PnP hypotheses (``pnp``, then ``refine_pose`` as the
        candidate) on the frame's lifted matches to that reference that the poses before left
        unexplained, up to ``EPIPOLAR_HYPOTHESES`` poses in all, each on at least
        ``MIN_INLIERS``. Returns the angle between the two (deg), or None. Those within
        ``SYMMETRIC_MIN_DEG`` but ``TWIN_MIN_M`` or more from ``T`` that pass it (translational
        twins, P28) are added to ``twin`` when given; with ``turned`` given, every confirmed one
        ``SYMMETRIC_MIN_DEG`` or more away is added to it (P30: the parallax may separate them)
        and the search goes on, the angle returned being the first one's."""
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
            far = twin is not None and float(np.linalg.norm(s.c - T[:3, 3])) >= TWIN_MIN_M
            if (deg >= SYMMETRIC_MIN_DEG or far) \
                    and depth_confirmed(DepthRef(s.T, own, f.K.K()), ref):
                if deg >= SYMMETRIC_MIN_DEG:
                    if turned is None:
                        return deg
                    turned.append(s)
                    first = deg if first is None else first
                else:
                    assert twin is not None
                    twin.append(s)
            left[inl] = False
        return first

    def _register(self, f: FrameIn, s: Solve, n: int, method: str, spi: float, sri: float,
                  sub: tuple[Array, Array, Array, NDArray[np.intp]], refs: Refs, corr: _Corr,
                  cands: list[Keyframe], pred: tuple[Array, float, float], ref: Array
                  ) -> Placement:
        """A frame with a prior that its image pose ``s`` confirms: the image pose, the prior and
        the sent camera height (a z measurement, map.md §2 oms/2.4: ``_height_z``) combined by
        their weights (``fuse_measures``): the image pose at its calibrated sigmas (isotropic;
        on depth-image references by its covariance's shape, the height-pitch trade of a turning
        camera), the prior per axis (``sigmas.rotation_axes``: pitch and roll by its
        ``sigma_tilt_deg`` when given, map.md §1), ``metric`` and ``drifting`` priors alike, by
        one path (``prior_measure``; a drifting prior as placed, with its drift-grown sigmas),
        never inside the refinement against the raw match information (map.md §1: calibrated
        sigmas mean the same thing)."""
        assert f.prior is not None
        T0, sp0, sr0 = pred
        rot_only = method == "rotation"
        metric = f.prior["trust"] == "metric"
        st0 = _tilt_sigma(f.prior)
        # the image pose's calibrated sigmas (``mapping.sigmas``): its covariance with the depth
        # bias it does not see and the image-registration noise of its data kind
        rp, rr = sigmas.calibrated(*_real_sigmas(s, refs), self._on_sensor(cands, sub[3]),
                                   f.prior["trust"])
        # a prior is weighed against the image pose's real uncertainty: depth images
        # misregistered to the colour, monocular depth, a few references — far more than the
        # covariance of hundreds of correlated matches says; a metric prior against at least
        # the documented image floors
        spi, sri = max(spi, rp), max(sri, rr)
        if metric:
            spi = max(spi, METRIC_IMAGE_SIGMA_POS_M)
            sri = max(sri, METRIC_IMAGE_SIGMA_ROT_DEG)
        # the reported sigmas: the calibrated image sigmas combined with the prior's own (as
        # given for a metric prior, drift-grown for a drifting one) as the estimate combines them
        gp, gr = _given_sigmas(f.prior) if metric else (sp0, sr0)
        gt = None if st0 is None else max(st0, REPORT_MIN_SIGMA_ROT_DEG)
        R_img, c_img = s.R, (T0[:3, 3].copy() if rot_only else s.c)
        hz = self._height_z(f)
        # one path for both trusts (map.md §1: a prior is weighed by its sigmas against the
        # image pose's calibrated ones): the image pose by its calibrated sigmas, isotropic, as
        # on monocular depth the covariance's shape does not describe its error; on depth images
        # by its covariance's shape (the height-pitch trade of a turning camera) at those sigmas
        shape = s.cov if self._on_sensor(cands, sub[3]) else np.zeros((6, 6))
        w = np.linalg.pinv(_scaled_cov(shape, spi, sri, not rot_only))
        ms = [Measure(np.zeros(6), w, _scaled_cov(shape, rp, rr, not rot_only)),
              prior_measure(R_img, c_img, T0, sp0, sr0, st0, (gp, gr, gt))]
        if hz is not None:
            ms.append(height_measure(c_img, *hz))
        T, fsp, fsr = fuse_measures(R_img, c_img, ms)
        pl = Placement(f.name, "registered", None, T, round(max(fsp, REPORT_MIN_SIGMA_POS_M), 4),
                       round(max(fsr, REPORT_MIN_SIGMA_ROT_DEG), 3), n, method,
                       pose_residual(T, ref),
                       lifted=_lifted(corr, cands), align_T=s.T,  # type: ignore[arg-type]
                       map_residual=_displacement(T, s.T, rot_only), prior_ref=ref,
                       image_sigmas=(rp, rr), has_prior=True, height_term=hz is not None,
                       # a rotation-only pose's centre is the prior's (map.md §1, Re-placement)
                       prior_share=(1.0 if rot_only else prior_share(sp0, spi),
                                    prior_share(sr0, sri)))
        if method == "pnp":
            # the reference keyframe (the most matches) as it is now: the placement may be
            # reused later in the job (``_place_cached``), when that keyframe may have moved
            j = int(np.bincount(corr.kf).argmax())
            k = cands[j]
            # every reference of its inliers, for the prior scale's baselines (oms/2.18)
            others = tuple((int(i), cands[i].centre.copy(), copy.deepcopy(cands[i].prior),
                            cands[i].depth_kind if cands[i].lifts() else "none")
                           for i in np.unique(sub[3][s.inliers]))
            ev = functools.partial(self._scale_evidence, s,
                                   np.asarray(f.prior["T_map_cam"], np.float64),
                                   f.prior["trust"], j, (k.centre.copy(), copy.deepcopy(k.prior),
                                                         k.depth_kind if k.lifts() else "none"),
                                   (sub, refs, f.K, (*_prior_sigmas(f.prior),
                                                     _tilt_sigma(f.prior))), self.scale.k,
                                   prior_epoch(f.prior), others)
            pl.evidence = lambda: self._record_evidence(ev())
        return pl

    def _scale_evidence(self, s: Solve, prior_T: Array, trust: str, j: int,
                        ref: tuple[Array, dict[str, Any] | None, str],
                        fit: tuple[Any, Refs, Intrinsics, tuple[float, float, float | None]],
                        k: float, epoch: int = 0,
                        others: tuple[tuple[int, Array, dict[str, Any] | None, str], ...] = ()
                        ) -> list[tuple[str, list[float]]]:
        """An image-only centre against its prior, both relative to the reference keyframe
        (the one with the most matches, candidate ``j``: its centre, prior and depth kind at
        placement, ``ref``). For a monocular reference, in its raw depth units: a
        metric prior is compared with the reference's map centre, a drifting one with the
        reference's own drifting prior (odometry baselines), both evidence of ``k``. For a
        reference whose depth scale is measured independently of the priors (a depth image,
        or camera heights), in metres: evidence of the metric priors' own scale bias. ``k`` is
        the map's depth scale at placement; the evidence is recorded only when the job keeps
        the frame (``_record_evidence``): a list of (``bias`` | ``priors`` | ``odometry``,
        entry)."""
        out: list[tuple[str, list[float]]] = []
        centre, prior, kind = ref
        b_img = float(np.linalg.norm(s.c - centre))
        # the prior baseline between the same two frames: to the reference's own metric prior
        ref_p = np.asarray(prior["T"])[:3, 3] if prior is not None \
            and prior["trust"] == "metric" else centre
        b_prior = float(np.linalg.norm(prior_T[:3, 3] - ref_p))
        # the prior scale's baselines (map.md §1 "Prior scale", oms/2.18): each depth-image
        # reference with a prior of the frame's trust and odometry epoch, its prior as sent;
        # the image baseline on that reference's own inliers alone (a pose on several
        # references mixes their placements, which priors pulled), from a reference that holds
        # at least the registration minimum of the frame's inliers; the frame's prior position
        # tells its baselines apart from other frames'
        for i, c_i, p_i, kind_i in others:
            if kind_i != "sensor" or p_i is None or p_i["trust"] != trust \
                    or prior_epoch(p_i) != epoch:
                continue
            sub, refs, K, _ = fit
            mine = (sub[3] == i) & s.inliers
            if int(mine.sum()) < MIN_INLIERS:
                continue
            one = Refs(refs.c[[i]], np.full(1, FIXED_SCALE_SIGMA), refs.median[[i]])
            si, _ = refine_pose(s.R, s.c, sub[0][mine], sub[1][mine], sub[2][mine],
                                np.zeros(int(mine.sum()), np.intp), one, K)
            out.append(("bias", [float(np.linalg.norm(prior_T[:3, 3] - np.asarray(
                p_i["T"])[:3, 3])), float(np.linalg.norm(si.c - c_i)),
                *[float(x) for x in prior_T[:2, 3]]]))
        if kind != "mono":
            return out
        b_img /= k
        if trust == "metric":
            # the depth scale the references need for the frame to sit at its metric prior: the
            # refinement with the prior and free reference scales (stored poses fixed)
            sub, refs, K, (sp, sr, st) = fit
            free = Refs(refs.c, np.full(len(refs.c), EVIDENCE_SCALE_SIGMA), refs.median)
            # the prior's rotation by its own sigmas, pitch and roll by its tilt sigma (map.md
            # §1 "Prior rotation sigma": wherever its rotation is used)
            _, sc = refine_pose(s.R, s.c, *sub, free, K, prior=(prior_T, sp, sr), prior_tilt=st)
            b_img = b_prior / float(sc[j]) / k
            out.append(("priors", [b_prior, b_img]))
        elif prior is not None and prior["trust"] == "drifting" and prior_epoch(prior) == epoch:
            # the image baseline on that reference's own depth alone, at its scale (oms/2.5:
            # since a drifting prior is weighed by its sigma, the references sit near their
            # priors, not where their depths' scale puts them, and a pose on several references
            # mixes their scales)
            sub, refs, K, _ = fit
            mine = sub[3] == j
            if int(mine.sum()) >= MIN_INLIERS:
                one = Refs(refs.c[[j]], np.full(1, FIXED_SCALE_SIGMA), refs.median[[j]])
                sj, _ = refine_pose(s.R, s.c, sub[0][mine], sub[1][mine], sub[2][mine],
                                    np.zeros(int(mine.sum()), np.intp), one, K)
                b_img = float(np.linalg.norm(sj.c - centre)) / k
            b_odo = float(np.linalg.norm(prior_T[:3, 3] - np.asarray(prior["T"])[:3, 3]))
            out.append(("odometry", [b_odo, b_img]))
        return out

    def _record_evidence(self, entries: list[tuple[str, list[float]]]) -> None:
        """Scale evidence measured at placement (``_scale_evidence``), recorded."""
        for kind, e in entries:
            if kind == "bias":
                self.bias = [*self.bias, e][-MAX_EVIDENCE:]
            elif kind == "priors":
                self.scale.priors = [*self.scale.priors, e][-MAX_EVIDENCE:]
            else:
                self.scale.odometry = [*self.scale.odometry, e][-MAX_EVIDENCE:]

    def _evidence(self, f: FrameIn, pl: Placement) -> None:
        """A registered frame's scale evidence measured at placement (``Placement.evidence``),
        recorded; the frame noted as scale evidence (``_evidence_from``: a pose duplicate that
        gave some is undone by a second registration, map.md §2 match graph step 6)."""
        if pl.evidence is not None:
            pl.evidence()
            self._evidence_from.add(f.name)

    # -- adding keyframes ----------------------------------------------------------------------

    def set_pose(self, kf: Keyframe, pl: Placement) -> None:
        """A keyframe placed again (re-registered, retried, a seed placed by its images, kept
        at a linked pose): its pose and sigmas, its own sigma and placement record."""
        assert pl.T is not None and pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
        kf.T, kf.sigma_pos_m, kf.sigma_rot_deg = pl.T.copy(), pl.sigma_pos_m, pl.sigma_rot_deg
        self.record_placement(kf, pl)

    def record_placement(self, kf: Keyframe, pl: Placement) -> None:
        """How a keyframe's committed position rests on its prior (``Keyframe.placed``,
        map.md §1 "Prior scale", Re-placement): its prior's lever and placement scale
        (``lever``; none without a prior), the prior's share and its main reference; and the
        position noise its depth is compared with the cloud at (``solve``, ``_carve``): its
        multi-view solve's (``Placement.solve_m``), else its own sigma."""
        kf.own_sp = pl.own_sigma_pos()
        lv, sc = (np.zeros(3), 1.0) if kf.prior is None else self.lever(kf.prior)
        drift = kf.prior is not None and kf.prior["trust"] == "drifting" \
            and self.drift.ref_T is not None
        kf.placed = {"lever": [float(x) for x in lv], "scale": float(sc),
                     "share": float(pl.prior_share[0]), "ref": pl.main_ref,
                     "drift": bool(drift),
                     "solve": kf.own_sp if pl.solve_m is None else pl.solve_m}

    def _keyframe_depth(self, f: FrameIn) -> tuple[NDArray[np.float32], Intrinsics, str, Any]:
        """The depth grid (metres as fused), its intrinsics, its kind and the descriptor."""
        if f.depth is not None and np.count_nonzero(f.depth > 0) > 0:
            return f.depth.astype(np.float32), f.K, "sensor", None
        if f.mono is None:
            return np.zeros((f.K.height, f.K.width), np.float32), f.K, "none", None
        d, Kg, desc, _ = f.mono()
        return (d * self.scale.k).astype(np.float32), Kg, "mono", desc

    def height_consistent(self, f: FrameIn, pl: Placement) -> bool:
        """The height gate (map.md §2) of a placed frame (``height_gate``): on its image-only
        pose and that pose's calibrated sigma when the sent height was a z measurement of it
        (``Placement.height_term``: the gate still measures a disagreement), else on its
        committed pose."""
        return self.placement_gate(f.height_m, f.height_sigma_m, pl)

    def placement_gate(self, height_m: float | None, height_sigma_m: float | None,
                       pl: Placement) -> bool:
        """``height_consistent`` with the height and its sigma given."""
        if pl.height_term and pl.align_T is not None and pl.image_sigmas is not None:
            return self.height_gate(height_m, height_sigma_m, pl.align_T, pl.image_sigmas[0])
        return self.height_gate(height_m, height_sigma_m, pl.T, pl.own_sigma_pos())

    def height_gate(self, height_m: float | None, height_sigma_m: float | None,
                    T: Array | None, sigma_pos_m: float | None) -> bool:
        """The height gate (map.md §2): with ``height_above_floor_m`` and ``height_sigma_m``
        sent, whether the frame's camera height (its centre's z over the map floor,
        ``floor_z``: about z 0 when priors or a camera height fixed the frame, map.md §1) agrees
        with the one sent
        within ``K_SIGMA`` × sqrt(height_sigma² + σ_z²), σ_z = ``sigma_pos_m`` / √3 (its
        committed position sigma being 3-D RMS). True when nothing is sent or the map has no
        floor convention (a camera-only map without a camera height)."""
        if height_m is None or height_sigma_m is None or T is None or sigma_pos_m is None:
            return True
        if not self.has_floor():
            return True
        sz = sigma_pos_m / math.sqrt(3.0)
        dz = float(T[2, 3]) - (self.floor_z or 0.0) - height_m
        return abs(dz) <= K_SIGMA * math.hypot(height_sigma_m, sz)

    def floor_check(self, kind: str, height_m: float | None, height_sigma_m: float | None,
                    T: Array, sigma_pos_m: float, depth: NDArray[np.float32], K_grid: Intrinsics,
                    raw_scale: float, ref_scale: float | None = None) -> FloorCheck:
        """The floor check (``floor_verdict``) of a keyframe's depth (map metres as it would be
        fused, ``raw_scale`` times its raw monocular depth) on a map with a floor convention: a
        monocular depth's own scale reported raw depth to map metres. The monocular scale bound
        is taken about the map's k, or about ``ref_scale`` (raw depth to map metres): the
        keyframe's own scale measured by motion stereo (map.md §1 "Keyframe depth scale")."""
        if not self.has_floor():
            return FloorCheck()
        chk = floor_verdict(kind, height_m, height_sigma_m, T, sigma_pos_m, depth, K_grid,
                            raw_scale / (ref_scale or self.scale.k))
        if chk.scale is not None:
            chk.scale = raw_scale * chk.factor
        return chk

    def floor_ratios(self) -> list[float]:
        """The job's frames' ratios H / h_f (``quality.scale_check``, api.md §4, oms/2.8): each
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

    def _floor_out(self, kf: Keyframe) -> None:
        """A keyframe the floor check left out of content, listed (``floor_inconsistent``)."""
        if not kf.floor_ok and kf.name not in self.floor_inconsistent:
            self.floor_inconsistent.append(kf.name)

    def _recheck_floor(self, kf: Keyframe) -> None:
        """The floor check of a stored keyframe at the pose a job confirmed it at (re-registered,
        retried or a seed placed by its images): its depth grid at the map's scale now, a
        monocular one's own scale then its content's factor (``floor_factor``; none when not
        judged: it keeps ``k``)."""
        ref = self._grid(kf)
        if ref is None or kf.K_grid is None:
            return
        cur = self._depth_factor(kf)
        raw = (kf.grid_scale or kf.k_used) * cur if kf.depth_kind == "mono" else 1.0
        chk = self.floor_check(kf.depth_kind, kf.height_m, kf.height_sigma_m, kf.T,
                               kf.own_sp or kf.sigma_pos_m, ref.depth, kf.K_grid, raw)
        kf.floor_ok, kf.floor_unjudged = chk.ok, not chk.judged
        if kf.depth_kind == "mono":
            kf.grid_scale = kf.grid_scale or kf.k_used
            kf.floor_factor = None if chk.scale is None else cur * chk.factor
        self._floor_out(kf)

    def refine_scale(self, f: FrameIn, T: Array, sigma_pos_m: float, depth: NDArray[np.float32],
                     K_grid: Intrinsics, raw: float, align: float | None = None
                     ) -> tuple[NDArray[np.float32], float]:
        """A registered monocular frame's depth (``raw`` over its raw depth) as scale evidence:
        its alignment onto the map's lifted points (``align``) as the monocular residual, its
        camera height (``add_height_evidence``), then the map's scale re-estimated and the depth
        brought onto it. Returns the depth and ``raw`` at the new scale. A frame the floor check
        does not judge at that scale (``mono_unjudged``: its own depth scale lies beyond the
        monocular bound) is no scale evidence either, which follows its content's exclusion
        (map.md §2, oms/2.5, P29b): what it recorded is taken back, and its depth is at the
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
        evidence, following its content's exclusion (map.md §2, oms/2.5, P29b)."""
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
        """Keep a placed frame as a keyframe and, when the images confirmed it, fuse it into the
        cloud (a frame kept at its prior is stored, not fused: map.md §2). A frame the height
        gate fails (``height_consistent``) stays a reference but gives no content, and is
        listed in ``height_inconsistent``; so does one the floor check fails (``floor_check``,
        listed in ``floor_inconsistent``), and a monocular one it keeps takes its own depth
        scale (``raw_scale``: its ``depth`` over its raw monocular depth; the map's ``k`` by
        default). ``multi_view``: its depth is a multi-view engine's (``Keyframe.multi_view``).
        While an update runs, the fusion waits for its end (``update``: a frame
        registered there may still be dropped)."""
        assert pl.T is not None and pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
        seed = self._seed_floor(pl) if pl.status == "registered" else None
        kid = f"k{self.next_id:06d}"
        self.next_id += 1
        prior = None
        if f.prior is not None and f.prior["trust"] in ("metric", "drifting"):
            prior = {"trust": f.prior["trust"], "T": np.asarray(f.prior["T_map_cam"]).tolist(),
                     "sigma_pos_m": _prior_sigmas(f.prior)[0],
                     "sigma_rot_deg": _prior_sigmas(f.prior)[1]}
            if _tilt_sigma(f.prior) is not None:
                prior["sigma_tilt_deg"] = _tilt_sigma(f.prior)
            if prior_epoch(f.prior):  # oms/2.18 (map.md §1 "Odometry epochs")
                prior["odometry_epoch"] = prior_epoch(f.prior)
        ignore = on_grid(f.ignore, depth.shape)
        depth = self._ignored_off(f, depth)
        raw = (self.scale.k if raw_scale is None else raw_scale) if kind == "mono" else 1.0
        chk = self.floor_check(kind, f.height_m, f.height_sigma_m, pl.T, pl.own_sigma_pos() or 0.0,
                               depth, K_grid, raw)
        # its own depth scale (map.md §2) is its content's only: its cloud, grid evidence and
        # objects (``floor_factor``); its stored grid and keypoint depths stay at k
        content = depth if chk.scale is None else (depth * chk.factor).astype(np.float32)
        valid = depth[np.isfinite(depth) & (depth > 0)]
        kf = Keyframe(kid, f.name, f.camera_id, f.K, pl.T.copy(), pl.sigma_pos_m,
                      pl.sigma_rot_deg, "provisional" if pl.status == "kept_at_prior" else "fused",
                      prior, kind, self.scale.k if kind == "mono" else 1.0,
                      float(np.median(valid)) if valid.size else None, pl.method or "prior",
                      pl.inliers, reason=pl.reason if pl.status == "kept_at_prior" else None,
                      conflict=pl.status == "kept_at_prior" and pl.detail == CONFLICT_DETAIL,
                      loose=pl.status == "kept_at_prior" and pl.detail == LOOSE_DETAIL)
        kf.multi_view = multi_view
        self.record_placement(kf, pl)
        kf.feats = feats
        kf.kdepth = sample_depth(depth, K_grid, f.K, feats.kps) if len(feats.kps) \
            else np.zeros(0, np.float32)
        kf.descriptor = None if descriptor is None else np.asarray(descriptor, np.float32)
        kf.grid, kf.K_grid, kf.rgb, kf.ignore = depth, K_grid, f.rgb, ignore
        kf.height_m, kf.height_sigma_m = f.height_m, f.height_sigma_m
        kf.body = None if f.body is None else f.body.to_json()
        if seed is not None:
            kf.seed, kf.seed_sigma = seed
        kf.height_ok = self.height_consistent(f, pl)
        if not kf.height_ok:
            self.height_inconsistent.append(f.name)
        if kind == "mono":
            kf.grid_scale = raw
            kf.floor_factor = None if chk.scale is None else chk.factor
        kf.floor_ok, kf.floor_unjudged = chk.ok, not chk.judged
        if pl.status == "registered" or kf.too_close_exception():
            self._floor_out(kf)  # only a frame that would give content is listed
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
              depth: NDArray[np.float32], K_grid: Intrinsics, gone: Sequence[Struck] = ()
              ) -> None:
        """A keyframe's depth into the cloud, but for its samples of what later keyframes saw
        ``gone`` (``_cleared``)."""
        from oh_my_slam.mapping.anchored_objects import CARVE_GROW_M, seen_through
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
        for s in gone:
            stays = ~seen_through(s.box, s.witnesses, pts @ kf.T[:3, :3].T + kf.centre,
                                  CARVE_GROW_M)
            pts, idx = pts[stays], idx[stays]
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
        same-scale visibility comparison, a measured own scale's does not: ``content_rel``), plus its position sigma, and never less than
        ``CARVE_MIN_VOXELS`` voxels — are removed, so stale content never survives because it
        was once fused. Voxels it sees at its surface, behind it or not at all stay: agreeing
        samples are averaged by the voxels (``Cloud.add``), occluded ones are no evidence.

        A multi-view engine's depth is held to its views' measured spread
        (``MULTI_VIEW_DEPTH_REL``) plus how far its solve disagrees with the map
        (``Placement.solve_m``) in place of the position sigma. It also sees through beyond the range it is fused to
        (``fusion_range_m``): what crossed an empty street stands in front of a far background.
        Where its surface and the cloud's lie within that tolerance but are not one surface
        (``CARVE_MIN_VOXELS``), two views measured the same thing from different distances: the
        much closer one (``CLOSER_VIEW``) keeps it, so a wall does not stand twice; also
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
            rel, sp = MULTI_VIEW_DEPTH_REL, float((kf.placed or {}).get("solve", sp))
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
        against the confirmed keyframes' depth near it (``agreement``: the median ratio of their
        depth to its own where they see it), when at least ``ALIGN_MIN_POINTS`` are seen and the
        ratio lies in ``ALIGN_RANGE``."""
        refs = [r for k in self._candidates(f, T, None) if k.lifts()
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
        if f.prior is None and f.mono is not None and f.mono()[3] is not None:
            # a camera-only frame: along its own gravity, not the chain of registrations
            R = first_camera(f.mono()[3])[:3, :3]
        planes = floor_candidates(pts @ R.T, 0.0, min_share=FLOOR_MIN_SHARE)
        if not planes:
            return
        sig = f.height_sigma_m if f.height_sigma_m else DEFAULT_HEIGHT_SIGMA_M
        fwd = T[:3, 2]
        yaw = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
        aligned = len(self.scale.height_yaws) == len(self.scale.heights)
        self.scale.heights = [*self.scale.heights,
                              [sig / f.height_m, *(f.height_m / h for h in planes)]
                              ][-MAX_EVIDENCE:]
        if aligned:
            self.scale.height_yaws = [*self.scale.height_yaws, yaw][-MAX_EVIDENCE:]
        self._evidence_from.add(f.name)
        log.debug("%s: camera height %.3f m over planes %s (raw)", f.name, f.height_m, planes)

    # -- an update -----------------------------------------------------------------------------

    def update(self, frames: list[FrameIn], progress: Callable[[str], None] = log.info,
               static: bool = True, hold: bool = False, fuse: bool = True) -> list[Placement]:
        """Register and fuse ``frames`` into the map over the job's match graph (map.md §2,
        order-independent): ``_register_job`` under the drift estimate as it stands, then the
        robust drift fit (``_fit_drift``); while it changes the estimate or leaves out other
        frames, the job is registered again under its decision (its outliers rejected, every
        other frame re-tested) until a fixed point; after ``DRIFT_PASSES`` fits a last pass
        applies the last fit's outliers without fitting again, so no outlier stays registered. The
        drift estimate takes this job's confirmations (``_close_drift``); then the job ends
        (``end_job``: the pose-duplicate pass, the fusion of the keyframes once their statuses
        are final). When a pose duplicate served the job (``plan_rerun``), it registers once
        more without the duplicates (map.md §2 match graph, step 6). With ``hold`` the job
        stays open for another engine's frames (MapAnything, ``retry_kept``): its caller ends
        it with ``end_job`` (and plans a second registration itself). A second registration
        starts from ``_start_drift`` when one is planned, its ``_exclude`` frames forced to
        their placement. Without ``fuse`` (a dry run, api.md §4: its quality is predicted without
        fusion) the job ends without fusing its keyframes into the cloud."""
        t0 = time.perf_counter()
        new = not self.keyframes
        self.begin_job()
        if self._close_base is None:  # a new job (not a held job's other engine)
            self.reanchored = None
        self._new_epoch(frames)
        self.set_bodies(frames)
        for f in frames:
            self.job_order.setdefault(f.name, len(self.job_order))
        prep = self._prepared(frames, static)
        snap = self._snapshot()
        self._keep_s = 0.0
        while True:
            out, used = self._register_drift(frames, prep, snap, progress)
            self._close_drift(frames, out, used)
            pls = [out[i] for i in range(len(frames))]
            if hold or not (self.plan_rerun(pls) or self.plan_depth_rerun(pls)
                            or self.plan_rotation_rerun(pls)):
                break
            self._restore(snap)
        if hold and self._close_base is None:
            self._close_base = copy.deepcopy(used)
        fuse_s = self._keep_s
        if not hold:
            dups, end_s = self.end_job(pls, new, fuse)
            pls = [dups.get(pl.name, pl) for pl in pls]
            fuse_s += end_s
        total = time.perf_counter() - t0
        self.timings = {"register": round(total - fuse_s, 3), "fuse": round(fuse_s, 3),
                        "total": round(total, 3)}
        return pls

    def _new_epoch(self, frames: list[FrameIn]) -> None:
        """A job whose ``drifting`` priors name a newer odometry epoch than the drift
        estimate's restarts it (map.md §1 "Odometry epochs", oms/2.18): the identity of that
        epoch, its odometry scale the prior scale in force (else 1), no support, evidence or
        held views. The job's priors are its frames' and those of every frame of its request
        (``job_priors``), one the input checks rejected included."""
        priors = [f.prior for f in frames if f.prior is not None] + self.job_priors
        eps = [prior_epoch(p) for p in priors if p["trust"] in ("metric", "drifting")]
        if eps and not self.keyframes:
            self.drift.epoch = max(eps)  # a new map: its estimate starts in its first epoch
            return
        eps = [prior_epoch(p) for p in priors if p["trust"] == "drifting"]
        if eps and max(eps) > self.drift.epoch:
            log.info("odometry epoch %d (was %d): the drift estimate restarts", max(eps),
                     self.drift.epoch)
            self.drift = Drift(odo_scale=self.fixed_odo() or 1.0, epoch=max(eps))
            self.reanchored = "signalled"

    def _register_drift(self, frames: list[FrameIn], prep: list[_Prep], snap: dict[str, Any],
                        progress: Callable[[str], None]) -> tuple[dict[int, Placement], Drift]:
        """The job's registration (``_register_job``) under the drift estimate as it stands
        (``_start_drift`` when a second registration starts from one), then the robust drift
        fit (``_fit_drift``) until a fixed point (``update``). Returns the placements by frame
        index and the estimate they were registered under (``_job_used``)."""
        used = copy.deepcopy(self._start_drift or self.drift)
        excluded = {i: self._exclude[f.name] for i, f in enumerate(frames)
                    if f.name in self._exclude}
        forced: dict[int, Placement] = {}
        passes, final = 0, False
        while True:
            if passes:
                self._restore(snap)
            passes += 1
            self.drift = copy.deepcopy(used)
            self.prior_disagreement_deg, self.reregistered, self.height_inconsistent = 0.0, [], []
            self.floor_inconsistent = []
            self._defer = list(snap["defer"] or [])
            out = self._register_job(frames, prep, {**forced, **excluded}, progress)
            if final:  # the last pass applies the last fit's outliers
                break
            got, outliers = self._fit_drift(frames, out, used)
            outliers = {i: pl for i, pl in outliers.items() if i not in excluded}
            if got is None and outliers.keys() == forced.keys():
                break  # a fixed point: the estimate stays and leaves out the same frames
            # re-test every frame under the accepted estimate (map.md §1): the left-out ones are
            # the latest fit's, a frame left out before may come back
            used = got or used
            forced = outliers
            final = passes >= DRIFT_PASSES
        self._job_used = copy.deepcopy(used)
        self.placed_drift = copy.deepcopy(used)
        return out, used

    def end_job(self, pls: list[Placement], new: bool, fuse: bool = True
                ) -> tuple[dict[str, Placement], float]:
        """The end of a job's registration (``update``; after the other engine's frames when it
        held the job open): the pose-duplicate pass (``_job_duplicates``), then the fusion of
        the keyframes left, in request order whatever order they registered in (``_addition``:
        the later observation wins, map.md §3, C13), the depth scale, and a new
        camera-only map levelled (``_level``, ``pls`` turned with it);
        the job's caches and its second-registration plan are dropped. Without ``fuse`` (a dry
        run) nothing is fused, so nothing is levelled by the cloud's floor either.
        Returns the duplicates' placements by frame name and the seconds of the fusion."""
        t = time.perf_counter()
        dups, gone = self._drop_duplicates(self._job_duplicates())
        pending, self._defer = self._defer or [], None
        self._order_added()
        # the prior scale, decided once the job's statuses are final, and the keyframes that
        # rest on their priors re-placed when it changed (map.md §1 "Prior scale", oms/2.18)
        self.replaced = []
        if self.estimate_prior_scale():
            self.replaced = self._replace([pl for pl in pls if pl.name not in dups],
                                          {kf.id for kf, *_ in pending})
        scaled = self._measure_scales()
        # the link-measured scales as a vote for k (map.md §1 "Scale", item 3, oms/2.15)
        self.scale.links = [[float(k.stereo_scale), float(k.stereo_sigma)]
                            for k in self.confirmed() if k.depth_kind == "mono"
                            and k.link_measured() and k.stereo_scale and k.stereo_sigma]
        at = self._addition()
        # a stored keyframe re-registered brings back nothing the updates since saw gone
        cleared = self._cleared() if any(e[0].id in self._stored_ids for e in pending) else []
        for kf, image, ignore, depth, K_grid in sorted(
                pending if fuse else [], key=lambda e: at.get(e[0].id, -1)):
            if self.stop():
                break
            if kf.id not in gone and kf.contributes():
                got = self.content_grid(kf) if kf.id in scaled else depth
                assert got is not None
                self._fuse(image, ignore, kf, got, K_grid, _seen_later(cleared, at, kf.id))
        self._estimate()
        if fuse and new and self.levels() and self.keyframes:
            self._level([pl for pl in pls if pl.name not in dups])
        for pl in dups.values():
            pl.keyframe = None
        # the job's caches end with it
        self._epi, self._placed, self._preps, self._digests = {}, {}, {}, {}
        self._exclude, self._no_rereg, self._start_drift = {}, set(), None
        self._close_base = None
        self._evidence_from, self._rereg_by, self._rereg_state = set(), {}, {}
        self._mine, self._job_used, self.reran, self._retried_drifting = [], None, set(), False
        self.job_order, self.ups = {}, {}
        return dups, time.perf_counter() - t

    def _addition(self) -> dict[str, int]:
        """Each keyframe's place in the order of addition (``Keyframe.order``), by id; one
        stored before it was kept, its place in the map's list."""
        return {k.id: i if k.order is None else k.order for i, k in enumerate(self.keyframes)}

    def _order_added(self) -> None:
        """The job's new keyframes take their places in the order of addition: after every
        stored one, in request order (``job_order``)."""
        new = [k for k in self.keyframes if k.id not in self._stored_ids]
        at = self._addition()
        start = max((at[k.id] + 1 for k in self.keyframes if k.id in self._stored_ids), default=0)
        last = len(self.job_order)
        for i, k in enumerate(sorted(new, key=lambda k: self.job_order.get(k.name, last))):
            k.order = start + i

    def _replace(self, pls: list[Placement], pending: set[str]) -> list[dict[str, Any]]:
        """The re-placement under a changed prior scale (map.md §1 "Prior scale",
        Re-placement): each keyframe with a placement record moves by Δ = a × λ × (s − s₀) +
        (1 − a) × Δ_ref (its prior's share a, lever λ, placement scale s₀, its main reference's
        correction), in the order of the references; a correction below ``REPLACE_MIN_M`` is not
        applied. The job's placements ``pls`` take their keyframes' new poses and their residuals
        against their priors as placed now; the drift estimate's reference moves with the
        keyframe that defines it; the cloud is fused again when a stored keyframe that gave
        content moved (the job's own, ``pending``, are fused afterwards). Returns
        ``quality.replaced``'s entries, in canonical order."""
        by = {k.id: k for k in self.keyframes}
        memo: dict[str, Array] = {}
        prior_move: dict[str, Array] = {}

        def now(k: Keyframe) -> float:
            assert k.placed is not None
            if k.placed.get("drift"):
                return self.drift.odo_scale
            return self.pscale.in_force

        def delta(k: Keyframe, seen: frozenset[str]) -> Array:
            if k.id in memo:
                return memo[k.id]
            out = np.zeros(3)
            if k.placed is not None and k.id not in seen:
                a = float(k.placed["share"])
                own = np.asarray(k.placed["lever"], np.float64) * (now(k) - k.placed["scale"])
                prior_move[k.id] = own
                ref = by.get(k.placed.get("ref") or "")
                up = np.zeros(3) if ref is None else delta(ref, seen | {k.id})
                out = a * own + (1.0 - a) * up
                if float(np.linalg.norm(out)) < REPLACE_MIN_M:
                    out = np.zeros(3)  # not applied: its dependents see it in place
            memo[k.id] = out
            return out

        moved: list[tuple[Keyframe, float]] = []
        for k in self.keyframes:
            d = delta(k, frozenset())
            if float(np.linalg.norm(d)) >= REPLACE_MIN_M:
                moved.append((k, float(np.linalg.norm(d))))
        for k in self.keyframes:
            if k.placed is not None:
                k.placed["scale"] = now(k)
        for k, _ in moved:
            k.T = k.T.copy()
            k.T[:3, 3] += memo[k.id]
        ids = {k.id for k, _ in moved}
        for pl in pls:
            kp = by.get(pl.keyframe or "")
            if kp is None or kp.id not in prior_move:
                continue
            if kp.id in ids:
                pl.T = kp.T.copy()
            if pl.prior_ref is not None and pl.status == "registered":
                pl.prior_ref = pl.prior_ref.copy()
                pl.prior_ref[:3, 3] += prior_move[kp.id]
                assert pl.T is not None
                pl.prior_residual = pose_residual(pl.T, pl.prior_ref)
        dr = self.drift
        if dr.ref_T is not None and dr.ref_prior is not None:
            for k, _ in moved:
                if k.prior is not None and k.prior["trust"] == "drifting" \
                        and np.allclose(np.asarray(k.prior["T"]), dr.ref_prior):
                    dr.ref_T = dr.ref_T.copy()
                    dr.ref_T[:3, 3] += memo[k.id]
                    break
        if any(k.id not in pending and k.contributes() for k, _ in moved):
            self._refuse(pending)
        log.info("prior scale %.4f in force: %d keyframes re-placed", self.pscale.in_force,
                 len(moved))
        return [{"name": k.name, "keyframe": k.id, "displacement_m": round(m, 4)}
                for k, m in sorted(moved, key=lambda e: natural_key(e[0].name))]

    def _refuse(self, pending: set[str]) -> None:
        """The cloud fused again from the stored keyframes that give content, at their poses
        now, from their stored images and depth grids as fused (a re-placement, map.md §1
        "Prior scale"); the job's own (``pending``) are fused by ``end_job``. What the updates
        saw gone stays out (``_cleared``)."""
        self.cloud = Cloud()
        cleared = self._cleared()
        at = self._addition()  # as they were first fused: the later observation wins (C13)
        for k in sorted(self.keyframes, key=lambda k: at[k.id]):
            if self.stop():
                break
            path = self.image_path(k.id)
            grid = self.root / KF_DIR / f"{k.id}.depth.npy"
            if k.id in pending or not k.contributes() or path is None or not grid.exists() \
                    or k.K_grid is None:
                continue
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            self._fuse(rgb, self.ignore_of(k.id), k, k.content_of(np.load(grid)), k.K_grid,
                       _seen_later(cleared, at, k.id))

    def _cleared(self) -> list[Struck]:
        """The places the updates cleared (map.md §5 "Movement and removal",
        ``anchored_objects.Clearing``), at the keyframes' poses now: what a keyframe shows there
        that a witness added after it sees through is not in the map (``_seen_later``)."""
        from oh_my_slam.mapping.anchored_objects import ObjectMap, Struck

        centres = {k.id: k.centre for k in self.keyframes}
        return [Struck(c.place(centres), [
            w for w in map(self.witness, c.frames) if w is not None])
            for c in ObjectMap.load(self.root).cleared]

    def shown_after(self) -> Callable[[list[str], Array], NDArray[np.bool_]]:
        """What ``ObjectMap.carve`` asks: for each keyframe (its id), which cloud points one added
        after it shows too, by a sample of its depth within a voxel of them. They stay whatever
        the earlier one saw there: the later observation wins (map.md §3, C13)."""
        from scipy.spatial import cKDTree

        from oh_my_slam.mapping.anchored_objects import Observer
        from oh_my_slam.reconstruction.pointcloud import pixel_points

        at = self._addition()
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
                    assert k.grid is not None  # it gives content
                    depth = k.content_of(k.grid)  # as fused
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

    def _measure_scales(self) -> set[str]:
        """Each image-confirmed monocular keyframe's own depth scale by motion stereo (map.md §1
        "Keyframe depth scale", oms/2.14), at a job's end, once its statuses are final: the
        job's keyframes (added or re-registered), and every stored one the job gave a new
        keyframe within ``KEYFRAME_PAIR_MAX_GAP`` (``_near``), measured again over all its
        neighbours (``_scale_neighbours``; none clears it), in canonical order; each measurement
        depends on the priors, the keyframes' features and its own raw depth only (never on a
        pose its depth lifted), so the job's outcome does not depend on its frames' order. Then
        a job keyframe the floor check did not judge about the map's k is judged about its
        measured scale when that scale is confident (``Keyframe.confident_scale``) and its own
        floor-check scale lies within the monocular scale bound of it (``stereo_judged``); one
        the floor check does not apply to (and whose height gate has not failed) gives its
        content at its confident measured scale (``content_factor``), but where that scale differs
        from k by more than the monocular scale bound and no triangulated point lies near
        (``content_out``: the frame's depth is then not one scale, and nothing tells which holds
        there). Returns the ids whose
        content takes a scale decided here."""
        # the neighbours: every image-confirmed keyframe with a prior or a body record, whatever
        # its depth (a neighbour gives its features and its prior only); the keyframes measured:
        # the monocular ones among them
        pool = [k for k in self.confirmed()
                if (k.prior is not None and k.prior["trust"] in ("metric", "drifting"))
                or self._linkable(k)]
        conf = [k for k in pool if k.depth_kind == "mono"]
        fresh = {k.id for k in pool if k.id not in self._stored_ids} | self._rereg_ids()
        scaled: set[str] = set()
        for a in sorted(conf, key=lambda k: (natural_key(k.name), k.camera_id)):
            if a.id not in fresh and not any(b.id in fresh and (
                    self._near(a, b) or self._path(a, b) is not None) for b in pool):
                continue
            uv, ln = self._measure_scale(a, self._scale_neighbours(a, pool))
            if a.id not in fresh:
                continue
            a.stereo_judged = False  # its floor verdict is the job's, about k
            a.content_factor = a.content_sigma = a.content_out = None
            ref = a.confident_scale()
            if ref is not None and a.floor_ok and not a.floor_unjudged \
                    and a.floor_factor is None and a.height_ok:
                # no floor to check it by: its content at its measured scale (map.md §1)
                a.grid_scale = a.grid_scale or a.k_used
                a.content_factor, a.content_sigma = ref / a.grid_scale, a.stereo_sigma
                if abs(math.log(ref / self.scale.k)) > MONO_FLOOR_BOUND_REL:
                    assert a.K_grid is not None  # measured on its grid
                    # a point vouches for the scale its own depth is nearer to
                    a.content_out = uncovered_cells(uv, np.abs(ln - math.log(ref)) < np.abs(
                        ln - math.log(self.scale.k)), a.K_grid)
                scaled.add(a.id)
                continue
            if not a.floor_unjudged or ref is None or a.K_grid is None:
                continue
            self._load_grid(a)
            assert a.grid is not None
            # its own sigma weighs it against its own floor (map.md §2), as at the job's check
            chk = self.floor_check(a.depth_kind, a.height_m, a.height_sigma_m, a.T,
                                   a.own_sp or a.sigma_pos_m, a.grid, a.K_grid,
                                   a.grid_scale or a.k_used, ref)
            if chk.judged and chk.scale is not None:
                a.floor_ok, a.floor_unjudged, a.stereo_judged = chk.ok, False, True
                a.floor_factor = chk.factor
                scaled.add(a.id)
                log.info("%s: judged about its measured depth scale", a.name)
        return scaled

    def _linkable(self, k: Keyframe) -> bool:
        """Whether a keyframe has a body record with a fresh mount (oms/2.15: it may have
        body-link pairs)."""
        b = self._bodies.get(k.name)
        return b is not None and b.mount is not None and b.mount.fresh

    def _path(self, a: Keyframe, b: Keyframe) -> bl.CameraLink | None:
        """Keyframe ``b``'s pose in keyframe ``a``'s optical frame through a body link path
        (map.md §1 "Body links": at most ``LINK_PATH_MAX`` links, both mounts fresh), None
        without one."""
        if a.camera_id != b.camera_id:
            return None
        return bl.path_link(self._bodies, a.name, b.name)

    def _scale_neighbours(self, a: Keyframe, conf: list[Keyframe]
                          ) -> list[tuple[Keyframe, Array, float, float, bool]]:
        """A keyframe's neighbours for its depth scale (map.md §1 "Keyframe depth scale"):
        first the body-link pairs (oms/2.15: keyframes of its camera joined to it by a body link
        path, whatever their priors, their relative pose and sigmas the path's), then the other
        image-confirmed keyframes of its camera with a prior of the same trust (none joined by a
        path), each with its pose in the keyframe's optical frame from the two priors as sent (a
        drifting one's translation in map metres: times the odometry scale) and that relative
        pose's sigmas: a drifting pair's translation sigma hypot(hypot(``DRIFT_POS_REL``,
        σ_odo) × |t|, ``KEYFRAME_BASELINE_SIGMA_MIN_M``, sqrt(|σ_a² − σ_b²|)), a metric pair's
        the root sum of squares of both priors' position sigmas; the rotation sigma the root
        sum of squares of both rotation sigmas. Only pairs whose optical axes lie within
        ``KEYFRAME_PAIR_MAX_DEG`` and whose σ_t / |t| lies within ``KEYFRAME_BASELINE_REL_MAX``,
        link pairs first, each kind the nearest in viewing direction first (then name), at most
        ``KEYFRAME_SCALE_PAIRS``; the last item tells a link pair."""
        from oh_my_slam.mapping import motion

        odo = self._odo_sigma_rel()
        out = []
        for b in conf:
            if b is a:
                continue
            link = self._path(a, b)
            if link is not None:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(link.T[2, 2])))))
                if ang <= KEYFRAME_PAIR_MAX_DEG \
                        and link.sigma_t <= motion.KEYFRAME_BASELINE_REL_MAX * link.baseline_m:
                    out.append((0, ang, natural_key(b.name), b, link.T, link.sigma_t,
                                link.sigma_rot_deg, True))
                continue
            if a.prior is None or b.prior is None or not self._near(a, b) \
                    or b.prior["trust"] != a.prior["trust"] \
                    or prior_epoch(a.prior) != prior_epoch(b.prior):
                continue
            Pa = np.asarray(a.prior["T"], np.float64)
            Pb = np.asarray(b.prior["T"], np.float64)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(Pa[:3, 2] @ Pb[:3, 2])))))
            if ang > KEYFRAME_PAIR_MAX_DEG:
                continue
            T = np.linalg.inv(Pa) @ Pb
            if a.prior["trust"] == "drifting":
                T[:3, 3] *= self.drift.odo_scale
            else:  # oms/2.18: the prior scale in force, in the origin's odometry epoch
                T[:3, 3] *= self.pscale.in_force \
                    if prior_epoch(a.prior) == self.origin_epoch else 1.0
            tl = float(np.linalg.norm(T[:3, 3]))
            sa, sb = float(a.prior["sigma_pos_m"]), float(b.prior["sigma_pos_m"])
            st = math.hypot(math.hypot(DRIFT_POS_REL, odo) * tl, KEYFRAME_BASELINE_SIGMA_MIN_M,
                            math.sqrt(abs(sa ** 2 - sb ** 2))) \
                if a.prior["trust"] == "drifting" else math.hypot(sa, sb)
            if st > motion.KEYFRAME_BASELINE_REL_MAX * tl:
                continue
            sr = math.hypot(a.prior["sigma_rot_deg"], b.prior["sigma_rot_deg"])
            out.append((1, ang, natural_key(b.name), b, T, st, sr, False))
        out.sort(key=lambda e: (e[0], e[1], e[2]))
        return [(b, T, st, sr, lk) for _, _, _, b, T, st, sr, lk
                in out[:motion.KEYFRAME_SCALE_PAIRS]]

    def _near(self, a: Keyframe, b: Keyframe) -> bool:
        """Whether two keyframes are of one camera and at most ``KEYFRAME_PAIR_MAX_GAP``
        keyframes of it apart in the map's order of addition (map.md §1 "Keyframe depth scale":
        the odometry's error between two priors grows with the travel between them, which that
        order bounds and their distance does not)."""
        if a.camera_id != b.camera_id:
            return False
        order = [k.id for k in self.keyframes if k.camera_id == a.camera_id]
        return abs(order.index(a.id) - order.index(b.id)) <= KEYFRAME_PAIR_MAX_GAP

    def _odo_sigma_rel(self) -> float:
        """The relative sigma of the odometry scale (map metres per odometry metre,
        ``Drift.odo_scale``): 0 while there is no drift estimate at all (``ref_T`` None: the
        priors' frame is the map's, their metres are the map's), ``DRIFT_POS_REL`` with fewer than
        ``SCALE_EVIDENCE_MIN`` odometry-scale baselines, else their robust spread in ln ratio
        over the root of their count."""
        if self.drift.ref_T is None:
            return 0.0
        ev = [e for e in self.drift.evidence if e[0] > 0 and e[1] > 0]
        if len(ev) < SCALE_EVIDENCE_MIN:
            return DRIFT_POS_REL
        r = np.log(np.array([e[1] / e[0] for e in ev], np.float64))
        return 1.4826 * float(np.median(np.abs(r - np.median(r)))) / math.sqrt(len(ev))

    def _measure_scale(self, a: Keyframe,
                       nbrs: list[tuple[Keyframe, Array, float, float, bool]]
                       ) -> tuple[Array, Array]:
        """A keyframe's own depth scale against its neighbours (``_scale_neighbours``):
        ``mapping.motion.pair_scale`` per neighbour on the keyframes' features and its raw depth
        (its grid over ``grid_scale``), combined (``mapping.motion.keyframe_scale``); none (the
        fields cleared) without a measurement. Returns the pixels (its depth grid's) of the
        points the agreeing pairs triangulated and each one's own scale (ln)."""
        from oh_my_slam.mapping import motion

        self._load_kf(a)
        self._load_grid(a)
        got = None
        if a.feats is not None and a.grid is not None and a.K_grid is not None and nbrs:
            raw = (a.grid / (a.grid_scale or a.k_used)).astype(np.float32)
            pairs = []
            for i, (b, T, st, sr, _) in enumerate(nbrs):
                self._load_kf(b)
                if b.feats is None:
                    continue
                o = motion.Other(np.zeros((0, 0, 3), np.uint8), None, T, st, sr)
                pairs.append(motion.pair_scale(i, a.feats, b.feats, a.K, o, raw, a.K_grid))
            got = motion.keyframe_scale(pairs, self.scale.k)
        if got is None:
            a.stereo_scale = a.stereo_sigma = a.stereo_pairs = a.stereo_links = None
            return np.zeros((0, 2)), np.zeros(0)
        a.stereo_scale, a.stereo_sigma = got.scale, got.sigma_rel
        a.stereo_pairs = [nbrs[i][0].name for i in got.used]
        a.stereo_links = [nbrs[i][0].name for i in got.used if nbrs[i][4]]
        log.info("%s: depth scale %.3f (k %.3f, sigma %.3f) from %s", a.name, got.scale,
                 self.scale.k, got.sigma_rel, a.stereo_pairs)
        used = [p for p in pairs if p.index in got.used]
        return np.concatenate([p.uv for p in used]), np.concatenate([p.ln for p in used])

    def _rereg_ids(self) -> set[str]:
        """The stored kept keyframes this job re-registered."""
        return {e["keyframe"] for e in self.reregistered}

    def _job_duplicates(self) -> dict[str, Placement]:
        """The pose-duplicate pass (map.md §2 match graph, step 6; api.md §4): after the
        registration fixed point, every frame the job registered, and every stored kept
        keyframe it re-registered (a frame of this job for the pass, P16), in canonical name
        order, against the stored confirmed keyframes and the job's frames named before it that
        are not duplicates themselves (``duplicate_among``: the registered pose within
        ``duplicate_limits``, its image agreeing). Of a pair, the later-named frame is the
        duplicate: rejected ``duplicate`` naming the other (``keyframe``: its id). Nothing is
        changed (``_drop_duplicates``)."""
        def loaded(k: Keyframe) -> Features | None:
            self._load_kf(k)
            return k.feats

        def entry(k: Keyframe) -> tuple[str, str, Array, Callable[[], Features | None]]:
            return k.name, k.camera_id, k.T, functools.partial(loaded, k)

        again = self._rereg_ids()
        cands = [entry(k) for k in self.confirmed() if k.id in self._stored_ids
                 and k.id not in again and k.suspect is None]
        out: dict[str, Placement] = {}
        for k in sorted((k for k in self.confirmed() if k.id not in self._stored_ids
                         or k.id in again), key=lambda k: (natural_key(k.name), k.camera_id)):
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
        """The pass's duplicates applied: a job frame's keyframe dropped (no content, no
        reference); a re-registered stored keyframe's re-registration undone (it stays kept, as
        stored). Returns the job frames' placements by name and the keyframe ids whose fusion
        is dropped."""
        gone = {pl.keyframe for pl in dups.values() if pl.keyframe is not None}
        again = gone & self._rereg_ids()
        for kid in again:
            kf = self.keyframe(kid)
            assert kf is not None
            (kf.T, kf.sigma_pos_m, kf.sigma_rot_deg, kf.state, kf.method, kf.inliers, kf.rgb,
             kf.reason, kf.height_ok, kf.seed, kf.seed_sigma,
             floor_state,
             (kf.own_sp, kf.placed)) = self._rereg_state[kid]
            kf.set_floor_state(floor_state)
        self.reregistered = [e for e in self.reregistered if e["keyframe"] not in again]
        drop = gone - again
        self.keyframes = [k for k in self.keyframes if k.id not in drop]
        self._added = [k for k in self._added if k.id not in drop]
        self.height_inconsistent = [n for n in self.height_inconsistent if n not in dups]
        self.floor_inconsistent = [n for n in self.floor_inconsistent if n not in dups]
        return {n: pl for n, pl in dups.items() if pl.keyframe not in again}, gone

    def _dup_effects(self, dups: dict[str, Placement], pls: list[Placement]) -> bool:
        """Whether a duplicate of the pass served the job (map.md §2 match graph, step 6): as a
        reference of another placement (``pls``: the job's, ``Placement.refs``; a seeded
        component's), as the drift reference or support (a job frame registered with a
        drifting prior: ``_close_drift`` confirmed it), as scale evidence (``_evidence_from``),
        or for a re-registration (``_rereg_by``)."""
        for name, d in dups.items():
            kid = d.keyframe
            kf = self.keyframe(kid or "")
            assert kid is not None and kf is not None
            if any(kid in p.refs for p in pls if p.name != name) \
                    or any(k.seed == kid and k.id != kid for k in self.keyframes) \
                    or any(kid in by for by in self._rereg_by.values()) \
                    or name in self._evidence_from:
                return True
            if kid not in self._stored_ids and kf.prior is not None \
                    and kf.prior["trust"] == "drifting":
                return True
        return False

    def job_start(self) -> dict[str, Any]:
        """A held job as it starts (``service.prior_first``): its fusion deferred to its end
        (``_fuse_later``), whichever engine adds a keyframe first, and the state a second
        registration starts again from (``job_restart``)."""
        self._defer = [] if self._defer is None else self._defer
        return self._snapshot()

    def job_restart(self, start: dict[str, Any]) -> None:
        """A held job back at ``start`` (``job_start``) for its second registration; the plan
        (``excluded``, ``reran``) stays."""
        self._restore(start)
        self._close_base = None

    def close_job(self, frames: list[FrameIn], pls: list[Placement]) -> None:
        """A held job's drift after both engines (before ``end_job``): ``_close_drift`` again
        over its final placements (``pls``, of ``frames``) from the estimate its registration
        closed from, so a drifting frame only the cross-engine retries confirmed
        (``retry_kept``) becomes a supporting frame, the reference and odometry-scale evidence
        like any other, all in canonical order (map.md §1, §2; none confirmed twice)."""
        if self._close_base is not None:
            self._close_drift(frames, dict(enumerate(pls)), self._close_base)

    def excluded(self) -> dict[str, Placement]:
        """The frames a planned second registration forces to a placement, by name."""
        return self._exclude

    def plan_rerun(self, pls: list[Placement]) -> bool:
        """Whether the job registers once more (map.md §2 match graph, step 6, P16): when a
        frame the pose-duplicate pass rejects served the job (``_dup_effects``), the second
        registration runs without the pass's duplicates (``_exclude``: their rejection; a
        re-registered stored keyframe: ``_no_rereg``). Once per job (``reran``: its ``duplicates``)."""
        if "duplicates" in self.reran:
            return False
        dups = self._job_duplicates()
        if not dups or not self._dup_effects(dups, pls):
            return False
        again = self._rereg_ids()
        for name, d in dups.items():
            assert d.keyframe is not None
            if d.keyframe in again:
                self._no_rereg.add(d.keyframe)
            else:
                self._exclude[name] = Placement(name, "rejected", "duplicate",
                                                inliers=d.inliers, duplicate_of=d.duplicate_of)
        self.reran.add("duplicates")
        log.info("pose duplicates %s served the job: it registers once more without them",
                 sorted(dups))
        return True

    def job_stored(self) -> set[str]:
        """The keyframes image-confirmed before the running job and not re-registered by it:
        the stored map the depth-consistency limit judges new frames against (oms/2.16)."""
        return {k.id for k in self.confirmed() if k.id in self._stored_ids} - self._rereg_ids()

    def plan_rotation_rerun(self, pls: list[Placement]) -> bool:
        """Whether a job without priors registers once more without the few frames whose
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
        "Resolution", oms/2.16): one round of ``standpoint.depth_plan`` over its placements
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
        pose and state, its depth kind and scale, its features, keypoint depths and depth
        grid (by content), its sigmas and its seeded component (its yaw sigma reads the seed's
        prior: ``_yaw_sigma``)."""
        self._load_kf(k)
        self._load_grid(k)
        f = k.feats
        return (k.id, k.name, k.camera_id, json.dumps(k.K.to_dict(), sort_keys=True),
                k.T.tobytes(), k.state, k.depth_kind, k.k_used, k.median_depth,
                json.dumps(k.prior, sort_keys=True, default=str),
                None if f is None else (self._digest(f.kps), self._digest(f.desc)),
                self._digest(k.kdepth), self._digest(k.grid),
                None if k.K_grid is None else json.dumps(k.K_grid.to_dict(), sort_keys=True),
                k.sigma_pos_m, k.sigma_rot_deg, k.seed, k.seed_sigma, self._yaw_sigma(k))

    def _prepare(self, f: FrameIn) -> _Prep:
        """A frame's features, its scene distance (depth image, else, for a suspicious frame,
        its monocular depth: too_close) and retrieval descriptor (frames without a prior)."""
        scene = _median(f.depth)
        mono = None
        if scene is None and f.mono is not None and (f.prior is None or f.check_close):
            mono = f.mono()
            if f.check_close:
                d = _median(mono[0])
                scene = None if d is None else d * self.scale.k
        feats = f.feats if f.feats is not None else features(f.rgb, f.ignore)
        return _Prep(feats, scene, scene is not None and scene < TOO_CLOSE_M,
                     None if mono is None else mono[2])

    def _snapshot(self) -> dict[str, Any]:
        """What registering a job changes in the map (``_restore``): the keyframes and the
        state of the stored ones, the scale evidence, the drift and the origin's records."""
        return {"keyframes": list(self.keyframes), "added": list(self._added),
                "next_id": self.next_id, "scale": copy.deepcopy(self.scale),
                "drift": copy.deepcopy(self.drift), "bias": list(self.bias),
                "origin": (self.created_with, self.origin_c, self.origin_height_m),
                "report": (self.prior_disagreement_deg, list(self.reregistered),
                           list(self.height_inconsistent), list(self.floor_inconsistent)),
                "defer": None if self._defer is None else list(self._defer),
                "job": (set(self._evidence_from), copy.deepcopy(self._rereg_by),
                        dict(self._rereg_state)),
                "stored": [(k, k.T.copy(), k.sigma_pos_m, k.sigma_rot_deg, k.state, k.method,
                            k.inliers, k.rgb, k.reason, k.height_ok, k.seed, k.seed_sigma,
                            k.floor_state(),
                            copy.deepcopy(k.placed), k.own_sp)
                           for k in self.keyframes]}

    def _restore(self, snap: dict[str, Any]) -> None:
        self.keyframes, self._added = list(snap["keyframes"]), list(snap["added"])
        self.next_id, self.bias = snap["next_id"], list(snap["bias"])
        self.scale, self.drift = copy.deepcopy(snap["scale"]), copy.deepcopy(snap["drift"])
        self.created_with, self.origin_c, self.origin_height_m = snap["origin"]
        d, r, h, fi = snap["report"]
        self.prior_disagreement_deg, self.reregistered, self.height_inconsistent = \
            d, list(r), list(h)
        self.floor_inconsistent = list(fi)
        self._defer = None if snap["defer"] is None else list(snap["defer"])
        ev, by, st = snap["job"]
        self._evidence_from, self._rereg_by, self._rereg_state = set(ev), copy.deepcopy(by), \
            dict(st)
        for k, T, sp, sr, state, method, n, rgb, reason, h_ok, seed, seed_s, fl, placed, own \
                in snap["stored"]:
            k.placed, k.own_sp = copy.deepcopy(placed), own
            k.T, k.sigma_pos_m, k.sigma_rot_deg, k.state, k.method = T.copy(), sp, sr, state, method
            k.inliers, k.rgb, k.reason, k.height_ok = n, rgb, reason, h_ok
            k.seed, k.seed_sigma = seed, seed_s
            k.set_floor_state(fl)

    def _keep(self, f: FrameIn, pr: _Prep, pl: Placement,
              progress: Callable[[str], None]) -> Keyframe:
        """Store a placed frame as a keyframe (``add``): its depth (a depth image; else its
        monocular depth brought onto the map's scale, its camera height refining that scale)
        and, registered with a depth image, its depth's residual against the map."""
        t = time.perf_counter()
        depth, Kg, kind, desc = self._keyframe_depth(f)
        raw = self.scale.k  # a monocular depth over its raw depth (``add``)
        if kind == "sensor" and pl.status == "registered" and pl.lifted is not None:
            assert pl.T is not None
            # the depth image against the map's lifted points: its source's residual
            a = depth_alignment(pl.T if pl.align_T is None else pl.align_T, *pl.lifted,
                                depth, Kg, f.K)
            if a is not None:
                self.scale.depth_residuals.setdefault("sensor", []).append(math.log(a))
                del self.scale.depth_residuals["sensor"][:-MAX_EVIDENCE]
                self._evidence_from.add(f.name)
        if kind == "mono" and pl.status == "registered":
            assert pl.T is not None
            # its own scale brought onto the map's (the monocular model's metres vary from
            # frame to frame), on the points lifted at the map's current scale
            a = None
            if pl.lifted is not None:
                a = depth_alignment(pl.T if pl.align_T is None else pl.align_T,
                                    *pl.lifted, depth, Kg, f.K)
                if a is not None:
                    depth = (depth * a).astype(np.float32)
                    raw *= a
            depth, raw = self.refine_scale(f, pl.T, pl.own_sigma_pos() or 0.0, depth, Kg, raw, a)
        kf = self.add(f, pr.feats, pl, depth, Kg, kind, desc, raw)
        progress(f"{f.name}: {pl.status} ({pl.method}, {pl.inliers} inliers)")
        self._keep_s += time.perf_counter() - t
        return kf

    @staticmethod
    def _trusted(f: FrameIn) -> bool:
        return f.prior is not None and f.prior["trust"] in ("metric", "drifting")

    def _register_job(self, frames: list[FrameIn], prep: list[_Prep],
                      forced: dict[int, Placement], progress: Callable[[str], None]
                      ) -> dict[int, Placement]:
        """One registration of the job over its match graph (map.md §2), the ``forced``
        frames (left out of the drift fit) rejected as given:

        1. without a confirmed keyframe, the origin (``_origin``): the first frame with a prior
           in canonical order (name, camera) that passes the checks, the ones before it kept at
           their priors; without any prior, the first frame in canonical order (map.md §1);
        2. rounds (``_rounds``): every frame not yet registered is placed against the confirmed
           keyframes as they stand, and those that register become references together;
        3. a component the confirmed map does not reach is placed by its own priors: a frame
           with a prior and no image pose seeds it at its prior, and stays registered when
           another frame registers through it (else it is undone);
        4. what never registered keeps its last placement: kept at its prior (stored, never a
           reference) or rejected.

        The result depends on the frames, not their request order (canonical order wherever an
        order matters). The pose duplicates are decided after it, once (``end_job``)."""
        out = {i: copy.copy(pl) for i, pl in forced.items()}
        pending = [i for i in range(len(frames)) if i not in forced]
        mine: list[tuple[FrameIn, Placement, Features]] = []
        self._mine = mine  # the cross-engine retries check against them (``retry_kept``)
        kept_before = [k for k in self.keyframes if not k.usable()]
        if not self.confirmed():
            self._origin_of(frames, prep, pending, out, progress)
        results: dict[int, Placement] = {}
        seen: dict[int, tuple[str, ...]] = {}
        self._rounds(frames, prep, pending, out, results, seen, mine, kept_before, progress)
        tried: set[int] = set()
        while True:
            seeds = [i for i in sorted(pending, key=lambda j: _order(frames, j))
                     if i not in tried and self._trusted(frames[i])
                     and results[i].detail == "no_image_pose"]
            if not seeds:
                break
            s = seeds[0]
            tried.add(s)
            snap = self._snapshot()
            before = (dict(results), dict(seen), list(mine), dict(out))
            pl = self._seed(frames[s])
            kf = self._keep(frames[s], prep[s], pl, lambda _: None)
            assert pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
            # what registers through it is floored by its prior's sigmas (``_seed_floor``)
            kf.seed, kf.seed_sigma = kf.id, (pl.sigma_pos_m, pl.sigma_rot_deg)
            rest = [i for i in pending if i != s]
            if self._rounds(frames, prep, rest, out, results, seen, mine, kept_before, progress):
                # the seed placed again against what registered since: an image pose when the
                # images now give it one (its prior was only the component's start)
                out[s] = results[s] = self._unseed(frames[s], prep[s], pl, kf, mine)
                pending = rest
                progress(f"{frames[s].name}: registered ({out[s].method})")
                continue
            self._restore(snap)
            results, seen, mine, out = before[0], before[1], before[2], before[3]
        for i in sorted(pending, key=lambda j: _order(frames, j)):
            out[i] = results.get(i) or Placement(frames[i].name, "rejected", "no_overlap")
            if out[i].status == "kept_at_prior":
                self._keep(frames[i], prep[i], out[i], progress)
        # a frame the drift fit left out without a measurable pose: kept at its prior
        # (``_drift_outliers``), stored as every kept frame
        for i in sorted(forced, key=lambda j: _order(frames, j)):
            if out[i].status == "kept_at_prior":
                self._keep(frames[i], prep[i], out[i], progress)
        self._link_kept(frames, prep, out)
        return out

    def _link_kept(self, frames: list[FrameIn], prep: list[_Prep],
                   out: dict[int, Placement]) -> None:
        """Every frame of the job that ends ``kept_at_prior`` (whatever the path: a failed
        check, the distance limit, kept before the origin, a drift outlier) with a usable link
        to a frame confirmed now is kept at the linked pose (map.md §1 "Body links", kept
        frames; ``_finish_link``), its keyframe with it."""
        for i, pl in out.items():
            f = frames[i]
            if pl.status != "kept_at_prior" or f.body is None or f.body.motion is None:
                continue
            ln = self._linked(f, prep[i].feats)
            assert ln is not None
            out[i] = pl = self._finish_link(pl, ln)
            k = self.keyframe(pl.keyframe or "")  # every kept frame is stored (``_keep``)
            assert k is not None and pl.T is not None and pl.sigma_pos_m is not None \
                and pl.sigma_rot_deg is not None
            self.set_pose(k, pl)

    def _origin_of(self, frames: list[FrameIn], prep: list[_Prep], pending: list[int],
                   out: dict[int, Placement], progress: Callable[[str], None]) -> None:
        """The origin of a map without a confirmed keyframe (``_register_job`` step 1), taken
        out of ``pending``; when no frame with a prior can be it (a map holding only kept
        frames), every frame left is rejected ``no_overlap``."""
        trusted = [i for i in pending if self._trusted(frames[i])]
        if trusted or self.keyframes:
            for i in sorted(trusted, key=lambda j: _order(frames, j)):
                pl = self._origin(frames[i], prep[i].close, prep[i].scene)
                pending.remove(i)
                out[i] = pl
                self._keep(frames[i], prep[i], pl, progress)
                if pl.status == "registered":
                    return
            for j in pending:  # nothing to register on
                out[j] = Placement(frames[j].name, "rejected", "no_overlap")
            pending.clear()
            return
        # the first camera, in canonical name order (map.md §1, §2)
        for i in sorted(pending, key=lambda j: _order(frames, j)):
            pl = self._origin(frames[i], prep[i].close, prep[i].scene)
            pending.remove(i)
            out[i] = pl
            if pl.status != "rejected":
                self._keep(frames[i], prep[i], pl, progress)
                return

    def _seed_floor(self, pl: Placement) -> tuple[str, tuple[float, float]] | None:
        """A seeded component's sigma floor (map.md §2 match graph, step 2; P13): a placement
        whose references (``Placement.refs``) are all in seeded components reports the seed
        prior's sigma combined with its own (root sum of squares: never tighter than the seed
        prior's), whatever the engine or pass; returns the seed it joins, for its keyframe. A
        placement that also rests on a confirmed keyframe outside them links those components
        to the map: their floor ends (``Keyframe.seed`` cleared), and it is not floored."""
        ks = [k for r in pl.refs for k in [self.keyframe(r)] if k is not None and k.usable()]
        seeded = [k for k in ks if k.seed is not None and k.seed_sigma is not None]
        if not seeded:
            return None
        if len(seeded) < len(ks):
            gone = {k.seed for k in seeded}
            for k in self.keyframes:
                if k.seed in gone:
                    k.seed = k.seed_sigma = None
            return None
        k0 = max(seeded, key=lambda k: (k.seed_sigma or (0.0, 0.0), k.id))
        assert k0.seed is not None and k0.seed_sigma is not None
        assert pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
        sp, sr = k0.seed_sigma
        pl.sigma_pos_m = round(math.hypot(sp, pl.sigma_pos_m), 4)
        pl.sigma_rot_deg = round(math.hypot(sr, pl.sigma_rot_deg), 3)
        return k0.seed, (sp, sr)

    def _unseed(self, f: FrameIn, pr: _Prep, seed: Placement, kf: Keyframe,
                mine: list[tuple[FrameIn, Placement, Features]]) -> Placement:
        """A component's seed once frames registered through it (``_register_job`` step 3):
        placed again against the confirmed keyframes but its own (``place``). When its images
        now give it a pose (the distance limit as in ``_rounds``), its keyframe takes that
        image pose and its sigmas (the seed floor, ``_seed_floor``: a pose resting on a
        confirmed keyframe outside the component links it to the map) and that placement is
        its own, checked against the job's other frames with a prior (``_checked``) and its
        scale evidence recorded as any registered frame's; else it stays at its prior, the
        seed."""
        cands = [k for k in self.candidates_for(f, pr.descriptor, self._predict(f))
                 if k is not kf]
        if not cands:
            return seed
        pl = self.place(f, pr.feats, pr.descriptor, cands=cands)
        if pl.status != "registered" or (pr.close and pl.inliers < TOO_CLOSE_INLIERS):
            return seed
        pl = self._checked(f, pl, mine, pr.feats)
        if not pr.close:
            self._evidence(f, pl)
        assert pl.T is not None and pl.sigma_pos_m is not None and pl.sigma_rot_deg is not None
        floor = self._seed_floor(pl)
        self.set_pose(kf, pl)
        kf.method, kf.inliers = pl.method or "pnp", pl.inliers
        if floor is None:  # its pose rests on confirmed keyframes outside: the component links
            for k in self.keyframes:
                if k.seed is not None and k.seed == kf.id:
                    k.seed = k.seed_sigma = None
        kf.height_ok = self.height_consistent(f, pl)
        self.height_inconsistent = [n for n in self.height_inconsistent if n != kf.name] + (
            [] if kf.height_ok else [kf.name])
        # the floor check at its image pose (map.md §2)
        self.floor_inconsistent = [n for n in self.floor_inconsistent if n != kf.name]
        self._recheck_floor(kf)
        pl.keyframe = kf.id
        log.info("%s: a component's seed, placed by its images now (%s)", f.name, pl.method)
        return pl

    def _seed(self, f: FrameIn) -> Placement:
        """A component's seed (``_register_job`` step 3): registered at its prior as placed,
        with the prior's sigmas, prior residual 0."""
        kept = self.kept_at(f, "no_overlap", 0)
        assert kept.T is not None
        return Placement(f.name, "registered", None, kept.T, kept.sigma_pos_m,
                         kept.sigma_rot_deg, 0, "prior", (0.0, 0.0), has_prior=True,
                         prior_share=(1.0, 1.0))

    def _rounds(self, frames: list[FrameIn], prep: list[_Prep], pending: list[int],
                out: dict[int, Placement], results: dict[int, Placement],
                seen: dict[int, tuple[str, ...]], mine: list[tuple[FrameIn, Placement, Features]],
                kept_before: list[Keyframe], progress: Callable[[str], None]) -> bool:
        """Rounds over the match graph (``_register_job`` step 2) until one registers nothing:
        in canonical order, each frame of ``pending`` is placed against the confirmed keyframes
        as they stand (again only when its candidates changed since its last placement), a
        frame without a prior joining a standpoint, the distance limit applied; one that
        registers becomes a reference at once (``_checked``, its scale evidence,
        ``_keep``) and leaves ``pending``. After each round the stored kept keyframes the new
        ones overlap are placed again (``reregister``), confirmed ones becoming references too.
        A frame that fails in one round is placed again in the next against what registered
        since: the fixed point does not depend on the request order. Returns whether any frame
        registered."""
        grown = False
        while pending:
            added = []
            for i in sorted(pending, key=lambda j: _order(frames, j)):
                f, pr = frames[i], prep[i]
                pred = self._predict(f)
                cands = self.candidates_for(f, pr.descriptor, pred)
                ids = tuple(k.id for k in cands) + self._link_key(f)[:1]
                if i in results and seen.get(i) == ids:
                    continue  # nothing new to match: as it was
                seen[i] = ids
                pl = self._place_cached(i, f, pr, pred, cands)
                if f.prior is None and pl.status == "registered" and pl.method != "linked" \
                        and self.standpoint is not None:
                    pl = self.standpoint(f, pr.feats, pl)
                # the 300-inlier exemption counts image feature inliers only (api.md §4)
                if pr.close and pl.inliers < TOO_CLOSE_INLIERS:
                    pl = self._too_close(f, pl, pr.scene)
                    ln = self._linked(f, pr.feats)
                    if ln is not None:  # kept: at the linked pose (oms/2.15)
                        pl = self._finish_link(pl, ln)
                results[i] = pl
                if pl.status != "registered":
                    continue
                pending.remove(i)
                pl = self._checked(f, pl, mine, pr.feats)
                if not pr.close:
                    self._evidence(f, pl)
                out[i] = results[i] = pl
                added.append(self._keep(f, pr, pl, progress))
            if not added:
                break
            grown = True
            self.reregistered += self.reregister([k for k in kept_before if not k.usable()],
                                                 added)
        return grown

    def _place_cached(self, i: int, f: FrameIn, pr: _Prep,
                      pred: tuple[Array, float, float] | None, cands: list[Keyframe]
                      ) -> Placement:
        """``place`` of job frame ``i``, once per prediction, candidate set (their ids, names
        and poses) and map depth scale (its factor, source and sigma: the lifted points, sigmas
        and scale evidence depend on it): a drift pass that predicts it as before, on the same
        scale, reuses it. A copy each time (its fields are reassigned, never changed in place,
        by the steps after)."""
        key = (i, id(f), id(pr.feats),
               None if pred is None else (pred[0].tobytes(), pred[1], pred[2]),
               tuple(self._kf_state(k) for k in cands),
               (self.scale.k, self.scale.source, self.scale.sigma_rel), self._link_key(f))
        got = self._placed.get(key)
        if got is None or got[0] is not f:  # (the frame kept with it: its id stays its own)
            got = self._placed[key] = (f, self.place(f, pr.feats, pr.descriptor, cands=cands))
        return copy.copy(got[1])

    def _drift_evidence(self, frames: list[FrameIn], out: dict[int, Placement]
                        ) -> list[_DriftObs]:
        """The job's frames with a drifting prior whose images give a pose of their own
        (registered, rejected ``prior_conflict``, or kept ``conflict_unsupported`` when it can
        support an estimate: ``_can_support``, map.md §1 "even if it conflicts"): the drift
        fit's observations."""
        obs = []
        for i, f in enumerate(frames):
            pl = out.get(i)
            if pl is None or f.prior is None or f.prior["trust"] != "drifting" \
                    or pl.image_method() == "linked" or prior_epoch(f.prior) != self.drift.epoch:
                # a linked pose, a kept frame's too, is its partner's plus the link (map.md §1,
                # oms/2.15); a prior of another odometry epoch than the estimate's is placed as
                # sent and gives no drift evidence (map.md §1 "Odometry epochs", oms/2.18)
                continue
            if pl.status == "registered" and pl.method in PRIOR_PLACED:
                # the origin or a component seed placed at its prior has no independent
                # image-only pose: it never enters the fit (map.md §1 "Drift estimate")
                continue
            if (pl.status == "registered" or pl.reason == "prior_conflict"
                    or (pl.detail == "conflict_unsupported"
                        and (_can_support(pl) or f.name in self._held_names))) \
                    and pl.align_T is not None and pl.image_sigmas is not None:
                T, sh = pl.align_T, pl.image_sigmas
            else:
                continue
            obs.append(_DriftObs(i, f.name, T, np.asarray(f.prior["T_map_cam"], np.float64),
                                 _prior_sigmas(f.prior), sh, pl.image_method() == "rotation", pl,
                                 _tilt_sigma(f.prior)))
        return obs

    def _fit_drift(self, frames: list[FrameIn], out: dict[int, Placement], used: Drift
                   ) -> tuple[Drift | None, dict[int, Placement]]:
        """The robust drift estimate (map.md §1 "Drift estimate") over the job's image-confirmed
        drifting-prior frames (``_drift_evidence``): the estimate in force (``used``) and one
        trial per observation (that frame as the reference) each count the observations within
        ``K_SIGMA`` × sqrt(σ_prior² + σ_hypothesis²) of their prediction (position and
        rotation); the trial with the most, refined over them (``_refined_drift``), replaces
        the estimate in force only when it has more. A change larger than ``K_SIGMA`` × its own
        sigma (``_drift_sigma``), and a first estimate (a map whose frame no drifting prior fixed,
        before its first), need min(``DRIFT_MIN_SUPPORT``, n) supporting inliers, n the job's
        drifting-prior frames that can support it, whatever their status (``_can_support``),
        ``DRIFT_SUPPORT_SHARE`` of those n, and never one alone (``DRIFT_NEVER_ALONE``). A
        refused first estimate leaves the drift at the identity (priors as sent, with their
        sigmas): only the frames that conflict with their priors under it are rejected. Returns
        the new estimate (None: the one in force stays) and the observations it leaves out,
        each a ``prior_conflict`` rejection."""
        every = self._drift_evidence(frames, out)
        able = {i for i, pl in out.items() for p in [frames[i].prior]
                if p is not None and p["trust"] == "drifting" and _can_support(pl)
                and prior_epoch(p) == used.epoch}  # oms/2.18: a stale epoch's frame, none
        if not every:
            self._held, self._rule = [], (False, [], [])
            return None, {}
        if self._reanchor(every, able, used):
            # an unsignalled re-anchor (map.md §1 "Odometry epochs"): restart, no change fitted
            self._held, self._rule = [], (False, [], [])
            self.reanchored = "detected"
            return Drift(odo_scale=self.fixed_odo() or 1.0, epoch=used.epoch), {}
        # no correction from one view (map.md §1, oms/2.13): a frame moving its prior beyond the
        # prior's own sigma without enough independent views agreeing is held out of the fit
        held = self._one_view_rule(every, used)
        held_out = _drift_outliers(used, [o for o in every if o.index in held], set())
        obs = [o for o in every if o.index not in held]
        got_fit, outliers = self._fit_obs(obs, able, used)
        return got_fit, {**outliers, **held_out}

    @staticmethod
    def _reanchor(obs: list[_DriftObs], able: set[int], used: Drift) -> bool:
        """Whether the job shows an unsignalled re-anchor of the odometry (map.md §1
        "Odometry epochs", oms/2.18): under a drift estimate, at least ``DRIFT_MIN_SUPPORT`` of
        its frames that can support an estimate, and more than half of them, have points-fit
        image poses within the conflict bound of their priors as sent and beyond it of their
        priors as placed. "Them" are all the frames that can support an estimate (``able``),
        a rotation-only one included, though only a points fit (a kept frame's image-only one
        too) can be a hit."""
        if used.ref_T is None:
            return False
        sup = [o for o in obs if o.index in able and not o.rotation_only]
        return reanchored([reanchor_hit(o.T, o.P, o.sigma_prior, o.sigma_image, o.sigma_tilt,
                                        used.predict(o.P, *o.sigma_prior, o.sigma_tilt))
                           for o in sup], len(able))

    def _one_view_rule(self, obs: list[_DriftObs], used: Drift) -> set[int]:
        """The frames the one-view rule holds (map.md §1 "No correction from one view",
        oms/2.13): those of ``obs`` whose image-only pose moves their prior beyond the prior's
        own sigma from where the estimate in force (``used``) places it (``_correction``) without
        ``DRIFT_AGREE_MIN`` independent views agreeing (``_agreeing``), the views the job's
        observations and the earlier jobs' held ones (``Drift.pending``). Records them for
        ``_close_drift`` (``_held``), their names for the next pass (``_held_names``) and the
        report (``_rule``: whether it held one, the views agreeing on the largest correction
        tested, and the kept views that agreed on an allowed one, consumed)."""
        # every observation is an independent image-only pose (``_drift_evidence``): a frame
        # kept at its prior with one (method ``prior``) included
        views = [DriftView.of(o) for o in obs]
        pool = views + [v for v in used.pending if v.name not in {w.name for w in views}]
        held: set[int] = set()
        largest: tuple[float, list[str]] | None = None
        consumed: list[str] = []
        for o in sorted(obs, key=lambda o: o.name):
            size = _correction(used, o)
            if size is None:
                continue
            # a pose resting on many off-floor inliers and no rival is evidence of its own
            share = o.pl.inlier_floor_share or 0.0
            if o.pl.inliers * (1.0 - share) >= MEASURABLE_INLIERS and not o.pl.rival:
                continue
            agree = _agreeing(DriftView.of(o), pool, used.odo_scale)
            names = sorted(v.name for v in agree)
            if largest is None or size > largest[0]:
                largest = (size, names)
            if len(_independent(agree)) >= DRIFT_AGREE_MIN:
                consumed += [v.name for v in agree]
                continue
            held.add(o.index)
            log.info("%s: its image pose moves its drifting prior by %.3f, beyond the prior's "
                     "sigma, and %d independent views agree (needs %d): held as a prior "
                     "conflict", o.name, size, len(_independent(agree)), DRIFT_AGREE_MIN)
        self._held = [DriftView.of(o) for o in obs if o.index in held]
        self._held_names = {o.name for o in obs if o.index in held}
        self._rule = (bool(held), [] if largest is None else largest[1], consumed)
        return held

    def _fit_obs(self, obs: list[_DriftObs], able: set[int], used: Drift
                 ) -> tuple[Drift | None, dict[int, Placement]]:
        """``_fit_drift``'s fit over the observations ``obs`` the one-view rule left in."""
        base = _drift_inliers(used, obs)
        best, best_in = None, base
        sent = (0.0, 0.0)  # the best trial's reference prior's sigmas
        for o in sorted(obs, key=lambda o: o.name):
            trial = Drift(o.T, o.P, used.odo_scale, epoch=used.epoch)
            got = _drift_inliers(trial, obs)
            if len(got) > len(best_in):
                best, best_in, sent = trial, got, o.sigma_prior
        if best is None:
            return None, _drift_outliers(used, obs, base)
        fitted = _refined_drift(best, [o for o in obs if o.index in best_in])
        # a first estimate, when the map has none yet (the identity: a map created with
        # drifting priors, or restarted in a new odometry epoch, included), needs the same
        # robust support as a large change (map.md §1 "Drift estimate")
        previous = used.ref_T is not None
        ref = best.ref_prior
        assert ref is not None
        dp, dr = pose_residual(fitted.predict(ref, 0.0, 0.0)[0], used.predict(ref, 0.0, 0.0)[0])
        sp, sr = _drift_sigma([o for o in obs if o.index in best_in])
        large = dp > K_SIGMA * sp or dr > K_SIGMA * sr
        # robust support (map.md §1): the inliers that can support it, at least min(3, n) of the
        # n that can, at least half of them, never one alone
        n, got_n = len(able), len(best_in & able)
        # the earlier jobs' held views that agreed on this job's correction support it too (map.md
        # §1, oms/2.13): a robot sending one frame per job is not refused for being alone
        kept = len({v.name for v in used.pending} & set(self._rule[2]))
        n, got_n = n + kept, got_n + kept
        supported = got_n >= max(min(DRIFT_MIN_SUPPORT, n), DRIFT_NEVER_ALONE) \
            and got_n >= DRIFT_SUPPORT_SHARE * n
        if (large or not previous) and not supported:
            log.info("drift change of %.3f m / %.2f deg refused: %d of %d frames support it",
                     dp, dr, got_n, n)
            return None, _drift_outliers(used, obs, base)
        fitted.fit_sigma = (sp, sr)
        within = [o for o in obs if o.index in best_in]
        fitted.sigma = _first_sigma(within)
        fitted.sent, fitted.made = sent, {o.name for o in within}
        fitted.support = [o.P[:3, 3].tolist() for o in obs if o.index in best_in]
        fitted.pending = list(used.pending)
        return fitted, _drift_outliers(fitted, obs, best_in)

    def _close_drift(self, frames: list[FrameIn], out: dict[int, Placement], used: Drift
                     ) -> None:
        """The drift estimate after the job: the one the job was registered under, then each
        registered view (``_drift_evidence``: a drifting frame with an independent image-only
        pose) in canonical order (map.md §2: the request order never matters) as the new
        reference and a supporting frame (``Drift.confirm``: its odometry-scale evidence); the
        reference pose at the last one's prior is then the weighted fit over the views and the
        estimate in force (``_closed_drift``, map.md §1 "Closing a job"), not its committed
        pose. A job without views leaves the estimate as it is."""
        self.drift = copy.deepcopy(used)
        obs = sorted((o for o in self._drift_evidence(frames, out)
                      if o.pl.status == "registered"), key=lambda o: _order(frames, o.index))
        for o in obs:
            assert o.pl.T is not None
            self.drift.confirm(o.pl.T, o.P, self.fixed_odo())
            self.drift.sent = o.sigma_prior
        if obs:
            _closed_drift(self.drift, used, [o for o in obs if o.name not in used.made])
        self.drift.made = set()
        # the views the one-view rule held are kept for later jobs, those that agreed on an
        # allowed correction consumed (map.md §1, oms/2.13)
        gone = set(self._rule[2]) | {v.name for v in self._held}
        self.drift.pending = [*(v for v in self.drift.pending if v.name not in gone),
                              *self._held][-DRIFT_PENDING_MAX:]

    def keyframe(self, kid: str) -> Keyframe | None:
        """The keyframe of id ``kid``, or None."""
        return next((k for k in self.keyframes if k.id == kid), None)

    def _origin(self, f: FrameIn, close: bool, scene: float | None) -> Placement:
        """A frame placed while the map has no image-confirmed keyframe (map.md §1): with a
        prior, at it (the priors' frame is the map frame): registered as the origin, or kept at
        it when its image failed a check or it is too close (api.md §4, the first failing check
        in the order of ``FrameIn.unconfirmed``, then ``too_close``); without one, the first
        camera (``first_camera``), rejected ``too_close`` when too close."""
        p = f.prior
        if p is not None and p["trust"] in ("metric", "drifting"):
            P = np.asarray(p["T_map_cam"], np.float64)
            sp, sr = _prior_sigmas(p)
            if self.created_with is None:
                self.created_with = p["trust"]
                self.origin_c = P[:3, 3].copy()
                self.origin_epoch = prior_epoch(p)
            if f.unconfirmed is not None or close:
                return self.kept_at(f, f.unconfirmed or "too_close", 0,
                                    scene if f.unconfirmed is None else None)
            return Placement(f.name, "registered", None, P, sp,
                             sigmas.axes_rms(sr, _tilt_sigma(p)), 0, "origin", (0.0, 0.0),
                             has_prior=True, prior_share=(1.0, 1.0))
        if close:  # an origin has no inliers: too close, it cannot be registered
            return Placement(f.name, "rejected", "too_close", scene_m=scene)
        h = f.height_m if f.height_m is not None and f.height_m > 0 else None
        self.created_with, self.origin_height_m = "none", h
        P = first_camera(None if f.mono is None else f.mono()[3], h)
        return Placement(f.name, "registered", None, P, MIN_SIGMA_POS_M, MIN_SIGMA_ROT_DEG, 0,
                         "origin", None)

    def _too_close(self, f: FrameIn, pl: Placement, scene: float | None) -> Placement:
        """A placed frame within the distance limit with fewer than ``TOO_CLOSE_INLIERS``
        inliers (api.md §4): kept at its prior when it has one, its reason the check its image
        failed, else ``too_close``; rejected ``too_close`` without one."""
        pred = self._predict(f)
        if pred is None:
            return Placement(f.name, "rejected", "too_close", inliers=pl.inliers, scene_m=scene)
        # the check wins the reason only: its image pose's conflict with the prior shows in its
        # detail (api.md §4, P30c)
        detail = CONFLICT_DETAIL if pl.detail == CONFLICT_DETAIL or (
            pl.status == "rejected" and pl.reason == "prior_conflict") else \
            LOOSE_DETAIL if pl.detail == LOOSE_DETAIL else None
        if f.unconfirmed is not None:
            return self.kept_at(f, f.unconfirmed, pl.inliers, pred=pred, detail=detail)
        return self.kept_at(f, "too_close", pl.inliers, scene, pred=pred, detail=detail)

    def overlaps(self, kept: Keyframe, other: Keyframe) -> bool:
        """Whether a new keyframe ``other`` makes a stored kept one eligible for re-registration
        (map.md §2): their matches (``epipolar``) hold at least the registration minimum
        ``MIN_INLIERS`` of inliers and cover at least ``REREGISTER_OVERLAP`` of the kept frame's
        image (the overlap of map.md §1 with the kept frame as the reference, ``cell_share``).
        Every new frame is matched: the kept frame's pose is a prior, which re-registration
        exists to correct, so no pose test chooses the pairs."""
        self._load_kf(kept)
        if kept.feats is None or other.feats is None:
            return False
        e = self._epipolar(kept.feats, kept.K, other.feats, other.K, MIN_INLIERS)
        return e is not None and cell_share(e.ua, kept.K) >= REREGISTER_OVERLAP

    def reregister(self, kept: list[Keyframe], new: list[Keyframe]) -> list[dict[str, Any]]:
        """The stored ``kept_at_prior`` keyframes ``kept`` that a new image-confirmed keyframe
        of ``new`` overlaps (``overlaps``), each placed again against the confirmed map
        (``place``, from its pose as kept, no scale evidence: map.md §2). One whose images now
        confirm it takes its registered pose and sigmas, becomes confirmed and is fused (its
        depth as stored, at the map's scale now). One a second registration of the job leaves
        out (``_no_rereg``) stays kept. Returns one ``{name, keyframe,
        displacement_m, displacement_deg}`` per keyframe confirmed: how far confirmation moved
        it from its prior-placed pose."""
        out: list[dict[str, Any]] = []
        for kf in kept:
            if kf.usable() or kf.prior is None or kf.id in self._no_rereg:
                continue
            by = next((n.id for n in new if self.overlaps(kf, n)), None)
            if by is None:
                continue
            got = self._place_again(kf)
            if got is None:
                continue
            pl, rgb = got
            # what it rests on, and its state before (a pose duplicate undoes it: map.md §2)
            self._rereg_by[kf.id] = {by, *pl.refs}
            self._rereg_state[kf.id] = (kf.T.copy(), kf.sigma_pos_m, kf.sigma_rot_deg,
                                        kf.state, kf.method, kf.inliers, kf.rgb, kf.reason,
                                        kf.height_ok, kf.seed, kf.seed_sigma,
                                        kf.floor_state(),
                                        # its placement record as stored (``set_pose``)
                                        (kf.own_sp, copy.deepcopy(kf.placed)))
            assert pl.T is not None and pl.sigma_pos_m is not None \
                and pl.sigma_rot_deg is not None
            seed = self._seed_floor(pl)  # through a seeded component: its floor
            # the too-close exception: its depth is in the cloud already, its detections in the
            # objects
            had, had_objects = kf.contributes(), kf.detects()
            dp, dr = pose_residual(kf.T, pl.T)
            self.set_pose(kf, pl)
            kf.state, kf.method, kf.inliers = "fused", pl.method or "pnp", pl.inliers
            kf.rgb, kf.reason = rgb, None
            kf.seed, kf.seed_sigma = seed or (None, None)
            # the height gate at its confirmed pose (map.md §2; its image-only pose when its
            # sent height was a z measurement of it)
            kf.height_ok = self.placement_gate(kf.height_m, kf.height_sigma_m, pl)
            if not kf.height_ok and kf.name not in self.height_inconsistent:
                self.height_inconsistent.append(kf.name)
            if not had:  # the floor check at its confirmed pose (map.md §2)
                self._recheck_floor(kf)
            ref = self._grid(kf, content=True)
            if not had and ref is not None and kf.depth_kind != "none" and kf.K_grid is not None:
                self._fuse_later(kf, rgb, None, ref.depth, kf.K_grid)
            out.append({"name": kf.name, "keyframe": kf.id, "displacement_m": round(dp, 4),
                        "displacement_deg": round(dr, 3), "content": had,
                        "objects": had_objects})
            log.info("%s: re-registered (%.3f m, %.2f deg from its prior)", kf.name, dp, dr)
        return out

    def retry_kept(self, kept: list[tuple[FrameIn, Keyframe]], new: list[Keyframe]
                   ) -> dict[str, Placement]:
        """The running job's own frames with a prior that ended ``kept_at_prior`` for want of an
        image pose (``no_overlap``), placed again once other job frames registered after them
        (``new``: those of another engine, MapAnything): one more round of the match graph
        (map.md §2, a job frame is an edge once it is registered), in canonical order, repeated
        until a pass confirms nothing new (a fixed point: a frame linked to the map only through
        one confirmed later in the same pass is tried again). A frame is placed again only when
        one of ``new``, or a frame confirmed here, is among its candidates. One that registers
        goes through the prior checks against the job's other frames (``_checked``:
        ``_against_priors``), records its scale evidence, takes its pose and sigmas and is
        fused (``Keyframe.contributes``; the job's pose-duplicate pass follows, ``end_job``).
        One whose images now give a pose that fails the prior checks takes that verdict
        (api.md §4, P16): rejected ``prior_conflict`` (its keyframe dropped) or kept with
        ``detail`` ``conflict_unsupported`` / ``loose_image_pose``. Returns the new placements
        by frame name. Frames kept for a failed check, or too close, stay kept. The drift fit
        over the job with these frames follows (``plan_drift_rerun``)."""
        ids = {k.id for k in new}
        out: dict[str, Placement] = {}
        tried: dict[str, frozenset[str]] = {}
        grown = True
        while grown:
            grown = False
            for f, kf in sorted(kept, key=lambda t: (natural_key(t[0].name), t[0].camera_id)):
                if (f.name in out and out[f.name].status != "kept_at_prior") or kf.usable() \
                        or f.unconfirmed is not None or kf.reason != "no_overlap" \
                        or tried.get(f.name) == frozenset(ids):
                    continue
                tried[f.name] = frozenset(ids)
                grown |= self._retry_one(f, kf, ids, out)
        return out

    def _retry_one(self, f: FrameIn, kf: Keyframe, ids: set[str], out: dict[str, Placement]
                   ) -> bool:
        """One kept job frame placed again (``retry_kept``): whether it registered (its
        keyframe id joins ``ids``, its placement into ``out``; a new verdict without a
        registration too)."""
        self._load_kf(kf)
        assert kf.feats is not None  # a job keyframe keeps its features
        cands = self.candidates_for(f, kf.descriptor, self._predict(f))
        if not any(c.id in ids for c in cands):
            return False
        pl = self.place(f, kf.feats, kf.descriptor, cands=cands)
        drifting = f.prior is not None and f.prior["trust"] == "drifting"
        if pl.align_T is not None and drifting:
            self._retried_drifting = True  # an image pose for the drift fit
        if pl.status == "rejected":  # the images confirm a conflict (api.md §4)
            self.keyframes = [k for k in self.keyframes if k is not kf]
            self._added = [k for k in self._added if k is not kf]
            out[f.name] = pl
            return False
        if pl.status != "registered":
            if pl.detail != kf_detail(out.get(f.name)) and pl.detail != "no_image_pose":
                pl.keyframe = kf.id
                out[f.name] = pl
            return False
        pl = self._checked(f, pl, self._mine, kf.feats)
        self._evidence(f, pl)
        assert pl.T is not None and pl.sigma_pos_m is not None \
            and pl.sigma_rot_deg is not None
        seed = self._seed_floor(pl)  # through a seeded component: its floor
        self.set_pose(kf, pl)
        kf.state, kf.method, kf.inliers = "fused", pl.method or "pnp", pl.inliers
        kf.reason = None
        kf.seed, kf.seed_sigma = seed or (None, None)
        kf.height_ok = self.height_consistent(f, pl)  # its image-only pose, with a height term
        if not kf.height_ok and kf.name not in self.height_inconsistent:
            self.height_inconsistent.append(kf.name)
        self._recheck_floor(kf)  # the floor check at its confirmed pose (map.md §2)
        ref = self._grid(kf, content=True)
        if ref is not None and kf.K_grid is not None and kf.depth_kind != "none":
            self._fuse_later(kf, f.rgb, f.ignore, ref.depth, kf.K_grid)
        pl.keyframe = kf.id
        out[f.name] = pl
        ids.add(kf.id)
        return True

    def plan_drift_rerun(self, frames: list[FrameIn], pls: list[Placement]) -> bool:
        """After the cross-engine fixed point (``retry_kept``), the robust drift fit over the
        job's frames with a prior as they ended (``pls``, of ``frames``), when a retry gave a
        drifting frame an image pose (map.md §1: the estimate is fitted over every
        image-confirmed drifting frame, whichever engine's frames confirmed it). Under the
        estimate the job registered under (``_job_used``), when the fit changes it or leaves
        out a frame not already left out, the job registers once more from the fitted
        estimate with those frames forced to the fit's verdict (``_start_drift``, ``_exclude``).
        Once per job (``reran``: its ``drift``); whether it does."""
        if not self._retried_drifting or "drift" in self.reran or self._job_used is None:
            return False
        out = dict(enumerate(pls))
        got, outliers = self._fit_drift(frames, out, self._job_used)
        new = {i for i, pl in outliers.items()
               if (out[i].status, out[i].reason, out[i].detail) != (pl.status, pl.reason,
                                                                      pl.detail)}
        if got is None and not new:
            return False
        self._start_drift = got or self._job_used
        self._exclude.update({frames[i].name: pl for i, pl in outliers.items()})
        self.reran.add("drift")
        log.info("the cross-engine drift fit changed the job's: it registers once more")
        return True

    def _place_again(self, kf: Keyframe) -> tuple[Placement, NDArray[np.uint8]] | None:
        """A stored kept keyframe placed again (``reregister``): its placement when its images
        register it, with its stored image; None otherwise (its features or image missing, or
        still unconfirmed). Only images confirm it, never depth (api.md §4, map.md §2: a frame
        kept for a failed check is eligible too): it is placed without its depth image, and a
        placement by depth is no confirmation. Unconfirmed, it stays kept with its reason."""
        self._load_kf(kf)
        path = self.image_path(kf.id)
        if kf.feats is None or path is None or kf.prior is None:
            return None
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.uint8)
        prior = {"trust": kf.prior["trust"], "T_map_cam": kf.prior["T"],
                 "sigma_pos_m": kf.prior["sigma_pos_m"], "sigma_rot_deg": kf.prior["sigma_rot_deg"]}
        if kf.prior.get("sigma_tilt_deg") is not None:
            prior["sigma_tilt_deg"] = kf.prior["sigma_tilt_deg"]
        # its stored depth only tests the fit's inliers (map.md §2, oms/2.13), never confirms it;
        # a depth the floor check did not judge serves nothing (P30d)
        grid = self._grid(kf) if kf.lifts() and kf.depth_kind != "none" else None
        f = FrameIn(kf.name, kf.camera_id, rgb, kf.K, prior, None, height_m=kf.height_m,
                    height_sigma_m=kf.height_sigma_m, features_count=len(kf.feats.kps),
                    own_depth=None if grid is None or kf.K_grid is None
                    else (grid.depth, kf.K_grid, kf.depth_kind))
        pl = self.place(f, kf.feats, kf.descriptor, (kf.T, kf.sigma_pos_m, kf.sigma_rot_deg))
        # its registration re-run whole, the distance limit included (as ``_rounds``: only
        # image feature inliers count toward ``TOO_CLOSE_INLIERS``)
        scene = None if kf.median_depth is None else kf.median_depth * self._depth_factor(kf)
        if scene is not None and scene < TOO_CLOSE_M and pl.inliers < TOO_CLOSE_INLIERS:
            return None
        return (pl, rgb) if pl.status == "registered" else None

    def levels(self) -> bool:
        """Whether the running job may still level the map: a new camera-only one (map.md §1);
        a stored map is never turned."""
        return self.created_with == "none" and not self._stored_ids

    def _gravity(self) -> tuple[Array, float]:
        """The up direction of a new camera-only map from every image's gravity (``ups``, each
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
        """A new camera-only map's up from gravity and the floor plane (map.md §1): the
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
        log.info("levelled the camera-only map by %s (%.2f deg)", by, tilt)

    def _checked(self, f: FrameIn, pl: Placement,
                 mine: list[tuple[FrameIn, Placement, Features]], feats: Features) -> Placement:
        """``pl``, a registered frame with a prior checked against the update's others
        (``_against_priors``); a linked pose's rotation is its images' against its ``from`` frame
        already (oms/2.15)."""
        if pl.status == "registered" and f.prior is not None and pl.method != "linked":
            self._against_priors(f, pl, mine, feats)
        return pl

    def _against_priors(self, f: FrameIn, pl: Placement,
                        mine: list[tuple[FrameIn, Placement, Features]], feats: Features) -> None:
        """A registered frame with a prior against the earlier ones of the update (map.md §1
        "Priors against images"): for each that overlaps it by at least ``OVERLAP_MIN`` (the
        overlap of map.md §1, no named reference: the smaller of the two ``coverage``s; a pair
        is not matched only when neither frame sees any point the other matched, at the
        committed poses or at the priors, in an image widened by ``OVERLAP_VIEW_PAD`` on every
        side (``_may_overlap``): a cost limit that cannot skip a pair the check must test, as
        the committed poses carry the very rotation error it corrects), the disagreement between the images'
        relative rotation and the priors' raises ``prior_disagreement_deg``; beyond ``K_SIGMA``
        of the two priors' combined rotation sigmas on any of them, this frame's rotation is
        corrected from the images (``_corrected``), the priors weighed by their sigmas against
        what every such pair measures. Then it joins ``mine``."""
        # registered with a prior in a round: placed by its image pose (``_register``)
        assert f.prior is not None and pl.T is not None and pl.align_T is not None \
            and pl.lifted is not None and pl.image_sigmas is not None
        P = np.asarray(f.prior["T_map_cam"], np.float64)
        sr, st = _prior_sigmas(f.prior)[1], _tilt_sigma(f.prior)
        tested: list[_PairTurn] = []
        beyond = False
        for g, q, gf in mine:
            assert g.prior is not None and q.T is not None and q.align_T is not None \
                and q.lifted is not None and q.image_sigmas is not None \
                and q.sigma_rot_deg is not None
            Q = np.asarray(g.prior["T_map_cam"], np.float64)
            if not _may_overlap(pl.lifted[0], pl.T, P, f.K, q.lifted[0], q.T, Q, g.K) \
                    or min(self._coverage(feats, f.K, gf, g.K)) < OVERLAP_MIN:
                continue
            img_rel = q.align_T[:3, :3].T @ pl.align_T[:3, :3]
            dis = rot_deg(img_rel.T @ (Q[:3, :3].T @ P[:3, :3]))
            self.prior_disagreement_deg = max(self.prior_disagreement_deg, round(dis, 3))
            sr_g, st_g = _prior_sigmas(g.prior)[1], _tilt_sigma(g.prior)
            # per part when a tilt sigma is given (map.md §1 "Prior rotation sigma"): this
            # frame's orientation the images imply from the earlier frame's prior, against its
            # own prior
            parts = [(dis, math.hypot(sr, sr_g))]
            if st is not None or st_g is not None:
                yaw, tilt = sigmas.yaw_tilt(Q[:3, :3] @ img_rel, P[:3, :3])
                parts = [(yaw, math.hypot(sr, sr_g)),
                         (tilt, math.hypot(sr if st is None else st,
                                           sr_g if st_g is None else st_g))]
            beyond = beyond or any(d > K_SIGMA * s for d, s in parts)
            image = math.hypot(pl.image_sigmas[1], q.image_sigmas[1])
            tested.append(_PairTurn(log_so3(q.T[:3, :3] @ img_rel @ pl.T[:3, :3].T),
                                    math.hypot(q.sigma_rot_deg, q.image_sigmas[1]),
                                    any(d > K_SIGMA * math.hypot(s, image) for d, s in parts)))
        if beyond:
            self._corrected(pl, tested, sigmas.rotation_axes(sr, st))
        mine.append((f, pl, feats))

    @staticmethod
    def _corrected(pl: Placement, pairs: list[_PairTurn], prior_axes: Array) -> None:
        """A placement's rotation corrected from the images (map.md §1 "Priors against
        images"): the orientation its pairs measure (their inverse-variance mean; the frame's
        own image noise is common to them all, so no number of pairs averages it away) and the
        committed one, combined by their sigmas per axis (the committed one's shaped as its
        prior's, ``prior_axes``). So one noisy pair moves a precise prior little. When most of
        the pairs disagree with the priors by more than the priors' and the images' sigmas
        together explain, the frame's prior is an outlier and has no weight: the rotation is
        what those pairs measure. The sigma is the combination's, never below the one before."""
        assert pl.T is not None and pl.align_T is not None and pl.image_sigmas is not None \
            and pl.sigma_rot_deg is not None and pl.prior_ref is not None
        out = [p for p in pairs if p.outlier]
        outlier = 2 * len(out) > len(pairs)
        use = out if outlier else pairs
        w = np.array([1.0 / p.sigma_deg ** 2 for p in use])
        x = (w[:, None] * np.array([p.turn for p in use])).sum(axis=0) / w.sum()
        var = 1.0 / float(w.sum()) + pl.image_sigmas[1] ** 2
        axes = 1.0 / np.sqrt(1.0 / prior_axes ** 2 + 1.0 / pl.image_sigmas[1] ** 2)
        own = (axes * pl.sigma_rot_deg / math.sqrt(float(np.mean(axes ** 2)))) ** 2
        share = np.ones(3) if outlier else own / (own + var)
        sigma = math.sqrt(float(np.mean(share ** 2 * var + (1.0 - share) ** 2 * own)))
        T = pl.T.copy()
        T[:3, :3] = exp_so3(share * x) @ T[:3, :3]
        pl.sigma_rot_deg = round(max(pl.sigma_rot_deg, sigma), 3)
        pl.prior_residual = pose_residual(T, pl.prior_ref)
        pl.map_residual = _displacement(T, pl.align_T, pl.method == "rotation")
        pl.T = T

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
        ``_depth_factor``), as a depth reference."""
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
        return replace(witness(kid, k.T, k.K_grid, ref.depth),
                       ignore=on_grid(self.ignore_of(kid), shape), withheld=k.withheld(shape),
                       depth_rel=k.content_rel,
                       range_m=fusion_range_m(ref.depth) if k.multi_view else JUDGE_MAX_DEPTH_M)

    def floor(self) -> tuple[float | None, float]:
        """The map's one floor estimate (map.md §5-§6): its height and the spread of the
        floor's points about it (``floor_spread``), which the objects and the grid both use: the
        estimate of the rules below (``_floor_estimate``), or the previous state's
        ``floor_z_m`` (``floor_prev``) while the estimate lies within max(0.06 m, 3 × its own
        ``floor_sigma_m``) of it (map.md §6 "Floor across updates", oms/2.5: on every map,
        whatever fixed its frame). The estimate is kept for ``save``."""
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
        horizontal planes of the cloud below every image-confirmed camera
        (``floor_candidates``):

        * priors fixed the map frame: z 0 (their origin is where the robot stands), unless the
          plane nearest it lies beyond max(0.06 m, 3 × its own spread) of it (the origin is then
          not on that plane, as an arm's on a worktop): then that plane. The planes are those
          under the robot, among the points within ``FLOOR_NEAR_M`` of a confirmed camera (not
          counters or a lower floor seen only past a worktop's edge, which are support
          surfaces), every one holding ``FLOOR_MIN_SHARE`` of those points, each at its own
          level, the height of its points (never its distance to the map's origin: a plane
          tilted by 2.5° reads 0.11 m lower 2.6 m from where it was seen, and the cameras of
          such a map are anywhere); without one, the lowest dense layer of those points;
          without that, z 0;
        * a camera-only map whose first frame had a camera height: z 0 (the floor that height
          defines, map.md §1), refined to the observed plane nearest it when that lies within
          ``FLOOR_BAND_SIGMAS`` of its own points' spread (``floor_sigma_m``);
        * otherwise the lowest at most ``FURNITURE_STEP_M`` below the nearest
          (``standing_floor``); without a plane, the lowest dense layer.

        On a camera-only map the planes are those holding ``MAP_FLOOR_SHARE`` of the best
        one's sampled points, at their distance below the lowest camera, as before, and (map.md
        §2: one definition of a large plane) ``FLOOR_MIN_SHARE`` of all the cloud's points."""
        pts = self.cloud.points()
        centres = np.array([k.centre for k in self.confirmed()]).reshape(-1, 3)
        below = float(centres[:, 2].min()) if len(centres) else 0.0
        floor = None
        # the heights of the points under the robot, which the floor's spread is taken over on
        # every map (map.md §6 "Floor sigma"), and its level where priors fixed the frame
        spread = self._floor_points()[:, 2]
        self._floor_convention = False
        if self.created_with == "none" and self.origin_height_m is not None:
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
        elif self.created_with in ("metric", "drifting") and not len(pts):
            floor = 0.0  # priors and no points: z 0 (map.md §6)
            self._floor_convention = True
        elif self.created_with in ("metric", "drifting"):
            # priors fixed the frame: the plane the robot stands on, nearest their origin height
            # (z 0), among the planes under it (the points within FLOOR_NEAR_M of a camera: not
            # counters or a lower floor seen only past a worktop's edge), each at its level (the
            # cameras are anywhere in the frame), every one with real support
            # (FLOOR_MIN_SHARE of those points), not only those with a share of the best one's:
            # the surface a robot stands on is often smaller than what it sees around it
            near = self._floor_points()
            planes = floor_candidates(near - np.array([0.0, 0.0, below]), 0.0, level=True,
                                      min_share=FLOOR_MIN_SHARE)
            floor = below - min(planes, key=lambda h: abs(below - h)) if planes \
                else lowest_layer(spread, below)
            if floor is None or abs(floor) <= floor_band_m(floor_spread(spread, floor)):
                floor = 0.0  # z 0 itself within the floor band of it (map.md §6, oms/2.5)
                self._floor_convention = True
        elif len(pts):
            h = standing_floor(pts - np.array([0.0, 0.0, below]))
            floor = lowest_layer(pts[:, 2], below) if h is None else below - h
        if floor is None:
            return None, FLOOR_SIGMA_DEFAULT_M
        return floor, floor_spread(spread, floor)

    def _floor_points(self) -> NDArray[np.float64]:
        """The cloud's points the floor's spread is taken on (``floor_spread``, map.md §6
        "Floor sigma"), and where priors fixed the frame its level too: those under the robot,
        within ``FLOOR_NEAR_M`` of an image-confirmed camera (the floor's points, not walls or
        counters away from it that lie within ``FLOOR_SPREAD_M`` of its height), on every
        map."""
        pts = self.cloud.points()
        centres = np.array([k.centre for k in self.confirmed()]).reshape(-1, 3)
        return pts[_near_standpoints(pts, centres)]

    def bounds(self) -> NDArray[np.float64]:
        """The points bounding the map: its cloud's (never a camera's: map.md §2)."""
        return self.cloud.points()

    def floor_and_bounds(self) -> tuple[float | None, NDArray[np.float64]]:
        """The floor height (``floor``) and the points bounding the map (``bounds``)."""
        return self.floor()[0], self.bounds()
