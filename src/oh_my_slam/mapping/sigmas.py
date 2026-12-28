"""Calibrated pose sigmas (api.md §4 "Pose sigmas", §6; README "Calibrated sigmas").

**Calibration.** A registration's own covariance (thousands of correlated matches, depth that is
misregistered to the colour, references whose poses are themselves uncertain) is far tighter
than its real error. The client measured, on replay truth: with depth images a reported
1.7 mm / 0.24° against an actual 7.2 mm / 1.06°; without depth a reported 0.031° against an
actual 2.1°. So every image pose's sigma is ``SIGMA_SCALE`` times its own covariance sigma,
combined in quadrature with the *image-registration noise floor* of its data kind
(``NOISE_FLOORS``: depth image or not). The floors are the documented model, tunable without
code: ``OH_MY_SLAM_SIGMA_FLOORS`` (JSON ``{"depth": [m, deg], ...}``, the keys of
``NOISE_FLOORS``) and ``OH_MY_SLAM_SIGMA_SCALE``.

**Weak consensus** (api.md §6). A located pose that explains less than ``LOW_RATIO`` of its
matched keypoints reports at least ``WEAK_CONSENSUS_SIGMA`` (0.05 m, 1.0°): defaults, tunable
without code by ``OH_MY_SLAM_WEAK_CONSENSUS_SIGMA`` (JSON ``[m, deg]``; ``weak_consensus``).

**Convention.** Every sigma is 3-D RMS (api.md §6 "Sigma convention"): σ² is the trace of the
position or rotation covariance, for update and locate and every engine; the noise floors are
3-D RMS errors too (the client's measurements are error norms)."""

from __future__ import annotations

import json
import math
import os

SIGMA_SCALE_ENV = "OH_MY_SLAM_SIGMA_SCALE"
SIGMA_FLOORS_ENV = "OH_MY_SLAM_SIGMA_FLOORS"
LOCATE_MAP_SIGMA_ENV = "OH_MY_SLAM_LOCATE_MAP_SIGMA"
WEAK_CONSENSUS_ENV = "OH_MY_SLAM_WEAK_CONSENSUS_SIGMA"
LOW_RATIO = 0.4  # a located pose's inlier ratio below this is a weak consensus (api.md §6) ...
WEAK_CONSENSUS_SIGMA = (0.05, 1.0)  # ... whose sigmas are then at least these (m, deg)
SIGMA_SCALE = 1.0  # the covariance sigma's factor before the floor is added
DEPTH, NO_DEPTH = "depth", "nodepth"
# (m, deg): the image-registration noise of one image pose, by data kind (module docstring).
# With depth, its rotation: the measured 1.06° is that of a pose combined with a rotation known
# to 2°, which needs an image noise of 1.25° (1 / 1.06² = 1 / 1.25² + 1 / 2²). Without depth
# (api.md §6) the measured 2.1° is the image pose's own; its position, 0.15 m, the median
# image-only error the client measured on monocular frames (0.08-0.22 m), the monocular depth's
# scale and bend included.
NOISE_FLOORS: dict[str, tuple[float, float]] = {DEPTH: (0.012, 1.25), NO_DEPTH: (0.15, 2.1)}


def floors() -> dict[str, tuple[float, float]]:
    """``NOISE_FLOORS`` with the overrides of ``OH_MY_SLAM_SIGMA_FLOORS``."""
    out = dict(NOISE_FLOORS)
    raw = os.environ.get(SIGMA_FLOORS_ENV, "").strip()
    if raw:
        given = json.loads(raw)
        for k, v in given.items():
            if k not in NOISE_FLOORS or len(v) != 2 or min(float(x) for x in v) < 0:
                raise ValueError(f"{SIGMA_FLOORS_ENV}: {k!r}: expected one of "
                                 f"{sorted(NOISE_FLOORS)} with [m, deg] >= 0")
            out[k] = (float(v[0]), float(v[1]))
    return out


def scale() -> float:
    """``SIGMA_SCALE``, or ``OH_MY_SLAM_SIGMA_SCALE``."""
    raw = os.environ.get(SIGMA_SCALE_ENV, "").strip()
    v = float(raw) if raw else SIGMA_SCALE
    if not v > 0:
        raise ValueError(f"{SIGMA_SCALE_ENV}={raw!r}: expected a positive number")
    return v


def weak_consensus() -> tuple[float, float]:
    """The weak-consensus minimum sigmas (m, deg): ``WEAK_CONSENSUS_SIGMA``, or
    ``OH_MY_SLAM_WEAK_CONSENSUS_SIGMA`` (JSON ``[m, deg]``, both >= 0)."""
    raw = os.environ.get(WEAK_CONSENSUS_ENV, "").strip()
    if not raw:
        return WEAK_CONSENSUS_SIGMA
    v = json.loads(raw)
    if not isinstance(v, list) or len(v) != 2 or min(float(x) for x in v) < 0:
        raise ValueError(f"{WEAK_CONSENSUS_ENV}={raw!r}: expected [m, deg] >= 0")
    return float(v[0]), float(v[1])


def locate_map_sigma() -> bool:
    """Whether a located pose's image-only sigma is combined with its reference keyframes' map
    sigmas (api.md §6 "Reference map sigmas"): the process-wide deployment switch
    ``OH_MY_SLAM_LOCATE_MAP_SIGMA``, which the operator turns on only after a replay with it on
    passes ``locate.sigma_containment`` and ``locate.sigma_tightness_bound``; off by default
    (σ_rel alone). Never decided from reports, per frame, request or map."""
    raw = os.environ.get(LOCATE_MAP_SIGMA_ENV, "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{LOCATE_MAP_SIGMA_ENV}={raw!r}: expected 0 or 1")


def floor_of(depth: bool) -> tuple[float, float]:
    """The noise floor (m, deg) of a data kind."""
    return floors()[DEPTH if depth else NO_DEPTH]


def calibrated(sp: float, sr: float, depth: bool) -> tuple[float, float]:
    """An image pose's calibrated sigmas (m, deg) from its own covariance sigmas."""
    fp, fr = floor_of(depth)
    k = scale()
    return math.hypot(k * sp, fp), math.hypot(k * sr, fr)
