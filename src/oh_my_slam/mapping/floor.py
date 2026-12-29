"""The floor among horizontal planes (map.md §5, §6): the planes below a camera or a map, the
one the robot stands on, its height's spread, and the floor a single image shows."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M, floor_band_m
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.reconstruction.pointcloud import pixel_points

Array = NDArray[np.float64]

DEFAULT_HEIGHT_SIGMA_M = 0.02  # of a camera height sent without its sigma (README)
K_SIGMA = 3.0
SCALE_RANGE = (0.2, 5.0)  # what one image's metres may be off by (``own_floor_plane``)
EDGE_REL = 0.06  # a depth sample whose 3x3 neighbourhood spans more than this is a depth edge
FLOOR_BINS = 50
FLOOR_PEAK_SHARE = 0.25
FLOOR_MIN_POINTS = 200
FLOOR_SPREAD_M = 0.12  # floor_spread: the floor's points lie this near its level
FLOOR_PEAK_MIN = 20.0  # points per 1 % height bin for a horizontal surface
FLOOR_BAND_REL = 0.05  # points this near a peak's height take part in its plane
FLOOR_PLANE_TOL_REL = 0.02
FLOOR_TILT_DEG = 10.0
# a plane's extent: its inliers' second principal spread (their second singular value over the
# root of their count, m) at least this share of its distance below the camera, and at least this
# many times their third (their thickness): a horizontal slice of a wall (one long axis, the
# other two its depth noise) is none
FLOOR_EXTENT_REL = 0.05
FLOOR_FLAT_RATIO = 8.0
FLOOR_RANSAC = 100
FLOOR_SAMPLE = 5000  # points a plane is fitted on (its support is counted on all of them)
# a floor plane holds at least this share of the points: on 97 keyframes of one robot the widest
# plane held 3-56 % where a floor was level within ``FLOOR_TILT_DEG``, and 0.4-0.7 % (slices of a
# floor tilted further) where none was
FLOOR_MIN_SHARE = 0.02
FLOOR_CANDIDATES = 8  # the most supported height peaks tried as planes
FLOOR_NEAR_M = 1.0  # the floor's spread is measured within this (horizontally) of a camera
MAP_FLOOR_SHARE = 0.5  # the map's floor planes hold this share of the best one's points
# without a camera height, the map's floor lies at most this far below the nearest large
# plane (``standing_floor``): between furniture, at most about 0.95 m above its floor, and a
# storey, at least about 2.7 m, for the monocular scale's error either way (README "The floor")
FURNITURE_STEP_M = 1.6
FLOOR_STAND_OUT = 1.5  # a plane of a later pass is this many times denser than its neighbours
FLOOR_SLICE_M = 0.04  # ... in a layer at least this thick on either side (two voxels of a cloud)
MIN_CAMERA_HEIGHT = 0.05
FLOOR_DEPTH_SIGMA_REL = 0.01  # a depth image's relative sigma at the floor
FLOOR_JUDGED_REL = 0.30  # a floor shown farther than this from the sent height contradicts it


def edge_free(depth: NDArray[np.float32]) -> NDArray[np.bool_]:
    """Valid depth samples off depth edges (their 3x3 neighbourhood within ``EDGE_REL``)."""
    d = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    hi = cv2.dilate(d, k)
    lo = cv2.erode(np.where(d > 0, d, np.float32(1e9)).astype(np.float32), k)
    out: NDArray[np.bool_] = (d > 0) & (lo > 0) & (hi <= lo * (1.0 + EDGE_REL))
    return out


def large_planes(p: Array, sampled_share: float) -> list[tuple[Array, float, int, float, int]]:
    """The large horizontal planes below the camera in the points ``p`` (camera-centred, z up
    along gravity, unscaled), each as ``horizontal_plane`` gives it, best supported first: the peaks
    of the points' log heights, each tried as a plane, kept when it holds ``FLOOR_MIN_SHARE`` of all
    the points ``p``, and among the sample it was fitted on ``sampled_share`` of the inliers of the
    one with most."""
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
    least = sampled_share * max((g[4] for g in planes), default=0)
    return [g for g in sorted(planes, key=lambda g: -g[2])
            if g[4] >= least and g[2] >= FLOOR_MIN_SHARE * len(p)]


def standing_floor(q: Array) -> float | None:
    """How far below the lowest camera (the origin of the points ``q``, z up) the surface the
    cameras' carrier stands on lies, on a map without a camera height (map.md §6): the lowest large
    horizontal plane at most ``FURNITURE_STEP_M`` below the nearest one (the room floor under a
    table, never a river below a square). The planes are looked for again among the points more than
    that step above the nearest one found, so that a far surface does not hide a nearer one by its
    number of points; what is left there is mostly walls, so such a plane counts only when it stands
    out (``_stands_out``). A plane's level says how it lies to the others and its points are at it,
    so each pass takes points away; its distance is the answer. None without a plane."""
    found: list[tuple[float, float]] = []  # level, distance
    rest = q
    while planes := large_planes(rest, MAP_FLOOR_SHARE):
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
    half = max(2.0 * FLOOR_PLANE_TOL_REL * level, FLOOR_SLICE_M)
    r = (q @ normal + distance) / half
    on, above, below = (int(((r >= lo) & (r < lo + 2.0)).sum()) for lo in (-1.0, 1.0, -3.0))
    return on >= FLOOR_STAND_OUT * max(above, below)


def horizontal_plane(q: Array, h0: float) -> tuple[Array, float, int, float, int] | None:
    """The plane (RANSAC, normal within ``FLOOR_TILT_DEG`` of vertical) among the points near
    height ``-h0``, or None: its unit normal (z up), fitted among the points
    within ``FLOOR_BAND_REL`` of ``h0`` (a sample of ``FLOOR_SAMPLE`` of them), then
    its distance to the origin, its support (all the points of ``q`` within the fit's tolerance of
    the plane, wherever they lie along it: the slice near ``h0`` of a plane that tilts counts
    the whole plane), its level and last the fit's inliers among its sample. Its level: how far its
    inliers lie below z 0 on average (their centre's depth: the plane's height where it was seen, at
    the points' most common height ``h0``, whatever its tilt and wherever the origin is; never the
    height of other points that the plane, carried on, would cross). Only a large plane counts
    (map.md §6): its inliers spread over two axes (the
    second singular value of their spread at least ``FLOOR_EXTENT_REL`` × ``h0`` and
    ``FLOOR_FLAT_RATIO`` times the third) and their own normal (the SVD's) within
    ``FLOOR_TILT_DEG`` of vertical; a horizontal slice of a wall is none."""
    near = q[np.abs(-q[:, 2] - h0) <= FLOOR_BAND_REL * h0]
    if len(near) < FLOOR_MIN_POINTS // 2:
        return None
    rng = np.random.default_rng(0)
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


def near_cameras(pts: Array, centres: Array) -> NDArray[np.bool_]:
    """The points of ``pts`` within ``FLOOR_NEAR_M`` horizontally of a camera centre of
    ``centres`` (none without one)."""
    out = np.zeros(len(pts), bool)
    for c in centres:
        out |= np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) <= FLOOR_NEAR_M
    return out


def kept_floor(prev: float | None, z: float | None, sigma: float) -> float | None:
    """A map's floor across updates (map.md §6): the previous state's ``floor_z_m`` ``prev`` while
    the new estimate ``z`` lies within max(0.06 m, 3 × its ``floor_sigma_m`` ``sigma``) of it, else
    ``z``."""
    if z is None or prev is None or abs(z - prev) > floor_band_m(sigma):
        return z
    return prev


def floor_spread(z: NDArray[Any], floor: float) -> float:
    """``floor_sigma_m`` of a floor at ``floor`` among point heights ``z`` (map.md §6,
    Floor): a robust standard deviation, 1.4826 × the median absolute deviation, of
    the heights of the floor's points (those within ``FLOOR_SPREAD_M`` of its level);
    ``FLOOR_SIGMA_DEFAULT_M`` with fewer than ``FLOOR_MIN_POINTS`` such points."""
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


def own_floor_plane(depth: NDArray[np.float32], K_grid: Intrinsics, R: Array,
                    expected: float | None, band_m: float) -> tuple[float, Array] | None:
    """A frame's own floor plane, among the large horizontal planes
    below the camera in its depth levelled by its rotation ``R``: the planes that hold
    ``FLOOR_MIN_SHARE`` of the frame's points (``large_planes``; a sliver is none, however near the
    height it lies). With an ``expected`` camera height:

    * the one nearest it among those within ``band_m`` of it (``floor_band``: the sent
      height's sigma band, a monocular depth's scale bound): a robot on a worktop that also
      sees wider counters below takes the worktop;
    * when none is near, the widest whose height is plausible for it (the scale it implies
      within ``SCALE_RANGE``): a monocular depth's metres are the model's (0.3-3.5 x the truth
      on the client's low camera), so the floor is where the widest plane is, not at the sent
      height.

    Without an expected height, the lowest. As its distance to the camera and its unit normal
    (z up) in the levelled frame. None without one: no measurable floor plane."""
    ok = edge_free(depth)
    if not ok.any():
        return None
    pts, _ = pixel_points(depth, K_grid, ok)
    planes = [(d, nrm) for nrm, d, _, _, _ in large_planes(pts @ R.T, 0.0)]
    if expected is None:
        return max(planes, key=lambda hn: hn[0], default=None)
    near = [hn for hn in planes if abs(hn[0] - expected) <= band_m]
    if near:
        return min(near, key=lambda hn: abs(hn[0] - expected))
    return next((hn for hn in planes
                 if SCALE_RANGE[0] <= expected / hn[0] <= SCALE_RANGE[1]), None)


def floor_band(kind: str, height_m: float, height_sigma_m: float | None) -> float:
    """How near its expected camera height ``height_m`` a frame's own floor plane is looked for
    before the widest one is taken (``own_floor_plane``): ``K_SIGMA`` x sqrt(height_sigma² +
    (``FLOOR_DEPTH_SIGMA_REL`` H)²), the height sigma ``DEFAULT_HEIGHT_SIGMA_M`` when none is
    sent; for a monocular depth (``kind`` not ``sensor``) at least ``FLOOR_JUDGED_REL`` x the
    height."""
    hs = height_sigma_m if height_sigma_m else DEFAULT_HEIGHT_SIGMA_M
    bound = K_SIGMA * math.hypot(hs, FLOOR_DEPTH_SIGMA_REL * height_m)
    return bound if kind == "sensor" else max(bound, FLOOR_JUDGED_REL * height_m)


def own_floor(depth: NDArray[np.float32], K_grid: Intrinsics, R: Array, expected: float | None,
              band_m: float) -> float | None:
    """A frame's own camera height above its floor: the distance of
    ``own_floor_plane``. None without a measurable floor plane."""
    got = own_floor_plane(depth, K_grid, R, expected, band_m)
    return None if got is None else got[0]


def floor_share(depth: NDArray[np.float32], K_grid: Intrinsics, R: Array, height: float,
                normal: Array) -> float:
    """The share of a frame's valid depth pixels (finite and positive: depth edges included) on
    its floor plane (``own_floor_plane``: ``height`` and ``normal``): their distance to the
    plane is within ``FLOOR_PLANE_TOL_REL`` × ``height``, the tolerance the plane was fitted
    with. 0 without a valid pixel."""
    ok = np.isfinite(depth) & (depth > 0)
    if not ok.any():
        return 0.0
    pts, _ = pixel_points(depth, K_grid, ok)
    near = np.abs((pts @ R.T) @ normal + height) < FLOOR_PLANE_TOL_REL * height
    return float(near.mean())
