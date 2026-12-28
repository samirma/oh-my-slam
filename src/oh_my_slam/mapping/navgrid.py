"""The navigation grid (map.md §6): free space from camera rays, a 2-D grid per height band, and
its regions, passages and frontiers.

**Free space.** The fused cloud (``anchored.Cloud``) keeps voxels at surfaces only, so it
cannot say where a camera saw through. The grid keeps its own occupancy volume instead
(``Volume``): voxels of ``VOXEL_M`` (horizontal) by ``VOXEL_Z_M``, and per voxel the number of
frames whose rays passed through it (``free``), ended in it (``hit``), and ended in it on a
horizontal surface (``flat``, normal within ``FLAT_DEG`` of vertical), plus per column the number of
frames that observed it (``obs``). A frame adds its depth's rays — every ``ray_stride`` pixel, off
depth edges, up to ``MAX_RANGE_M`` — once per voxel, so the counts are frame counts and a state's
volume is the previous one plus its new frames (``Volume.integrate``). Before a frame's evidence is
added, the earlier evidence it contradicts beyond the depth and pose tolerance is removed
(``Volume._change``, map.md §3 "What a later observation does": the later observation wins): the
surfaces it sees through, and the free space where it measures a surface no earlier frame had
(but where a camera stood: ``stood_places``).

**A band** (``layers``). Relative to the floor ``f`` and the band ``[z_min, z_max]``:

* a voxel is a surface when ``hit >= OCC_RATIO * (hit + free)``, except a floor-like voxel
  (its hits' mean height, ``Volume.surface_z``, within the floor band, max(0.06 m, 3 floor
  sigmas), of the floor: ``core.constants.floor_band_m``);
* a cell is ``occupied`` when a surface voxel's surface height (its hits' mean, as the floor
  band reads it, never the voxel's centre) lies in the band, ``free`` when it is not
  occupied and a ray passed through it in the band (or its floor was seen), else ``unknown``;
* ``height_m`` is the highest surface at or below the height cap (the request's ``height_cap_m``,
  else its ``z_max``, else ``HEIGHT_CAP_M``); ``floor_observed`` is a floor-like voxel there;
* a cell without a floor-like voxel that holds a surface voxel lower than the floor band (its
  hits' mean height below the floor less the band) is a **drop** (oms/2.9): ``occupied`` whatever
  the band, ``floor_observed`` ``FLOOR_DROP`` (3), ``height_m`` its highest such surface
  (negative) — unless an obstacle of the band stands in the cell above the floor (it reads as
  that obstacle), that surface continues the observed floor without a step (``drop_step_m``:
  the floor's own sheet sagging below the band, a ramp) or the cells are fewer than
  ``DROP_MIN_M2`` together (``_drops``). A drop is never a wall (``inflate_walls``) nor a
  passage's jamb (``features``).

**Camera stands** (``mark_stands``). The cell under each keyframe camera, and the robot's footprint
there, are free whatever was seen; so are the cells of the disc the camera could not see, but for
surfaces above its lowest line of sight and what lies behind them:
radius ``h / tan(depression)`` of its lower field-of-view edge at height ``h`` above the floor
(``blind_radius``, at most ``BLIND_RING_MAX_M``). The request's ``blind_disc`` limits it
(``BLIND_DISCS``: ``full``; ``footprint``, the footprint alone; ``none``, the camera's own cell),
and no cell is freed that is a drop or lies past one on the straight segment from the camera
(``_past_drop``).

**Features** (``features``). Passages are chords across narrow free gaps that lie in a wall:
through every free cell on the medial axis of the free space (its clearance a local maximum across
some direction) with a clearance below ``PASSAGE_MAX_W / 2``, the chord toward its nearest
obstacle and on to the opposite one, refined to the shortest within ``CHORD_REFINE_DEG``. A chord
is kept when the obstacle goes on beyond both of its ends along its line (``_walled``: a gap
between furniture, or between furniture and a wall, is no passage) and it cuts the free space
there (``_separates``: its two sides do not connect within ``SEPARATE_M``, with the chords kept
before it cut), the shortest one of each gap; a chord that cuts nothing neither wins a door's
ranking nor suppresses the chords beside it (those that cut only together are kept for the test
below: ``_together``). Isolated occupied specks (``_specks``) are no jamb and no wall. A
region smaller than ``POCKET_M2`` that a chord bounds is a pocket, merged back into its
neighbour, the chord dropped (``_pockets``).
Its ends are the jambs, its length the clear width (the free width at the narrowest point: an
open leaf is an obstacle), its midpoint the centre, its normal the crossing direction. Every chord
is cut out of the free space, and the connected parts are the regions (at least
``MIN_REGION_M2``); a chord whose two sides stay connected is no passage. A chord with a region
on one side only is a passage to a never-observed side (regions ``[a, null]``) when a frontier lies
on the other side within ``PASSAGE_FRONTIER_M`` (``_far_frontier``). A passage is a ``door`` when a
door object shaped as a leaf lies within ``DOOR_OBJECT_M`` of its jamb line (``_door_leaves``: its
leaves, each with its object id), else an ``opening``; ``narrow`` says whether it is narrower than
twice the robot's footprint radius. Frontiers are the free cells next to unknown ones, in connected
runs longer than ``MIN_FRONTIER_M``.

**Passage sigmas** (``passage_sigmas``, oms/2.20). Each jamb's horizontal error is the sum of an
own part, independent between the two jambs (the jamb cell's discretisation, ``cell`` / √12 per
axis; the observers' depth noise over its distance, over the root of the frames that observed the
occupied cells beside it; one more cell per axis when no occupied cell beside it was observed), a
common part (the observing frames' position sigma per axis), and the scale's (the map's
``scale_sigma_rel`` times its offset from the scale origin, fully correlated between the jambs).
The centre, their midpoint, and the width along the gap follow with that covariance: a common
shift moves both jambs and cancels in the width."""

from __future__ import annotations

import io
import itertools
import math
import mmap
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, sparse
from scipy.sparse import csgraph

from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M, floor_band_m

VOXEL_M = 0.05
VOXEL_Z_M = 0.05
MAX_RANGE_M = 6.0  # rays end here: monocular depth beyond it is not trusted for free space
STRIDE_RANGE_M = 4.0  # ray spacing: one voxel at this range
MAX_RAYS = 40000  # free-space rays per frame
MAX_HITS = 400000  # surface points per frame
FREE_MARGIN_M = VOXEL_M  # a ray is free up to this (plus FREE_MARGIN_REL of its length) short of its hit
FREE_MARGIN_REL = 0.02
FLAT_DEG = 25.0
HIT_INTO_M = 0.01  # a hit counts this far behind the surface: a face on a voxel boundary is solid
EDGE_REL = 0.04  # depth edges (relative jump) give no rays: they are neither surface
PAD_M = 1.0  # the volume grows by this beyond what a frame reaches
BELOW_CAMERA_M = 3.0  # vertical extent kept around the cameras
ABOVE_CAMERA_M = 2.0
MAX_CELLS_XY = 2400 * 2400  # a volume never grows beyond this many columns
SAME_POSE_M = 0.005  # a frame is re-integrated only when its pose moved more than this
SAME_POSE_DEG = 0.1
NORMAL_STENCIL_M = 0.03  # normals from points this far apart at STRIDE_RANGE_M (in pixels)
MAX_FOOTPRINT_M = 0.3  # a grazing flat point's floor footprint, at most
FLOOR_BIN_M = 0.01
FLOOR_SMOOTH_BINS = 3
FLOOR_PEAK_SHARE = 0.5
FLOOR_REFINE_M = 0.03
FLOOR_MATCH_M = 0.10  # estimate_floor: a peak this near the named floor is that floor
MIN_CAMERA_HEIGHT_M = 0.05
NEAR_WEIGHT_M = 4.0  # range_weight
MAX_WEIGHT = 4

OCC_RATIO = 0.2  # a voxel is a surface unless rays saw through it four times as often
WALL_EXTENT_M = 1.5  # inflate_walls: an occupied structure this long is a wall,
WALL_THICK_CELLS = 4  # ... grown beside it where it is thinner than this
HEIGHT_CAP_M = 2.0  # the height_m layer's ceiling when the request gives no z_max
MAPPED_BYTES = 1 << 20  # ``_zeros``: arrays from this size are mappings of their own
LAYER_VOXELS = 4_000_000  # ``layers`` works on this many voxels at a time (about 150 MB)
BLIND_RING_MAX_M = 2.0
MIN_DEPRESSION_DEG = 2.0
SIGHT_MARGIN_M = 0.10  # a blind disc's surface this far above the lowest line of sight stays

MIN_REGION_M2 = 0.25
MIN_FRONTIER_M = 0.3
CHORD_REFINE_DEG = 10.0
PASSAGE_MAX_W = 2.0  # wider gaps are not narrowings
SENSOR_DEPTH_REL = 0.01  # passage_sigmas: a depth image's relative noise
MONO_DEPTH_REL = 0.05  # ... monocular depth's
JAMB_UNSUPPORTED_CELLS = 1.0  # ... a jamb no observed occupied cell bounds: this many cells more
DOOR_CHORD_MAX_W = 2.5  # ... unless a door object says so (a wide double door)
MIN_PASSAGE_W = 0.2
NMS_M = 0.3
NARROW_SHIFT_M = 0.5
NARROW_TURN_DEG = 20.0
NARROW_EXACT = 8  # screened chords measured exactly
CHORD_MAX_M = 4.0  # a chord is measured this far each way
JAMB_RUN_M = 0.4  # a passage's jambs: wall that goes on this far along the gap's line
JAMB_OCCUPIED = 0.5
JAMB_IN_CELL = 0.5  # a jamb's face: this far (in cells) into the cell its chord ends on
DOOR_MIN_W = 0.55
DOOR_MAX_W = 1.3
DOOR_OBJECT_M = 0.6  # a door object this close to a passage's jamb line is its leaf
DOOR_CHORD_STEP_DEG = 10.0
DOOR_SEARCH_M = 1.0  # a door object's chord passes through free cells this near it
DOOR_CLEAR_SHARE = 0.4  # a door chord's midpoint is at least this share of its length from obstacles
DOOR_WALL_M = 1.0  # _door_walled: the door's wall is looked for this far beyond a chord's end
LEAF_MIN_M = 0.3
LEAF_MATCH_M = 0.5  # a door object names the open leaf the grid shows this near its centre
LEAF_SAMPLES = 5  # _box_leaf: a box footprint sampled on this many points per side
PASSAGE_FRONTIER_M = 1.0  # a passage to a never-observed side: its frontier is this near
PASSAGE_FRONTIER_BEHIND_M = 0.1  # ... and not farther than this behind the jamb line
LEAF_WALL_M = 0.15  # cells farther than this from the jamb line, near a jamb, are leaf cells
SEPARATE_M = 3.0  # _separates: a chord's two sides must not connect within this of its midpoint
POCKET_M2 = 1.0  # a region smaller than this is a pocket (_pockets): no place of its own
BLOCK_STEP = 0.25  # _blocked: a chord sampled every this (cells)
CHANGE_SIGMAS = 3.0  # Volume._change: a later view's contradiction, as the cloud's carving
# (``anchored.CARVE_SIGMAS``)
SPECK_M2 = 0.05  # _specks: an occupied piece smaller than this, free all around, is no obstacle

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
FLOOR_BY_RULE = 2  # floor_observed: free by rule (camera stand, blind disc), floor not seen
FLOOR_DROP = 3  # floor_observed: a drop (oms/2.9): no floor seen, a surface below the floor band
DROP = 3  # features: a drop cell's state there (not free, not unknown, never a wall or a jamb)
BLIND_DISCS = ("full", "footprint", "none")  # the request's blind_disc (map.md §6)
DROP_STEP_BANDS = 0.5  # drop_step_m: a drop's step beside the floor, in floor bands,
DROP_STEP_MIN_M = 0.06  # ... and at least (a smaller step continues the floor: _drops)
DROP_MIN_M2 = 0.05  # a drop is at least this large (connected cells)

Array = NDArray[np.float64]


# ------------------------------------------------------------------------------------------------
# the occupancy volume


def ray_stride(fx: float, width: int, height: int, voxel: float = VOXEL_M) -> int:
    """Pixel spacing of a frame's rays: one voxel apart at ``STRIDE_RANGE_M``, at most
    ``MAX_RAYS`` rays."""
    s = max(1, int(fx * voxel / STRIDE_RANGE_M))
    return max(s, math.ceil(math.sqrt(width * height / MAX_RAYS)))


def pose_moved(a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether two 4x4 poses (flattened) differ by more than ``SAME_POSE_M`` / ``SAME_POSE_DEG``."""
    A, B = np.asarray(a, np.float64).reshape(4, 4), np.asarray(b, np.float64).reshape(4, 4)
    c = (float(np.trace(A[:3, :3].T @ B[:3, :3])) - 1.0) / 2.0
    deg = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    return bool(np.linalg.norm(A[:3, 3] - B[:3, 3]) > SAME_POSE_M or deg > SAME_POSE_DEG)


def range_weight(r: NDArray[Any]) -> NDArray[np.int64]:
    """The weight of a frame's evidence at range ``r`` (m): ``NEAR_WEIGHT_M / r``, rounded, from 1
    to ``MAX_WEIGHT``. Depth errors grow with range, so near views outvote far ones on where a
    surface ends."""
    with np.errstate(divide="ignore"):
        w = np.round(NEAR_WEIGHT_M / np.maximum(np.asarray(r, np.float64), 1e-6))
    return np.clip(w, 1, MAX_WEIGHT).astype(np.int64)


def _zeros(shape: tuple[int, ...], dtype: Any) -> NDArray[Any]:
    """Zeros in memory of their own, which the system gets back the moment the array is dropped:
    a street's volume grows with nearly every frame, and the allocator kept its former copies
    for seconds (10 GB beside a volume of 1.4 GB)."""
    n = math.prod(int(k) for k in shape) * np.dtype(dtype).itemsize
    if n < MAPPED_BYTES:
        return np.zeros(shape, dtype)
    return np.frombuffer(mmap.mmap(-1, n), dtype).reshape(shape)


def _grown(a: NDArray[Any], pad: tuple[tuple[int, int], ...]) -> NDArray[Any]:
    """``np.pad(a, pad)`` in ``_zeros``."""
    out = _zeros(tuple(int(n + b + e) for n, (b, e) in zip(a.shape, pad, strict=True)), a.dtype)
    out[tuple(slice(int(b), int(b) + n) for n, (b, _) in zip(a.shape, pad, strict=True))] = a
    return out


@dataclass
class Volume:
    origin: Array = field(default_factory=lambda: np.zeros(3))  # corner of voxel [0, 0, 0]
    voxel: float = VOXEL_M
    vz: float = VOXEL_Z_M
    free: NDArray[np.uint16] = field(default_factory=lambda: np.zeros((0, 0, 0), np.uint16))
    hit: NDArray[np.uint16] = field(default_factory=lambda: np.zeros((0, 0, 0), np.uint16))
    flat: NDArray[np.uint16] = field(default_factory=lambda: np.zeros((0, 0, 0), np.uint16))
    obs: NDArray[np.uint16] = field(default_factory=lambda: np.zeros((0, 0), np.uint16))
    frames: dict[str, list[float]] = field(default_factory=dict)  # key -> flattened T_map_cam
    # heights of the flat surface points, in FLOOR_BIN_M bins from origin z (the floor's height)
    flat_z: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0, np.float64))
    # per voxel, the sum of its hits' heights about the voxel's centre, each frame's mean
    # weighted as its ``hit`` count: the surface's height (``surface_z``, map.md §6 floor band);
    # None for a volume of a state derived before it (its voxel centres stand in)
    hit_dz: NDArray[np.float32] | None = field(
        default_factory=lambda: np.zeros((0, 0, 0), np.float32))
    cleared: int = 0  # how many of the map's cleared places it has cleared (``service.derived``)

    @property
    def bins_per_voxel(self) -> int:
        return max(1, round(self.vz / FLOOR_BIN_M))

    @property
    def shape(self) -> tuple[int, int, int]:
        z, y, x = self.free.shape
        return int(z), int(y), int(x)

    @property
    def empty(self) -> bool:
        return self.free.size == 0

    # -- extent ---------------------------------------------------------------------------------

    def ensure(self, lo: Array, hi: Array) -> bool:
        """Grow the arrays to hold the box ``[lo, hi]`` (plus ``PAD_M``); False when that would
        exceed ``MAX_CELLS_XY`` columns (the volume is unchanged)."""
        step = np.array([self.voxel, self.voxel, self.vz])
        lo = np.floor((np.asarray(lo) - PAD_M * np.array([1, 1, 0])) / step) * step
        hi = np.ceil((np.asarray(hi) + PAD_M * np.array([1, 1, 0])) / step) * step
        if self.empty:
            n = np.maximum(np.round((hi - lo) / step).astype(int), 1)
            if n[0] * n[1] > MAX_CELLS_XY:
                return False
            self.origin = lo.astype(np.float64)
            shape = (int(n[2]), int(n[1]), int(n[0]))
            self.free, self.hit, self.flat = (_zeros(shape, np.uint16) for _ in range(3))
            self.obs = np.zeros((n[1], n[0]), np.uint16)
            self.flat_z = np.zeros(n[2] * self.bins_per_voxel, np.float64)
            self.hit_dz = _zeros(shape, np.float32)
            return True
        Z, Y, X = self.shape
        cur_hi = self.origin + step * np.array([X, Y, Z])
        new_lo = np.minimum(self.origin, lo)
        new_hi = np.maximum(cur_hi, hi)
        before = np.round((self.origin - new_lo) / step).astype(int)
        after = np.round((new_hi - cur_hi) / step).astype(int)
        if not (before.any() or after.any()):
            return True
        nx, ny = X + before[0] + after[0], Y + before[1] + after[1]
        if nx * ny > MAX_CELLS_XY:
            return False
        pad3 = ((before[2], after[2]), (before[1], after[1]), (before[0], after[0]))
        self.free = _grown(self.free, pad3)
        self.hit = _grown(self.hit, pad3)
        self.flat = _grown(self.flat, pad3)
        if self.hit_dz is not None and self.hit_dz.shape == (Z, Y, X):
            self.hit_dz = _grown(self.hit_dz, pad3)
        self.obs = np.pad(self.obs, pad3[1:])
        b = self.bins_per_voxel
        self.flat_z = np.pad(self.flat_z, (before[2] * b, after[2] * b))
        self.origin = self.origin - before * step
        return True

    def _index(self, P: NDArray[Any]) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
        """(flat voxel index, inside) of points ``P`` (N, 3)."""
        Z, Y, X = self.shape
        step = np.array([self.voxel, self.voxel, self.vz])
        ijk = np.floor((np.asarray(P, np.float64) - self.origin) / step).astype(np.int64)
        inside = ((ijk >= 0) & (ijk < np.array([X, Y, Z]))).all(axis=1)
        flat = (ijk[:, 2] * Y + ijk[:, 1]) * X + ijk[:, 0]
        return flat, inside

    # -- integration ----------------------------------------------------------------------------

    def integrate(self, key: str, depth: NDArray[Any], K: NDArray[Any], T_map_cam: NDArray[Any],
                  valid: NDArray[Any] | None = None, depth_rel: float = SENSOR_DEPTH_REL,
                  sigma_pos_m: float = 0.0, stood: Array | None = None) -> bool:
        """Add a frame's rays: ``depth`` (metres, z along the optical axis, 0 = none) on the grid
        of intrinsics ``K`` (3x3), camera pose ``T_map_cam`` (4x4), after the earlier evidence
        it contradicts is removed (``_change``: ``depth_rel`` its depth's relative noise,
        ``sigma_pos_m`` its pose's, ``stood`` the places cameras stood: ``stood_places``). False
        when it added nothing (no valid ray, or beyond the
        volume's limits)."""
        from oh_my_slam.core.geometry import depth_edge_mask, unproject_pixels

        d_full = np.asarray(depth, np.float64)
        H, W = d_full.shape
        ok_full = np.isfinite(d_full) & (d_full > 0)
        if valid is not None:
            ok_full &= np.asarray(valid, bool)
        ok_full &= ~depth_edge_mask(np.where(ok_full, d_full, 0.0), EDGE_REL)
        hs = max(1, math.ceil(math.sqrt(H * W / MAX_HITS)))  # surface points: nearly every pixel
        rows = np.arange(hs // 2, H, hs)
        cols = np.arange(hs // 2, W, hs)
        d = d_full[np.ix_(rows, cols)]
        ok = ok_full[np.ix_(rows, cols)]
        if not ok.any():
            return False
        T = np.asarray(T_map_cam, np.float64)
        R, C = T[:3, :3], T[:3, 3]
        Kf = np.asarray(K, np.float64)
        u, v = np.meshgrid(cols + 0.5, rows + 0.5)
        rays = unproject_pixels(u, v, np.ones_like(u), Kf)
        P = (rays * np.where(ok, d, 0.0)[..., None]) @ R.T + C  # (h, w, 3)
        # normals of the point grid (map frame), for the flat surfaces: central differences
        # ``ns`` points apart (a wider stencil averages the depth's pixel noise)
        h_, w_ = ok.shape
        ns = max(1, round(NORMAL_STENCIL_M * float(Kf[0, 0]) / hs / STRIDE_RANGE_M))
        dx = np.zeros_like(P)
        dy = np.zeros_like(P)
        has_n = np.zeros_like(ok)
        if w_ > 2 * ns and h_ > 2 * ns:
            dx[ns:-ns, ns:-ns] = P[ns:-ns, 2 * ns:] - P[ns:-ns, :-2 * ns]
            dy[ns:-ns, ns:-ns] = P[2 * ns:, ns:-ns] - P[:-2 * ns, ns:-ns]
            has_n[ns:-ns, ns:-ns] = (ok[ns:-ns, ns:-ns] & ok[ns:-ns, 2 * ns:] & ok[ns:-ns, :-2 * ns]
                                     & ok[2 * ns:, ns:-ns] & ok[:-2 * ns, ns:-ns])
        n = np.cross(dx, dy)
        nn = np.linalg.norm(n, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            flat_px = has_n & (np.abs(n[..., 2]) / np.where(nn > 0, nn, 1.0)
                               > math.cos(math.radians(FLAT_DEG)))
        dirs_all = rays @ R.T
        rng_all = d * np.linalg.norm(rays, axis=-1)
        dirs_all /= np.linalg.norm(dirs_all, axis=-1, keepdims=True)
        surf = ok & (rng_all <= MAX_RANGE_M)
        ends = P[surf] + dirs_all[surf] * HIT_INTO_M
        ends_r = rng_all[surf]
        fl = surf & flat_px
        flats = P[fl] + dirs_all[fl] * HIT_INTO_M
        flats_r = rng_all[fl]
        flat_heights = P[fl][:, 2]
        # a flat point seen at a grazing angle stands for the floor between it and the next row's:
        # its footprint along the ray's horizontal direction (pixel angle / sine of the grazing)
        sin_g = np.abs(dirs_all[fl][:, 2])
        foot = np.minimum(rng_all[fl] * (hs / float(Kf[1, 1])) / np.maximum(sin_g, 1e-3),
                          MAX_FOOTPRINT_M)
        long = (foot > self.voxel) & (flat_heights < C[2])  # seen from above
        if long.any():
            hd = dirs_all[fl][long] * [1.0, 1.0, 0.0]
            hd /= np.maximum(np.linalg.norm(hd, axis=1, keepdims=True), 1e-9)
            k_n = np.ceil(foot[long] / (0.7 * self.voxel)).astype(np.int64)
            rep = np.repeat(np.arange(int(long.sum())), k_n)
            start = np.repeat(np.cumsum(k_n) - k_n, k_n)
            frac = ((np.arange(int(k_n.sum())) - start + 0.5) / k_n[rep] - 0.5) * foot[long][rep]
            extra = flats[long][rep] + hd[rep] * frac[:, None]
            extra_r = flats_r[long][rep]
            flats, flats_r = np.vstack([flats, extra]), np.concatenate([flats_r, extra_r])
            ends, ends_r = np.vstack([ends, extra]), np.concatenate([ends_r, extra_r])
        # the free-space rays: every ``ray_stride`` pixel
        k = max(1, ray_stride(float(Kf[0, 0]), W, H, self.voxel) // hs)
        sub = np.zeros_like(ok)
        sub[k // 2::k, k // 2::k] = True
        sub &= ok
        dirs = dirs_all[sub]
        rng = rng_all[sub]
        hit_ok = rng <= MAX_RANGE_M
        reach = np.minimum(rng, MAX_RANGE_M)
        far = C + dirs * reach[:, None]
        pts = np.vstack([ends, far, C[None]])
        lo, hi = pts.min(0), pts.max(0)
        lo[2] = max(lo[2], C[2] - BELOW_CAMERA_M)
        hi[2] = min(hi[2], C[2] + ABOVE_CAMERA_M)
        if not self.ensure(lo, hi):
            return False
        self._change(np.where(ok_full, d_full, 0.0), Kf, T, ends, ends_r, depth_rel, sigma_pos_m,
                     stood)
        # free samples along each ray, short of its hit
        step = 0.7 * self.voxel
        free_len = np.where(hit_ok, rng - FREE_MARGIN_M - FREE_MARGIN_REL * rng, reach)
        counts = np.maximum(np.floor(free_len / step).astype(np.int64), 0)
        total = int(counts.sum())
        idx_ray = np.repeat(np.arange(len(dirs)), counts)
        start = np.repeat(np.cumsum(counts) - counts, counts)
        t = (np.arange(total) - start + 0.5) * step
        samples = C + dirs[idx_ray] * t[:, None]
        _Z, Y, X = self.shape
        cols_seen = np.zeros(Y * X, bool)
        for arr, at, r_at in ((self.free, samples, rng[idx_ray]), (self.hit, ends, ends_r),
                              (self.flat, flats, flats_r)):
            fi, inside = self._index(at)
            w = range_weight(r_at[inside])
            fi = fi[inside]
            order = np.lexsort((-w, fi))  # per voxel, the frame's most precise evidence once
            fi, w = fi[order], w[order]
            first = np.concatenate([[True], fi[1:] != fi[:-1]]) if fi.size else np.zeros(0, bool)
            zmean = None
            if arr is self.hit and fi.size:  # the mean height of the frame's hits per voxel
                grp = np.cumsum(first) - 1
                z = np.asarray(at, np.float64)[inside][order, 2]
                zmean = np.bincount(grp, z) / np.bincount(grp)
            fi, w = fi[first], w[first]
            old = arr.reshape(-1)[fi].astype(np.int64)
            new = np.minimum(old + w, np.iinfo(np.uint16).max)
            arr.reshape(-1)[fi] = new.astype(np.uint16)
            if zmean is not None and self.hit_dz is not None \
                    and self.hit_dz.shape == self.hit.shape:
                centre = self.origin[2] + (fi // (Y * X) + 0.5) * self.vz
                np.add.at(self.hit_dz.reshape(-1), fi,
                          ((new - old) * (zmean - centre)).astype(np.float32))
            cols_seen[fi % (Y * X)] = True
        zb = np.floor((flat_heights - self.origin[2]) / FLOOR_BIN_M).astype(np.int64)
        zb = zb[(zb >= 0) & (zb < len(self.flat_z))]
        self.flat_z += np.bincount(zb, minlength=len(self.flat_z))[:len(self.flat_z)]
        seen = np.flatnonzero(cols_seen)
        self.obs.reshape(-1)[seen] = np.minimum(self.obs.reshape(-1)[seen].astype(np.int64) + 1,
                                                np.iinfo(np.uint16).max).astype(np.uint16)
        self.frames[key] = T.reshape(-1).tolist()
        return True

    def hits(self) -> tuple[NDArray[np.int64], Array]:
        """The voxels with hits (flat index) and their surface points (map frame): the voxel's
        centre at its hits' mean height."""
        hit = self.hit.reshape(-1)
        at = np.flatnonzero(hit)
        k, j, i = np.unravel_index(at, self.shape)
        P = self.origin + (np.stack([i, j, k], 1) + 0.5) * [self.voxel, self.voxel, self.vz]
        if self.hit_dz is not None and self.hit_dz.shape == self.hit.shape:
            P[:, 2] += self.hit_dz.reshape(-1)[at] / hit[at]
        return at, P

    def unhit(self, at: NDArray[np.int64]) -> None:
        """Remove the hits of the voxels ``at`` (flat index)."""
        self.hit.reshape(-1)[at] = 0
        self.flat.reshape(-1)[at] = 0
        if self.hit_dz is not None and self.hit_dz.shape == self.hit.shape:
            self.hit_dz.reshape(-1)[at] = 0.0

    def _change(self, depth: Array, K: Array, T: Array, ends: Array, ends_r: Array, rel: float,
                sigma_pos_m: float, stood: Array | None = None) -> None:
        """Remove the earlier evidence a later frame contradicts (map.md §3 "What a later
        observation does", C13), beyond the fusion's tolerance: ``CHANGE_SIGMAS`` × (``rel`` ×
        depth + ``sigma_pos_m``), at least a voxel's diagonal (voxel rounding is no change). Two
        ways: a surface in front of the one its ``depth`` (0: none, no edges) measures along the
        ray, the smallest of the 3 x 3 pixels around, is gone (its hits), when that holds all
        over its voxel (one cut by a surface's edge stands); a surface it measures
        (``ends``, at ranges ``ends_r``) where earlier rays passed on beyond the tolerance and no
        earlier surface lies within it stands there now (that voxel's free evidence), but where a
        camera stood (``stood``: x, y, radius per camera; map.md §6 "Where the robot stood
        is free"): the robot was there, so one frame's surface never clears what was seen free
        there, only outvotes it by count (``OCC_RATIO``). Evidence that agrees within the
        tolerance stays and accumulates."""
        step = np.array([self.voxel, self.voxel, self.vz])
        least = float(np.linalg.norm(step))
        hit = self.hit.reshape(-1)
        at, P = self.hits()
        if at.size:
            surf = ndimage.minimum_filter(depth, size=3, mode="constant", cval=0.0)
            left = np.flatnonzero(np.linalg.norm(P - T[:3, 3], axis=1) <= MAX_RANGE_M)
            for c in itertools.product((0.0, -0.5, 0.5), repeat=3):  # its centre first
                left = left[self._through(surf, K, T, P[left] + c * step, rel, sigma_pos_m,
                                          least)]
            self.unhit(at[left])
        # one of its surface points per voxel
        fi, inside = self._index(ends)
        vox, first = np.unique(fi[inside], return_index=True)
        E, r = ends[inside][first], ends_r[inside][first]
        free = self.free.reshape(-1)
        was = free[vox] > 0
        vox, E, r = vox[was], E[was], r[was]
        for x, y, radius in stood if stood is not None else ():
            off = np.hypot(E[:, 0] - x, E[:, 1] - y) > radius
            vox, E, r = vox[off], E[off], r[off]
        if not vox.size:
            return
        ray = (E - T[:3, 3]) / np.linalg.norm(E - T[:3, 3], axis=1, keepdims=True)
        margin = np.maximum(CHANGE_SIGMAS * (rel * r + sigma_pos_m), least)
        beyond, ok = self._index(E + ray * margin[:, None])
        new = np.zeros(len(vox), bool)
        new[ok] = free[beyond[ok]] > 0
        for t in np.linspace(-1.0, 1.0, 2 * math.ceil(float(margin.max()) / (0.7 * self.voxel)) + 1):
            near, ok = self._index(E + ray * (t * margin)[:, None])
            new[ok] &= hit[near[ok]] == 0
        free[vox[new]] = 0

    @staticmethod
    def _through(surf: Array, K: Array, T: Array, P: Array, rel: float, sigma_pos_m: float,
                 least: float) -> NDArray[np.bool_]:
        """Which points ``P`` (map) a frame's ``surf`` depth sees through by more than the
        tolerance (``_change``: ``least`` at least); a point outside its view or on a pixel without depth: no."""
        from oh_my_slam.core.geometry import project

        uv, z = project((P - T[:3, 3]) @ T[:3, :3], K)
        h, w = surf.shape
        ok = (uv >= 0).all(axis=1) & (uv < [w, h]).all(axis=1)
        d = np.zeros(len(P))
        d[ok] = surf[uv[ok, 1].astype(np.intp), uv[ok, 0].astype(np.intp)]
        margin = np.maximum(CHANGE_SIGMAS * (rel * d + sigma_pos_m), least)
        return np.asarray((d > 0) & (d - z > margin))

    # -- storage --------------------------------------------------------------------------------

    def to_bytes(self) -> bytes:
        import json

        buf = io.BytesIO()
        extra = {} if self.hit_dz is None else {"hit_dz": self.hit_dz}
        np.savez_compressed(buf, origin=self.origin, voxel=np.array([self.voxel, self.vz]),
                            free=self.free, hit=self.hit, flat=self.flat, obs=self.obs,
                            flat_z=self.flat_z, cleared=np.int64(self.cleared), **extra,
                            frames=np.frombuffer(json.dumps(self.frames).encode(), np.uint8))
        return buf.getvalue()

    @staticmethod
    def from_bytes(data: bytes) -> Volume:
        import json

        z = np.load(io.BytesIO(data))
        vox = z["voxel"]
        v = Volume(np.asarray(z["origin"], np.float64), float(vox[0]), float(vox[1]),
                   z["free"], z["hit"], z["flat"], z["obs"],
                   json.loads(bytes(z["frames"]).decode()))
        v.flat_z = np.asarray(z["flat_z"], np.float64) if "flat_z" in z.files else \
            np.zeros(v.shape[0] * v.bins_per_voxel, np.float64)  # a volume of an older format
        v.hit_dz = np.asarray(z["hit_dz"], np.float32) if "hit_dz" in z.files else None
        v.cleared = int(z["cleared"]) if "cleared" in z.files else 0
        return v

    def surface_z(self, rows: slice = slice(None)) -> Array:
        """Per voxel (of the ``rows`` in y), the height of its surface (map frame): the mean
        height of its hits (``hit_dz``), the voxel's centre where it has none or the volume
        predates them."""
        Z = self.shape[0]
        zc = self.origin[2] + (np.arange(Z) + 0.5) * self.vz
        out = np.broadcast_to(zc[:, None, None], self.hit[:, rows].shape).astype(np.float64)
        if self.hit_dz is None or self.hit_dz.shape != self.hit.shape:
            return out
        h = self.hit[:, rows].astype(np.float64)
        got: Array = out + self.hit_dz[:, rows] / np.where(h > 0, h, 1.0)
        return got

    def estimate_floor(self, below: float | None = None, near: float | None = None
                       ) -> float | None:
        """The floor's height for a state whose record holds no ``floor_sigma_m`` (before
        oms/2.2, ``service.derived``); every later one takes its record's (map.md §6,
        ``AnchoredMap.floor``). The lowest large horizontal plane below the cameras (``below``:
        their lowest height, less ``MIN_CAMERA_HEIGHT_M``), the rule of those records. The flat surface
        points' heights, in ``FLOOR_BIN_M`` bins smoothed over ``FLOOR_SMOOTH_BINS``, are
        searched for peaks holding at least ``FLOOR_PEAK_SHARE`` of the highest one; the floor is
        the mean height of the points within ``FLOOR_REFINE_M`` of the lowest such peak, or of
        the one nearest ``near`` when given (the surface the robot stands on, when priors fixed
        the map frame: map.md §6). Falls
        back on the layers of flat hits (a volume without heights); None without flat hits."""
        if self.empty:
            return None
        zc = self.origin[2] + (np.arange(len(self.flat_z)) + 0.5) * FLOOR_BIN_M
        h = self.flat_z.copy()
        if below is not None:
            h[zc > below - MIN_CAMERA_HEIGHT_M] = 0.0
        if h.max() > 0:
            k = np.ones(FLOOR_SMOOTH_BINS) / FLOOR_SMOOTH_BINS
            s = np.convolve(h, k, mode="same")
            left = np.concatenate([[-1.0], s[:-1]])
            right = np.concatenate([s[1:], [-1.0]])
            peaks = np.flatnonzero((s >= left) & (s > right) & (s >= FLOOR_PEAK_SHARE * s.max()))
            p = int(peaks[0]) if near is None else \
                int(peaks[np.argmin(np.abs(zc[peaks] - near))])
            if near is not None and abs(float(zc[p]) - near) > FLOOR_MATCH_M:
                return float(near)  # no such plane among the flat points: as named
            sel = np.abs(zc - zc[p]) <= FLOOR_REFINE_M
            return float((zc[sel] * h[sel]).sum() / h[sel].sum())
        per = self.flat.reshape(self.shape[0], -1).sum(axis=1).astype(np.float64)
        if per.max() <= 0:
            return None
        k_ = int(np.argmax(per >= 0.25 * per.max()))
        return float(self.origin[2] + (k_ + 0.5) * self.vz)


# ------------------------------------------------------------------------------------------------
# a band


@dataclass
class Layers:
    origin: Array  # x, y of cell [0, 0]'s corner
    cell: float
    state: NDArray[np.uint8]  # (rows y, cols x)
    observations: NDArray[np.uint16]
    height: NDArray[np.float32]
    floor_observed: NDArray[np.uint8]
    top: NDArray[np.float32] | None = None  # the highest surface in the band (NaN: none)

    @property
    def shape(self) -> tuple[int, int]:
        r, c = self.state.shape
        return int(r), int(c)

    def cell_of(self, xy: Sequence[float]) -> tuple[int, int]:
        """(row, col) of a map point (may lie outside the grid)."""
        return (math.floor((xy[1] - self.origin[1]) / self.cell),
                math.floor((xy[0] - self.origin[0]) / self.cell))

    def centre(self, row: float, col: float) -> Array:
        return np.array([self.origin[0] + (col + 0.5) * self.cell,
                         self.origin[1] + (row + 0.5) * self.cell])


def layers(vol: Volume, floor_z: float, z_min: float, z_max: float,
           floor_sigma: float = FLOOR_SIGMA_DEFAULT_M, height_cap: float = HEIGHT_CAP_M
           ) -> Layers:
    """The band's layers at the volume's resolution (see the module docstring): the floor band
    is ``core.constants.floor_band_m(floor_sigma)``, ``height_m`` is capped at ``height_cap``
    (both relative to ``floor_z``)."""
    Z, Y, X = vol.shape
    # a column needs no other's voxels, so a few rows of columns at a time: their voxels as
    # floats take ten times the volume's own memory (a street of 55 x 41 m: 1.4 GB)
    n = max(1, LAYER_VOXELS // max(1, Z * X))
    parts = [_columns(vol, slice(a, a + n), floor_z, z_min, z_max, floor_sigma, height_cap)
             for a in range(0, max(Y, 1), n)]
    c = _Columns(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(_Columns)))
    height, floor_obs = c.height, c.floor_obs
    # a drop (map.md §6, oms/2.9): no floor seen in the cell, and a surface (the evidence an
    # occupied cell needs) lower than the floor band, by its height as the band classifies;
    # but a cell where an obstacle of the band stands above the floor (a wall that rises from
    # below the floor, a wall's foot under a floor estimated too high) reads as that obstacle
    drop = c.below & ~floor_obs & ~c.obstacle
    if drop.any():
        drop = _drops(drop, c.below_z, c.floor_z, drop_step_m(floor_sigma), vol.voxel)
        height = np.where(drop, c.below_z - floor_z, height).astype(np.float32)
    free2 = (c.passed | floor_obs) & ~c.occupied & ~drop
    state = np.where(c.occupied | drop, OCCUPIED, np.where(free2, FREE, UNKNOWN)).astype(np.uint8)
    floor_observed = np.where(drop, FLOOR_DROP, floor_obs).astype(np.uint8)
    return Layers(vol.origin[:2].copy(), vol.voxel, state, vol.obs.copy(), height,
                  floor_observed, c.band_top)


@dataclass
class _Columns:
    """What ``layers`` needs of each column (rows y, columns x)."""

    occupied: NDArray[np.bool_]  # a surface in the band
    obstacle: NDArray[np.bool_]  # ... above the floor
    band_top: NDArray[np.float32]  # the highest one, relative to the floor (NaN: none)
    floor_obs: NDArray[np.bool_]  # a floor-like surface
    floor_z: Array  # the lowest one's height (NaN: none)
    height: NDArray[np.float32]  # the highest surface up to the cap, relative to the floor
    below: NDArray[np.bool_]  # a surface below the floor band
    below_z: Array  # the highest one's height (NaN: none)
    passed: NDArray[np.bool_]  # a ray through the band


def _columns(vol: Volume, rows: slice, floor_z: float, z_min: float, z_max: float,
             floor_sigma: float, height_cap: float) -> _Columns:
    Z = vol.shape[0]
    zc = vol.origin[2] + (np.arange(Z) + 0.5) * vol.vz - floor_z  # relative to the floor
    hits, frees = vol.hit[:, rows], vol.free[:, rows]
    hit = hits.astype(np.float32)
    free = frees.astype(np.float32)
    surface = (hits > 0) & (hit >= OCC_RATIO * (hit + free))
    # floor-like: a surface within the floor band of the floor's height (map.md §6: it never
    # makes an occupied cell), by the height of the surface its hits make, not the voxel's
    # centre, wherever the floor falls in the voxels; whatever its normals (the stencil's
    # normals break at grazing angles and image borders)
    sz = vol.surface_z(rows)
    floorlike = (hits > 0) & (np.abs(sz - floor_z) <= floor_band_m(floor_sigma))
    surface &= ~floorlike
    # the height band, the height cap and the heights reported go by the surface's height too
    # (map.md §6: only surfaces inside the band make a cell occupied); a voxel's surface lies
    # inside the voxel, so the highest voxel holding one holds the highest surface
    rel = sz - floor_z
    in_band = surface & (rel >= z_min) & (rel <= z_max)

    def pick(m: NDArray[np.bool_], of: Array, highest: bool = True) -> Array:
        """Per column, ``of`` at the highest (else the lowest) voxel of ``m`` (NaN: none)."""
        if not Z:
            return np.full(m.shape[1:], np.nan)
        k = Z - 1 - np.argmax(m[::-1], axis=0) if highest else np.argmax(m, axis=0)
        return np.where(m.any(axis=0), np.take_along_axis(of, k[None], 0)[0], np.nan)

    below = surface & (sz < floor_z - floor_band_m(floor_sigma))
    band = ((zc >= z_min) & (zc <= z_max))[:, None, None]  # rays through the band: by voxel
    return _Columns(
        in_band.any(axis=0), (in_band & (sz > floor_z)).any(axis=0),
        pick(in_band, rel).astype(np.float32), floorlike.any(axis=0),
        pick(floorlike, sz, highest=False),
        pick((surface | floorlike) & (rel <= height_cap), rel).astype(np.float32),
        below.any(axis=0), pick(below, sz), ((frees > 0) & band).any(axis=0))


def drop_step_m(floor_sigma: float) -> float:
    """The height step a drop needs beside the floor it is seen next to: half the floor band,
    ``DROP_STEP_MIN_M`` at least (``_drops``)."""
    return max(DROP_STEP_MIN_M, DROP_STEP_BANDS * floor_band_m(floor_sigma))


def _drops(cand: NDArray[np.bool_], h_below: Array, h_floor: Array, step: float, cell: float
           ) -> NDArray[np.bool_]:
    """The drop cells among the candidates ``cand`` (no floor seen, a surface below the floor
    band): those whose surface does not continue the observed floor, in connected pieces
    (8-connected) of ``DROP_MIN_M2`` at least.

    ``h_below`` is each column's highest surface below the band (NaN: none), ``h_floor`` its
    lowest floor-like surface (NaN: no floor seen). A surface below the band **continues the
    floor** when it is reached from a floor-like surface through neighbouring columns
    (8-connected) whose heights differ by ``step`` at most, along the surfaces below the band
    alone (those under a seen floor included), never down a column: the floor's own sheet,
    sagging or sloping below the band as far monocular depth and tilted poses make it, or a
    ramp. A drop has a step: the lower floor past an edge, seen beyond the strip the edge
    hides or right beside it, a stair, a hole. Without this, the floor of a real room seen
    from a low camera made hundreds to thousands of drop cells, some more than 1 m down
    (README, "Drops"). The reach is by connection, so a lower floor that a slope or a leaning
    face joins to the floor's height reads as its continuation too."""
    Y, X = cand.shape
    has = np.isfinite(h_below)
    n = int(has.sum())
    ids = np.full((Y + 2, X + 2), -1, np.int64)
    ids[1:-1, 1:-1][has] = np.arange(n)
    pf = np.pad(h_floor, 1, constant_values=np.nan)
    pb = np.pad(h_below, 1, constant_values=np.nan)
    seed = np.zeros((Y, X), bool)
    a: list[NDArray[np.int64]] = []
    b: list[NDArray[np.int64]] = []
    for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1), (0, -1), (-1, 1), (-1, 0), (-1, -1)):
        win = (slice(1 + dr, Y + 1 + dr), slice(1 + dc, X + 1 + dc))
        seed |= np.abs(h_below - pf[win]) <= step  # beside a floor-like surface (NaN: never)
        if (dr, dc) > (0, 0):  # each pair of neighbours once
            link = np.abs(h_below - pb[win]) <= step
            a.append(ids[1:-1, 1:-1][link])
            b.append(ids[win][link])
    rows, cols = np.concatenate(a), np.concatenate(b)
    graph = sparse.coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(n, n))
    _, part = csgraph.connected_components(graph, directed=False)
    continues = np.zeros((Y, X), bool)
    continues[has] = np.isin(part, part[ids[1:-1, 1:-1][seed]])
    drop = cand & ~continues
    lab, _ = ndimage.label(drop, np.ones((3, 3), bool))
    big: NDArray[np.bool_] = np.bincount(lab.ravel()) * cell * cell >= DROP_MIN_M2
    return drop & big[lab]


def resample(lay: Layers, cell: float) -> Layers:
    """The layers on cells of ``cell`` metres over the same extent: nearest for finer cells; for
    coarser ones, the worst state (occupied, then free), the most observations, the highest
    surface and any observed floor of the cells each covers; a coarse cell covering a drop is a
    drop (as its worst state is occupied), its height the highest of its drops' surfaces."""
    if abs(cell - lay.cell) < 1e-9:
        return lay
    R, C = lay.shape
    rows = max(1, math.ceil(R * lay.cell / cell - 1e-9))
    cols = max(1, math.ceil(C * lay.cell / cell - 1e-9))
    if cell < lay.cell:
        r = np.minimum(((np.arange(rows) + 0.5) * cell / lay.cell).astype(int), R - 1)
        c = np.minimum(((np.arange(cols) + 0.5) * cell / lay.cell).astype(int), C - 1)
        g = np.ix_(r, c)
        return Layers(lay.origin, cell, lay.state[g], lay.observations[g], lay.height[g],
                      lay.floor_observed[g], None if lay.top is None else lay.top[g])
    r = np.minimum(((np.arange(R) + 0.5) * lay.cell / cell).astype(int), rows - 1)
    c = np.minimum(((np.arange(C) + 0.5) * lay.cell / cell).astype(int), cols - 1)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    target = (rr * cols + cc).ravel()
    prio = np.array([0, 1, 2], np.uint8)[lay.state.ravel()]  # unknown < free < occupied
    state = np.zeros(rows * cols, np.uint8)
    np.maximum.at(state, target, prio)
    obs = np.zeros(rows * cols, np.uint16)
    np.maximum.at(obs, target, lay.observations.ravel())
    # a drop (3) over seen (1) over free by rule (2) over not seen (0)
    rank = np.zeros(rows * cols, np.uint8)
    np.maximum.at(rank, target, np.array([0, 2, 1, 3], np.uint8)[lay.floor_observed.ravel()])
    fl = np.array([0, 2, 1, 3], np.uint8)[rank].reshape(rows, cols)

    def highest(a: NDArray[np.float32]) -> NDArray[np.float32]:
        h = np.full(rows * cols, -np.inf, np.float32)
        np.maximum.at(h, target, np.where(np.isnan(a), -np.inf, a).ravel())
        h[np.isinf(h)] = np.nan
        return h.reshape(rows, cols)

    drops = highest(np.where(lay.floor_observed == FLOOR_DROP, lay.height, np.nan))
    height = np.where(fl == FLOOR_DROP, drops, highest(lay.height)).astype(np.float32)
    return Layers(lay.origin, cell, state.reshape(rows, cols), obs.reshape(rows, cols),
                  height, fl, None if lay.top is None else highest(lay.top))


def inflate_walls(lay: Layers) -> Layers:
    """The layers with every thin wall grown by one cell into the cells beside it: a wall is a
    connected occupied structure (8-connected) at least ``WALL_EXTENT_M`` long, grown on a side
    where it is less than ``WALL_THICK_CELLS`` thick across (the noise of the depth has not
    thickened it already). A wall's
    face lies anywhere in its cell, and a thin wall seen from both sides sits on a cell boundary:
    the cell beside it may hold the surface. Furniture and thin obstacles are left as seen. The
    grown cells take the highest surface of the wall cells beside them (``top``). A drop cell is
    no wall: it neither grows nor is grown into."""
    occ = (lay.state == OCCUPIED) & (lay.floor_observed != FLOOR_DROP)
    lab, n = ndimage.label(occ, np.ones((3, 3), bool))
    big = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        assert sl is not None
        big[i] = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * lay.cell \
            >= WALL_EXTENT_M
    cross = ndimage.generate_binary_structure(2, 1)
    wall = np.pad(big[lab], WALL_THICK_CELLS + 1)
    R, C = occ.shape
    k = WALL_THICK_CELLS + 1
    grow = np.zeros_like(occ)
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        def at(m: int, dr: int = dr, dc: int = dc) -> NDArray[np.bool_]:
            return wall[k + m * dr:k + m * dr + R, k + m * dc:k + m * dc + C]
        thick = np.ones_like(occ)
        for m in range(1, WALL_THICK_CELLS + 1):
            thick &= at(m)
        grow |= at(1) & ~thick  # beside a wall thinner than WALL_THICK_CELLS that way
    grow &= lay.state != OCCUPIED
    state = lay.state.copy()
    state[grow] = OCCUPIED
    top = None
    if lay.top is not None:
        t = np.where(np.isnan(lay.top) | ~big[lab], -np.inf, lay.top)
        top = lay.top.copy()
        top[grow] = ndimage.maximum_filter(t, footprint=cross)[grow]
    return Layers(lay.origin, lay.cell, state, lay.observations, lay.height,
                  lay.floor_observed.copy(), top)


# ------------------------------------------------------------------------------------------------
# camera stands


@dataclass(frozen=True)
class Stand:
    """A keyframe camera: its pose, the intrinsics of its image and, when the frame stated it,
    its height above the floor."""

    T_map_cam: Array
    K: Array  # 3x3
    width: int
    height: int
    height_m: float | None = None


def camera_height(stand: Stand, floor_z: float) -> float:
    """The camera's height above the floor: its pose above ``floor_z``, or the frame's stated
    height when that is larger (a floor estimate too high would shrink the blind disc)."""
    h = float(np.asarray(stand.T_map_cam, np.float64)[2, 3]) - floor_z
    return max(h, stand.height_m) if stand.height_m is not None else h


def blind_radius(stand: Stand, floor_z: float) -> float:
    """Horizontal radius of the floor the camera could not see in front of it: where its lower
    field-of-view edge (the bottom row's centre) meets the floor; 0 when that edge looks
    less than ``MIN_DEPRESSION_DEG`` below the horizon; at most ``BLIND_RING_MAX_M``."""
    from oh_my_slam.core.geometry import unproject_pixels

    T = np.asarray(stand.T_map_cam, np.float64)
    h = camera_height(stand, floor_z)
    if h <= 0:
        return 0.0
    K = np.asarray(stand.K, np.float64)
    ray = unproject_pixels(np.array([K[0, 2]]), np.array([float(stand.height)]), np.ones(1), K)[0]
    d = T[:3, :3] @ ray
    d /= np.linalg.norm(d)
    depression = math.degrees(math.asin(max(-1.0, min(1.0, -float(d[2])))))
    if depression < MIN_DEPRESSION_DEG:
        return 0.0
    return min(h / math.tan(math.radians(depression)), BLIND_RING_MAX_M)


def stood_places(stands: Sequence[Stand], floor_z: float, voxel: float = VOXEL_M) -> Array:
    """The stands (map.md §6 "Where the robot stood is free"): per camera its x, y and the
    radius of its blind disc (``blind_radius``), a voxel at least (its own cell)."""
    return np.array([[*np.asarray(st.T_map_cam, np.float64)[:2, 3],
                      max(blind_radius(st, floor_z), voxel)] for st in stands]).reshape(-1, 3)


def _disc(lay: Layers, xy: Array, radius: float
          ) -> tuple[NDArray[np.int64], NDArray[np.int64], Array]:
    """(rows, cols, distances) of the cells whose centres lie within ``radius`` of ``xy``, plus
    its own."""
    R, C = lay.shape
    r0, c0 = lay.cell_of(xy)
    # the disc's square, clipped to the grid: a radius of any size costs at most the grid
    k = math.ceil(min(radius / lay.cell, float(R + C + abs(r0) + abs(c0)))) + 1
    (ra, rb), (ca, cb) = (np.clip([i - k, i + k + 1], 0, n) for i, n in ((r0, R), (c0, C)))
    rr, cc = np.mgrid[ra:rb, ca:cb]
    cen_x = lay.origin[0] + (cc + 0.5) * lay.cell
    cen_y = lay.origin[1] + (rr + 0.5) * lay.cell
    dist = np.hypot(cen_x - xy[0], cen_y - xy[1])
    inside = (dist <= radius) | ((rr == r0) & (cc == c0))
    return rr[inside], cc[inside], dist[inside]


def _past_drop(lay: Layers, drop: NDArray[np.bool_], xy: Array, r: NDArray[np.int64],
               c: NDArray[np.int64], dist: Array) -> NDArray[np.bool_]:
    """Per cell (``r``, ``c``, its centre ``dist`` from ``xy``): whether it is a drop cell or the
    straight segment from ``xy`` to its centre crosses one (map.md §6: such a cell is never free
    by rule). Exact: each segment is tested against the square of every drop cell in the cells'
    bounding box (a segment stays inside it), a segment that only touches a square's edge or
    corner not crossing it."""
    out = np.zeros(r.shape, bool)
    if not r.size:
        return out
    me_r, me_c = lay.cell_of(xy)
    r0, r1 = min(int(r.min()), me_r), max(int(r.max()), me_r)
    c0, c1 = min(int(c.min()), me_c), max(int(c.max()), me_c)
    R, C = lay.shape
    sub = drop[max(r0, 0):min(r1, R - 1) + 1, max(c0, 0):min(c1, C - 1) + 1]
    dr, dc = np.nonzero(sub)
    if not dr.size:
        return out  # no drop near these cells
    cell, eps = lay.cell, 1e-9 * lay.cell
    x0 = lay.origin[0] + (dc + max(c0, 0)) * cell + eps  # the drop squares, shrunk by eps
    y0 = lay.origin[1] + (dr + max(r0, 0)) * cell + eps
    x1, y1 = x0 + cell - 2 * eps, y0 + cell - 2 * eps
    ex = lay.origin[0] + (c + 0.5) * cell - xy[0]  # each segment: xy + t (ex, ey), t in [0, 1]
    ey = lay.origin[1] + (r + 0.5) * cell - xy[1]

    def slab(lo: Array, hi: Array, p: float, e: Array) -> tuple[Array, Array]:
        """The t range inside [lo, hi] along one axis, (segments, squares)."""
        e2 = e[:, None]
        flat = np.abs(e2) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (lo[None] - p) / np.where(flat, 1.0, e2)
            b = (hi[None] - p) / np.where(flat, 1.0, e2)
        inside = (lo[None] <= p) & (p <= hi[None])
        tmin = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(a, b))
        tmax = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(a, b))
        return tmin, tmax

    step = max(1, 2_000_000 // max(dr.size, 1))
    for k in range(0, r.size, step):
        sl = slice(k, k + step)
        ax, bx = slab(x0, x1, float(xy[0]), ex[sl])
        ay, by = slab(y0, y1, float(xy[1]), ey[sl])
        lo = np.maximum(np.maximum(ax, ay), 0.0)
        hi = np.minimum(np.minimum(bx, by), 1.0)
        out[sl] = (lo <= hi).any(axis=1)
    past: NDArray[np.bool_] = drop[r, c] | out
    return past


def mark_stands(lay: Layers, stands: Sequence[Stand], floor_z: float,
                footprint_radius: float | None, blind_disc: str = "full") -> None:
    """Free the camera cells (and the footprint) whatever was seen there, and each camera's blind
    disc (in place): its floor out to ``blind_radius``, which the camera could not see. A cell of
    the disc stays occupied only when it holds a surface the camera could see: higher, by
    ``SIGHT_MARGIN_M``, than the camera's lowest line of sight above that cell (a wall, a door
    jamb, a table's leg), not what lies below it (other frames' floor noise, a low step); and
    the disc stops at those surfaces (not the floor behind a wall that cuts the disc). Every
    other cell of the disc is free, already free ones included; those whose floor nobody saw get
    ``floor_observed`` 2 (free by rule).

    ``blind_disc`` (map.md §6, oms/2.9, one of ``BLIND_DISCS``): ``full`` as above;
    ``footprint`` the footprint's disc alone; ``none`` the camera's own cell alone, whatever the
    footprint. Whatever it is, a drop cell stays a drop, and so does every cell past one from
    the camera (``_past_drop``): no cell at all for a camera that stands over a drop."""
    drop = lay.floor_observed == FLOOR_DROP
    for st in stands:
        xy = np.asarray(st.T_map_cam, np.float64)[:2, 3]
        r, c, dist = _disc(lay, xy, 0.0 if blind_disc == "none" else footprint_radius or 0.0)
        ok = ~_past_drop(lay, drop, xy, r, c, dist)
        r, c = r[ok], c[ok]
        lay.state[r, c] = FREE
        _by_rule(lay, r, c)
        if blind_disc != "full":
            continue
        ring = blind_radius(st, floor_z)
        if ring <= lay.cell:
            continue
        r, c, dist = _disc(lay, xy, ring)
        if not r.size:  # the camera and its disc lie outside the grid
            continue
        sight = camera_height(st, floor_z) * (1.0 - dist / ring)
        occ = lay.state[r, c] == OCCUPIED
        if lay.top is None:
            keep = occ
        else:
            with np.errstate(invalid="ignore"):
                keep = occ & ~(lay.top[r, c] <= sight + SIGHT_MARGIN_M)
        # the disc's cells the camera cell reaches without crossing a kept surface
        r0, c0 = r.min(), c.min()
        box = np.zeros((r.max() - r0 + 1, c.max() - c0 + 1), bool)
        box[r - r0, c - c0] = ~keep
        lab, _ = ndimage.label(box)
        me = lay.cell_of(xy)
        if not (0 <= me[0] - r0 < box.shape[0] and 0 <= me[1] - c0 < box.shape[1]):
            continue  # the camera lies outside the grid
        go = (lab[r - r0, c - c0] == lab[me[0] - r0, me[1] - c0]) & ~keep
        go &= ~_past_drop(lay, drop, xy, r, c, dist)
        lay.state[r[go], c[go]] = FREE
        _by_rule(lay, r[go], c[go])


def _by_rule(lay: Layers, r: NDArray[np.int64], c: NDArray[np.int64]) -> None:
    """``floor_observed`` 2 on free cells whose floor was not seen."""
    m = (lay.floor_observed[r, c] == 0) & (lay.state[r, c] == FREE)
    lay.floor_observed[r[m], c[m]] = FLOOR_BY_RULE


# ------------------------------------------------------------------------------------------------
# features


@dataclass
class Region:
    cells: NDArray[np.bool_]
    area_m2: float
    centroid: Array
    polygon: list[list[float]]
    coverage_share: float
    id: int = 0


@dataclass
class Passage:
    centre: Array
    width: float
    normal_deg: float
    jambs: tuple[Array, Array]
    # indices into the regions list until ids are assigned; None: a never-observed far side
    regions: tuple[int, int | None]
    kind: str  # "door" when ``leaves`` is not empty, else "opening"
    leaf: dict[str, Any] | None  # the largest of ``leaves`` (deprecated in the API)
    id: int = 0
    # every door leaf, largest first: ``polygon_m``, ``intrudes``, ``object_id``
    leaves: list[dict[str, Any]] = field(default_factory=list)
    narrow: bool | None = None  # narrower than the robot (null without its footprint)
    frontier: int | None = None  # index into the frontiers on the unobserved far side


@dataclass
class Frontier:
    centre: Array
    length: float
    region: int | None  # index into the regions list until ids are assigned
    id: int = 0


@dataclass
class Features:
    regions: list[Region]
    passages: list[Passage]
    frontiers: list[Frontier]
    labels: NDArray[np.int32]  # region index + 1 per cell (0: none)


def _geodesic_labels(free: NDArray[np.bool_], seeds: NDArray[np.int32]) -> NDArray[np.int32]:
    """Each free cell's nearest seed label through free cells (8-connected breadth-first, by
    steps), 0 where none reaches."""
    R, C = free.shape
    lab = np.where(free, seeds, 0).astype(np.int32)
    pad_free = np.pad(free, 1)
    lab = np.pad(lab, 1)
    W = C + 2
    front = np.flatnonzero(lab.ravel())
    offs = np.array([-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1])
    flat_lab, flat_free = lab.ravel(), pad_free.ravel()
    while front.size:
        nb = (front[:, None] + offs[None, :]).ravel()
        src = np.repeat(front, len(offs))
        ok = flat_free[nb] & (flat_lab[nb] == 0)
        nb, src = nb[ok], src[ok]
        if not nb.size:
            break
        nb, first = np.unique(nb, return_index=True)
        flat_lab[nb] = flat_lab[src[first]]
        front = nb
    return flat_lab.reshape(R + 2, C + 2)[1:-1, 1:-1]


def _march(free: NDArray[np.bool_], p: Array, u: Array, max_t: float) -> tuple[float, tuple[int, int] | None]:
    """Distance (in cells) from ``p`` (cell coordinates: col + 0.5, row + 0.5 is a centre) along
    the unit direction ``u`` (col, row) to the boundary of the first cell that is not free (at
    most ``max_t``), and that cell (None beyond the grid: the grid's edge is the boundary)."""
    R, C = free.shape
    step = 0.25
    t = np.arange(1, int(max_t / step) + 1) * step
    x = np.floor(p[0] + u[0] * t).astype(np.int64)
    y = np.floor(p[1] + u[1] * t).astype(np.int64)
    inside = (x >= 0) & (x < C) & (y >= 0) & (y < R)
    blocked = ~inside
    blocked[inside] = ~free[y[inside], x[inside]]
    if not blocked.any():
        return max_t, None
    k = int(np.argmax(blocked))
    col, row, tk = int(x[k]), int(y[k]), float(t[k])
    # entry into that cell (slab method), within the last step
    ts = [min((lo - p[a]) / u[a], (lo + 1 - p[a]) / u[a])
          for a, lo in ((0, col), (1, row)) if abs(u[a]) > 1e-12]
    entry = min(max(max(ts), tk - step), tk)
    return entry, (row, col) if bool(inside[k]) else None


def _march_many(free: NDArray[np.bool_], P: Array, U: Array, max_t: float) -> Array:
    """``_march`` of many rays at once, to the first step inside a cell not free (a screening:
    up to half a cell past its boundary)."""
    R, C = free.shape
    step = 0.5
    t = np.arange(1, int(max_t / step) + 1) * step
    x = np.floor(P[:, 0:1] + U[:, 0:1] * t[None]).astype(np.int64)
    y = np.floor(P[:, 1:2] + U[:, 1:2] * t[None]).astype(np.int64)
    inside = (x >= 0) & (x < C) & (y >= 0) & (y < R)
    blocked = ~inside
    blocked[inside] = ~free[y[inside], x[inside]]
    first = np.argmax(blocked, axis=1)
    return np.where(blocked.any(axis=1), t[first], max_t)


def _walled_many(state: NDArray[np.uint8], E1: Array, E2: Array, cell: float
                 ) -> NDArray[np.bool_]:
    """``_walled`` of many chords at once (ends (N, 2) in cell coordinates)."""
    R, C = state.shape
    L = np.linalg.norm(E2 - E1, axis=1)
    U = (E2 - E1) / np.maximum(L, 1e-9)[:, None]
    nrm = np.column_stack([-U[:, 1], U[:, 0]])
    n = max(2, round(JAMB_RUN_M / cell * 4))
    t = (np.arange(n) + 0.5) * (JAMB_RUN_M / cell) / n
    ok = L > 1e-9
    for end, d in ((E2, U), (E1, -U)):
        pts = end[:, None, :] + d[:, None, :] * t[None, :, None]
        occ = np.zeros((len(E1), n), bool)
        for off in (0.0, -1.0, 1.0):
            q = pts + off * nrm[:, None, :]
            x, y = np.floor(q[..., 0]).astype(np.int64), np.floor(q[..., 1]).astype(np.int64)
            inside = (x >= 0) & (x < C) & (y >= 0) & (y < R)
            ok &= inside.all(axis=1)
            v = np.where(inside, state[np.clip(y, 0, R - 1), np.clip(x, 0, C - 1)], UNKNOWN)
            occ |= v == OCCUPIED
            if off == 0.0:
                ok &= ~(v == FREE).any(axis=1)
        ok &= occ.mean(axis=1) >= JAMB_OCCUPIED
    return ok


def _chord_at(free: NDArray[np.bool_], p: Array, theta: float, max_t: float
              ) -> tuple[float, Array, Array, tuple[int, int] | None, tuple[int, int] | None]:
    """The free chord through ``p`` (cell coordinates) at angle ``theta``: (length in cells, end
    a, end b, the non-free cells it ends on)."""
    u = np.array([math.cos(theta), math.sin(theta)])
    t1, c1 = _march(free, p, u, max_t)
    t2, c2 = _march(free, p, -u, max_t)
    return t1 + t2, p + u * t1, p - u * t2, c1, c2


def _passage_chords(state: NDArray[np.uint8], cell: float,
                    cut_free: NDArray[np.bool_] | None = None
                    ) -> tuple[list[Any], list[Any], list[Any]]:
    """The passages' chords: through every free cell on the ridge of the clearance (its distance
    to anything not free a local maximum) with a clearance below ``PASSAGE_MAX_W / 2``, the chord
    toward its nearest obstacle, refined to the shortest within ``CHORD_REFINE_DEG``; kept when it
    lies in a wall (``_walled``), narrowed beside it (``_narrowest``) and cuts the free space
    (``cut_free``, else ``state``'s; ``_separates``, with the chords kept before it), the
    shortest of those whose centres lie within half its length or ``NMS_M`` of each other: a chord
    that does not cut the free space suppresses none. (kept, rest, pockets): ``rest`` the chords
    that cut nothing alone, or only a pocket, the shortest per gap beside no kept one
    (``_together``); ``pockets`` those of them that cut off a pocket."""
    free = state == FREE
    edt, idx = ndimage.distance_transform_edt(np.pad(free, 1), return_indices=True)
    edt = edt[1:-1, 1:-1]
    iy, ix = idx[0][1:-1, 1:-1] - 1, idx[1][1:-1, 1:-1] - 1
    pad = np.pad(edt, 1)
    R, C = edt.shape
    axis = np.zeros(edt.shape, bool)  # a local maximum across some direction: the medial axis
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = pad[1 + dr:R + 1 + dr, 1 + dc:C + 1 + dc]
        b = pad[1 - dr:R + 1 - dr, 1 - dc:C + 1 - dc]
        axis |= (edt >= a) & (edt >= b)
    ridge = free & axis & (edt * cell <= PASSAGE_MAX_W / 2 + cell) & \
        (edt * cell >= MIN_PASSAGE_W / 2)
    max_t = CHORD_MAX_M / cell
    rc = np.argwhere(ridge)
    P = rc[:, ::-1] + 0.5
    D = np.column_stack([ix[rc[:, 0], rc[:, 1]], iy[rc[:, 0], rc[:, 1]]]) + 0.5 - P
    lim = PASSAGE_MAX_W / cell + 1
    found = []
    for theta in (np.arctan2(D[:, 1], D[:, 0]),):  # toward the nearest obstacle
        U = np.column_stack([np.cos(theta), np.sin(theta)])
        t1 = _march_many(free, P, U, lim)
        t2 = _march_many(free, P, -U, lim)
        keep = (t1 + t2) * cell <= PASSAGE_MAX_W + cell
        keep[keep] = _walled_many(state, P[keep] - U[keep] * t2[keep, None],
                                  P[keep] + U[keep] * t1[keep, None], cell)
        for k in np.flatnonzero(keep):
            L, e1, e2, _, _ = _chord_at(free, P[k], float(theta[k]), max_t)
            if L * cell <= PASSAGE_MAX_W and _walled(state, e1, e2, cell):
                found.append((L, P[k], float(theta[k])))
    out: list[tuple[float, Array, Array, tuple[int, int] | None, tuple[int, int] | None]] = []
    rest: list[tuple[float, Array, Array, tuple[int, int] | None, tuple[int, int] | None]] = []
    centres: list[tuple[Array, float]] = []
    left: list[tuple[Array, float, Any]] = []  # chords that do not separate the free space alone
    pockets: list[Any] = []  # those of rest that cut off a pocket
    barrier = np.zeros(state.shape, np.uint8)
    cut_free = state == FREE if cut_free is None else cut_free

    def near(p: Array) -> bool:
        return any(float(np.linalg.norm(p - q)) * cell < max(Lq * cell / 2, NMS_M)
                   for q, Lq in centres)

    def accept(p: Array, L: float, narrow: Any, into: list[Any]) -> None:
        centres.append((p, L))
        mid = (narrow[1] + narrow[2]) / 2
        if all(float(np.linalg.norm(mid - (o[1] + o[2]) / 2)) * cell >= NMS_M
               for o in [*out, *rest]):
            into.append(narrow)
            if into is out:
                _draw(barrier, narrow[1], narrow[2])

    for _, p, th in sorted(found, key=lambda f: (f[0], f[1][1], f[1][0])):
        if near(p):
            continue
        walled = [ch for ch in (_chord_at(free, p, th + math.radians(a), max_t)
                                for a in np.arange(-CHORD_REFINE_DEG, CHORD_REFINE_DEG + 0.5, 1.0))
                  if _walled(state, ch[1], ch[2], cell)]
        best = min(walled, key=lambda ch: round(ch[0], 6)) if walled else \
            _chord_at(free, p, th, max_t)
        narrow = _narrowest(free, best, cell, max_t, state)
        cuts = _separates(cut_free, barrier, narrow, cell)
        if cuts == "cuts":
            accept(p, best[0], narrow, out)
        elif cuts == "pocket":  # suppressing the chords beside it, as before, for features' test
            n_rest = len(rest)
            accept(p, best[0], narrow, rest)
            pockets += rest[n_rest:]
        elif cuts == "no":  # neither kept nor suppressing the chords beside it, for now
            left.append((p, best[0], narrow))
    # those that may cut it only together, the shortest per gap
    for p, L, narrow in left:
        if not near(p):
            accept(p, L, narrow, rest)
    return out, rest, pockets


def _door_chords(state: NDArray[np.uint8], lay: Layers, chords: Sequence[Any],
                 doors: Sequence[Sequence[float]], cut_free: NDArray[np.bool_] | None = None,
                 others: Sequence[Any] = ()) -> tuple[list[Any], list[Any]]:
    """The chords of the door-labelled objects no chord passes near (within ``DOOR_OBJECT_M``;
    ``chords``, the cut ones, ``others``, the pockets' chords, and the doors' before, fallbacks
    included):
    a wall seen from one side, or partly, or hidden behind open leaves, need not pass
    ``_walled``, but a door object says where the gap is. Through the free cells within
    ``DOOR_SEARCH_M`` of the door, every ``DOOR_CHORD_STEP_DEG``, the free chords that end on
    occupied cells at both ends, ``DOOR_MIN_W`` to ``DOOR_CHORD_MAX_W`` of free width, across the
    gap (their midpoint's clearance ``DOOR_CLEAR_SHARE`` of their length at least): of those that
    lie in the door's wall line (``_door_walled``) and end on occupied cells, or on a jamb hidden
    behind an open leaf (unknown, with the wall going on beyond it), the one with most wall seen
    beyond its ends, then the shortest; else (a door seen partly) the shortest ending on occupied
    cells of a door's width (up to ``DOOR_MAX_W``) or in a wall (``_walled``). Then narrowed
    beside it (``_narrowest``): open leaves count as obstacles. Only a chord that cuts the free
    space (``cut_free``, else ``state``'s), with ``chords`` and the doors' chords before it
    (``_separates``, before and after narrowing), is picked. (picked, rest): ``rest`` the
    pick of the rules alone (of a door's width) of each door where none does, unless its
    midpoint lies within ``NMS_M`` of a cut chord's (``_together``)."""
    free = state == FREE
    cut_free = free if cut_free is None else cut_free
    cell = lay.cell
    max_t = CHORD_MAX_M / cell
    clear = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1]
    barrier = np.zeros(state.shape, np.uint8)
    for ch in chords:
        _draw(barrier, ch[1], ch[2])
    out: list[Any] = []
    rest: list[Any] = []
    for d in doors:
        c = np.array([(d[0] - lay.origin[0]) / cell, (d[1] - lay.origin[1]) / cell])
        if any(_segment_distance(c, ch[1], ch[2]) * cell <= DOOR_OBJECT_M
               for ch in [*chords, *others, *out, *rest]):
            continue
        k = math.ceil(DOOR_SEARCH_M / cell)
        r0, c0 = math.floor(c[1]), math.floor(c[0])
        ranked: dict[Any, tuple[Any, Any]] = {}  # per pair of end cells: (key, chord)
        other: dict[Any, tuple[Any, Any]] = {}
        for r in range(max(r0 - k, 0), min(r0 + k + 1, state.shape[0])):
            for cc in range(max(c0 - k, 0), min(c0 + k + 1, state.shape[1])):
                if not free[r, cc] or math.hypot(r - r0, cc - c0) > k:
                    continue
                for a in np.radians(np.arange(0.0, 180.0, DOOR_CHORD_STEP_DEG)):
                    ch = _chord_at(free, np.array([cc + 0.5, r + 0.5]), float(a), max_t)
                    w = (ch[0] + 2 * JAMB_IN_CELL) * cell
                    if ch[3] is None or ch[4] is None or not DOOR_MIN_W <= w <= DOOR_CHORD_MAX_W:
                        continue
                    mid = np.floor((ch[1] + ch[2]) / 2).astype(int)
                    if clear[mid[1], mid[0]] < DOOR_CLEAR_SHARE * ch[0]:
                        continue  # a chord along a wall, not across a gap
                    ends = (state[ch[4]], state[ch[3]])  # the cells beyond e2's end, e1's
                    walled = _door_walled(state, ch[1], ch[2], cell)
                    if walled is not None and all(v == OCCUPIED or on for v, on in
                                                  zip(ends, walled[:2], strict=True)):
                        # the most wall beyond its ends (the wall line, not a chord between
                        # two open leaves), then the shortest
                        _rank(ranked, (ch[3], ch[4]), (-round(walled[2] / cell), ch[0]), ch)
                    elif ends == (OCCUPIED, OCCUPIED):
                        _rank(other, (ch[3], ch[4]), (ch[0],), ch)
        # the best that cuts the free space; else the shortest of a door's width, or in a wall,
        # that does; else the best of the rules alone, for features' test
        first = sorted(ranked.values(), key=lambda kc: kc[0])
        second = sorted(other.values(), key=lambda kc: kc[0])
        door_wide = [ch for _, ch in second if (ch[0] + 2 * JAMB_IN_CELL) * cell <= DOOR_MAX_W]
        pick = None
        for ch in itertools.chain((ch for _, ch in first), (
                ch for _, ch in second if (ch[0] + 2 * JAMB_IN_CELL) * cell <= DOOR_MAX_W
                or _walled(state, ch[1], ch[2], cell))):
            if _separates(cut_free, barrier, ch, cell) == "cuts" and _separates(
                    cut_free, barrier, narrow := _narrowest(free, ch, cell, max_t, state),
                    cell) == "cuts":
                pick = narrow
                break
        if pick is not None:
            out.append(pick)
            _draw(barrier, pick[1], pick[2])
            continue
        fallback = first[0][1] if first else door_wide[0] if door_wide else None
        if fallback is not None:
            narrow = _narrowest(free, fallback, cell, max_t, state)
            mid = (narrow[1] + narrow[2]) / 2
            if all(float(np.linalg.norm(mid - (o[1] + o[2]) / 2)) * cell >= NMS_M
                   for o in [*chords, *out]):
                rest.append(narrow)
    return out, rest


def _together(free: NDArray[np.bool_], chords: Sequence[Any], rest: Sequence[Any], cell: float
              ) -> list[Any]:
    """The chords of ``rest`` (none cutting the free space alone) that may cut it together (two
    doorways between the same rooms, nearer each other than ``SEPARATE_M``), for ``features``'
    test as before: those that neither cross one of ``chords`` (the cut ones), nor lie beside one
    (``_separates`` "beside"), nor have their midpoint within ``NMS_M`` of an earlier one's (a
    door's chord found by the plain search too)."""
    barrier = np.zeros(free.shape, np.uint8)
    for ch in chords:
        _draw(barrier, ch[1], ch[2])
    out: list[Any] = []
    for ch in rest:
        line = np.zeros(free.shape, np.uint8)
        _draw(line, ch[1], ch[2])
        mid = (ch[1] + ch[2]) / 2
        if not (line & barrier).any() and _separates(free, barrier, ch, cell) != "beside" and \
                all(float(np.linalg.norm(mid - (o[1] + o[2]) / 2)) * cell >= NMS_M for o in out):
            out.append(ch)
    return out


def _pockets(free: NDArray[np.bool_], chords: Sequence[Any], cell: float) -> list[Any]:
    """``chords`` but those that cut off pockets: a region smaller than ``POCKET_M2`` (a niche, a
    corner, a slice of a corridor: no place of its own) is merged, smallest first, into its
    smallest neighbour across one of the chords that bound it, that chord dropped, until no
    chord bounds one."""
    chords = list(chords)
    fixed: set[int] = set()  # pockets no chord bounds, by their first cell
    order = np.arange(free.size).reshape(free.shape)
    while True:
        barrier = np.zeros(free.shape, np.uint8)
        for ch in chords:
            _draw(barrier, ch[1], ch[2])
        parts, n = ndimage.label(free & (barrier == 0))
        area = np.bincount(parts.ravel(), minlength=n + 1) * cell * cell
        labels = np.where(area[parts] >= MIN_REGION_M2, parts, 0)
        first = ndimage.minimum(order, parts, np.arange(n + 1))
        small = [i for i in range(1, n + 1)
                 if MIN_REGION_M2 <= area[i] < POCKET_M2 and int(first[i]) not in fixed]
        if not small:
            return chords
        p = min(small, key=lambda i: (area[i], int(first[i])))
        sides = [_sides(labels, ch[1], ch[2]) for ch in chords]
        bound = [k for k, sd in enumerate(sides) if p in sd]
        if not bound:
            fixed.add(int(first[p]))
            continue
        del chords[min(bound, key=lambda k: (area[sum(sides[k]) - p], k))]


def _rank(best: dict[Any, tuple[Any, Any]], ends: Any, key: Any, ch: Any) -> None:
    """Keep in ``best`` the chord of lowest ``key`` per pair of end cells."""
    if ends not in best or key < best[ends][0]:
        best[ends] = (key, ch)


def _draw(barrier: NDArray[np.uint8], e1: Array, e2: Array) -> None:
    """Draw a chord (ends in cell coordinates) into ``barrier``, as ``features`` cuts it."""
    import cv2

    cv2.line(barrier, (math.floor(e1[0]), math.floor(e1[1])),
             (math.floor(e2[0]), math.floor(e2[1])), 1, 1)


def _sides(labels: NDArray[Any], e1: Array, e2: Array, offset: tuple[int, int] = (0, 0)
           ) -> list[int]:
    """The labels on a chord's two sides: of the cells 1 to 3 cells off its midpoint along its
    normal, the commonest non-zero label per side (0: none). ``offset``: the (row, col) of
    ``labels``' first cell."""
    return [lab for lab, _ in _side_cells(labels, e1, e2, offset)]


def _side_cells(labels: NDArray[Any], e1: Array, e2: Array, offset: tuple[int, int]
                ) -> list[tuple[int, tuple[int, int]]]:
    """``_sides``, each with the first of its cells holding that label (in ``labels``)."""
    R, C = labels.shape
    u = (e2 - e1) / max(float(np.linalg.norm(e2 - e1)), 1e-9)
    n = np.array([-u[1], u[0]])
    mid = (e1 + e2) / 2
    sides = []
    for sgn in (-1, 1):
        votes: dict[int, int] = {}
        first: dict[int, tuple[int, int]] = {}
        for t in np.arange(1.0, 3.5, 0.5):
            x, y = mid + sgn * n * t
            r, c = math.floor(y) - offset[0], math.floor(x) - offset[1]
            if 0 <= r < R and 0 <= c < C and labels[r, c] > 0:
                votes[int(labels[r, c])] = votes.get(int(labels[r, c]), 0) + 1
                first.setdefault(int(labels[r, c]), (r, c))
        best = max(votes, key=lambda v: votes[v]) if votes else 0
        sides.append((best, first.get(best, (0, 0))))
    return sides


def _blocked(state: NDArray[np.uint8], e1: Array, e2: Array) -> float:
    """How much (cells) of a chord (ends in cell coordinates) lies outside its longest run of
    cells that are not occupied: a speck the chord search took as free (a chair leg, perhaps)
    still narrows the width a robot passes. Sampled at the middles of steps of about
    ``BLOCK_STEP`` cell (never on its ends, which lie on the jambs' boundaries)."""
    L = float(np.linalg.norm(e2 - e1))
    n = max(1, math.ceil(L / BLOCK_STEP))
    q = e1[None] + (e2 - e1)[None] * ((np.arange(n) + 0.5) / n)[:, None]
    R, C = state.shape
    x = np.clip(np.floor(q[:, 0]).astype(np.int64), 0, C - 1)
    y = np.clip(np.floor(q[:, 1]).astype(np.int64), 0, R - 1)
    occ = np.flatnonzero(state[y, x] == OCCUPIED)
    free_run = int(np.max(np.diff(np.concatenate([[-1], occ, [n]])) - 1))
    return L - free_run * L / n


def _specks(state: NDArray[np.uint8], cell: float) -> NDArray[np.bool_]:
    """The isolated occupied specks: 8-connected pieces of occupied cells smaller than
    ``SPECK_M2`` (as ``DROP_MIN_M2``), every cell around them free (not unknown, a drop or the
    grid's edge) — depth noise in a doorway, a chair leg: no jamb a chord ends on, no wall."""
    occ = state == OCCUPIED
    eight = np.ones((3, 3), bool)
    lab, n = ndimage.label(occ, structure=eight)
    small = np.bincount(lab.ravel(), minlength=n + 1) * cell * cell < SPECK_M2
    small[0] = False
    other = np.pad(~occ & (state != FREE), 1, constant_values=True)
    small[lab[occ & ndimage.binary_dilation(other, eight)[1:-1, 1:-1]]] = False
    return small[lab]


def _parts(cut: NDArray[np.bool_], cell: float, min_m2: float = MIN_REGION_M2
           ) -> NDArray[np.int32]:
    """The connected parts of ``cut`` as ``features`` labels its regions: parts smaller than
    ``MIN_REGION_M2`` are 0."""
    parts, n = ndimage.label(cut)
    big = np.bincount(parts.ravel(), minlength=n + 1) * cell * cell >= min_m2
    big[0] = False
    return np.where(big[parts], parts, 0).astype(np.int32)


def _cut(free: NDArray[np.bool_], barrier: NDArray[np.uint8], ch: Any, cell: float,
         min_m2: float = MIN_REGION_M2) -> tuple[list[int], list[int]]:
    """A chord's two sides (``_sides``, of the parts ``_parts`` labels) within ``SEPARATE_M``
    of its midpoint, with the chords drawn in ``barrier`` and it: the labels, without it, of the
    cells that give them, and the labels with it."""
    mid = (ch[1] + ch[2]) / 2
    k = math.ceil(SEPARATE_M / cell)
    r0, c0 = max(math.floor(mid[1]) - k, 0), max(math.floor(mid[0]) - k, 0)
    win = barrier[r0:math.floor(mid[1]) + k + 1, c0:math.floor(mid[0]) + k + 1].copy()
    near = free[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    before = _parts(near & (win == 0), cell, min_m2)
    _draw(win, ch[1] - (c0, r0), ch[2] - (c0, r0))
    after = _side_cells(_parts(near & (win == 0), cell, min_m2), ch[1], ch[2], (r0, c0))
    return [int(before[rc]) for _, rc in after], [lab for lab, _ in after]


def _separates(free: NDArray[np.bool_], barrier: NDArray[np.uint8], ch: Any, cell: float
               ) -> str:
    """How a chord (ends in cell coordinates) cuts the free space, with the chords already drawn
    in ``barrier`` (``_cut``), as ``features`` judges a passage but locally: within
    ``SEPARATE_M`` of its midpoint (a doorway's chord is judged before the room's other doorways
    are cut; the window holds the detour around an obstacle beside a gap — a door's width,
    ``PASSAGE_MAX_W``, beyond the gap — but rarely a loop through another doorway).
    ``"no"``: its two sides still connect, or one has no region beside its midpoint (a chord
    along an obstacle's face); ``"beside"``: the regions on its two sides were apart already (a
    chord beside one drawn: it adds nothing); ``"pocket"``: it cuts off less than ``POCKET_M2``
    on a side (a corner, a niche: no room of its own); ``"cuts"``: it splits two regions of
    ``POCKET_M2`` at least."""
    before, after = _cut(free, barrier, ch, cell)
    if after[0] == after[1] or 0 in after:
        return "no"
    if before[0] != before[1]:
        return "beside"
    return "pocket" if 0 in _cut(free, barrier, ch, cell, POCKET_M2)[1] else "cuts"


def _segment_distance(p: Array, a: Array, b: Array) -> float:
    """Distance from ``p`` to the segment ``a``-``b``."""
    d = b - a
    t = min(max(float((p - a) @ d) / max(float(d @ d), 1e-12), 0.0), 1.0)
    return float(np.linalg.norm(p - (a + t * d)))


def _door_walled(state: NDArray[np.uint8], e1: Array, e2: Array, cell: float
                 ) -> tuple[bool, bool, float] | None:
    """Whether a chord near a door object lies in the door's wall line: per end (``e2``'s,
    ``e1``'s), whether the wall goes on beyond it, and the length of wall seen beyond both (m);
    None when the chord is not in a wall line.
    Beyond an end, along the chord for up to ``DOOR_WALL_M``, the wall goes on when, before any
    free cell on the line, at least ``JAMB_RUN_M`` of it is occupied (on the line or beside it:
    perhaps after a stretch hidden behind an open leaf); an end may also see nothing free at all
    (a wall wholly hidden), but the wall must go on beyond one end at least. A chord across the
    room's corner crosses the walls instead of running along one; a chord between two open
    leaves, or behind one, has free floor beyond an end."""
    R, C = state.shape
    L = float(np.linalg.norm(e2 - e1))
    u = (e2 - e1) / max(L, 1e-9)
    nrm = np.array([-u[1], u[0]])
    n = max(2, round(DOOR_WALL_M / cell * 4))
    step = DOOR_WALL_M / n
    t = (np.arange(n) + 0.5) * (DOOR_WALL_M / cell) / n
    out = []
    seen = 0.0
    for end, d in ((e2, u), (e1, -u)):
        pts = end[None] + d[None] * t[:, None]
        occ = np.zeros(n, bool)
        on = np.zeros(n, bool)
        for off in (0.0, -1.0, 1.0):
            q = pts + off * nrm
            x, y = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
            inside = (x >= 0) & (x < C) & (y >= 0) & (y < R)
            v = np.where(inside, state[np.clip(y, 0, R - 1), np.clip(x, 0, C - 1)], UNKNOWN)
            occ |= v == OCCUPIED
            if off == 0.0:
                on = v == FREE
        k_free = int(np.argmax(on)) if on.any() else n
        run = float(occ[:k_free].sum()) * step
        goes_on = run >= JAMB_RUN_M
        if not goes_on and k_free < n:
            return None
        out.append(goes_on)
        seen += run
    return (out[0], out[1], seen) if any(out) else None


def _narrowest(free: NDArray[np.bool_], ch: tuple[float, Array, Array, Any, Any], cell: float,
               max_t: float, state: NDArray[np.uint8]
               ) -> tuple[float, Array, Array, tuple[int, int] | None, tuple[int, int] | None]:
    """The narrowest free chord of a passage: shifted along its normal by up to
    ``NARROW_SHIFT_M``, turned by up to ``NARROW_TURN_DEG``, ending on obstacles at both ends
    (cells of ``state`` that are not unknown: the free gap's end is no jamb where
    nothing was seen, as beyond a doorway to a never-observed side), its midpoint between the
    walled chord ``ch``'s jambs (along their line). An open leaf, or a door frame deeper than the
    wall, narrows the gap beside the wall line."""
    L0, a, b = ch[0], ch[1], ch[2]
    u = (b - a) / max(L0, 1e-9)
    n = np.array([-u[1], u[0]])
    mid = (a + b) / 2
    th0 = math.atan2(u[1], u[0])
    shift = NARROW_SHIFT_M / cell
    S, A = np.meshgrid(np.arange(-shift, shift + 1e-9, 1.0),
                       np.radians(np.arange(-NARROW_TURN_DEG, NARROW_TURN_DEG + 1e-9, 2.5)))
    P = mid + np.outer(S.ravel(), n)
    th = th0 + A.ravel()
    U = np.column_stack([np.cos(th), np.sin(th)])
    lim = L0 + 2.0  # a screening of every shift and turn, then the best ones exactly
    t1 = _march_many(free, P, U, lim)
    t2 = _march_many(free, P, -U, lim)
    along = ((P + U * ((t1 - t2) / 2)[:, None]) - a) @ u
    R, C = free.shape
    pr, pc = np.floor(P[:, 1]).astype(np.int64), np.floor(P[:, 0]).astype(np.int64)
    inside = (pr >= 0) & (pr < R) & (pc >= 0) & (pc < C)
    on_free = inside & free[np.clip(pr, 0, R - 1), np.clip(pc, 0, C - 1)]  # chords of free space
    ok = on_free & (t1 < lim) & (t2 < lim) & (along >= 0) & (along <= L0)
    best, best_off = ch, 0.0
    # the shortest first, of equal ones (within a cell's tenth: open leaves at 90 deg) the
    # nearest to the walled chord, so the jambs stay on its line
    order = np.lexsort((np.abs(S.ravel())[ok], np.round((t1 + t2)[ok] * 10.0)))
    for k in np.flatnonzero(ok)[order][:NARROW_EXACT]:
        c = _chord_at(free, P[k], float(th[k]), max_t)
        mid = (c[1] + c[2]) / 2
        mid_along = float((mid - a) @ u)
        off = abs(float((mid - a) @ n))
        shorter = c[0] < best[0] - 0.1 or (c[0] < best[0] - 1e-9 and off <= best_off + 1e-9)
        if shorter and c[3] is not None and c[4] is not None and state[c[3]] != UNKNOWN \
                and state[c[4]] != UNKNOWN and 0.0 <= mid_along <= L0:
            best, best_off = (c[0], c[2], c[1], c[4], c[3]), off  # from a's side to b's
    return best


def _walled(state: NDArray[np.uint8], e1: Array, e2: Array, cell: float) -> bool:
    """Whether a chord (ends in cell coordinates) lies in a wall: beyond each end, along the chord,
    the obstacle goes on for ``JAMB_RUN_M`` with no free cell and at least ``JAMB_OCCUPIED`` of
    its cells occupied. A gap between pieces of furniture, or between furniture and a wall, has
    an end whose obstacle stops (a box's unseen inside, the room behind a wall): it is no
    passage, and the free space on both sides stays one region."""
    R, C = state.shape
    L = float(np.linalg.norm(e2 - e1))
    if L < 1e-9:
        return False
    u = (e2 - e1) / L
    n = max(2, round(JAMB_RUN_M / cell * 4))
    nrm = np.array([-u[1], u[0]])
    for end, d in ((e2, u), (e1, -u)):
        t = (np.arange(n) + 0.5) * (JAMB_RUN_M / cell) / n
        pts = end[None] + d[None] * t[:, None]
        occ = np.zeros(n, bool)
        on = None
        for off in (0.0, -1.0, 1.0):  # a wall seen from one side: its occupied face beside
            q = pts + off * nrm
            x, y = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
            if not ((x >= 0) & (x < C) & (y >= 0) & (y < R)).all():
                return False
            v = state[y, x]
            occ |= v == OCCUPIED
            on = v if on is None else on
        assert on is not None
        if (on == FREE).any() or occ.mean() < JAMB_OCCUPIED:
            return False
    return True


def _polygon(mask: NDArray[np.bool_], lay: Layers) -> list[list[float]]:
    """The outer boundary of a region's cells (map x, y), traced at half-cell resolution."""
    import cv2

    up = np.kron(mask.astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(np.pad(up, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2).astype(np.float64)
    if len(approx) < 3:  # a one-cell region: its square
        approx = cnt.reshape(-1, 2).astype(np.float64)
    pts = []
    for x, y in approx - 1:  # undo the pad
        pts.append([round(float(lay.origin[0] + (x + 0.5) * lay.cell / 2), 4),
                    round(float(lay.origin[1] + (y + 0.5) * lay.cell / 2), 4)])
    return pts


def _leaves(state: NDArray[np.uint8], lay: Layers, j1: Array, j2: Array) -> list[dict[str, Any]]:
    """The open door leaves at the gap ``j1``-``j2`` (map x, y), largest first: the occupied cells
    off the jamb line by more than ``LEAF_WALL_M`` (and less than the gap's width), along it within
    ``LEAF_WALL_M`` of the gap, in connected pieces (a double door's two leaves) spanning at least
    ``LEAF_MIN_M``; each one's footprint, and whether it reaches into the gap between the jambs."""
    gap = float(np.linalg.norm(j2 - j1))
    u = (j2 - j1) / max(gap, 1e-9)
    n = np.array([-u[1], u[0]])
    occ = np.argwhere(state == OCCUPIED)
    if not len(occ):
        return []
    cen = np.column_stack([lay.origin[0] + (occ[:, 1] + 0.5) * lay.cell,
                           lay.origin[1] + (occ[:, 0] + 0.5) * lay.cell])
    along = (cen - j1) @ u
    off = np.abs((cen - j1) @ n)
    pick = (off > LEAF_WALL_M) & (off <= gap + lay.cell) & (along >= -LEAF_WALL_M) & \
        (along <= gap + LEAF_WALL_M)
    if int(pick.sum()) < 2:
        return []
    mask = np.zeros(state.shape, bool)
    mask[occ[pick, 0], occ[pick, 1]] = True
    parts, n_parts = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n_parts + 1):
        rc = np.argwhere(parts == i)
        pts = np.column_stack([lay.origin[0] + (rc[:, 1] + 0.5) * lay.cell,
                               lay.origin[1] + (rc[:, 0] + 0.5) * lay.cell])
        if len(pts) < 2:
            continue
        span = float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=-1)))
        if span + lay.cell < LEAF_MIN_M:
            continue
        a_ = (pts - j1) @ u  # the leaf's rectangle, along the jamb line and across it
        b_ = (pts - j1) @ n
        h_ = lay.cell / 2
        poly = [[round(float(x), 4), round(float(y), 4)] for x, y in
                (j1 + u * (a_.min() - h_) + n * (b_.min() - h_),
                 j1 + u * (a_.max() + h_) + n * (b_.min() - h_),
                 j1 + u * (a_.max() + h_) + n * (b_.max() + h_),
                 j1 + u * (a_.min() - h_) + n * (b_.max() + h_))]
        intrudes = bool(np.any((a_ > lay.cell) & (a_ < gap - lay.cell)))
        out.append((len(pts), {"polygon_m": poly, "intrudes": intrudes}))
    return [leaf for _, leaf in sorted(out, key=lambda x: -x[0])]


def _far_frontier(front_xy: Sequence[Array], centre: Array, n: Array) -> int | None:
    """The frontier on a passage's unobserved far side (map.md §6): the index of the one with a
    cell nearest ``centre`` within ``PASSAGE_FRONTIER_M`` and not behind the jamb line (along the
    normal ``n`` toward that side, a cell's tolerance), else None."""
    best, pick = PASSAGE_FRONTIER_M, None
    for i, xy in enumerate(front_xy):
        d = np.linalg.norm(xy - centre, axis=1)
        ahead = (xy - centre) @ n >= -PASSAGE_FRONTIER_BEHIND_M
        if ahead.any() and float(d[ahead].min()) <= best:
            best, pick = float(d[ahead].min()), i
    return pick


def _box_leaf(o: dict[str, Any], j1: Array, j2: Array, cell: float) -> dict[str, Any]:
    """The leaf of a door object at the gap ``j1``-``j2`` from its box: its footprint, and
    whether it reaches into the gap between the jambs (as ``_leaves``)."""
    a = math.radians(float(o["yaw_deg"]))
    ux, vx = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.asarray(o["centre_m"][:2], np.float64)
    hx, hy = float(o["size_m"][0]) / 2, float(o["size_m"][1]) / 2
    poly = [[round(float(x), 4), round(float(y), 4)] for x, y in
            (c - ux * hx - vx * hy, c + ux * hx - vx * hy, c + ux * hx + vx * hy,
             c - ux * hx + vx * hy)]
    gap = float(np.linalg.norm(j2 - j1))
    u = (j2 - j1) / max(gap, 1e-9)
    t = np.linspace(-1.0, 1.0, LEAF_SAMPLES)
    pts = (c + ux * hx * t[:, None, None] + vx * hy * t[None, :, None]).reshape(-1, 2)
    along = (pts - j1) @ u
    off = np.abs((pts - j1) @ np.array([-u[1], u[0]]))
    intrudes = bool(np.any((along > cell) & (along < gap - cell) & (off <= gap + cell)))
    return {"polygon_m": poly, "intrudes": intrudes, "object_id": int(o["id"])}


def _area(poly: Sequence[Sequence[float]]) -> float:
    x = np.array([p[0] for p in poly])
    y = np.array([p[1] for p in poly])
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def _door_leaves(state: NDArray[np.uint8], lay: Layers, j1: Array, j2: Array,
                 leaves: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The door leaves of the gap ``j1``-``j2`` (map.md §6), largest first: each door object
    shaped as a leaf (``leaves``) within ``DOOR_OBJECT_M`` of the jamb line, with its object id,
    and the footprint of the open leaf the grid shows nearest it (``_leaves``, within
    ``LEAF_MATCH_M``), else its box's (``_box_leaf``). A leaf the grid shows that no door object
    names is no leaf: a door is a detected door object (map.md §5)."""
    dist = [_segment_distance(np.asarray(o["centre_m"][:2], np.float64), j1, j2) for o in leaves]
    near = [leaves[i] for i in np.argsort(dist, kind="stable") if dist[i] <= DOOR_OBJECT_M]
    if not near:
        return []
    seen = _leaves(state, lay, j1, j2)
    used: set[int] = set()
    out = []
    for o in near:
        c = np.asarray(o["centre_m"][:2], np.float64)
        best, pick = LEAF_MATCH_M, None
        for i, lf in enumerate(seen):
            d = float(np.linalg.norm(np.mean(np.asarray(lf["polygon_m"]), axis=0) - c))
            if i not in used and d <= best:
                best, pick = d, i
        if pick is None:
            out.append(_box_leaf(o, j1, j2, lay.cell))
        else:
            used.add(pick)
            out.append({**seen[pick], "object_id": int(o["id"])})
    return sorted(out, key=lambda lf: -_area(lf["polygon_m"]))


@dataclass
class Observer:
    """A frame of the state as a passage's sigmas see it: its camera's map x, y, its committed
    position sigma (3-D RMS) and its depth's relative noise."""

    xy: Array
    sigma_pos_m: float
    depth_rel: float


def passage_sigmas(p: Passage, lay: Layers, cell: float, observers: Sequence[Observer],
                   scale_sigma_rel: float, origin: Sequence[float] = (0.0, 0.0)
                   ) -> tuple[float, float, float]:
    """(``sigma_centre_m``, ``sigma_width_m``, ``sigma_jambs_m``) of a passage found on ``lay``
    (map.md §6, oms/2.20; see the module docstring): ``cell`` the answer's cell size (at least
    the layers'), ``observers`` the state's frames with depth (those within ``MAX_RANGE_M`` of
    a jamb see it; every one when none is that near), the scale's sigma about ``origin``."""
    jambs = [np.asarray(j, np.float64)[:2] for j in p.jambs]
    c = max(float(cell), float(lay.cell))
    own: list[float] = []
    seen_all: dict[int, Observer] = {}
    for j in jambs:
        seen = [o for o in observers if math.dist(o.xy, j) <= MAX_RANGE_M] or list(observers)
        seen_all.update((id(o), o) for o in seen)
        r, k = lay.cell_of(j)
        win = (slice(max(r - 1, 0), max(r + 2, 0)), slice(max(k - 1, 0), max(k + 2, 0)))
        occ = lay.state[win] == OCCUPIED
        n = int(lay.observations[win][occ].max()) if occ.any() else 0
        var = c * c / 12.0
        if seen:  # the depth along its rays, per axis, over the frames that saw it
            d2 = float(np.mean([(o.depth_rel * math.dist(o.xy, j)) ** 2 for o in seen]))
            var += d2 / 2.0 / max(n, 1)
        if n == 0:
            var += (JAMB_UNSUPPORTED_CELLS * c) ** 2
        own.append(var)
    common = float(np.mean([o.sigma_pos_m ** 2 for o in seen_all.values()])) / 3.0 \
        if seen_all else 0.0
    o2 = np.asarray(origin, np.float64)[:2]
    a = [j - o2 for j in jambs]
    s2 = scale_sigma_rel ** 2
    eye = np.eye(2)
    S11 = (own[0] + common) * eye + s2 * np.outer(a[0], a[0])
    S22 = (own[1] + common) * eye + s2 * np.outer(a[1], a[1])
    S12 = common * eye + s2 * np.outer(a[0], a[1])
    centre = (S11 + S22 + S12 + S12.T) / 4.0
    gap = jambs[1] - jambs[0]
    u = gap / float(np.linalg.norm(gap)) if float(np.linalg.norm(gap)) > 1e-9 \
        else np.array([1.0, 0.0])
    width = float(u @ (S11 + S22 - S12 - S12.T) @ u)
    return (math.sqrt(float(np.trace(centre))), math.sqrt(max(width, 0.0)),
            max(math.sqrt(float(np.trace(S11))), math.sqrt(float(np.trace(S22)))))


def features(lay: Layers, footprint_radius: float | None = None,
             doors: Sequence[Sequence[float]] = (),
             leaves: Sequence[dict[str, Any]] = ()) -> Features:
    """Regions, passages and frontiers of a grid (see the module docstring); ``doors``: the map x,
    y of door-labelled objects (hints where to look for a passage); ``leaves``: the door objects
    shaped as leaves (``id``, ``centre_m``, ``size_m``, ``yaw_deg``), which a passage names. A
    drop cell (oms/2.9) bounds the free space as an obstacle does (no region or frontier runs
    over it: it is not unknown), but it is no wall: no passage's chord is walled by drops, and
    no door's jamb or leaf is one (``DROP``)."""
    state = np.where(lay.floor_observed == FLOOR_DROP, DROP, lay.state).astype(np.uint8)
    free = state == FREE
    R, C = state.shape
    cell = lay.cell
    # the chords are looked for with isolated specks as free (no jamb, no wall), and must cut the
    # free space as it is
    search = np.where(_specks(state, cell), FREE, state).astype(np.uint8)
    kept, left, pockets = _passage_chords(search, cell, free)
    picked, fallback = _door_chords(search, lay, kept, doors, free, pockets)
    chords = _pockets(free, kept + picked + _together(free, kept + picked, left + fallback, cell),
                      cell)
    # cut the chords out of the free space; the parts are the regions
    barrier = np.zeros((R, C), np.uint8)
    for _, e1, e2, *_ in chords:
        _draw(barrier, e1, e2)
    cut = free & (barrier == 0)
    parts, n_parts = ndimage.label(cut)
    areas = ndimage.sum(cut, parts, np.arange(1, n_parts + 1)) * cell * cell
    index = np.zeros(n_parts + 1, np.int32)
    regions: list[Region] = []
    for i, area in enumerate(areas, start=1):
        if area < MIN_REGION_M2:
            continue
        cells = parts == i
        filled = ndimage.binary_fill_holes(cells)
        enclosed_unknown = int((filled & (state == UNKNOWN)).sum())
        n_cells = int(cells.sum())
        seen = int((cells & (lay.floor_observed == 1)).sum())
        rows, cols = np.nonzero(cells)
        regions.append(Region(cells, round(float(area), 4),
                              lay.centre(float(rows.mean()), float(cols.mean())),
                              _polygon(cells, lay),
                              round(seen / (n_cells + enclosed_unknown), 4)))
        index[i] = len(regions)
    labels = index[parts].astype(np.int32)
    near_lab = _geodesic_labels(free, labels)  # barrier cells and small parts: nearest region
    # frontiers: free cells next to unknown ones (or the grid's edge)
    unknown = np.pad(state == UNKNOWN, 1, constant_values=True)
    next_unknown = unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
    front = free & next_unknown
    flab, nf = ndimage.label(front, structure=np.ones((3, 3)))
    frontiers: list[Frontier] = []
    front_xy: list[Array] = []  # each frontier's cell centres (map x, y)
    for i in range(1, nf + 1):
        cells = np.argwhere(flab == i)
        length = len(cells) * cell
        if round(length, 9) <= MIN_FRONTIER_M:  # longer than the minimum (map.md §6)
            continue
        mean = cells.mean(axis=0)
        r, c = cells[int(np.argmin(np.hypot(cells[:, 0] - mean[0], cells[:, 1] - mean[1])))]
        labs = near_lab[cells[:, 0], cells[:, 1]]
        labs = labs[labs > 0]
        region = int(np.bincount(labs).argmax()) - 1 if labs.size else None
        frontiers.append(Frontier(lay.centre(float(r), float(c)), round(length, 4), region))
        front_xy.append(np.column_stack([lay.origin[0] + (cells[:, 1] + 0.5) * cell,
                                         lay.origin[1] + (cells[:, 0] + 0.5) * cell]))
    passages: list[Passage] = []
    for _, e1, e2, _c1, _c2 in chords:
        u = (e2 - e1) / max(float(np.linalg.norm(e2 - e1)), 1e-9)
        n = np.array([-u[1], u[0]])
        sides = _sides(labels, e1, e2)
        if sides[0] == sides[1]:  # one region on both sides (or none): no narrowing between
            continue
        # the jambs' faces lie inside the cells the chord ends on: half a cell beyond its ends
        # on average (the chord stops at those cells' boundaries)
        j1 = np.array([lay.origin[0] + e1[0] * cell, lay.origin[1] + e1[1] * cell]) \
            - u * cell * JAMB_IN_CELL
        j2 = np.array([lay.origin[0] + e2[0] * cell, lay.origin[1] + e2[1] * cell]) \
            + u * cell * JAMB_IN_CELL
        width = float(np.linalg.norm(j2 - j1)) - _blocked(state, e1, e2) * cell
        centre = (j1 + j2) / 2
        frontier = None
        if 0 in sides:  # a doorway whose far side was never observed: regions [a, null]
            if sides[0] == 0:  # the region first; the normal toward the unobserved side
                sides, n = [sides[1], 0], -n
            frontier = _far_frontier(front_xy, centre, n)
            if frontier is None:  # nothing unobserved beyond: no passage
                continue
        normal = math.degrees(math.atan2(n[1], n[0]))  # from regions[0] to regions[1]
        found = _door_leaves(state, lay, j1, j2, leaves)
        passages.append(Passage(
            centre, width, normal, (j1, j2), (sides[0] - 1, sides[1] - 1 if sides[1] else None),
            "door" if found else "opening", found[0] if found else None, leaves=found,
            # on the width as answered (``width_m``, 4 decimals): narrow agrees with it
            narrow=None if footprint_radius is None
            else bool(round(width, 4) < 2 * footprint_radius),
            frontier=frontier))
    return Features(regions, passages, frontiers, near_lab)


# ------------------------------------------------------------------------------------------------
# objects


def object_region(feat: Features, lay: Layers, centre: Sequence[float], size: Sequence[float],
                  yaw_deg: float, seen_from: Sequence[Sequence[float]] = ()) -> int | None:
    """The region index of an object (map.md §5): the region its footprint (or centre) lies in
    when it overlaps exactly one. An object on a wall, whose footprint overlaps several regions
    (a door between two) or none (in the wall's own cells, then its boundary ring, one cell
    around it, counts), belongs to the region the cameras that saw it stand in (``seen_from``:
    their map x, y) among those it touches, else to the one it overlaps most (the footprint's
    own overlap before the ring's); an object touching no region, to the cameras' region; None
    when it touches no region and no camera stands in one."""
    R, C = lay.shape
    a = math.radians(yaw_deg)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    own = np.array([max(size[0], lay.cell) / 2, max(size[1], lay.cell) / 2])
    c0 = np.asarray(centre[:2], np.float64)
    reach = float(np.linalg.norm(own + lay.cell)) + lay.cell
    r0, cc0 = lay.cell_of(c0 - reach)
    r1, cc1 = lay.cell_of(c0 + reach)
    rr, cc = np.meshgrid(np.arange(max(r0, 0), min(r1, R - 1) + 1),
                         np.arange(max(cc0, 0), min(cc1, C - 1) + 1), indexing="ij")
    cx = lay.origin[0] + (cc + 0.5) * lay.cell - c0[0]
    cy = lay.origin[1] + (rr + 0.5) * lay.cell - c0[1]
    votes = []
    for xy in seen_from:
        r, c = lay.cell_of(xy)
        if 0 <= r < R and 0 <= c < C and feat.labels[r, c] > 0:
            votes.append(int(feat.labels[r, c]))
    for half in (own, own + lay.cell):  # the footprint, then with its boundary
        inside = (np.abs(cx * u[0] + cy * u[1]) <= half[0]) & \
            (np.abs(cx * v[0] + cy * v[1]) <= half[1])
        labs = feat.labels[rr[inside], cc[inside]]
        labs = labs[labs > 0]
        if labs.size:
            # on a wall between regions: the one it was seen from, among those it touches
            among = [x for x in votes if x in set(labs.tolist())]
            if among and np.unique(labs).size > 1:
                return int(np.bincount(among).argmax()) - 1
            return int(np.bincount(labs).argmax()) - 1
    return int(np.bincount(votes).argmax()) - 1 if votes else None


def thin_points(xyz: NDArray[Any], lo: Array, hi: Array, voxel: float, max_points: int
                ) -> tuple[NDArray[np.int64], bool]:
    """(indices, truncated) of the points inside the box ``[lo, hi]``: one per ``voxel``
    (``core.geometry.voxel_downsample_indices``), then, beyond ``max_points``, the budget grid
    (``core.geometry.budget_voxel_indices``), or, when no grid is that coarse (a cap of a few
    points on a cloud around the origin), ``max_points`` of them evenly spaced in the cloud."""
    from oh_my_slam.core.geometry import budget_voxel_indices, voxel_downsample_indices

    idx = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    sel = idx[np.sort(voxel_downsample_indices(xyz[idx], voxel))] if idx.size else idx
    if sel.size <= max_points:
        return sel, False
    try:
        keep, _ = budget_voxel_indices(xyz[sel], max_points)
    except ValueError:
        keep = np.linspace(0, sel.size - 1, max_points).astype(np.int64)
    return sel[np.sort(keep)], True
