"""A map as its mapper folder holds it: its keyframes, their fused points and its floor (map.md
§2, §3, §6).

``mapping.register`` says where images lie; ``FusedMap`` keeps those it is given and fuses their
depth into one cloud, in the order of addition: what a later image sees through is removed, what
it agrees with is averaged. A stored pose never changes.

* ``state.json`` — the keyframes, the scale, the floor, the next id;
* ``cloud.npz`` — the fused voxels;
* ``kf/<id>.*`` — of each keyframe its image (``jpg``), its depth in metres (``depth.npy``), its
  features (``npz``) and its ignored pixels (``ignore.png``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.core.constants import FLOOR_BAND_SIGMAS, FLOOR_SIGMA_DEFAULT_M, MAP_DEPTH_REL
from oh_my_slam.core.geometry import voxel_keys
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping.floor import (
    MAP_FLOOR_SHARE,
    edge_free,
    floor_spread,
    kept_floor,
    large_planes,
    lowest_layer,
    near_cameras,
    standing_floor,
)
from oh_my_slam.mapping.map_objects import Observer, View
from oh_my_slam.mapping.matching import Features
from oh_my_slam.reconstruction.pointcloud import pixel_points

Array = NDArray[np.float64]

STATE_JSON, CLOUD_NPZ, KF_DIR = "state.json", "cloud.npz", "kf"
KF_JPEG_QUALITY = 92
VOXEL_M = 0.02
FUSE_STRIDE = 2
SPARSE_VOXELS = 4  # a surface's samples farther apart than this drop the stride
SLOPE_PX = 5  # the pixels a surface's slope is taken over
MIN_DEPTH_M = 0.05
# map.md §3 "A later observation wins": a keyframe removes the voxels it sees through by more
# than this many sigmas of its depth's noise and its place, never fewer voxels than this
CARVE_SIGMAS = 3.0
CARVE_MIN_VOXELS = 3
DEPTH_REL = 0.02  # how far two views of one surface differ (README "Fusion range")
# a depth is fused to this many times its image's median depth, within these bounds: README
# "Fusion range"
FUSE_MEDIANS = 2.5
FUSE_NEAR_M, FUSE_FAR_M = 6.0, 30.0
# of two depths of one surface, the one seen from less than this share of the other's distance is
# the cloud's: their noise grows with the distance
CLOSER_VIEW = 0.7
# a far wall seen almost edge-on read this share of its distance too far, from this many metres;
# the share grows with the distance. Up to it is depth error against a much closer view, not a
# change, where the surface is seen aslant: its ``surface_reach`` at least this many times its
# depth (60 degrees off its normal)
FAR_OVER_REL, FAR_OVER_M = 0.2, 30.0
ASLANT_REACH = 2.0
BLANK_PX, BLANK_RANGE = 9, 8  # a patch this wide with no more grey levels than this is blank;
BLANK_REL, BLANK_COLOUR = 0.2, 20.0  # how far behind, and how alike, the same surface is


@dataclass
class Keyframe:
    """An image of the map: its place, and what a later update or a read needs of it."""

    id: str
    name: str
    camera_id: str
    K: Intrinsics
    T: Array  # camera to map
    sigma_pos_m: float
    sigma_rot_deg: float
    K_grid: Intrinsics  # of its depth grid
    solve_m: float  # how far the images it was placed with disagree on where (m)
    height_m: float | None = None  # the camera height sent with it, and its sigma
    height_sigma_m: float | None = None
    # what withholds its content (map.md §2 "Content withheld"): its height is wrong for its
    # place, the floor it shows contradicts the map's scale
    height_wrong: bool = False
    floor_unjudged: bool = False
    order: int = 0  # its place in the order of addition: the cloud's and the objects'
    # its files, read or written once (``FusedMap``): the depth in metres, 0 where ignored; and
    # until it is written, the image the job has of it
    feats: Features | None = field(default=None, repr=False)
    depth: NDArray[np.float32] | None = field(default=None, repr=False)
    rgb: NDArray[np.uint8] | None = field(default=None, repr=False)
    ignore: NDArray[np.bool_] | None = field(default=None, repr=False)
    path: Path | None = None

    def contributes(self) -> bool:
        """Whether it gives points, grid evidence and objects (map.md §2)."""
        return not (self.height_wrong or self.floor_unjudged)

    @property
    def centre(self) -> Array:
        out: Array = self.T[:3, 3]
        return out

    def to_json(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in KF_FILES}
        return {**out, "K": self.K.to_dict(), "K_grid": self.K_grid.to_dict(),
                "T": self.T.tolist()}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Keyframe:
        return Keyframe(**{**d, "K": Intrinsics.from_dict(d["K"]),
                           "K_grid": Intrinsics.from_dict(d["K_grid"]),
                           "T": np.asarray(d["T"], np.float64)})


KF_FILES = ("feats", "depth", "rgb", "ignore", "path")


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


def _lattice(depth: NDArray[np.float32], K: Intrinsics) -> NDArray[np.bool_]:
    """The samples of a depth grid that are fused: every ``FUSE_STRIDE``-th column and row. Where
    a surface would fall into dots at that (its samples more than
    ``SPARSE_VOXELS`` apart), every one: along both axes on a far surface, along the one the depth
    changes on where it is seen aslant, as the walls and the floor of a corridor are."""
    out = np.ones(depth.shape, bool)
    for axis, f in enumerate((K.fy, K.fx)):
        on = np.zeros(depth.shape, bool)
        on[(slice(None),) * axis + (slice(None, None, FUSE_STRIDE),)] = True
        window = (SLOPE_PX, 1) if axis == 0 else (1, SLOPE_PX)
        step = np.hypot(depth / f, _depth_span(depth, window) / (SLOPE_PX - 1))
        on |= FUSE_STRIDE * step > SPARSE_VOXELS * VOXEL_M
        out &= on
    return out


def fusion_range_m(depth: NDArray[np.float32]) -> float:
    """How far a depth grid is fused (metres): ``FUSE_MEDIANS``
    times its median, within [``FUSE_NEAR_M``, ``FUSE_FAR_M``]."""
    v = depth[np.isfinite(depth) & (depth > 0)]
    return float(np.clip(FUSE_MEDIANS * np.median(v), FUSE_NEAR_M,
                         FUSE_FAR_M)) if v.size else FUSE_NEAR_M


def _fusible(depth: NDArray[np.float32]) -> NDArray[np.bool_]:
    """The pixels of a depth that may be fused: at no edge, in range."""
    out: NDArray[np.bool_] = edge_free(depth) & (depth >= MIN_DEPTH_M) \
        & (depth <= fusion_range_m(depth))
    return out


class FusedMap:
    """A map in its mapper folder ``root`` (see the module docstring)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.keyframes: list[Keyframe] = []
        self.next_id = 0
        self.cloud = Cloud()
        self.scale_source, self.scale_sigma_rel = "", 0.0  # fixed by its first update
        self.on_floor = False  # a camera height put z 0 on the floor (map.md §1)
        self.floor_z: float | None = None  # as last estimated (``floor``)
        self.floor_was: float | None = None  # as loaded
        # asked between two keyframes: the job is cancelled, what is left is skipped
        self.stop: Callable[[], bool] = lambda: False
        self._new: list[Keyframe] = []  # not written yet

    # -- files -----------------------------------------------------------------------------------

    @staticmethod
    def load(root: Path) -> FusedMap:
        m = FusedMap(root)
        d = json.loads((root / STATE_JSON).read_text())
        m.keyframes = [Keyframe.from_json(k) for k in d["keyframes"]]
        m.next_id, m.on_floor = d["next_id"], d["on_floor"]
        m.scale_source, m.scale_sigma_rel = d["scale_source"], d["scale_sigma_rel"]
        m.floor_z = m.floor_was = d["floor_z_m"]
        m.cloud = Cloud.load(root / CLOUD_NPZ)
        return m

    def save(self) -> None:
        """The map on disk, with the files of its new keyframes."""
        (self.root / KF_DIR).mkdir(parents=True, exist_ok=True)
        for k in self._new:
            assert k.depth is not None and k.rgb is not None and k.feats is not None
            np.savez(self._file(k, "npz"), at=k.feats.at, desc=k.feats.desc)
            np.save(self._file(k, "depth.npy"), k.depth.astype(np.float16))
            cv2.imwrite(str(self._file(k, "jpg")), cv2.cvtColor(k.rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, KF_JPEG_QUALITY])
            if k.ignore is not None:
                cv2.imwrite(str(self._file(k, "ignore.png")), k.ignore.astype(np.uint8) * 255)
        self._new = []
        self.cloud.save(self.root / CLOUD_NPZ)
        atomic_write_json(self.root / STATE_JSON, {
            "keyframes": [k.to_json() for k in self.keyframes], "next_id": self.next_id,
            "scale_source": self.scale_source, "scale_sigma_rel": self.scale_sigma_rel,
            "on_floor": self.on_floor, "floor_z_m": self.floor_z})

    def _file(self, k: Keyframe, what: str) -> Path:
        return self.root / KF_DIR / f"{k.id}.{what}"

    def image_path(self, k: Keyframe) -> Path:
        """A keyframe's image, on its canonical pinhole."""
        return k.path or self._file(k, "jpg")

    def image_of(self, k: Keyframe) -> NDArray[np.uint8]:
        if k.rgb is None:
            k.rgb = np.asarray(cv2.cvtColor(cv2.imread(str(self.image_path(k))),  # type: ignore[arg-type]
                                            cv2.COLOR_BGR2RGB), np.uint8)
        return k.rgb

    def ignore_of(self, k: Keyframe) -> NDArray[np.bool_] | None:
        """A keyframe's ignored pixels, on its depth grid; None without any."""
        p = self._file(k, "ignore.png")
        if k.ignore is None and p.exists():
            k.ignore = np.asarray(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) > 0
        return k.ignore

    def depth_of(self, k: Keyframe) -> NDArray[np.float32]:
        """A keyframe's depth (metres; 0 on its ignored pixels)."""
        if k.depth is None:
            k.depth = np.load(self._file(k, "depth.npy")).astype(np.float32)
        return k.depth

    def feats_of(self, k: Keyframe) -> Features:
        if k.feats is None:
            with np.load(self._file(k, "npz")) as z:
                k.feats = Features(z["at"], z["desc"])
        return k.feats

    def keyframe(self, kid: str) -> Keyframe | None:
        return next((k for k in self.keyframes if k.id == kid), None)

    # -- fusion ----------------------------------------------------------------------------------

    def add(self, k: Keyframe) -> None:
        """Take in a placed image with its files (``Keyframe``), the last in the order of
        addition, and fuse its depth when it gives content."""
        k.id = f"k{self.next_id:06d}"
        self.next_id += 1
        k.order = max((o.order + 1 for o in self.keyframes), default=0)
        self.keyframes.append(k)
        self._new.append(k)
        if k.contributes():
            self._fuse(k)

    def _fuse(self, k: Keyframe) -> None:
        assert k.depth is not None and k.rgb is not None
        depth = k.depth
        rgb = np.asarray(cv2.resize(k.rgb, (depth.shape[1], depth.shape[0]),
                                    interpolation=cv2.INTER_AREA), np.uint8)
        # the later observation wins where it shows a change (map.md §3): what it sees through
        gives = self._carve(k, depth, rgb)
        pts, at = pixel_points(depth, k.K_grid,
                               _fusible(depth) & ~gives & _lattice(depth, k.K_grid))
        self.cloud.add(pts @ k.T[:3, :3].T + k.centre, rgb.reshape(-1, 3)[at].astype(np.float64),
                       np.stack([pts[:, 2], surface_reach(depth, k.K_grid).reshape(-1)[at]], 1))

    def _carve(self, kf: Keyframe, depth: NDArray[np.float32], rgb: NDArray[np.uint8]
               ) -> NDArray[np.bool_]:
        """A later observation's change against the cloud (map.md §3 "A later observation wins"):
        the voxels a keyframe about to be fused sees through — in front of the surface its depth
        measures along their ray (the smallest depth of the 3 x 3 around, so an edge never
        carves) by more than its depth's noise (``DEPTH_REL``) and how far it may be off its
        neighbours (``Keyframe.solve_m``), ``CARVE_SIGMAS`` times, and never less than
        ``CARVE_MIN_VOXELS`` voxels — are removed. Voxels it sees at its surface, behind it or not
        at all stay: agreeing samples are averaged by the voxels (``Cloud.add``), occluded ones
        are no evidence.

        It also sees through beyond the range it is fused to (``fusion_range_m``): what crossed an
        empty street stands in front of a far background. Where its surface and the cloud's lie
        within that tolerance but are not one surface (``CARVE_MIN_VOXELS``), two views measured
        the same thing from different distances: the much closer one (``CLOSER_VIEW``) keeps it,
        so a wall does not stand twice; also where the later view, seeing its surface almost
        edge-on (``ASLANT_REACH``), reads up to ``FAR_OVER_REL`` too far at ``FAR_OVER_M``, less in
        proportion from closer. On a blank patch of the photo (``BLANK_PX``) a surface of its
        colour up to ``BLANK_REL`` behind is the same one too: the later view has it. Returns the
        keyframe's pixels that give way to a closer view's."""
        gives = np.zeros(depth.shape, bool)
        if not len(self.cloud.keys):
            return gives
        K, ok = kf.K_grid, edge_free(depth) & (depth >= MIN_DEPTH_M)
        surf = np.asarray(cv2.erode(np.where(ok, depth, 0.0).astype(np.float32),
                                    np.ones((3, 3), np.uint8), borderValue=0.0), np.float32)
        X = (self.cloud.points() - kf.centre) @ kf.T[:3, :3]
        z = X[:, 2]
        front = z > MIN_DEPTH_M
        h, w = depth.shape
        u = np.full(len(z), -1, np.int64)
        v = np.full(len(z), -1, np.int64)
        u[front] = np.floor(K.fx * X[front, 0] / z[front] + K.cx).astype(np.int64)
        v[front] = np.floor(K.fy * X[front, 1] / z[front] + K.cy).astype(np.int64)
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.zeros(len(z), np.float32)
        d[inside] = surf[v[inside], u[inside]]
        margin = np.maximum(CARVE_SIGMAS * (DEPTH_REL * d + kf.solve_m), CARVE_MIN_VOXELS * VOXEL_M)
        # and the depth its surface spans over a few pixels: a wall seen aslant
        margin[inside] += _depth_span(depth, SLOPE_PX)[v[inside], u[inside]]
        through = inside & (d > 0) & (d - z > margin)
        mine = np.zeros(len(z), np.float32)
        mine[inside] = surface_reach(depth, K)[v[inside], u[inside]]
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

    def shown_after(self) -> Callable[[list[str], Array], NDArray[np.bool_]]:
        """What ``ObjectMap.carve`` asks: for each keyframe (its id), which cloud points one added
        after it shows too, by a sample of its depth within a voxel of them. They stay whatever
        the earlier one saw there: the later observation wins (map.md §3)."""
        at = {k.id: k.order for k in self.keyframes}
        samples: dict[str, NDArray[np.float32]] = {}  # by keyframe, map frame

        def shown(kids: list[str], xyz: Array) -> NDArray[np.bool_]:
            last = np.full(len(xyz), -1)  # the place of the last keyframe that shows each point
            first = min((at[kid] for kid in kids), default=0)
            for k in self.keyframes if len(xyz) else ():
                if at[k.id] <= first or not k.contributes() \
                        or not Observer(k.T, k.K, 0.0).sees(xyz):
                    continue
                if k.id not in samples:
                    depth = self.depth_of(k)
                    pts, _ = pixel_points(depth, k.K_grid,
                                          _fusible(depth) & _lattice(depth, k.K_grid))
                    samples[k.id] = (pts @ k.T[:3, :3].T + k.centre).astype(np.float32)
                near = samples[k.id]
                near = near[((near >= xyz.min(0) - VOXEL_M)
                             & (near <= xyz.max(0) + VOXEL_M)).all(axis=1)]
                there = np.isfinite(cKDTree(near).query(xyz, distance_upper_bound=VOXEL_M)[0])
                last[there] = np.maximum(last[there], at[k.id])
            return np.array([last > at[kid] for kid in kids]).reshape(len(kids), len(xyz))

        return shown

    def witness(self, kid: str) -> View | None:
        """A stored keyframe with its depth, to see through a place with
        (``map_objects.seen_through``) or to judge an object on (``judge``); None when the
        map does not hold it."""
        k = self.keyframe(kid)
        if k is None:
            return None
        depth = self.depth_of(k)
        return View(kid, k.T, k.sigma_pos_m, k.K_grid, depth, np.zeros((0, 0, 3), np.uint8), [],
                    self.ignore_of(k), MAP_DEPTH_REL, fusion_range_m(depth))

    def floor(self) -> tuple[float | None, float]:
        """The map's one floor (map.md §5, §6): its height and the spread of the floor's points
        about it (``floor_spread``), which the objects and the grid both use. A floor the map
        had stays while the new estimate lies within the floor band of it (``kept_floor``)."""
        z, sig = self._floor_estimate()
        kept = kept_floor(self.floor_was, z, sig)
        if kept != z:
            assert kept is not None
            z, sig = kept, floor_spread(self._floor_points()[:, 2], kept)
        self.floor_z = z
        return z, sig

    def _floor_estimate(self) -> tuple[float | None, float]:
        """A map's floor estimate by the rules of map.md §6, before the one it had
        is kept (``floor``). The floor is the surface the robot stands on, among the large
        horizontal planes of the cloud below every camera (``large_planes``):

        * a camera height fixed z 0 (``on_floor``): the floor that height defines (map.md §1),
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
        # (map.md §6, Floor)
        spread = self._floor_points()[:, 2]
        if self.on_floor:
            floor = 0.0
            if len(pts):
                # the observed plane nearest the height's floor, accepted within
                # FLOOR_BAND_SIGMAS of its own points' spread (map.md §6)
                planes = [below - p[1] for p in large_planes(
                    pts - np.array([0.0, 0.0, below]), MAP_FLOOR_SHARE)]
                if planes:
                    z = min(planes, key=abs)
                    if abs(z) <= FLOOR_BAND_SIGMAS * floor_spread(spread, z):
                        floor = z
        elif len(pts):
            h = standing_floor(pts - np.array([0.0, 0.0, below]))
            floor = lowest_layer(pts[:, 2], below) if h is None else below - h
        if floor is None:
            return None, FLOOR_SIGMA_DEFAULT_M
        return floor, floor_spread(spread, floor)

    def _floor_points(self) -> NDArray[np.float64]:
        """The cloud's points the floor's spread is taken on (``floor_spread``, map.md §6,
        Floor): those under the robot, within ``FLOOR_NEAR_M`` of a camera (the floor's
        points, not walls or counters away from it that lie within ``FLOOR_SPREAD_M`` of its
        height)."""
        pts = self.cloud.points()
        centres = np.array([k.centre for k in self.keyframes]).reshape(-1, 3)
        return pts[near_cameras(pts, centres)]
