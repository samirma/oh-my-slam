"""Objects, support surfaces and relations of an anchored map (O8; map.md §5).

The prior-first engine (``mapping.anchored``) fuses each update's new keyframes only; so does
this module, keyframe by keyframe in request order, after the keyframes are placed and fused:

* **Observations.** A keyframe's detections (``segmentation.api.detect_on_grid``, masks on its
  depth grid) are lifted into the map frame on its fused depth (``lift_on_grid``, without the
  support a mask bled onto and without the floor named as an object). Each one is a ``Sighting``:
  its centre, distance, pixel count, which image borders cut its mask, its viewing direction,
  the pose's sigma, and its colour (``robust_rgb``).
* **Association** (``match``, reusable by frame analysis): an observation goes to the object it
  overlaps most — the share of its points inside the object's box grown by ``MATCH_GROW_M`` (or
  of the object's inside its own; both, for other labels), or the nearness of the centres for
  compatible labels — one
  object per observation and one observation per object in a keyframe. Compatible labels match
  from ``MATCH_MIN`` (a generic label, ``GENERIC_LABELS``, goes with any), others (a
  flickering label) only from ``MATCH_ANY``; a detection cut by the image border with half its
  points within an object's grown box is that object, whatever its label (a fragment of it), and
  votes for its label with a quarter of its score; round produce the detector confuses
  (``PRODUCE``) goes together. The label has the most evidence (``MapObject.evidence``: the
  scores of the sightings detected as it and those the detector gave the others under it,
  ``Detection.alternatives``), weighted by how well the box and its relief seen from above
  (``relief``) fit the class (``segmentation.api.label_fit``), a specific one first
  (``MapObject.label``). An unmatched
  observation starts a new object, its id the next of ``next_id`` (never reused).
* **Merge** (``ObjectMap._merge``). A detector that names a thing differently from its two sides
  starts two objects; after the update's views, an object it created joins the lower id when they
  are one thing (``one_thing``), fill one place (``one_place``), or one that keyframes of one place, whose monocular depths
  disagree in scale, put at two distances (``one_sight``: their masks coincide once turned by
  the images' own rotation). Pieces of one worktop, on one measured surface, are joined once the
  surfaces are known (``ObjectMap._join_surfaces``).
* **Latest wins** (map.md §3). Every object that a keyframe has in view (``IN_VIEW_SHARE`` of its
  samples in the image, within the range its depth is fused to: ``View.range_m``, up to 30 m
  outdoors) but did not detect is judged on that keyframe's
  depth (``judge``): samples seen through by more than ``tau`` (max(``SEEN_TAU_M``,
  ``SEEN_TAU_REL`` x depth)) against samples seen in place; samples hidden by something nearer
  and those in the bottom ``FOOT_SHARE`` of the box (the support at its foot looks the same with
  or without it) tell nothing. An object the depth sees through (``see_through``: a keyframe
  detected it after a keyframe's depth had seen it gone, or in several of its sightings the
  depth inside its mask lies beyond its own points — a glass globe, a window, trees behind one) is never judged on depth: only a keyframe that has its place in view,
  unhidden and large enough, and does not detect it counts against it, and one such keyframe
  never strikes it. Nor does a keyframe judge an object on depth where one of its detections of
  a comparable size covers the object's place (``_detected_there``: a glass detected under
  another label). After an object's last sighting, in the order the images were added and
  whatever updates they came in (``MapObject.since`` keeps the verdicts), it is ``struck``
  when the keyframes that saw it gone outnumber those that saw it in place (a single one must see
  ``GONE_ALONE`` of it through, with a depth image: one monocular view is not enough). A struck
  object keeps its record until the next update, which removes it; the cloud voxels inside its box
  that its witnesses see through are carved (``carve``), and the grid's hits with them
  (``Clearing``, ``service.derived``), so the surface behind it shows the latest view. The place a
  moved object left is cleared the same way. What only a re-registered stored keyframe shows is
  judged by the stored ones added after it too (``ObjectMap._judge_later``).
* **Moved.** A new object of a compatible label, similar size (``MOVE_SIZE``) and colour
  (``MOVE_RGB``) that appears in the update in which an object is struck takes that object's id:
  ``state: moved`` with ``moved_from_m`` its old centre.
* **Published.** Detections are kept from a score of 0.2 (``service.backend.MAP_MIN_SCORE``),
  without masks over 40 % of the image (background) or nearer the camera than 12 cm (the robot).
  An object is listed once two keyframes detected it, or one did, whole (its mask touching no
  image border) and within the range its depth is fused to, and no later keyframe that had it in
  view saw its place without detecting it, in place or gone; and only under a name one view is
  sure of (``MapObject.trust``: a score of ``TRUSTED_SCORE`` on a box of a size the name can
  have, or a label the client asked for, which needs the two keyframes below that score) or
  that several views agree on (``MapObject.named``). Once listed it stays listed. A
  single or doubtful detection that later keyframes see gone is dropped; two or more make it
  ``struck``.
* **Boxes** are upright boxes (``segmentation.api.fit_object_obb``) fitted to the points of its
  sightings that agree on the centre; floor-standing classes are grounded on the map's floor.
* **Surfaces** (``find_surfaces``): horizontal planes of the fused cloud's points that face up
  (normals within 25 degrees of up, turned towards the cameras: no object sides, walls or
  ceiling) — cells of
  ``SURFACE_CELL_M`` whose points concentrate (``FLAT_SHARE``) in a slab of ``SLAB_BINS`` bins either side at a
  height that many cells share; their connected areas over ``SURFACE_MIN_AREA_M2``. Ids are
  stable across updates (``assign_surface_ids``: height within ``SURFACE_ID_DZ`` and overlapping
  extent). Their sigmas (oms/2.20, ``surface_sigmas``): ``sigma_height_m`` from the plane
  points' median standard error and the common-mode terms of the confirmed keyframes that see
  it (their position sigmas, their depth noise over its distance) and the map scale's sigma over
  its height above the floor; ``sigma_polygon_m``, each vertex's horizontal 2-D RMS from the same
  pose and depth terms, the scale's sigma over its offset from the map origin (the scale
  origin: with metric priors the start pose, map.md §1), and at least the
  contour cell's discretisation (``SURFACE_CELL_M`` / √12 per axis), the largest over the
  vertices.
* **Relations.** ``supported_by``: the surface or the top of an object within
  ``SUPPORT_TOL_M`` of the box's bottom under its centre (a surface when both fit, unless the
  object's top is clearly nearer and it is no furniture top; of surfaces as near, the largest;
  a support object is at least as large as the object and no floor covering, which is listed
  only on a room-sized surface); the box, as fitted, rests on it: a view from above sees only
  an object's top, so its height is completed down to the support, found up to
  ``SUPPORT_REACH_M`` below it (``z`` stays ``partial``
  unless a sighting saw its height from the side). ``inside_of``:
  the centre within a container's box (``CONTAINERS``: a bowl, a box, a drawer, a cup) that is
  larger than the object, which then is supported by it too.
* **Uncertainty.** ``sigma_centre_m`` combines the sightings' pose sigmas and depth noise (over
  their number) and, while an axis is seen only in part or centres seen from one place
  spread more than that noise, that spread.
  ``extent_seen`` per box axis (``extent_from``): ``full`` when a sighting whose mask no image
  border cuts sees the axis across (``ACROSS_COS``), or sightings from both ends of it see it;
  ``z`` when a sighting whose mask neither the top nor the bottom border cuts sees it from the
  side, or when an uncut sighting sees its top from above (``TOP_VIEW_COS``) and a support
  plane is measured under its footprint (``supported_by``: it bounds the bottom). A view where
  the object lies mostly on ignored pixels (``masked_by``) is no view of it: no vote, no vote
  denominator, no extent evidence.

State lives in the mapper folder: ``objects.json`` (objects without points,
surface ids, ``next_id``) and ``objects.npz`` (each object's points and their sighting)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.core.constants import (
    FLOOR_SIGMA_DEFAULT_M,
    IGNORED_DETECTION_MAX_SHARE,
    floor_band_m,
)
from oh_my_slam.core.geometry import project, unproject_pixels, voxel_keys
from oh_my_slam.core.images import masked_view, on_grid
from oh_my_slam.core.log import get_logger
from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.segmentation.api import (
    DOOR_LABEL,
    OBB,
    PASSAGE_LABELS,
    Detection,
    Region,
    compatible,
    door_leaf,
    fit_object_obb,
    label_fit,
    lift_on_grid,
    normalize_label,
    on_the_floor,
    raised_regions,
    size_fit,
    surface_label,
    trim_support,
)

if TYPE_CHECKING:
    from oh_my_slam.mapping.anchored import AnchoredMap, Keyframe, Placement

log = get_logger("oh_my_slam.mapping.anchored_objects")

Array = NDArray[np.float64]

OBJECTS_JSON = "objects.json"
OBJECTS_NPZ = "objects.npz"
UP = np.array([0.0, 0.0, 1.0])

SIGHTING_POINTS = 600  # points kept per sighting (thinned to POINT_VOXEL_M first)
POINT_VOXEL_M = 0.01
SHAPING_SIGHTINGS = 8  # the largest sightings keep their points
MATCH_GROW_M = 0.05
MATCH_MIN = 0.3
MATCH_ANY = 0.7
MERGE_SHARE = 0.5  # two objects are one: this share of either one's points on the other
MERGE_SIZE = 0.5  # ... and longest sides within this ratio (no part, no item resting on it)
MERGE_NEAR_M = 0.05  # on it: within this, or 2 % of the viewing distance if more
TURN_MAX_DEG = 10.0  # one_sight: directions farther apart are not compared
TURN_NEAR_PX = 4.0  # ... a sample of one mask on the other's: within this, or two of its spacings
TURN_SHIFT = 0.5  # ... the pair's parallax, at most this share of the smaller mask's side
MATCH_CENTRE_M = 0.15  # compatible labels: centres this near (plus half the size) match
BORDER_PX = 2  # a mask within this of an image border is cut by it
RGB_ERODE_PX = 2
RGB_TRIM = (10.0, 90.0)  # luminance percentiles kept for the robust mean
RGB_VIEWS = 3
JUDGE_SAMPLES = 300
IN_VIEW_SHARE = 0.6
IN_VIEW_MARGIN_PX = 2
JUDGE_MAX_DEPTH_M = 6.0  # as anchored.FUSE_MAX_DEPTH_M; a multi-view depth's: fusion_range_m
SEEN_TAU_M = 0.04
SEEN_TAU_REL = 0.04
FOOT_SHARE = 0.25
JUDGE_MIN = 15
GONE_SHARE = 0.6
PLACE_SHARE = 0.4
GONE_ALONE = 0.7
MOVE_SIZE = 1.6
MOVE_RGB = 60.0
MOVE_MIN_M = 0.10
AGREE_REL = 2.5  # sightings whose centres are within this many median deviations shape the box
AGREE_MIN_M = 0.05
DEPTH_NOISE_REL = 0.02
SENSOR_DEPTH_REL = 0.01  # a depth image's relative noise
MONO_DEPTH_REL = 0.05  # monocular depth's, once brought onto the map
MIN_SIGMA_M = 0.005
MAD_SIGMA = 1.4826  # a normal sample's sigma over its median absolute deviation
MEDIAN_SE = 1.2533  # a median's standard error over sigma / sqrt(n), normal samples
ACROSS_COS = 0.8
# a view sees an object's top from above when its ray's z is below minus this (the same |ray z|
# threshold as a side view's, ``ACROSS_COS``; map.md §5 ``extent_seen``, P21)
TOP_VIEW_COS = ACROSS_COS
ENDS_COS = 0.3
SURFACE_CELL_M = 0.05
SURFACE_BIN_M = 0.01
SLAB_BINS = 2  # the slab: this many bins either side (5 cm: monocular depth spreads a plane)
BAND_BINS = 10  # the column a cell's slab share is counted in: +-10 cm
FLAT_SHARE = 0.5
SURFACE_MIN_AREA_M2 = 0.06
SURFACE_MIN_POINTS = 200
UP_NORMAL_Z = 0.9  # a point of a support plane's top: its normal within 25 degrees of up
CORE_SHARE = 0.25  # of the least area: cells left after one erosion (no lines of cells)
SURFACE_PEAK_BINS = 2
SURFACE_ID_DZ = 0.04
SURFACE_ID_IOU = 0.25
SURFACE_ID_CENTRE_M = 0.3
SUPPORT_TOL_M = 0.05
SUPPORT_PREFER_OBJECT_M = 0.01
CARVE_GROW_M = 0.02
BEHIND_SHARE = 0.3  # of a detection's mask: depth beyond its own points (it is seen through)
SEE_THROUGH_VIEWS = 2
ABSENT_SHARE = 0.5  # a see-through object's verdict when a keyframe does not detect it
DETECT_MIN_PX = 200  # ... judged only where it would cover this many pixels
COVERED_SHARE = 0.5  # a keyframe that detects something over this share of an object's place
COVER_SIZE = 4.0  # ... at most this many times its size, sees it there: no depth verdict
# labels the detector gives what it cannot name better: they never outvote a specific label that
# has SPECIFIC_SHARE of their votes, and they go with any label
GENERIC_LABELS = frozenset({"ball", "food", "fruit", "vegetable", "toy", "container"})
SPECIFIC_SHARE = 0.25
# relief (``relief``): of an object at most RELIEF_MAX_M across, seen from above (a ray within
# 45 degrees of down) in RELIEF_VIEWS sightings, its top inside (RELIEF_INNER of its half
# footprint) against its rim (from RELIEF_RIM): lower by RELIEF_M or RELIEF_SHARE of its height
# is "open", higher by as much "closed"
RELIEF_MAX_M = 0.6
RELIEF_DOWN = 0.7
RELIEF_VIEWS = 1
RELIEF_INNER = 0.4
RELIEF_RIM = 0.6
RELIEF_M = 0.01
RELIEF_SHARE = 0.25
RELIEF_MIN_POINTS = 10
MIN_OBJECT_M = 0.03  # a box smaller than this on its longest side is a fragment, not listed
TRUSTED_SCORE = 0.5  # an object is listed only once a detection of its label scored this ...
AGREED_SCORE = 0.35  # ... or this, when at least AGREED_VIEWS views agree on it (MapObject.named)
AGREED_VIEWS = 3
PLACE_ANY = 0.7  # one_place: this share of each of two objects' points on the other's
PLACE_NEAR_SHARE = 0.25  # ... on it: within MERGE_NEAR_M, but at most this share of its side
SURFACE_MATCH_M = 0.05  # _join_surfaces: a top within this of a surface's height is that surface
PIECE_STRIDE = 8  # ... of every so many of its points
SURFACE_ON = 0.2  # ... and at least this share of its points within the surface's outline
MAX_MASK_SHARE = 0.4  # a mask over more of the image than this is the background
NEAR_CAMERA_M = 0.12  # a detection nearer the camera than this is on the robot
PRODUCE = frozenset({"apple", "orange", "tomato", "peach", "lemon", "pear", "onion", "potato"})
FRAGMENT_INSIDE = 0.5  # a border-cut detection with this share of its points in an object's box
CUT_VOTE = 0.25  # (grown by MATCH_GROW_M) is that object; it votes with this share of its score
# floor coverings: never a support, and listed only on a room-sized surface (ROOM_FLOOR_M2)
FLOOR_COVERINGS = frozenset({"rug", "carpet", "mat", "doormat", "bath mat"})
ROOM_FLOOR_M2 = 3.0
SUPPORT_AREA_RATIO = 1.0  # a support object's footprint is at least the object's
SUPPORT_SAME_M = 0.01
SUPPORT_REACH_M = 0.30  # surfaces this near in gap: the larger one supports
VIEW_NEAR_M = 0.05  # a point nearer a camera than this is not in its view (detection_votes)
CONTAINERS = frozenset({
    "bowl", "box", "cardboard box", "basket", "bin", "trash can", "recycling bin", "bucket",
    "drawer", "cup", "mug", "pot", "pan", "sink", "tray", "crate", "container", "storage box",
    "lunch box", "tissue box", "toolbox", "jar", "vase", "bathtub", "glass",
})


# -- one keyframe as the objects see it ----------------------------------------------------------


@dataclass
class View:
    """A new keyframe: its pose (``T_map_cam``) and sigma, its depth grid (metres as fused, 0:
    none) with that grid's intrinsics, its image on the grid, its detections (masks on the grid)
    its ignore mask and where its depth is withheld (``Keyframe.withheld``), both on the grid."""

    kid: str
    T: Array
    sigma_pos_m: float
    K: Intrinsics
    depth: NDArray[np.float32]
    rgb: NDArray[np.uint8]
    dets: list[Detection]
    ignore: NDArray[np.bool_] | None = None
    depth_rel: float = DEPTH_NOISE_REL  # relative noise of its depth (monocular: more)
    withheld: NDArray[np.bool_] | None = None
    range_m: float = JUDGE_MAX_DEPTH_M  # how far its depth is fused, so how far it judges

    @property
    def centre(self) -> Array:
        out: Array = self.T[:3, 3]
        return out

    def camera(self, X: Array) -> Array:
        """Points of the map frame in the camera frame."""
        out: Array = (np.asarray(X, np.float64) - self.centre) @ self.T[:3, :3]
        return out

    def pixels(self, X: Array) -> tuple[Array, Array, Array]:
        """The pixel (u, v; -1 behind or too near) and depth of map-frame points."""
        uv, z = project(self.camera(X), self.K.K())
        ok = z > 0.05
        u = np.where(ok, uv[:, 0], -1.0)
        v = np.where(ok, uv[:, 1], -1.0)
        return u, v, z


@dataclass
class Sighting:
    kid: str
    centre: list[float]
    distance: float
    pixels: int
    cut: list[bool]  # mask cut by the left, right, top, bottom border
    ray: list[float]  # unit direction from the camera to the centre
    cam: list[float]  # the camera's centre
    sigma_pos_m: float
    rgb: list[float]
    label: str
    score: float
    depth_rel: float = DEPTH_NOISE_REL  # the keyframe depth's relative noise
    # see-through evidence (``see_through``): the share of the mask's depth beyond the object's
    # own points, and the median range of the mask's depth from the camera
    behind: float = 0.0
    mask_range: float = 0.0
    beyond: bool = False  # farther than its keyframe's depth is fused: the cloud has none of it

    @property
    def truncated(self) -> bool:
        return any(self.cut)

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_json(d: dict[str, Any]) -> Sighting:
        # one stored before oms/3.0 also has the ``version`` that made it
        return Sighting(**{k: v for k, v in d.items() if k != "version"})


def yaw_deg(a: float) -> float:
    """An upright box's yaw in (-90, 90], to 3 decimals."""
    y = round((a + 90.0) % 180.0 - 90.0, 3)
    return 90.0 if y <= -90.0 else y


@dataclass
class Box:
    centre: Array
    size: Array  # x (longer horizontal), y, z
    yaw_deg: float

    @property
    def R(self) -> Array:
        a = math.radians(self.yaw_deg)
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @property
    def bottom(self) -> float:
        return float(self.centre[2] - self.size[2] / 2)

    @property
    def top(self) -> float:
        return float(self.centre[2] + self.size[2] / 2)

    def contains(self, X: Array, margin: float = 0.0) -> NDArray[np.bool_]:
        local = (np.asarray(X, np.float64).reshape(-1, 3) - self.centre) @ self.R
        out: NDArray[np.bool_] = np.all(np.abs(local) <= self.size / 2 + margin, axis=1)
        return out

    def footprint_contains(self, xy: Array, margin: float = 0.0) -> bool:
        local = (np.array([xy[0], xy[1], self.centre[2]]) - self.centre) @ self.R
        return bool(np.all(np.abs(local[:2]) <= self.size[:2] / 2 + margin))

    def footprint(self) -> list[list[float]]:
        h = self.size[:2] / 2
        R = self.R[:2, :2]
        return [(R @ np.array(c) + self.centre[:2]).round(4).tolist()
                for c in ((-h[0], -h[1]), (h[0], -h[1]), (h[0], h[1]), (-h[0], h[1]))]

    def to_json(self) -> dict[str, Any]:
        return {"centre": self.centre.tolist(), "size": self.size.tolist(),
                "yaw_deg": self.yaw_deg}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Box:
        return Box(np.asarray(d["centre"], np.float64), np.asarray(d["size"], np.float64),
                   float(d["yaw_deg"]))

    @staticmethod
    def of(obb: OBB) -> Box:
        """The upright box of an OBB: x the longer horizontal side, yaw in (-90, 90]."""
        size = np.asarray(obb.size, np.float64).copy()
        ax = np.asarray(obb.R, np.float64)[:, 0]
        if size[1] > size[0]:
            size[0], size[1] = size[1], size[0]
            ax = np.asarray(obb.R, np.float64)[:, 1]
        return Box(np.asarray(obb.center, np.float64).copy(), size,
                   yaw_deg(math.degrees(math.atan2(float(ax[1]), float(ax[0])))))


def fitted_box(points: Array, label: str, floor_z: float | None) -> Box:
    """The upright box of an object's points (map frame, z up) under ``label``
    (``segmentation.api.fit_object_obb``: a floor-standing class grounded on the floor
    ``floor_z``): a map object's, and an analysed frame's (``mapping.analysis``)."""
    return Box.of(fit_object_obb(points, label, UP, floor_z))


class Verdict(NamedTuple):
    """What a keyframe says of an object (``judge``): ``seen`` (detected), ``gone`` or
    ``in_place``, the share seen through, and whether its depth is a depth image's."""

    what: str
    share: float
    kid: str
    sensor: bool


@dataclass
class MapObject:
    id: int
    votes: dict[str, float]
    sightings: list[Sighting] = field(default_factory=list)
    points: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    source: NDArray[np.int32] = field(default_factory=lambda: np.zeros(0, np.int32))
    box: Box | None = None
    state: str = "confirmed"
    moved_from: list[float] | None = None
    published: bool = False
    misses: int = 0  # keyframes that saw its place in place without detecting it
    # keyframes that detected it after a keyframe's depth saw it gone (``see_through``)
    contradicted: int = 0
    # the verdicts of the keyframes added after the last one that detected it, in that order
    since: list[Verdict] = field(default_factory=list)
    supported_by: dict[str, Any] | None = None
    inside_of: dict[str, Any] | None = None
    # the scores the detector gave its sightings under the labels they were not detected as
    # (``Detection.alternatives``), summed: label -> score
    others: dict[str, float] = field(default_factory=dict)
    # the keyframes whose view is no view of it (``masked_by``: it lies mostly on their ignored
    # pixels), set on its box as fitted (``ObjectMap.finish``); stored, so that a later job's
    # publication and strikes count no earlier masked sighting either (map.md §5)
    masked: set[str] = field(default_factory=set)

    @property
    def label(self) -> str:
        """The label with the most evidence (``evidence``), the specific ones first: a specific
        label with at least ``SPECIFIC_SHARE`` of the leading generic one's evidence wins (an
        apple also scored as a ball or a fruit is an apple)."""
        ev = self.evidence()
        best = max(sorted(ev), key=lambda k: ev[k])
        specific = [k for k in sorted(ev) if k not in GENERIC_LABELS]
        if not specific or best not in GENERIC_LABELS:
            return best
        top = max(specific, key=lambda k: ev[k])
        return top if ev[top] >= SPECIFIC_SHARE * ev[best] else best

    def trust(self, viewed: list[Sighting], scale_sigma_rel: float = 0.0,
              asked: frozenset[str] = frozenset()) -> float:
        """How sure its name is: the best score of the sightings ``viewed`` detected as it, times
        how well its box's longest side fits it (``size_fit``, loosened by the map's relative scale
        sigma, at most twofold). A label the client ``asked`` for is trusted from any score."""
        label = self.label
        best = max((s.score for s in viewed if s.label == label), default=0.0)
        if self.box is None or not best or label in asked:
            return 1.0 if best else 0.0
        seen = extent_seen(self)
        return best * size_fit(label, float(np.max(self.box.size)),
                               seen["x"] == "full" and seen["y"] == "full",
                               1.0 + min(scale_sigma_rel, 1.0))

    def named(self, viewed: list[Sighting], scale_sigma_rel: float = 0.0,
              asked: frozenset[str] = frozenset()) -> bool:
        """Whether its name is sure enough to list it: one view is sure of it (``trust`` of
        ``TRUSTED_SCORE``), or at least ``AGREED_VIEWS`` all gave it, none gave it any other
        name, and the best of them scored ``AGREED_SCORE`` on a box of a size the name has, the
        map's scale taken as it is."""
        return self.trust(viewed, scale_sigma_rel, asked) >= TRUSTED_SCORE or (
            len(viewed) >= AGREED_VIEWS and len(self.evidence()) == 1
            and self.trust(viewed) >= AGREED_SCORE)

    def evidence(self) -> dict[str, float]:
        """Each label's evidence: the scores of the sightings detected as it (``votes``) and
        those the detector gave the other sightings under it (``others``: label scores), summed
        over the views, times how well the object's box and relief fit the label
        (``segmentation.api.label_fit``: a mug's rim seen from above, scored as a satellite dish,
        defers to the cup it was also scored as)."""
        ev = {k: self.votes.get(k, 0.0) + self.others.get(k, 0.0)
              for k in sorted(set(self.votes) | set(self.others))}
        if self.box is None or len(ev) < 2:
            return ev
        seen = extent_seen(self)
        whole = seen["x"] == "full" and seen["y"] == "full"
        size = (float(self.box.size[0]), float(self.box.size[1]), float(self.box.size[2]))
        shape = relief(self)
        return {k: v * label_fit(k, size, whole, shape) for k, v in ev.items()}

    @property
    def score(self) -> float:
        return max((s.score for s in self.sightings), default=0.0)

    def detected_as(self) -> list[str]:
        """The labels it was detected as, most votes first; the label chosen first when only
        the label scores (``others``) gave it."""
        out = sorted(self.votes, key=lambda k: (-self.votes[k], k))
        label = self.label
        return out if label in out else [label, *out]

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "votes": self.votes,
                "sightings": [s.to_json() for s in self.sightings],
                "box": None if self.box is None else self.box.to_json(), "state": self.state,
                "moved_from": self.moved_from, "published": self.published,
                "misses": self.misses, "supported_by": self.supported_by,
                "inside_of": self.inside_of,
                "contradicted": self.contradicted, "since": [list(v) for v in self.since],
                "others": self.others, "masked": sorted(self.masked)}

    @staticmethod
    def from_json(d: dict[str, Any]) -> MapObject:
        return MapObject(int(d["id"]), {k: float(v) for k, v in d["votes"].items()},
                         [Sighting.from_json(s) for s in d["sightings"]],
                         box=None if d["box"] is None else Box.from_json(d["box"]),
                         state=d["state"], moved_from=d["moved_from"],
                         published=bool(d["published"]), misses=int(d["misses"]),
                         supported_by=d["supported_by"], inside_of=d["inside_of"],
                         contradicted=int(d.get("contradicted", 0)),
                         since=[Verdict(*v) for v in d.get("since", [])],
                         others={k: float(v) for k, v in d.get("others", {}).items()},
                         masked=set(d.get("masked", [])))


@dataclass
class Observation:
    """One lifted detection of a keyframe (map frame)."""

    label: str
    score: float
    points: Array
    mask: NDArray[np.bool_]
    sighting: Sighting
    alternatives: dict[str, float] = field(default_factory=dict)
    # the flat pixels of the keyframe's depth grid its points were lifted from, in their order
    # (frame analysis' point ids, ``mapping.analysis``)
    pixels: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))

    @property
    def centre(self) -> Array:
        return np.asarray(self.sighting.centre, np.float64)


# -- association (also frame analysis') ----------------------------------------------------------


def alike(a: str, b: str) -> bool:
    """Compatible labels (``segmentation.api.compatible``), one of them generic
    (``GENERIC_LABELS``: a ball, a fruit, a container may be anything of its shape), or both
    round produce the detector confuses (``PRODUCE``: an apple seen as an orange)."""
    return compatible(a, b) or a in GENERIC_LABELS or b in GENERIC_LABELS or (
        a in PRODUCE and b in PRODUCE)


def _extent(points: Array) -> float:
    if not len(points):
        return 0.0
    lo, hi = np.percentile(points, [2, 98], axis=0)
    return float(np.max(hi - lo))


def affinity(label: str, points: Array, centre: Array, o: MapObject, cut: bool = False
             ) -> float:
    """How strongly an observation (its label, map-frame points and centre; ``cut``: its mask
    touches the image border) is object ``o``."""
    if o.box is None or not len(points):
        return 0.0
    inside = float(np.mean(o.box.contains(points, MATCH_GROW_M)))
    if cut and inside >= FRAGMENT_INSIDE:
        # a fragment at the image border, within or touching the object's box: the object,
        # whatever the label it was given
        return max(MATCH_MIN, inside * MATCH_ANY)
    back = 0.0
    if len(o.points):
        lo, hi = points.min(0) - MATCH_GROW_M, points.max(0) + MATCH_GROW_M
        back = float(np.mean(np.all((o.points >= lo) & (o.points <= hi), axis=1)))
    if alike(label, o.label) or any(alike(label, k) for k in o.votes):
        a = max(inside, back)
        gate = MATCH_CENTRE_M + 0.5 * max(_extent(points), float(np.max(o.box.size)))
        d = float(np.linalg.norm(centre - o.box.centre))
        if d < gate:
            a = max(a, MATCH_MIN + (1.0 - MATCH_MIN) * (1.0 - d / gate) * 0.5)
        return a if a >= MATCH_MIN else 0.0
    # another label (a flickering one): the two must hold each other, so that a large object
    # (a table) never takes the detection of what stands on it
    a = min(inside, back)
    return a if a >= MATCH_ANY else 0.0


def match(obs: list[tuple[str, Array, Array]], objects: list[MapObject],
          cut: list[bool] | None = None) -> list[int | None]:
    """The object id of each observation (label, map-frame points, centre; ``cut``: its mask
    touches the image border) of one image, or None: strongest affinity first, one object per
    observation and one observation per object. Frame analysis (O7) gives its detections the ids
    of the map objects they match."""
    pairs = []
    for i, (label, pts, c) in enumerate(obs):
        for o in objects:
            a = affinity(label, pts, c, o, bool(cut[i]) if cut is not None else False)
            if a > 0:
                pairs.append((-a, i, o.id))
    out: list[int | None] = [None] * len(obs)
    used: set[int] = set()
    for _, i, oid in sorted(pairs):
        if out[i] is None and oid not in used:
            out[i] = oid
            used.add(oid)
    return out


def one_thing(a: MapObject, b: MapObject) -> float:
    """The strength (0: they are not) with which two objects are one that the detector's
    keyframes saw apart, whatever the labels: no keyframe detected both, at least one was
    detected in two (two single sightings are noise), their longest sides within ``MERGE_SIZE``
    and their colours within ``MOVE_RGB``, and at least ``MERGE_SHARE`` of either one's points
    lie on the other's, with ``MATCH_MIN`` of the other's on it (each holds the other). A door
    is one thing with a door only: another thing's front seen as one is no leaf (``listed``)."""
    if (a.label == DOOR_LABEL) != (b.label == DOOR_LABEL):
        return 0.0
    if a.box is None or b.box is None or max(len(a.sightings), len(b.sightings)) < 2 \
            or {s.kid for s in a.sightings} & {s.kid for s in b.sightings}:
        return 0.0
    la, lb = float(np.max(a.box.size)), float(np.max(b.box.size))
    if min(la, lb) < MERGE_SIZE * max(la, lb) \
            or float(np.linalg.norm(a.box.centre - b.box.centre)) > la + lb \
            or float(np.linalg.norm(np.subtract(mean_rgb(a), mean_rgb(b)))) > MOVE_RGB:
        return 0.0
    near = max(MERGE_NEAR_M, DEPTH_NOISE_REL * min(
        float(np.median([s.distance for s in o.sightings])) for o in (a, b)))
    on = [float(np.mean(np.isfinite(cKDTree(q.points).query(
        p.points, distance_upper_bound=near)[0]))) for p, q in ((a, b), (b, a))]
    return sum(on) if max(on) >= MERGE_SHARE and min(on) >= MATCH_MIN else 0.0


def one_place(a: MapObject, b: MapObject) -> float:
    """The strength (0: they are not) with which two objects fill one place, whatever their labels,
    colours and the keyframes that detected both: ``PLACE_ANY`` of each one's points lie on the
    other's. Two things cannot; what stands on another, or is a part of it, holds a small share of
    the other's points, and neighbours of a few centimetres lie farther apart than
    ``PLACE_NEAR_SHARE`` of their side. A door is one with a door only."""
    if (a.label == DOOR_LABEL) != (b.label == DOOR_LABEL) or a.box is None or b.box is None \
            or min(len(a.points), len(b.points)) < JUDGE_MIN:
        return 0.0
    la, lb = float(np.max(a.box.size)), float(np.max(b.box.size))
    if float(np.linalg.norm(a.box.centre - b.box.centre)) > 0.5 * (la + lb):
        return 0.0
    near = min(MERGE_NEAR_M, PLACE_NEAR_SHARE * min(la, lb))
    on = [float(np.mean(np.isfinite(cKDTree(q.points).query(
        p.points, distance_upper_bound=near)[0]))) for p, q in ((a, b), (b, a))]
    return sum(on) if min(on) >= PLACE_ANY else 0.0


@dataclass
class Turn:
    """Two keyframes whose images measure their relative rotation (``standpoint.turned``):
    camera b's in a's, their canonical intrinsics and committed poses, the pair's parallax (px)
    and the intrinsics of their depth grids."""

    R_ab: Array
    K_a: Intrinsics
    K_b: Intrinsics
    T_a: Array
    T_b: Array
    parallax: float
    G_a: Intrinsics
    G_b: Intrinsics


Turned = Callable[[str, str], Turn | None]


def _mask_on(X: Array, R: Array, K: Intrinsics) -> tuple[Array, float]:
    """The pixels (inside the image ``K``) of a sighting's points ``X`` (its camera's frame)
    turned by ``R`` into another camera's, and the share of them inside."""
    uv, z = project(X @ R, K.K())
    ok = (z > 0) & (uv >= 0).all(axis=1) & (uv < [K.width, K.height]).all(axis=1)
    return uv[ok], float(ok.mean())


def _seen_as(P: Array, T: Array, K: Intrinsics, G: Intrinsics) -> Array:
    """A sighting's map-frame points ``P`` on the rays of the pixels they were lifted from, in its
    camera ``K`` at ``T``: ``G`` is its depth grid's intrinsics, whose focal length the
    multi-view model estimates itself (756 px for a camera of 1392 on ``examples/camera``)."""
    X = (np.asarray(P, np.float64) - T[:3, 3]) @ T[:3, :3]
    uv, z = project(X, G.K())
    d = K.rays(uv * [K.width / G.width, K.height / G.height])
    out: Array = np.c_[d, np.ones(len(d))] * z[:, None]
    return out


def _covered(p: Array, q: Array) -> float:
    """The share of the pixels ``p`` on the mask sampled at ``q``: within ``TURN_NEAR_PX`` or two
    of the samples' spacings of one."""
    tree = cKDTree(q)
    gap = 2.0 * float(np.median(tree.query(q, 2)[0][:, 1]))
    return float(np.mean(tree.query(p)[0] <= max(TURN_NEAR_PX, gap)))


def same_mask(P: Array, Q: Array, t: Turn) -> float | None:
    """How far two keyframes' masks (their map-frame points ``P`` in a, ``Q`` in b) are the same
    part of the scene as seen from one place: each turned into the other's image by the rotation
    the images measure — no depth, scale or committed pose decides — the smaller share of either
    on the other. None when the pair cannot tell: too few points, less than ``IN_VIEW_SHARE`` of
    either in the other's image (or its own: a pose moved since), or a parallax of more than ``TURN_SHIFT`` of the smaller mask's
    side (it would move one thing's mask off itself, or onto its neighbour's)."""
    if min(len(P), len(Q)) < JUDGE_MIN:
        return None
    A, B = _seen_as(P, t.T_a, t.K_a, t.G_a), _seen_as(Q, t.T_b, t.K_b, t.G_b)
    (a_a, on_a), (b_b, on_b) = _mask_on(A, np.eye(3), t.K_a), _mask_on(B, np.eye(3), t.K_b)
    (a_b, in_b), (b_a, in_a) = _mask_on(A, t.R_ab, t.K_b), _mask_on(B, t.R_ab.T, t.K_a)
    if min(in_a, in_b, on_a, on_b) < IN_VIEW_SHARE:
        return None
    side = min(float(np.min(np.ptp(m, axis=0))) for m in (a_a, b_b))
    if t.parallax > TURN_SHIFT * side:
        return None
    return min(_covered(a_b, b_b), _covered(b_a, a_a))


def one_sight(a: MapObject, b: MapObject, turned: Turned) -> float:
    """The strength (0: they are not) with which two objects are one thing that keyframes of one
    place put at two distances: monocular depths of a camera that only turns disagree in scale
    and no parallax tells which is right, so the copies stand behind each other on one ray. No
    keyframe detected both, none with a depth image (which places what it sees), their colours
    lie within ``MOVE_RGB``, and the masks coincide (``same_mask``) in the median over the
    keyframe pairs that can tell: ``MERGE_SHARE`` for labels that go together (``alike``), else
    ``MATCH_ANY``. A door is one thing with a door only."""
    if (a.label == DOOR_LABEL) != (b.label == DOOR_LABEL) \
            or {s.kid for s in a.sightings} & {s.kid for s in b.sightings} \
            or min(s.depth_rel for o in (a, b) for s in o.sightings) <= SENSOR_DEPTH_REL \
            or float(np.linalg.norm(np.subtract(mean_rgb(a), mean_rgb(b)))) > MOVE_RGB:
        return 0.0
    cos = math.cos(math.radians(TURN_MAX_DEG))
    got = []
    for i in np.unique(a.source):
        for j in np.unique(b.source):
            p, q = a.sightings[i], b.sightings[j]
            t = turned(p.kid, q.kid) if float(np.dot(p.ray, q.ray)) >= cos else None
            m = None if t is None else same_mask(a.points[a.source == i],
                                                 b.points[b.source == j], t)
            if m is not None:
                got.append(m)
    share = float(np.median(got)) if got else 0.0
    kin = any(alike(p, q) for p in a.votes for q in b.votes)
    return share if share >= (MERGE_SHARE if kin else MATCH_ANY) else 0.0


# -- observations of a keyframe ------------------------------------------------------------------


def robust_rgb(rgb: NDArray[np.uint8], mask: NDArray[np.bool_]) -> list[float] | None:
    """The robust mean sRGB of a mask's pixels: inside the mask eroded by ``RGB_ERODE_PX``,
    the pixels between the ``RGB_TRIM`` luminance percentiles."""
    inner = ndimage.binary_erosion(mask, iterations=RGB_ERODE_PX)
    if inner.sum() < 10:
        inner = mask
    px = rgb[inner].astype(np.float64)
    if not len(px):
        return None
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.percentile(lum, RGB_TRIM)
    keep = (lum >= lo) & (lum <= hi)
    return [round(float(v), 2) for v in (px[keep] if keep.any() else px).mean(0)]


def _thin(points: Array, cap: int = SIGHTING_POINTS) -> Array:
    if not len(points):
        return points
    q = voxel_keys(points, POINT_VOXEL_M)
    _, first = np.unique(q, axis=0, return_index=True)
    pts = points[np.sort(first)]
    if len(pts) > cap:
        pts = pts[np.linspace(0, len(pts) - 1, cap).astype(np.intp)]
    return pts


def observe(view: View, floor_z: float | None,
            floor_sigma: float = FLOOR_SIGMA_DEFAULT_M) -> list[Observation]:
    """The lifted detections of a keyframe (see the module docstring). A detection naming an
    opening (``detect.PASSAGE_LABELS``) is no object; a floor-standing one that lies within the
    floor band (``core.constants.floor_band_m`` of ``floor_sigma``) of the floor ``floor_z`` is
    the floor (map.md §5)."""
    if not view.dets:
        return []
    depth = np.where(np.isfinite(view.depth), view.depth, 0.0).astype(np.float32)
    valid = depth > 0
    if view.ignore is not None:
        valid &= ~view.ignore
    pose = Pose.from_matrix(view.T)
    insts = [trim_support(i, depth, view.K, valid, pose)
             for i in lift_on_grid(view.dets, depth, view.K, pose, valid)]
    h, w = depth.shape
    out = []
    for inst in insts:
        pts = np.asarray(inst.lifted.points, np.float64)
        if len(pts) < 10 or inst.mask.mean() > MAX_MASK_SHARE:
            continue  # too few points, or the background (a tree, a sign over the whole view)
        if float(np.median(np.linalg.norm(pts - view.centre, axis=1))) < NEAR_CAMERA_M:
            continue  # on the camera (a gripper, a lens hood)
        if inst.detection.label in PASSAGE_LABELS:
            continue  # a doorway is a passage of the grid, not an object (map.md §5)
        if floor_z is not None and on_the_floor(inst, UP, floor_z, floor_band_m(floor_sigma)):
            continue
        rgb = robust_rgb(view.rgb, inst.mask) or [128.0, 128.0, 128.0]
        rows, cols = np.flatnonzero(inst.mask.any(1)), np.flatnonzero(inst.mask.any(0))
        cut = [bool(cols[0] < BORDER_PX), bool(cols[-1] >= w - BORDER_PX),
               bool(rows[0] < BORDER_PX), bool(rows[-1] >= h - BORDER_PX)]
        c = np.median(pts, axis=0)
        ray = c - view.centre
        dist = float(np.linalg.norm(ray))
        behind, mask_range = _behind(inst.mask, depth, valid, view, pts)
        s = Sighting(view.kid, c.round(5).tolist(), round(dist, 4),
                     int(inst.mask.sum()), cut, (ray / max(dist, 1e-9)).round(5).tolist(),
                     view.centre.round(5).tolist(), float(view.sigma_pos_m), rgb,
                     inst.detection.label, round(float(inst.detection.score), 4),
                     view.depth_rel, round(behind, 4), round(mask_range, 4),
                     dist > view.range_m)
        out.append(Observation(inst.detection.label, float(inst.detection.score), pts,
                               inst.mask, s, dict(inst.detection.alternatives),
                               np.asarray(inst.lifted.pixels, np.int64)))
    return out


def _behind(mask: NDArray[np.bool_], depth: NDArray[np.float32], valid: NDArray[np.bool_],
            view: View, pts: Array) -> tuple[float, float]:
    """(share of the inner mask's depth beyond the object's own points by more than ``tau``,
    median range of the inner mask's depth): what a detection sees through (a glass, a window,
    trees behind one)."""
    inner = ndimage.binary_erosion(mask, iterations=RGB_ERODE_PX) & valid
    if inner.sum() < 10:
        inner = mask & valid
    vv, uu = np.nonzero(inner)
    r_mask = np.linalg.norm(unproject_pixels(uu, vv, depth[vv, uu], view.K.K()), axis=1)
    far = float(np.percentile(np.linalg.norm(pts - view.centre, axis=1), 90))
    tau = max(SEEN_TAU_M, SEEN_TAU_REL * far)
    return float(np.mean(r_mask > far + tau)), float(np.median(r_mask))


def _detected_there(view: View, u: Array, v: Array, px: float) -> bool:
    """Whether one of the keyframe's detections covers ``COVERED_SHARE`` of an object's samples
    (their pixels ``u``, ``v``) with a mask at most ``COVER_SIZE`` times the pixels the object
    covers (``px``): the keyframe sees an object there, whatever its label or depth."""
    if not len(u):
        return False
    uu, vv = u.astype(np.intp), v.astype(np.intp)
    for det in view.dets:
        if det.mask[vv, uu].mean() >= COVERED_SHARE and det.mask.sum() <= COVER_SIZE * max(px, 1):
            return True
    return False


def see_through(o: MapObject) -> bool:
    """Whether the depth sees through the object (see the module docstring): a keyframe detected
    it after a keyframe's depth had seen it gone (``contradicted``), or several of its
    sightings, at least ``SEE_THROUGH_VIEWS`` and a third of them, see the depth inside its mask
    beyond its own points (``BEHIND_SHARE`` of the mask), or the mask's median depth beyond its
    box by more than half its size."""
    if o.contradicted:
        return True
    if o.box is None:
        return False
    half = 0.5 * float(np.max(o.box.size))
    n = 0
    for s in o.sightings:
        box_range = float(np.linalg.norm(o.box.centre - np.asarray(s.cam)))
        tau = max(SEEN_TAU_M, SEEN_TAU_REL * box_range)
        if s.behind >= BEHIND_SHARE or s.mask_range > box_range + max(tau, half):
            n += 1
    return n >= SEE_THROUGH_VIEWS and 3 * n >= len(o.sightings)


def judge(o: MapObject, view: View) -> tuple[str, float] | None:
    """A keyframe's verdict on an object it did not detect: ("gone" | "in_place", share seen
    through), or None when it does not judge it (out of view, too far, hidden, or mostly where the
    keyframe's depth is withheld: no view of it, as on ignored pixels). An object the
    depth sees through (``see_through``) is judged by its detection alone: "gone" at
    ``ABSENT_SHARE`` (so that one keyframe never strikes it) when the keyframe has its place in
    view, unhidden, at a size the detector sees (``DETECT_MIN_PX``)."""
    if o.box is None or not len(o.points):
        return None
    pts = o.points[o.box.contains(o.points, 0.01)]
    if len(pts) < JUDGE_MIN:
        return None
    if len(pts) > JUDGE_SAMPLES:
        pts = pts[np.linspace(0, len(pts) - 1, JUDGE_SAMPLES).astype(np.intp)]
    u, v, z = view.pixels(pts)
    h, w = view.depth.shape
    m = IN_VIEW_MARGIN_PX
    inside = (u >= m) & (u < w - m) & (v >= m) & (v < h - m)
    if inside.mean() < IN_VIEW_SHARE or float(np.median(z[inside])) > view.range_m:
        return None
    if view.withheld is not None and view.withheld[
            v[inside].astype(np.intp), u[inside].astype(np.intp)
            ].mean() > IGNORED_DETECTION_MAX_SHARE:
        return None
    foot = pts[:, 2] < o.box.bottom + FOOT_SHARE * o.box.size[2]
    sel = inside & ~foot
    if view.ignore is not None:
        sel[sel] &= ~view.ignore[v[sel].astype(np.intp), u[sel].astype(np.intp)]
    d = view.depth[v[sel].astype(np.intp), u[sel].astype(np.intp)].astype(np.float64)
    zs = z[sel]
    has = d > 0
    d, zs = d[has], zs[has]
    tau = np.maximum(SEEN_TAU_M, SEEN_TAU_REL * zs)
    z_med = float(np.median(z[inside]))
    px = float(np.median([s.pixels * (s.distance / z_med) ** 2 for s in o.sightings])) \
        if o.sightings else 0.0
    if _detected_there(view, u[inside], v[inside], px):
        return None  # the keyframe detects something of its size there (another label)
    if see_through(o):
        hidden = float(np.mean(d < zs - tau)) if len(zs) else 1.0
        if hidden >= 0.5 or px < DETECT_MIN_PX:
            return None
        return "gone", ABSENT_SHARE
    through = int(np.sum(d > zs + tau))
    place = int(np.sum(np.abs(d - zs) <= tau))
    judged = through + place
    if judged < JUDGE_MIN or judged < 0.5 * len(zs):
        return None
    share = through / judged
    if share >= GONE_SHARE:
        return "gone", share
    if share <= PLACE_SHARE:
        return "in_place", share
    return None


# -- surfaces -------------------------------------------------------------------------------------


@dataclass
class Surface:
    height_m: float
    polygon: list[list[float]]
    area_m2: float
    centre: list[float]
    bbox: list[float]  # x0, y0, x1, y1
    id: int = 0
    # the plane points' median standard error (m), the point term of ``sigma_height_m``
    height_se: float = 0.0
    # oms/2.20 (``surface_sigmas``); None until ``ObjectMap.finish`` measured them
    sigma_height_m: float | None = None
    sigma_polygon_m: float | None = None

    def contains(self, xy: Array) -> bool:
        """Whether a point's x, y lies within the outline (a cell's width of margin)."""
        poly = np.asarray(self.polygon, np.float32).reshape(-1, 1, 2)
        d = cv2.pointPolygonTest(poly, (float(xy[0]), float(xy[1])), True)
        return bool(d >= -SURFACE_CELL_M)

    def body(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "height_m": round(self.height_m, 4),
                               "polygon_m": self.polygon, "area_m2": round(self.area_m2, 4)}
        if self.sigma_height_m is not None and self.sigma_polygon_m is not None:
            out["sigma_height_m"] = round(self.sigma_height_m, 4)
            out["sigma_polygon_m"] = round(self.sigma_polygon_m, 4)
        return out


@dataclass
class Observer:
    """A confirmed keyframe as a surface's sigmas see it: its camera (``T_map_cam``, its
    intrinsics), its committed position sigma (3-D RMS) and its depth's relative noise."""

    T: Array
    K: Intrinsics
    sigma_pos_m: float
    depth_rel: float

    def sees(self, X: Array) -> bool:
        """Whether any of the map points ``X`` lies in its image, in front of it."""
        uv, z = project((np.asarray(X, np.float64) - self.T[:3, 3]) @ self.T[:3, :3], self.K.K())
        ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < self.K.width) & (uv[:, 1] >= 0) \
            & (uv[:, 1] < self.K.height)
        return bool(ok.any())


def surface_sigmas(s: Surface, observers: list[Observer], scale_sigma_rel: float,
                   floor_z: float | None, origin: tuple[float, float] = (0.0, 0.0)
                   ) -> tuple[float, float]:
    """(``sigma_height_m``, ``sigma_polygon_m``) of a surface (map.md §5, oms/2.20; the model in
    README.md). The observers are the confirmed keyframes that see its outline or centre (all of
    them when none does); their position sigma (per axis: the RMS over √3) and depth noise (each
    one's relative noise times its distance, RMS over them, over the root of their number) are
    common to every point of the plane, so averaging many points never removes them.
    ``sigma_height_m`` adds the points' median standard error and the scale sigma over the
    height above the floor (above the map origin without one), at least ``MIN_SIGMA_M``;
    ``sigma_polygon_m`` the scale sigma over each vertex's horizontal offset from the scale
    origin (``origin``, by default the map origin) and the contour cell's
    discretisation (``SURFACE_CELL_M`` / √12 per axis), the largest over the vertices."""
    h = s.height_m
    pts = np.array([[x, y, h] for x, y in s.polygon] + [[s.centre[0], s.centre[1], h]])
    seen = [o for o in observers if o.sees(pts)] or list(observers)
    pose2 = depth2 = 0.0
    if seen:
        centre = pts[-1]
        pose2 = float(np.mean([o.sigma_pos_m ** 2 for o in seen])) / 3.0
        depth2 = float(np.mean([(o.depth_rel * float(np.linalg.norm(o.T[:3, 3] - centre))) ** 2
                                for o in seen])) / len(seen)
    scale_h = scale_sigma_rel * abs(h - (floor_z if floor_z is not None else 0.0))
    sigma_h = max(MIN_SIGMA_M, math.sqrt(s.height_se ** 2 + pose2 + depth2 + scale_h ** 2))
    cell2 = 2.0 * SURFACE_CELL_M ** 2 / 12.0
    far = max(math.hypot(x - origin[0], y - origin[1]) for x, y in s.polygon)
    sigma_xy = math.sqrt(2.0 * pose2 + depth2 + (scale_sigma_rel * far) ** 2 + cell2)
    return sigma_h, sigma_xy


def _polygon(mask: NDArray[np.bool_], x0: int, y0: int) -> list[list[float]]:
    """The outline of a cell mask (rows y, cols x from cell x0, y0) in map x, y."""
    m = np.pad(mask.astype(np.uint8), 1)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, 0.7, True).reshape(-1, 2)
    if len(approx) < 3:  # a cell or a line of cells: its bounding rectangle
        x, y, w, h = cv2.boundingRect(cnt)
        approx = np.array([[x - 0.5, y - 0.5], [x + w - 0.5, y - 0.5],
                           [x + w - 0.5, y + h - 0.5], [x - 0.5, y + h - 0.5]])
    pts = (np.asarray(approx, np.float64) - 1 + 0.5 + np.array([x0, y0])) * SURFACE_CELL_M
    return [[round(float(x), 4), round(float(y), 4)] for x, y in pts]


def find_surfaces(xyz: NDArray[Any], top_z: float | None = None,
                  viewpoints: NDArray[Any] | None = None) -> list[Surface]:
    """Horizontal support planes of a cloud (map frame, z up; see the module docstring), lowest
    first; none above ``top_z``. With ``viewpoints`` (the cameras), only the points whose normal,
    turned towards the cameras, points up (``UP_NORMAL_Z``) take part: a plane's top, not the
    sides of what stands on it, nor walls, nor a ceiling."""
    p = np.asarray(xyz, np.float64)
    if viewpoints is not None and len(p) >= SURFACE_MIN_POINTS:
        from oh_my_slam.reconstruction.pointcloud import PointNormals

        n = PointNormals(p, viewpoints).at(np.arange(len(p)))
        p = p[n[:, 2] >= UP_NORMAL_Z]
    if len(p) < SURFACE_MIN_POINTS:
        return []
    cxy = voxel_keys(p[:, :2], SURFACE_CELL_M)
    iz = voxel_keys(p[:, 2], SURFACE_BIN_M)
    lo = cxy.min(0)
    cxy -= lo
    iz0 = int(iz.min())
    iz -= iz0
    W = int(cxy[:, 0].max()) + 1
    NZ = int(iz.max()) + 1 + 2 * BAND_BINS
    izp = iz + BAND_BINS
    cell = cxy[:, 1] * W + cxy[:, 0]
    key = cell * NZ + izp
    uk, cnt = np.unique(key, return_counts=True)
    cs = np.concatenate([[0], np.cumsum(cnt)])

    def window(r: int) -> NDArray[np.int64]:
        a = np.searchsorted(uk, uk - r, "left")
        b = np.searchsorted(uk, uk + r, "right")
        out: NDArray[np.int64] = cs[b] - cs[a]
        return out

    slab, band = window(SLAB_BINS), window(BAND_BINS)
    flat = (slab >= 2) & (slab >= FLAT_SHARE * band)
    f_cell, f_z = uk[flat] // NZ, uk[flat] % NZ
    if not len(f_cell):
        return []
    hist = np.bincount(f_z, minlength=NZ).astype(np.float64)
    min_cells = SURFACE_MIN_AREA_M2 / SURFACE_CELL_M ** 2
    peak = ndimage.maximum_filter1d(hist, 2 * SURFACE_PEAK_BINS + 1)
    zs: list[int] = []
    for b in sorted(np.flatnonzero((hist >= peak) & (hist >= min_cells)).tolist(),
                    key=lambda b: (-hist[b], b)):
        if all(abs(b - c) > 2 * SLAB_BINS for c in zs):  # a plateau: its strongest bin
            zs.append(b)
    out: list[Surface] = []
    for b in zs:
        cells = np.unique(f_cell[np.abs(f_z - b) <= SLAB_BINS])
        cx, cy = cells % W, cells // W
        x0, y0 = int(cx.min()), int(cy.min())
        grid = np.zeros((int(cy.max()) - y0 + 1, int(cx.max()) - x0 + 1), bool)
        grid[cy - y0, cx - x0] = True
        closed = ndimage.binary_closing(np.pad(grid, 1), np.ones((3, 3), bool))[1:-1, 1:-1]
        lab, n = ndimage.label(closed | grid, np.ones((3, 3), bool))
        core = ndimage.binary_erosion(closed, np.ones((3, 3), bool))
        for k in range(1, n + 1):
            comp = lab == k
            seen = comp & grid
            # a line of cells (a wall's points) is no plane: it has no core
            if seen.sum() < min_cells or (core & comp).sum() < CORE_SHARE * min_cells:
                continue
            rr, cc = np.nonzero(seen)
            comp_cells = (rr + y0) * W + (cc + x0)
            pt = np.isin(cell, comp_cells) & (np.abs(izp - b) <= SLAB_BINS)
            height = float(np.median(p[pt, 2]))
            mad = float(np.median(np.abs(p[pt, 2] - height)))
            se = MEDIAN_SE * MAD_SIGMA * mad / math.sqrt(int(pt.sum()))
            gx, gy = cc + x0 + lo[0], rr + y0 + lo[1]
            out.append(Surface(height, _polygon(comp, x0 + int(lo[0]), y0 + int(lo[1])),
                               float(comp.sum()) * SURFACE_CELL_M ** 2,
                               [round(float(np.mean(p[pt, 0])), 4),
                                round(float(np.mean(p[pt, 1])), 4)],
                               [float(gx.min()) * SURFACE_CELL_M,
                                float(gy.min()) * SURFACE_CELL_M,
                                float(gx.max() + 1) * SURFACE_CELL_M,
                                float(gy.max() + 1) * SURFACE_CELL_M], height_se=se))
    out = [s for s in out if top_z is None or s.height_m <= top_z]
    return sorted(out, key=lambda s: (s.height_m, s.centre))


def _iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def assign_surface_ids(surfaces: list[Surface], known: list[dict[str, Any]], next_id: int
                       ) -> tuple[list[dict[str, Any]], int]:
    """Stable surface ids: a surface takes the id of the known one nearest in height (within
    ``SURFACE_ID_DZ``) whose extent overlaps it, else the next id; returns the registry."""
    cands = []
    for i, s in enumerate(surfaces):
        for e in known:
            dz = abs(s.height_m - e["h"])
            if dz > SURFACE_ID_DZ:
                continue
            near = math.hypot(s.centre[0] - e["c"][0], s.centre[1] - e["c"][1])
            if _iou(s.bbox, e["bbox"]) >= SURFACE_ID_IOU or near <= SURFACE_ID_CENTRE_M:
                cands.append((dz, near, i, e["id"]))
    used: set[int] = set()
    for _, _, i, eid in sorted(cands):
        if surfaces[i].id or eid in used:
            continue
        surfaces[i].id = eid
        used.add(eid)
    reg = {e["id"]: e for e in known}
    for s in surfaces:
        if not s.id:
            s.id = next_id
            next_id += 1
        reg[s.id] = {"id": s.id, "h": round(s.height_m, 4), "c": s.centre, "bbox": s.bbox}
    return sorted(reg.values(), key=lambda e: e["id"]), next_id


# -- the objects of a map ------------------------------------------------------------------------


@dataclass
class Struck:
    """The place of an object an update saw gone, struck or moved, and the keyframes that saw it
    gone (cloud carving)."""

    box: Box
    witnesses: list[View]


@dataclass
class Clearing:
    """A ``Struck`` place as the map keeps it, for what is built again from its keyframes (the
    cloud, ``AnchoredMap._refuse``; the grid's volume, ``service.derived``): the place's box and
    its witnesses' keyframe ids. What a witness sees through goes when a keyframe added before
    that witness put it there; what later ones put there stays. ``seen``: the keyframes that
    detected the thing, each with its camera's centre as the box was measured."""

    box: Box
    frames: list[str]
    seen: dict[str, list[float]] = field(default_factory=dict)

    def place(self, centres: Mapping[str, Array]) -> Box:
        """The box where it lies with the keyframes' cameras at ``centres``: a re-placement
        (map.md §1) moves what the keyframes that detected the thing put there with them."""
        moves = [centres[k] - np.asarray(c) for k, c in self.seen.items() if k in centres]
        if not moves:
            return self.box
        return replace(self.box, centre=self.box.centre + np.median(moves, axis=0))

    def to_json(self) -> dict[str, Any]:
        return {"box": self.box.to_json(), "frames": self.frames, "seen": self.seen}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Clearing:
        return Clearing(Box.from_json(d["box"]), list(d["frames"]), dict(d.get("seen", {})))


def witness(kid: str, T: Array, K: Intrinsics, depth: NDArray[np.float32]) -> View:
    """A stored keyframe as a witness (``seen_through``): its pose and its depth alone."""
    return View(kid, T, 0.0, K, depth, np.zeros((0, 0, 3), np.uint8), [])


def seen_through(box: Box, witnesses: list[View], xyz: Array, grow: float) -> NDArray[np.bool_]:
    """Which points ``xyz`` (map frame) lie in ``box`` grown by ``grow`` and are seen through by
    one of ``witnesses``, by the tolerance that judged the object gone (``judge``)."""
    out = np.zeros(len(xyz), bool)
    inside = np.flatnonzero(box.contains(xyz, grow))
    if not len(inside):
        return out
    for view in witnesses:
        uf, vf, z = view.pixels(xyz[inside])
        h, w = view.depth.shape
        u, v = np.round(uf).astype(np.intp), np.round(vf).astype(np.intp)
        ok = (uf >= 0) & (u >= 0) & (u < w) & (vf >= 0) & (v >= 0) & (v < h)
        d = np.zeros(len(z))
        d[ok] = view.depth[v[ok], u[ok]]
        tau = np.maximum(SEEN_TAU_M, SEEN_TAU_REL * z)
        out[inside[ok & (d > z + tau)]] = True
    return out


class ObjectMap:
    """The objects of an anchored map in its mapper folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.objects: list[MapObject] = []
        self.next_id = 1
        self.surface_ids: list[dict[str, Any]] = []
        self.next_surface_id = 1
        self.surfaces: list[Surface] = []
        self.created: set[int] = set()  # the ids the latest update gave (``update``)
        self.cleared: list[Clearing] = []  # the places every update cleared, in their order
        self.floor_z: float | None = None  # the floor of the latest update (box grounding)
        self.floor_sigma = FLOOR_SIGMA_DEFAULT_M  # its height sigma (the floor band)
        # the image-confirmed keyframes (id, T_map_cam, intrinsics) the votes count views over
        # (``detection_votes``), set by ``finish``
        self.cameras: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]] = []
        # those whose depth is withheld in places, with where (``Keyframe.withheld``)
        self.withheld: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]] = []

    @staticmethod
    def load(root: Path) -> ObjectMap:
        m = ObjectMap(root)
        p = root / OBJECTS_JSON
        if not p.exists():
            return m
        d = json.loads(p.read_text())
        m.objects = [MapObject.from_json(o) for o in d["objects"]]
        m.next_id = int(d["next_id"])
        m.surface_ids = list(d["surface_ids"])
        m.next_surface_id = int(d["next_surface_id"])
        m.cleared = [Clearing.from_json(c) for c in d.get("cleared", [])]
        m.surfaces = [Surface(s["height_m"], s["polygon_m"], s["area_m2"], s["centre"],
                              s["bbox"], s["id"], float(s.get("height_se", 0.0)),
                              s.get("sigma_height_m"), s.get("sigma_polygon_m"))
                      for s in d["surfaces"]]
        z = root / OBJECTS_NPZ
        if z.exists():
            with np.load(z) as arrays:
                for o in m.objects:
                    o.points, o.source = arrays[f"p{o.id}"], arrays[f"s{o.id}"]
        return m

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {}
        for o in self.objects:
            arrays[f"p{o.id}"] = o.points.astype(np.float32)
            arrays[f"s{o.id}"] = o.source.astype(np.int32)
        tmp = self.root / "objects.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(self.root / OBJECTS_NPZ)
        atomic_write_json(self.root / OBJECTS_JSON, {
            "objects": [o.to_json() for o in self.objects], "next_id": self.next_id,
            "cleared": [c.to_json() for c in self.cleared],
            "surface_ids": self.surface_ids, "next_surface_id": self.next_surface_id,
            "surfaces": [{**s.body(), "centre": s.centre, "bbox": s.bbox,
                          "height_se": s.height_se} for s in self.surfaces]})

    def by_id(self) -> dict[int, MapObject]:
        return {o.id: o for o in self.objects}

    def live(self) -> list[MapObject]:
        """The listed objects that are not struck."""
        return [o for o in self.objects if listed(o) and o.state != "struck"]

    # -- an update ------------------------------------------------------------------------------

    def update(self, views: list[View], floor_z: float | None,
               floor_sigma: float = FLOOR_SIGMA_DEFAULT_M,
               cameras: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]] | None
               = None, turned: Turned | None = None, scale_sigma_rel: float = 0.0,
               asked: Sequence[str] = (), order: dict[str, int] | None = None,
               recall: Callable[[str], View | None] | None = None) -> list[Struck]:
        """Fold the new keyframes ``views`` into the objects, on the
        map's floor estimate (``floor_z``, ``floor_sigma``: map.md §5); returns the
        places of the objects seen gone, for carving. ``order``: each keyframe's place in the
        order of addition, a re-registered stored one's among them (else the order of
        ``views``, after every earlier update's); ``recall``: a stored keyframe as a witness,
        which also judges what only a re-registered keyframe added before it shows
        (``_judge_later``). ``cameras``: the map's keyframes that detect (as
        ``finish`` takes them), against which each object's box as the update leaves it is
        masked (map.md §5 "Ignored pixels"); without them, the masking ``finish`` stored and
        the new views'. ``turned``: the keyframe pairs' measured rotations (``one_sight``).
        ``scale_sigma_rel`` and ``asked``, the client's labels: ``MapObject.trust``'s."""
        self.floor_z, self.floor_sigma = floor_z, floor_sigma
        self.objects = [o for o in self.objects if o.state != "struck"]
        created: set[int] = set()
        self.created = created
        if not views:
            return []
        wanted = frozenset(normalize_label(lab) for lab in asked)
        events: dict[int, list[Verdict]] = {}
        at = order or {}
        by_kid = {v.kid: v for v in views}
        new = [(v.kid, v.T, v.K, v.ignore) for v in views]
        every = None if cameras is None else list({c[0]: c for c in [*cameras, *new]}.values())
        centres = {kid: T[:3, 3] for kid, T, _, _ in every or new}

        def rank(kid: str) -> int:
            return at.get(kid, len(at) if kid in by_kid else -1)

        def after_last(sightings: list[Sighting], verdicts: list[Verdict]) -> list[Verdict]:
            """The ``verdicts`` on an object of the keyframes added after the last of its
            ``sightings``, in the order of addition, whatever update brought each (map.md §5
            "Movement and removal")."""
            ev = sorted(verdicts, key=lambda e: rank(e.kid))
            last = max((i for i, e in enumerate(ev) if e.what == "seen"), default=-1)
            seen = max((rank(s.kid) for s in sightings), default=-1)
            return [e for e in ev[last + 1:] if rank(e.kid) >= seen]

        def stored(o: MapObject) -> list[Verdict]:
            return [e for e in o.since if e.kid not in by_kid]

        views = sorted(views, key=lambda v: rank(v.kid))

        for view in views:
            sensor = view.depth_rel <= SENSOR_DEPTH_REL
            obs = observe(view, floor_z, floor_sigma)
            cands = [o for o in self.objects if o.box is not None]
            ids = match([(ob.label, ob.points, ob.centre) for ob in obs], cands,
                        [ob.sighting.truncated for ob in obs])
            by_id = self.by_id()
            seen: set[int] = set()
            for ob, oid in zip(obs, ids, strict=True):
                if oid is None:
                    o = MapObject(self.next_id, {})
                    self.next_id += 1
                    self.objects.append(o)
                    created.add(o.id)
                else:
                    o = by_id[oid]
                now = rank(view.kid)
                said = after_last([s for s in o.sightings if rank(s.kid) <= now], [
                    e for e in stored(o) if rank(e.kid) < now] + events.get(o.id, []))
                if said and said[-1].what == "gone":
                    o.contradicted += 1  # its depth said gone, the detector sees it
                self._add(o, ob, floor_z)
                events.setdefault(o.id, []).append(Verdict("seen", 1.0, view.kid, sensor))
                seen.add(o.id)
            for o in cands:
                if o.id not in seen:
                    verdict = judge(o, view)
                    if verdict is not None:
                        events.setdefault(o.id, []).append(Verdict(*verdict, view.kid, sensor))
        self._merge(created, events, views, floor_z, turned)
        late = self._judge_later(events, by_kid, at, every, recall) if recall else set()
        struck: list[MapObject] = []
        places: list[Struck] = []
        dropped: set[int] = set()
        for o in self.objects:
            # its sightings and verdicts from the views that are views of it (map.md §5
            # "Ignored pixels": a view where it lies mostly in ignored pixels enters no view
            # count, seen, gone or in place), its box as the update leaves it
            hidden = masked_by(o, every) if every is not None \
                else set(o.masked) | masked_by(o, new)
            viewed = [x for x in o.sightings if x.kid not in hidden]
            new_ev = [e for e in events.get(o.id, []) if e.kid not in hidden]
            seen_now = any(e.what == "seen" for e in new_ev)
            o.since = ev = after_last(viewed, [e for e in stored(o) if e.kid not in hidden]
                                      + new_ev)
            log.debug("object %d %s: %s", o.id, o.label,
                      [(e.what, round(e.share, 2), e.kid) for e in ev])
            gone = [e for e in ev if e.what == "gone"]
            place = sum(e.what == "in_place" for e in ev)
            o.misses += sum(e.what == "in_place" and e in new_ev for e in ev)
            # one keyframe alone strikes only with a depth image: monocular depth sees past
            # glass and foliage (a tree behind a window, a window pane) from one view or another
            alone = len(gone) == 1 and gone[0].share >= GONE_ALONE and gone[0].sensor
            sure = o.published or o.named(viewed, scale_sigma_rel, wanted)
            if gone and len(gone) > place and (len(gone) >= 2 or alone):
                if o.id in late or (not o.published and (len(viewed) < 2 or not sure)):
                    # a single or doubtful detection seen gone was never there; what only old
                    # images show, gone in the stored later ones, was never in the map
                    dropped.add(o.id)
                else:
                    o.published = True  # seen twice, then gone: listed once, as struck
                    struck.append(o)
                if o.id in late or o.id not in dropped:
                    assert o.box is not None
                    found = [by_kid.get(e.kid) or (recall(e.kid) if recall else None)
                             for e in gone]
                    saw = [v for v in found if v is not None]
                    c = Clearing(o.box, [v.kid for v in saw], {s.kid: s.cam for s in o.sightings})
                    self.cleared.append(c)
                    places.append(Struck(c.place(centres), saw))
                continue
            if seen_now and o.id not in created:
                o.state, o.moved_from = "confirmed", None  # seen again where it is
            # an object is listed under a name one view is sure of (``MapObject.trust``), from two
            # keyframes, or from one that saw it whole (no fragment at the image's border) within
            # the range its depth is fused to, and scored it so (a label the client asked for
            # needs two views below that), and that no later one contradicts
            if not o.published and seen_now and (len(viewed) >= 2 or (
                    o.misses == 0 and not gone and len(viewed) == 1
                    and not viewed[0].truncated and not viewed[0].beyond
                    and viewed[0].score >= TRUSTED_SCORE)) and sure:
                o.published = True
        self.objects = [o for o in self.objects if o.id not in dropped]
        self._moves(struck, created)
        for o in struck:
            if o.state != "moved":
                o.state = "struck"
        return places

    def _judge_later(self, events: dict[int, list[Verdict]], by_kid: dict[str, View],
                     at: dict[str, int],
                     every: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]] | None,
                     recall: Callable[[str], View | None]) -> set[int]:
        """The verdicts (into ``events``) of the stored keyframes (those of ``every`` that have
        its place in view) on each object this update gave that only re-registered keyframes
        added before them show: they were folded in without it. Returns these objects' ids."""
        out: set[int] = set()
        cams = None if every is None else {kid: Observer(T, K, 0.0, 0.0) for kid, T, K, _ in every}
        for o in self.objects:
            if o.id not in self.created or o.box is None:
                continue
            last = max(at.get(s.kid, len(at)) for s in o.sightings)
            later = [kid for kid, k in at.items() if k > last and kid not in by_kid and (
                cams is None or (kid in cams and cams[kid].sees(o.box.centre[None])))]
            for view in map(recall, later):
                verdict = None if view is None else judge(o, view)
                if view is not None and verdict is not None:
                    out.add(o.id)
                    events[o.id].append(
                        Verdict(*verdict, view.kid, view.depth_rel <= SENSOR_DEPTH_REL))
        return out

    def _add(self, o: MapObject, ob: Observation, floor_z: float | None) -> None:
        # a detection cut by the image border votes for its label with CUT_VOTE of its score:
        # the label of a whole view wins
        cut = CUT_VOTE if ob.sighting.truncated else 1.0
        o.votes[ob.label] = round(o.votes.get(ob.label, 0.0) + ob.score * cut, 4)
        for alt, v in ob.alternatives.items():
            o.others[alt] = round(o.others.get(alt, 0.0) + v * cut, 4)
        o.sightings.append(ob.sighting)
        k = len(o.sightings) - 1
        pts = _thin(ob.points).astype(np.float32)
        o.points = np.concatenate([o.points, pts])
        o.source = np.concatenate([o.source, np.full(len(pts), k, np.int32)])
        self._shape(o, floor_z)  # the next keyframe of the update matches the box as it is now

    def _shape(self, o: MapObject, floor_z: float | None) -> None:
        # only the largest sightings keep their points
        big = sorted(range(len(o.sightings)), key=lambda i: -o.sightings[i].pixels)
        keep = set(big[:SHAPING_SIGHTINGS])
        sel = np.isin(o.source, list(keep))
        o.points, o.source = o.points[sel], o.source[sel]
        self._fit(o, floor_z)

    def _merge(self, created: set[int], events: dict[int, list[Verdict]],
               views: list[View], floor_z: float | None, turned: Turned | None = None
               ) -> None:
        """Join each object this update ``created`` to the lower id it is one thing with
        (``one_thing``; with ``turned``, else ``one_sight``), the strongest pair first: a
        published id never goes. A keyframe that saw either has seen it (``events``); one that
        judged either judges the whole again."""
        order = {v.kid: i for i, v in enumerate(views)}
        known: dict[tuple[int, int, int, int], float] = {}  # by ids and sightings

        def strength(a: MapObject, b: MapObject) -> float:
            key = (a.id, b.id, len(a.sightings), len(b.sightings))
            if key not in known:
                known[key] = one_thing(a, b) or one_place(a, b) or (
                    one_sight(a, b, turned) if turned else 0.0)
            return known[key]

        while True:
            pairs = [(strength(a, b), -a.id, -b.id) for b in self.objects if b.id in created
                     for a in self.objects if a.id < b.id]
            best = max(pairs, default=(0.0, 0, 0))
            if best[0] <= 0.0:
                return
            by_id = self.by_id()
            a, b = by_id[-best[1]], by_id[-best[2]]
            log.debug("object %d %s is %d %s", b.id, b.label, a.id, a.label)
            self._join(a, b, floor_z)
            ev = [*events.get(a.id, []), *events.pop(b.id, [])]
            at = {order[e.kid]: e for e in ev if e.what == "seen"}
            for i in {order[e.kid] for e in ev} - set(at):
                verdict = judge(a, views[i])  # it judged one side of it: now the whole, once
                if verdict is not None:
                    at[i] = Verdict(*verdict, views[i].kid,
                                    views[i].depth_rel <= SENSOR_DEPTH_REL)
            events[a.id] = [at[i] for i in sorted(at)]

    def _join(self, a: MapObject, b: MapObject, floor_z: float | None) -> None:
        """Object ``b`` is ``a``: its sightings, points and votes are ``a``'s, its id goes."""
        a.source = np.concatenate([a.source, b.source + len(a.sightings)]).astype(np.int32)
        a.points = np.concatenate([a.points, b.points])
        a.sightings += b.sightings
        for mine, its in ((a.votes, b.votes), (a.others, b.others)):
            for k, v in its.items():
                mine[k] = round(mine.get(k, 0.0) + v, 4)
        a.contradicted += b.contradicted
        self.objects.remove(b)
        self._shape(a, floor_z)

    def _join_surfaces(self, floor_z: float | None) -> None:
        """Join the pieces of one horizontal surface. A worktop runs out of every view and under
        what stands on it, so its views name and place pieces of it: objects labelled as a
        support surface (``surface_label``, no floor covering) that lie on the same measured
        surface of the cloud (``Surface``, one connected plane) are one. Only an id this update
        gave goes, into the lowest."""
        for sf in self.surfaces:
            on = [o for o in sorted(self.objects, key=lambda o: o.id)
                  if o.box is not None and o.state != "struck" and surface_label(o.label)
                  and o.label not in FLOOR_COVERINGS
                  and abs(o.box.top - sf.height_m) <= SURFACE_MATCH_M
                  and np.mean([sf.contains(p) for p in o.points[::PIECE_STRIDE, :2]])
                  >= SURFACE_ON]
            for o in on[1:]:
                if o.id in self.created:
                    on[0].published |= o.published
                    self._join(on[0], o, floor_z)

    def _moves(self, struck: list[MapObject], created: set[int]) -> None:
        """A new object like one struck in this update (label, size, colour) is that object,
        moved: it takes its id. Not one seen gone too, which is not in the map either; nor one
        seen once beyond its keyframe's fused range, which is not listed: a passing car would go
        on as the next one far down the road."""
        gone = {o.id for o in struck}
        fresh = [o for o in self.objects if o.id in created - gone and o.box is not None
                 and (o.published or not all(s.beyond for s in o.sightings))]
        used: set[int] = set()
        for old in sorted(struck, key=lambda o: o.id):
            if old.box is None:
                continue
            best = None
            for n in fresh:
                if n.id in used or n.box is None or not alike(n.label, old.label):
                    continue
                if float(np.linalg.norm(n.box.centre - old.box.centre)) < MOVE_MIN_M:
                    continue
                a, b = np.sort(n.box.size), np.sort(old.box.size)
                if np.any(np.maximum(a, b) > MOVE_SIZE * np.maximum(np.minimum(a, b), 0.02)):
                    continue
                dc = float(np.linalg.norm(np.subtract(mean_rgb(n), mean_rgb(old))))
                if dc > MOVE_RGB:
                    continue
                if best is None or dc < best[0]:
                    best = (dc, n)
            if best is None:
                continue
            n = best[1]
            used.add(n.id)
            old.moved_from = old.box.centre.round(4).tolist()
            old.state = "moved"
            old.sightings, old.points, old.source = n.sightings, n.points, n.source
            old.box = n.box
            old.votes = {k: old.votes.get(k, 0.0) + v for k, v in n.votes.items()}
            old.others = {k: old.others.get(k, 0.0) + n.others.get(k, 0.0)
                          for k in sorted(set(old.others) | set(n.others))}
            old.misses, old.since = 0, n.since
            self.objects.remove(n)

    def _fit(self, o: MapObject, floor_z: float | None) -> None:
        """The box of the sightings that agree on the centre."""
        idx = sorted(set(o.source.tolist()))
        if not idx:
            return
        C = np.array([o.sightings[i].centre for i in idx])
        med = np.median(C, axis=0)
        dev = np.linalg.norm(C - med, axis=1)
        tol = max(AGREE_MIN_M, AGREE_REL * float(np.median(dev)))
        agree = [i for i, d in zip(idx, dev, strict=True) if d <= tol]
        pts = o.points[np.isin(o.source, agree)]
        o.box = fitted_box(pts, o.label, floor_z)
        if o.label == DOOR_LABEL and not door_leaf(o.box.size):
            # each view may see a thin leaf where their depths put it at several distances, which
            # makes the union thick: a leaf in most of them is the leaf the largest one sees
            seen = [(o.sightings[i].pixels, fitted_box(o.points[o.source == i], o.label, floor_z))
                    for i in agree]
            leaves = [(n, b) for n, b in seen if door_leaf(b.size)]
            if 2 * len(leaves) >= len(seen):
                o.box = max(leaves, key=lambda e: e[0])[1]

    def carve(self, struck: list[Struck], xyz: Array,
              shown: Callable[[list[str], Array], NDArray[np.bool_]] | None = None
              ) -> NDArray[np.bool_]:
        """The cloud points (``xyz``, map frame) to drop: inside a struck object's box (grown by
        ``CARVE_GROW_M``) and seen through by one of its witnesses, but for those that a keyframe
        added after that witness shows there (``shown``: ``AnchoredMap.shown_after``)."""
        drop = np.zeros(len(xyz), bool)
        for s in struck:
            at = np.flatnonzero(seen_through(s.box, s.witnesses, xyz, CARVE_GROW_M))
            kids = [w.kid for w in s.witnesses]
            stays = np.zeros((len(kids), len(at)), bool) if shown is None else shown(kids, xyz[at])
            for w, there in zip(s.witnesses, stays, strict=True):
                drop[at[seen_through(s.box, [w], xyz[at], CARVE_GROW_M) & ~there]] = True
        return drop

    # -- what the cloud says ------------------------------------------------------------------

    def finish(self, xyz: Array, top_z: float | None,
               viewpoints: Array | None = None, floor_z: float | None = None,
               cameras: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]] | None
               = None, observers: list[Observer] | None = None,
               scale_sigma_rel: float = 0.0,
               withheld: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]] | None
               = None) -> None:
        """Surfaces from the fused cloud (the points facing up, seen from ``viewpoints``) with
        their sigmas (``surface_sigmas`` over ``observers``, the confirmed keyframes, and the
        map's ``scale_sigma_rel`` about the map origin), then every listed object's relations,
        on its box as fitted (it rests on its support anew). ``cameras``: the map's
        image-confirmed keyframes, which ``detection_votes`` counts; ``withheld``: those whose
        depth is withheld in places, with these places as their masks."""
        self.cameras, self.withheld = list(cameras or []), list(withheld or [])
        self.surfaces = find_surfaces(xyz, top_z, viewpoints)
        ref = self.floor_z if floor_z is None else floor_z
        for sf in self.surfaces:
            sf.sigma_height_m, sf.sigma_polygon_m = surface_sigmas(
                sf, list(observers or []), scale_sigma_rel, ref)
        self.surface_ids, self.next_surface_id = assign_surface_ids(
            self.surfaces, self.surface_ids, self.next_surface_id)
        self._join_surfaces(ref)
        for o in self.objects:
            if o.label in FLOOR_COVERINGS and o.published and o.box is not None and \
                    not any(s.area_m2 >= ROOM_FLOOR_M2 and abs(o.box.bottom - s.height_m)
                            <= SUPPORT_TOL_M for s in self.surfaces):
                o.published = False  # a rug on a worktop: a false detection
        live = self.live()
        for o in live:
            self._fit(o, self.floor_z if floor_z is None else floor_z)
        for o in self.objects:  # views it lies mostly masked in: no view of it (map.md §5)
            o.masked = masked_by(o, self.cameras)
        for o in live:
            self._relate(o, live)
        for o in live:  # on its box as it rests on its support
            o.masked = masked_by(o, self.cameras)

    def _relate(self, o: MapObject, live: list[MapObject]) -> None:
        assert o.box is not None
        box = o.box
        inside: MapObject | None = None
        least = math.inf
        for p in live:
            if p is o or p.box is None or p.label not in CONTAINERS:
                continue
            vol = float(np.prod(p.box.size))
            if vol > np.prod(box.size) and p.box.contains(box.centre[None], 0.01)[0] \
                    and vol < least:
                inside, least = p, vol
        support: tuple[str, int, float] | None = None
        if inside is not None:
            support = ("object", inside.id, 0.0)
        else:
            # an object whose height no sighting saw (seen from above) may stand on a support
            # as far below its visible top part as SUPPORT_REACH_M
            # (its height seen from the side: a support it rests on is not evidence here)
            reach = SUPPORT_TOL_M if extent_seen(o, support=False)["z"] == "full" \
                else SUPPORT_REACH_M
            best_s = None
            for s in sorted(self.surfaces, key=lambda s: -s.area_m2):
                gap = box.bottom - s.height_m
                if -SUPPORT_TOL_M <= gap <= reach and s.contains(box.centre) and (
                        best_s is None or abs(gap) < abs(best_s[1]) - SUPPORT_SAME_M):
                    best_s = (s, gap)  # the nearest in height, the largest when as near
            best_o = None
            area = float(box.size[0] * box.size[1])
            for p in live:
                if p is o or p.box is None or p.box.top > box.top or \
                        p.label in FLOOR_COVERINGS or \
                        float(p.box.size[0] * p.box.size[1]) < SUPPORT_AREA_RATIO * area:
                    continue
                gap = box.bottom - p.box.top
                if -SUPPORT_TOL_M <= gap <= reach and p.box.footprint_contains(box.centre) and (
                        best_o is None or abs(gap) < abs(best_o[1])):
                    best_o = (p, gap)
            if best_o is not None and (best_s is None or (
                    abs(best_o[1]) + SUPPORT_PREFER_OBJECT_M < abs(best_s[1])
                    and not surface_label(best_o[0].label))):
                support = ("object", best_o[0].id, best_o[1])
            elif best_s is not None:
                support = ("surface", best_s[0].id, best_s[1])
        o.supported_by = None
        if support is not None:
            kind, sid, gap = support
            if gap != 0.0:
                # the box rests on its support (a top-down view sees only its top)
                level = next(s.height_m for s in self.surfaces if s.id == sid) \
                    if kind == "surface" else next(p for p in live if p.id == sid).box.top
                top = max(box.top, level + POINT_VOXEL_M)
                box.centre[2] = (top + level) / 2
                box.size[2] = top - level
            o.supported_by = {"kind": kind, "id": sid}
        o.inside_of = None if inside is None else {"id": inside.id}

    # -- records ---------------------------------------------------------------------------------

    def records(self) -> dict[str, Any]:
        """The ``Objects`` content of the map, without ``region`` (the grid's) and
        ``color`` (the display colour of the id, segmentation's): the service sets them. Every
        listed object and the surfaces, map frame."""
        out = []
        for o in sorted(self.objects, key=lambda o: o.id):
            if not listed(o):
                continue
            out.append({
                "id": o.id, "label": o.label, "detected_as": o.detected_as(),
                "score": round(o.score, 4), "centre_m": o.box.centre.round(4).tolist(),
                "size_m": o.box.size.round(4).tolist(), "yaw_deg": yaw_deg(o.box.yaw_deg),
                "sigma_centre_m": round(sigma_centre(o), 4), "extent_seen": extent_seen(o),
                "mean_rgb": [round(v) for v in mean_rgb(o)],
                "detection_votes": detection_votes(o, self.cameras, self.withheld),
                "state": o.state,
                "moved_from_m": o.moved_from,
                "supported_by": o.supported_by, "inside_of": o.inside_of,
                "seen_from": sorted({(round(s.cam[0], 3), round(s.cam[1], 3))
                                     for s in o.sightings})})
        return {"objects": out, "surfaces": [s.body() for s in self.surfaces]}


# -- per-object summaries ------------------------------------------------------------------------


def listed(o: MapObject) -> bool:
    """Whether the objects read lists an object: published, with a box of at least
    ``MIN_OBJECT_M`` on its longest side (a few pixels of a mask lifted are no object); a door
    only as a leaf (``detect.door_leaf``, map.md §5)."""
    return o.published and o.box is not None and float(np.max(o.box.size)) >= MIN_OBJECT_M \
        and (o.label != DOOR_LABEL or door_leaf(o.box.size))


def in_view(X: Array, T: Array, K: Intrinsics) -> bool:
    """Whether the camera ``T`` (``T_map_cam``) with intrinsics ``K`` has the map point ``X``
    in its view frustum: in front of it and inside its image. Ignored pixels do not narrow the
    frustum: whether the view is one of the object is ``masked_by``'s (map.md §5, a view where
    the object lies mostly in ignored pixels), not where its centre falls."""
    pc = (np.asarray(X, np.float64) - T[:3, 3]) @ T[:3, :3]
    if pc[2] <= VIEW_NEAR_M:
        return False
    u, v = K.fx * pc[0] / pc[2] + K.cx, K.fy * pc[1] / pc[2] + K.cy
    return bool(0.0 <= u < K.width and 0.0 <= v < K.height)


def unignored(dets: list[Detection], ignore: NDArray[np.bool_] | None) -> list[Detection]:
    """The detections of a view (masks on the grid of ``ignore``) without those lying mostly
    on its ignored pixels: more than ``IGNORED_DETECTION_MAX_SHARE`` of the mask (of the box
    without one) inside them (map.md §2 "Ignored pixels"). The rest lose those pixels: their
    masks keep only the pixels outside ``ignore`` (no colour, area, border, pixel ownership or
    sighting evidence from them), and their depth is lifted without them (``observe``:
    ``valid``)."""
    if ignore is None:
        return dets
    out = []
    for d in dets:
        has_mask = d.mask.shape == ignore.shape and bool(d.mask.any())
        area = d.mask if has_mask else _box_mask(d.box, ignore.shape)
        n = int(area.sum())
        if n and float((area & ignore).sum()) / n > IGNORED_DETECTION_MAX_SHARE:
            continue
        out.append(replace(d, mask=d.mask & ~ignore) if has_mask else d)
    return out


def _box_mask(box: tuple[float, float, float, float], shape: tuple[int, ...]
              ) -> NDArray[np.bool_]:
    m = np.zeros(shape[:2], bool)
    x0, y0, x1, y1 = (round(c) for c in box)
    m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return m


def detection_votes(o: MapObject,
                    cameras: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]],
                    withheld: Sequence[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]]
                    = ()) -> list[dict[str, Any]]:
    """``detection_votes`` (map.md §5): per label, the keyframes that detected the object as it
    over the image-confirmed keyframes whose view frustum holds its box centre, detected or not
    (``cameras``; its sightings come from confirmed keyframes only, and every keyframe that
    detected it counts as seeing it), highest share first. One that did not detect it where its
    depth is ``withheld`` is no evidence of absence (map.md §1 "Keyframe depth scale")."""
    masked = masked_by(o, cameras)  # no view of it: neither a vote nor its denominator
    frames: dict[str, set[str]] = {}
    for s in o.sightings:
        if s.kid not in masked:
            frames.setdefault(s.label, set()).add(s.kid)
    seen = set().union(*frames.values()) if frames else set()
    if o.box is not None:
        blind = masked | masked_by(o, list(withheld))
        seen |= {kid for kid, T, K, _ign in cameras
                 if kid not in blind and in_view(o.box.centre, T, K)}
    n = max(len(seen), 1)
    out = [{"label": k, "share": vote_share(len(v), n)} for k, v in frames.items()]
    return sorted(out, key=lambda e: (-e["share"], e["label"]))


def relief(o: MapObject) -> str | None:
    """``"open"``, ``"closed"`` or None (unknown) for the top of an object seen from above (see
    ``RELIEF_MAX_M``): its points inside the footprint against those at its rim."""
    if o.box is None or float(np.max(o.box.size[:2])) > RELIEF_MAX_M or \
            sum(s.ray[2] <= -RELIEF_DOWN for s in o.sightings) < RELIEF_VIEWS:
        return None
    local = (np.asarray(o.points, np.float64) - o.box.centre) @ o.box.R
    half = np.maximum(o.box.size[:2] / 2, 1e-6)
    r = np.hypot(local[:, 0] / half[0], local[:, 1] / half[1])
    inner, rim = local[r < RELIEF_INNER, 2], local[(r >= RELIEF_RIM) & (r <= 1.0), 2]
    if len(inner) < RELIEF_MIN_POINTS or len(rim) < RELIEF_MIN_POINTS:
        return None
    step = max(RELIEF_M, RELIEF_SHARE * float(o.box.size[2]))
    top = float(np.percentile(rim, 90))
    if float(np.median(inner)) < top - step:
        return "open"
    if float(np.median(inner)) > float(np.median(rim)) + step:
        return "closed"
    return None


def mean_rgb(o: MapObject) -> list[float]:
    """The colour of the ``RGB_VIEWS`` sightings that saw the object best (uncut first, then by
    pixels): their pixel-weighted mean."""
    best = sorted(o.sightings, key=lambda s: (s.truncated, -s.pixels))[:RGB_VIEWS]
    if not best:
        return [128.0, 128.0, 128.0]
    w = np.array([s.pixels for s in best], np.float64)
    c = np.array([s.rgb for s in best], np.float64)
    out: list[float] = np.clip((c * w[:, None]).sum(0) / w.sum(), 0, 255).tolist()
    return out


def sigma_centre(o: MapObject) -> float:
    """One sigma of the centre: each sighting's pose sigma and depth noise, over their number;
    while a box axis is seen only in part (each sighting sees another part of it), or where the
    centres seen from one place (within ``MATCH_CENTRE_M``) spread more than that noise (depths
    that disagree: ``one_sight``), also that spread over their number. A masked view (``MapObject.masked``, map.md §5
    "Ignored pixels") is no view of it and counts in neither; an object whose every sighting is
    masked keeps them all (no view would claim a sigma of 0)."""
    s = [x for x in o.sightings if x.kid not in o.masked] or o.sightings
    if not s:
        return 0.0
    noise = float(np.sqrt(np.mean([x.sigma_pos_m ** 2 + (x.depth_rel * x.distance) ** 2
                                   for x in s]) / len(s)))
    spread = 0.0
    if len(s) >= 2:
        C = np.array([x.centre for x in s])
        spread = float(np.sqrt(np.sum((C - C.mean(0)) ** 2) / (len(s) - 1) / len(s)))
        cams = np.array([x.cam for x in s])
        one_place = np.linalg.norm(cams - cams.mean(0), axis=1).max() <= MATCH_CENTRE_M
        if "partial" not in extent_seen(o).values() and not (one_place and spread > noise):
            spread = 0.0
    return max(MIN_SIGMA_M, math.hypot(spread, noise))


def vote_share(count: float, n: float) -> float:
    """A ``detection_votes`` share, ``count`` votes over ``n`` frames, in 0–1 and rounded down
    to 4 decimals: a record's shares, which sum to at most 1, still do once rounded, and so do
    the ``label_scores`` taken from them (map.md §5)."""
    return min(max(math.floor(count / n * 1e4 + 1e-9) / 1e4, 0.0), 1.0)


def masked_by(o: MapObject,
              cameras: list[tuple[str, Array, Intrinsics, NDArray[np.bool_] | None]]
              ) -> set[str]:
    """The keyframes of ``cameras`` whose view is no view of the object (map.md §5 "Ignored
    pixels", ``core.images.masked_view``): its box projected there lies mostly on their ignored
    pixels. Empty without a box."""
    if o.box is None:
        return set()
    h = o.box.size / 2
    local = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1])
                      for z in (-h[2], h[2])])
    corners = local @ o.box.R.T + o.box.centre
    return {kid for kid, T, K, ign in cameras
            if masked_view((corners - T[:3, 3]) @ T[:3, :3], K, ign)}


def extent_seen(o: MapObject, support: bool = True) -> dict[str, str]:
    """``full`` or ``partial`` per box axis (see the module docstring), from its sightings in
    the views that are views of it (not ``MapObject.masked``; ``extent_from``), with the support
    it rests on (``supported_by``) bounding its bottom unless ``support`` is false."""
    if o.box is None:
        return {"x": "partial", "y": "partial", "z": "partial"}
    return extent_from(o.box.R, [(s.ray, s.cut) for s in o.sightings if s.kid not in o.masked],
                       support and o.supported_by is not None)


def extent_from(R: Array, views: list[tuple[Any, Any]], supported: bool = False
                ) -> dict[str, str]:
    """``extent_seen`` of a box (axes ``R``, columns x, y, z) from the views that bound it
    (map.md §5): each its unit ray from the camera to the box (map frame) and which image borders
    (left, right, top, bottom) cut its mask. An axis x or y is ``full`` when an uncut view sees it
    across (|cos| to the ray at most ``ACROSS_COS``) or views from both of its ends see it
    (``ENDS_COS``); ``z`` when a view whose mask neither the top nor the bottom border cuts sees
    it from the side (|ray z| at most ``ACROSS_COS``; a view the left or right border cuts still
    sees the top and the bottom; a view from above sees the top alone), or when ``supported`` (a
    support plane measured under its footprint, from any views, bounds the bottom) and a view
    that no border cuts sees its top from above (ray z below -``TOP_VIEW_COS``, map.md §5, P21)."""
    out = {"x": "partial", "y": "partial", "z": "partial"}
    whole = [np.asarray(r, np.float64) for r, cut in views if not any(cut)]
    rays = [np.asarray(r, np.float64) for r, _ in views]
    for k, name in ((0, "x"), (1, "y")):
        a = R[:, k]
        dots = [float(np.dot(r, a)) for r in rays]
        across = any(abs(float(np.dot(r, a))) <= ACROSS_COS for r in whole)
        ends = any(d > ENDS_COS for d in dots) and any(d < -ENDS_COS for d in dots)
        if across or ends:
            out[name] = "full"
    if any(not cut[2] and not cut[3] and abs(float(np.asarray(r)[2])) <= ACROSS_COS
           for r, cut in views):
        out["z"] = "full"
    if supported and any(float(np.asarray(r)[2]) < -TOP_VIEW_COS for r in whole):
        out["z"] = "full"
    return out


# -- an update's objects (map.md §5), orchestrated for the prior-first engine ---------------------

# the closer look at a keyframe looking down at its support (image, raised areas, detections,
# grid): its detections, more and with their other labels
Closer = Callable[[Path, list[Region], list[Detection], tuple[int, int]], list[Detection]]


def _on_grid(a: NDArray[Any], shape: tuple[int, int], interp: int) -> NDArray[Any]:
    if a.shape[:2] == shape:
        return a
    return cv2.resize(a, (shape[1], shape[0]), interpolation=interp)


def regrid(dets: list[Detection], shape: tuple[int, int]) -> list[Detection]:
    """Detections with their masks and boxes on a depth grid of ``shape`` (rows, columns): a
    keyframe's, or an analysed frame's (``mapping.analysis``)."""
    out = []
    for d in dets:
        m = _on_grid(d.mask.astype(np.uint8), shape, cv2.INTER_NEAREST) > 0
        sx, sy = shape[1] / d.mask.shape[1], shape[0] / d.mask.shape[0]
        b = d.box
        out.append(Detection(d.label, d.score, d.source, m,
                             (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)))
    return out


def fuse_objects(am: AnchoredMap,
                 frames: list[tuple[Placement, NDArray[np.bool_] | None, Path | None,
                                    Future[list[Detection]]]],
                 closer: Closer,
                 again: list[tuple[Keyframe, Future[list[Detection]]]] | None = None,
                 turned: Turned | None = None, asked: Sequence[str] = ()
                 ) -> tuple[ObjectMap, int]:
    """The objects of the new image-confirmed keyframes (``frames``: each placement, its ignore
    mask, its image and its detections) and of the stored keyframes this update re-registered
    (``again``, their stored image's detections), fused into the map's in the order of addition: struck objects carved from the cloud, then
    the surfaces, the relations and each object's votes over the confirmed keyframes that see
    it. A frame kept at its prior gives no object (map.md §2), but for the too-close exception
    (``Keyframe.detects``: kept only for too_close, with a metric prior; api.md §4), whose
    detections count at its prior pose (on its depth image, else its monocular depth) and which
    counts as confirmed in the votes.
    ``closer`` looks closer at a keyframe looking down at its support
    (``segmentation.api.raised_regions``; the backend's ``look_closer``); ``turned``: ``ObjectMap.update``'s;
    ``asked``: the client's labels. Returns the objects and how many are listed."""
    from oh_my_slam.mapping.anchored import fusion_range_m

    om = ObjectMap.load(am.root)
    by_id = {k.id: k for k in am.keyframes}
    todo: list[tuple[Keyframe, NDArray[np.float32], NDArray[np.bool_] | None, Path | None,
                     Future[list[Detection]]]] = []
    for pl, own_ignore, path, fut in frames:
        kf = by_id.get(pl.keyframe or "")
        if kf is None or not kf.detects() or kf.grid is None or kf.K_grid is None:
            continue
        grid = am.content_grid(kf)  # its content's depth (its own scale)
        assert grid is not None
        todo.append((kf, grid, own_ignore, path, fut))
    # a re-registered keyframe has its stored image (``AnchoredMap.reregister`` set ``rgb``)
    todo += [(kf, ref.depth, None, am.image_path(kf.id), fut) for kf, fut in again or []
             for ref in [am._grid(kf, content=True)] if ref is not None]
    views = []
    for kf, grid, own_ignore, path, fut in todo:
        if am.stop():  # cancelled: nothing of it is committed
            return om, 0
        assert kf.rgb is not None and kf.K_grid is not None
        shape = grid.shape
        dets = regrid(fut.result(), shape)
        # the union of its camera's and its own mask (map.md §2 "Ignored pixels"), kept with
        # the keyframe: a re-registered stored keyframe's too
        ignore = on_grid(own_ignore if own_ignore is not None else am.ignore_of(kf.id), shape)
        # what lies mostly where its depth is withheld is no sighting either: the rest of it is
        # an edge, at the wrong distance (map.md §1 "Keyframe depth scale")
        withheld = kf.withheld((shape[0], shape[1]))
        dets = unignored(unignored(dets, ignore), withheld)
        rel = SENSOR_DEPTH_REL if kf.depth_kind == "sensor" else MONO_DEPTH_REL
        regions = raised_regions(grid, kf.K_grid, kf.T, rel, None if ignore is None else ~ignore)
        if regions:  # a view looking down at its support
            assert path is not None  # a frame kept has its image
            dets = unignored(unignored(closer(path, regions, dets, (shape[1], shape[0])),
                                       ignore), withheld)
        views.append(View(kf.id, kf.T, kf.sigma_pos_m, kf.K_grid, grid,
                          _on_grid(kf.rgb, shape, cv2.INTER_AREA), dets, ignore,
                          kf.content_rel, withheld,
                          fusion_range_m(grid) if kf.multi_view else JUDGE_MAX_DEPTH_M))
    if am.stop():
        return om, 0
    # the map's one floor estimate (map.md §5): the objects' and, through the state's
    # record, the grid's (``run_anchored``: ``om.floor_z``, ``om.floor_sigma``)
    floor, floor_sigma = am.floor()
    cameras = [(k.id, k.T, k.K, am.ignore_of(k.id)) for k in am.keyframes if k.detects()]
    struck = om.update(views, floor, floor_sigma, cameras=cameras, turned=turned,
                       scale_sigma_rel=am.scale_summary()[1], asked=asked,
                       order=am._addition(), recall=am.witness)
    if struck:
        am.cloud.drop(om.carve(struck, am.cloud.points(), am.shown_after()))
    confirmed = am.confirmed()
    top = max((float(k.centre[2]) for k in confirmed), default=None)
    om.finish(am.cloud.points(), top,
              np.array([k.centre for k in confirmed]).reshape(-1, 3), floor, cameras,
              [Observer(k.T, k.K, k.sigma_pos_m,
                        k.content_rel)
               for k in confirmed], am.scale_summary()[1],
              [(k.id, k.T, k.K_grid, k.withheld((k.K_grid.height, k.K_grid.width)))
               for k in am.keyframes if k.content_out is not None and k.K_grid is not None])
    return om, len(om.live())  # a struck one is no longer in the map (map.md §5)
