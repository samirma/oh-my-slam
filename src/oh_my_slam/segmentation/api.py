"""Segmentation API: detections → exclusive masks → 3D points → upright OBBs → ids and colours.

``detect_on_grid`` gives the detections of an image on a depth grid (a map's keyframe, a frame to
analyse) and ``look_closer`` looks again at the raised areas they leave uncovered;
``lift_on_grid`` lifts them to 3-D, ``trim_support`` takes off the support their masks bled onto,
``fit_object_obb`` fits the boxes. Other
packages use segmentation through this module, never its internals (import-linter contract).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from oh_my_slam.client.client import InferenceClient
from oh_my_slam.core.geometry import depth_edge_mask
from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.segmentation.colors import UNSEGMENTED as UNSEGMENTED
from oh_my_slam.segmentation.colors import color_for_id as color_for_id
from oh_my_slam.segmentation.detect import (
    DEFAULT_MIN_SCORE,
    GROUND_MIN_VISIBLE,
    PASS_IOU,
    claim_order,
    dedupe,
    detect,
    detect_regions,
    grounding,
    label_scores,
    mask_iou,
    order,
)
from oh_my_slam.segmentation.detect import DOOR_LABEL as DOOR_LABEL
from oh_my_slam.segmentation.detect import PASSAGE_LABELS as PASSAGE_LABELS
from oh_my_slam.segmentation.detect import Detection as Detection
from oh_my_slam.segmentation.detect import compatible as compatible
from oh_my_slam.segmentation.detect import door_leaf as door_leaf
from oh_my_slam.segmentation.detect import label_fit as label_fit
from oh_my_slam.segmentation.detect import normalize_label as normalize_label
from oh_my_slam.segmentation.detect import prompt_of as prompt_of
from oh_my_slam.segmentation.detect import request_floor as request_floor
from oh_my_slam.segmentation.detect import size_fit as size_fit
from oh_my_slam.segmentation.detect import surface_label as surface_label
from oh_my_slam.segmentation.lift import (
    MIN_POINTS,
    SUPPORT_MAX_SHARE,
    Lifted,
    lift_mask,
    support_fringe,
)
from oh_my_slam.segmentation.obb import OBB as OBB
from oh_my_slam.segmentation.obb import fit_obb
from oh_my_slam.segmentation.regions import Region as Region
from oh_my_slam.segmentation.regions import raised_regions as raised_regions


@dataclass
class LiftedInstance:
    detection: Detection
    mask: NDArray[np.bool_]  # exclusive mask on the grid
    lifted: Lifted


def pixel_owners(dets: list[Detection], shape: tuple[int, int]) -> NDArray[np.int32]:
    """Index of the detection owning each pixel (-1: none), claimed in ``claim_order``: among the
    trusted detections (the default threshold and above) the smallest mask covering a pixel wins,
    so nested objects keep their pixels; lower-scoring detections only get the pixels left over.
    The result depends on the detections alone, never on the ``min_score`` applied later."""
    owner = np.full(shape, -1, np.int32)
    for i in sorted(range(len(dets)), key=lambda k: claim_order(dets[k])):
        mask = dets[i].mask
        rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        if len(rows) == 0:
            continue
        box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))  # a view of owner
        sub = owner[box]
        sub[mask[box] & (sub < 0)] = i
    return owner


def trim_support(inst: LiftedInstance, depth: NDArray[Any], K: Intrinsics, valid: NDArray[Any],
                 T_parent_cam: Pose) -> LiftedInstance:
    """``inst`` without the support its mask bled onto (``lift.support_fringe``: a strip of the
    windowsill in front of a window, the floor in front of a chair), from its mask and its lifted
    points; ``inst`` itself when there is none. The parent frame is gravity-aligned (z up), as the
    instance's points are."""
    drop = support_fringe(inst.mask, depth, K, valid, T_parent_cam, inst.lifted.pixels)
    if not drop.any():
        return inst
    keep = ~drop.reshape(-1)[inst.lifted.pixels]
    mask = inst.mask & ~drop
    lifted = Lifted(inst.lifted.points[keep], inst.lifted.pixels[keep], inst.lifted.through)
    return LiftedInstance(inst.detection, mask, lifted)


# The floor named as an object. An open-vocabulary detector names bare floor at the bottom of a
# low camera's views after the furniture it saw elsewhere: "bed" at 0.50-0.79 on the floor strip
# of 20 of 45 frames of a robot's rendered room, a camera 0.44 m above the floor, in frames that
# show no bed at all. A detection is the floor, not the object it names, when its class stands on
# the floor (``detect.grounding``: a body rises from it — a bed, a table, a chair, a cabinet) and
# more than FLOOR_SHARE of its lifted points lie within the floor's own thickness
# (``reconstruction.gravity.floor_band``: the floor's spread about its level, measured from the
# floor's points); nothing more of a body is left than the share a support fringe may take of an
# object (``lift.SUPPORT_MAX_SHARE``). The floor strips of that room: 100 % of their points; the
# room's real detections at most 12 %. A floor covering (a rug, a mat) or what may lie flat on
# the floor (a towel, a book) is no floor-standing class and is kept. On a map the band is the
# version's floor band (map.md §5: ``core.constants.floor_band_m``, at least 6 cm): a
# floor-standing object must rise above it. The rule judges only what stands on the floor
# estimate: an object on another support, a worktop above or a lower floor more than the band
# below, keeps its detection whatever its height, and no support surface becomes an object.
FLOOR_SHARE = 1.0 - SUPPORT_MAX_SHARE


def on_the_floor(inst: LiftedInstance, up: NDArray[Any], floor_level: float, band: float
                 ) -> bool:
    """Whether a lifted detection is the floor itself (see ``FLOOR_SHARE``): its points (in a
    frame whose unit up is ``up``) lie within ``band`` of the floor at ``floor_level`` (along
    ``up``)."""
    pts = np.asarray(inst.lifted.points, np.float64)
    if grounding(inst.detection.label)[0] <= 0 or not len(pts):
        return False
    h = pts @ np.asarray(up, np.float64) - floor_level
    return bool(np.mean(np.abs(h) <= band) > FLOOR_SHARE)


def fit_object_obb(points: NDArray[Any], label: str, up: NDArray[Any],
                   floor_level: float | None = None, support_level: float | None = None) -> OBB:
    """Upright OBB of an object's points; floor-standing classes are grounded on the floor at
    ``floor_level`` (the floor's coordinate along ``up``) when their visible bottom floats just
    above it and the visible part is not a sliver of the grounded box (``detect.grounding``).
    ``support_level``: the surface beneath an object whose lower part nothing saw (the mapper
    decides it from its keyframes); the box rests on it unless its visible part is a sliver of
    the box that would (``detect.GROUND_MIN_VISIBLE``, any class)."""
    return fit_obb(points, up, floor_level, *grounding(label), support_level, GROUND_MIN_VISIBLE)


def lift_on_grid(dets: list[Detection], depth: NDArray[Any], K: Intrinsics,
                 T_parent_cam: Pose, valid: NDArray[Any] | None = None) -> list[LiftedInstance]:
    """Exclusive masks of ``dets`` (on ``depth``'s grid, intrinsics ``K``) lifted into the parent
    frame: a map's keyframe (``mapping.anchored_objects``) or a frame to analyse."""
    d = np.asarray(depth, np.float32)
    v = (np.isfinite(d) & (d > 0)) if valid is None else np.asarray(valid, bool)
    edges = depth_edge_mask(np.where(v, d, 0.0))
    owner = pixel_owners(dets, d.shape)
    out = []
    for i, det in enumerate(dets):
        m = owner == i
        if not m.any():
            continue
        lifted = lift_mask(m, d, K, v, T_parent_cam, edges=edges)
        if len(lifted.points) >= MIN_POINTS:
            out.append(LiftedInstance(det, m, lifted))
    return out


def detect_on_grid(image_path: Path, grid: tuple[int, int], client: InferenceClient | None = None,
                   min_score: float = DEFAULT_MIN_SCORE, labels: Sequence[str] = (),
                   defaults: bool = True) -> list[Detection]:
    """Detections of an image with masks and boxes on ``grid`` (width, height): a keyframe's
    depth grid, whatever its size (the detector's input does not depend on it). Without
    ``defaults`` the detector is shown ``labels`` alone (``detect.own_prompts``: frame analysis
    with ``labels_only``)."""
    from oh_my_slam.segmentation.detect import resample_mask

    dets = detect(image_path, min_score=min_score, floor=min_score, max_side=max(grid),
                  client=client, labels=labels, defaults=defaults)
    out = []
    for d in dets:
        h, w = d.mask.shape
        if (w, h) == grid:
            out.append(d)
            continue
        sx, sy = grid[0] / w, grid[1] / h
        b = d.box
        out.append(Detection(d.label, d.score, d.source, resample_mask(d.mask, grid),
                             (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)))
    return out


# Geometry-first candidates (``segmentation.regions``): a raised area of a view looking down at
# its support that the frame's detections leave uncovered (less than REGION_COVERED of it) is
# looked at closer (``detect.detect_regions``); a detection of that crop is kept when
# REGION_ON_SHARE of its mask lies on the raised area (grown by REGION_GROW_PX: a rim's outer
# edge), so the texture of the support itself is never named, and when it is no detection the
# frame already has (``detect.PASS_IOU``).
REGION_COVERED = 0.5
REGION_ON_SHARE = 0.6
REGION_GROW_PX = 3


def uncovered_regions(regions: list[Region], dets: list[Detection]) -> list[Region]:
    """The candidates the frame's detections cover less than ``REGION_COVERED`` of."""
    if not dets:
        return list(regions)
    covered = np.logical_or.reduce([d.mask for d in dets])
    return [r for r in regions if float(covered[r.mask].mean()) < REGION_COVERED]


def label_regions(regions: list[Region], looks: list[list[Detection]], dets: list[Detection]
                  ) -> list[Detection]:
    """The detections of the closer looks (``looks[i]``: the crop around ``regions[i]``) that lie
    on their raised area and that the frame's ``dets`` do not have yet, ``priority`` order."""
    out: list[Detection] = []
    for r, found in zip(regions, looks, strict=True):
        on = ndimage.binary_dilation(r.mask, iterations=REGION_GROW_PX)
        for d in found:
            if float(on[d.mask].mean()) < REGION_ON_SHARE:
                continue
            if any(mask_iou(d.mask, e.mask) > PASS_IOU for e in dets):
                continue
            out.append(d)
    return order(dedupe(out))



def look_closer(image_path: Path, regions: list[Region], dets: list[Detection],
                grid: tuple[int, int], client: InferenceClient,
                min_score: float = DEFAULT_MIN_SCORE, labels: Sequence[str] = ()
                ) -> list[Detection]:
    """The detections ``dets`` (masks on ``grid``) of a view looking down at its support (its
    raised areas ``regions``), looked at closer: the areas they leave uncovered labelled from a
    crop around each (``detect.detect_regions``, ``label_regions``, from ``min_score``), then the
    other labels the detector scores every detection as (``detect.label_scores``)."""
    todo = uncovered_regions(regions, dets)
    if todo:
        dets = dets + label_regions(
            todo, detect_regions(image_path, [r.box for r in todo], grid, client, min_score,
                                 labels), dets)
    return label_scores(image_path, dets, grid, client, labels)
