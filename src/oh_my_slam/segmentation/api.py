"""Segmentation API: detections → exclusive masks → 3D points → upright OBBs → ids and colours.

``detect_on_grid`` gives the detections of an image on a depth grid (a map's keyframe, a frame to
analyse) and ``look_closer`` looks again at the raised areas they leave uncovered;
``lift_on_grid`` lifts them to 3-D, ``trim_support`` takes off the support their masks bled onto,
``fit_obb`` fits the boxes. Other
packages use segmentation through this module, never its internals (import-linter contract).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from oh_my_slam.client.client import InferenceClient
from oh_my_slam.core.geometry import depth_edge_mask, fit_plane, ransac_plane, unproject_pixels
from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.segmentation.colors import color_for_id as color_for_id
from oh_my_slam.segmentation.detect import (
    DEFAULT_MIN_SCORE,
    PASS_IOU,
    claim_order,
    dedupe,
    detect,
    detect_regions,
    label_scores,
    mask_iou,
    resample_mask,
)
from oh_my_slam.segmentation.detect import Detection as Detection
from oh_my_slam.segmentation.detect import normalize_label as normalize_label
from oh_my_slam.segmentation.detect import request_floor as request_floor
from oh_my_slam.segmentation.lift import (
    MIN_POINTS,
    SUPPORT_MAX_SHARE,
    Lifted,
    lift_mask,
    support_fringe,
)
from oh_my_slam.segmentation.obb import fit_obb as fit_obb
from oh_my_slam.segmentation.regions import RAISE_MIN_M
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


# The floor named as an object. An open-vocabulary detector names bare floor after things it saw
# elsewhere. Only the depth tells such a detection from a body on the floor, never its label: more
# than FLOOR_SHARE of its lifted points lie within the map's floor band
# (``core.constants.floor_band_m``), and next to nothing of its mask rises from the floor. The floor
# is looked for among the pixels within the band around the mask (within FLOOR_RING_PX of it), many
# of which may be a container's walls or another thing: the plane with the most of them on it, to half
# of ``regions.RAISE_MIN_M``. What lies within ``regions.RAISE_MIN_M`` of it is the floor: the plane
# is fitted again to that, twice, and how far that lies off it is the depth's noise. What is above
# FLOOR_NOISE times the noise, and above ``regions.RAISE_MIN_M``, rises; for both, each pixel is the
# mean over 3 x 3 pixels of the same side: the mask's, or those around it within the band. A body's
# own flat part may be at the floor's level (the bottom of a tray), so BODY_SHARE of the mask is
# enough, its depth edges included, which lifting drops. README "The floor named as an object" has
# the measures.
FLOOR_SHARE = 1.0 - SUPPORT_MAX_SHARE
FLOOR_RING_PX = 40
FLOOR_MIN_UP = 0.7  # z of the normal of a plane that can be a floor: steeper is a wall's foot
FLOOR_NOISE = 5.0
BODY_SHARE = 0.08


def on_the_floor(inst: LiftedInstance, depth: NDArray[Any], K: Intrinsics, valid: NDArray[Any],
                 T_parent_cam: Pose, floor_z: float, band: float) -> bool:
    """Whether a lifted detection is the floor itself (see ``FLOOR_SHARE``), at ``floor_z`` give or
    take ``band`` in the parent frame, which is gravity-aligned (z up); also when the view shows
    no floor around it to tell it from, or more of a steep plane there than of the floor."""
    if np.mean(np.abs(inst.lifted.points[:, 2] - floor_z) <= band) <= FLOOR_SHARE:
        return False
    near = ndimage.binary_dilation(inst.mask, iterations=FLOOR_RING_PX) & valid
    v, u = np.nonzero(near)
    points = T_parent_cam.apply(unproject_pixels(u, v, depth[v, u], K.K()))
    floor = near & ~inst.mask
    floor[v, u] &= np.abs(points[:, 2] - floor_z) <= band
    around = points[floor[v, u]]
    plane = ransac_plane(around, RAISE_MIN_M / 2) if len(around) >= MIN_POINTS else None
    if plane is None:
        return True
    normal, offset, _ = plane
    for _ in range(2):
        flat = np.abs(around @ normal + offset) <= RAISE_MIN_M
        normal, offset = fit_plane(around[flat])
    if abs(normal[2]) < FLOOR_MIN_UP:
        return True
    rise = np.zeros(depth.shape)
    rise[v, u] = (points @ normal + offset) * np.sign(normal[2])

    def evened(of: NDArray[Any]) -> NDArray[Any]:
        """The rise of these pixels, each the mean with those of them beside it."""
        total, share = (ndimage.uniform_filter(x, 3) for x in (rise * of, of.astype(float)))
        return np.asarray(total[of] / share[of])

    noise = 1.4826 * float(np.median(np.abs(evened(floor)[flat])))
    rises = evened(inst.mask & valid) > max(RAISE_MIN_M, FLOOR_NOISE * noise)
    return bool(np.mean(rises) <= BODY_SHARE)


def lift_on_grid(dets: list[Detection], depth: NDArray[Any], K: Intrinsics,
                 T_parent_cam: Pose, valid: NDArray[Any] | None = None) -> list[LiftedInstance]:
    """Exclusive masks of ``dets`` (on ``depth``'s grid, intrinsics ``K``) lifted into the parent
    frame: a map's keyframe (``mapping.map_objects``) or a frame to analyse."""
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
                   defaults: bool = True, scored: Sequence[str] = ()) -> list[Detection]:
    """Detections of an image with masks and boxes on ``grid`` (width, height): a keyframe's
    depth grid, whatever its size (the detector's input does not depend on it). Without
    ``defaults`` the detector is shown ``labels`` alone (``detect.own_prompts``: frame analysis
    with ``labels_only``), and each detection comes with its scores under those ``scored``."""
    dets = detect(image_path, min_score=min_score, floor=min_score, max_side=max(grid),
                  client=client, labels=labels, defaults=defaults, scored=scored)
    out = []
    for d in dets:
        h, w = d.mask.shape
        if (w, h) == grid:
            out.append(d)
            continue
        sx, sy = grid[0] / w, grid[1] / h
        b = d.box
        out.append(replace(d, mask=resample_mask(d.mask, grid),
                           box=(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)))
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
    return dedupe(out)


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
