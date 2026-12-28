"""A dry run of an update (O10, api.md §4): ``POST /api/maps/{name}/updates?dry_run=1``.

It runs synchronously and writes nothing (no camera, state, job or mapper file):

* the per-frame checks of an update (``Updater._check``), with the monocular median depth of its
  suspicious frames (``too_close``);
* per kept frame, its link to the map: the job's own registration (``AnchoredMap.update``: the
  match graph, the distance limit, pose duplicates and the height gate) on a clone of the current
  state's mapper map, its monocular depth asked only when a frame needs it, so the predicted
  statuses are the update's (map.md §2); the clone is discarded. ``map_inliers`` are its inliers.
  Frames that the update would give MapAnything or the external engine in its place
  (``prior_first.multiview_none``) are predicted by the same geometric registration;
* its links to its neighbours in the request (the previous and the next frame): the inliers of a
  fundamental matrix (RANSAC) on their ratio-test SIFT matches;
* the predicted status (``registered`` or ``rejected``) and reason, with ``too_close`` its
  distances and with ``duplicate`` the frame it duplicates, the predicted quality report with its
  gate (``accept_if``), the predicted scale and the predicted durations from the measured
  per-frame timings.

Its inference requests (monocular depth, gravity) are sent as interactive
(``Backend.interactive``): the inference server serves them before a job's fusion requests
(inference.md, single worker)."""

from __future__ import annotations

import copy
import functools
import shutil
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from oh_my_slam.mapping import checks, standpoint
from oh_my_slam.mapping.anchored import (
    TOO_CLOSE_M,
    AnchoredMap,
    Features,
    Placement,
    features,
    match,
)
from oh_my_slam.segmentation.detect import vocabulary
from oh_my_slam.service.prior_first import (
    _canonical,
    _frame_in,
    _has_depth,
    frame_class,
    multiview_none,
    reason_fields,
    report,
    without_ignored,
)
from oh_my_slam.service.store import clone_tree

if TYPE_CHECKING:
    from pathlib import Path

    from oh_my_slam.service.store import State
    from oh_my_slam.service.update import Updater, UpdateWork, _Frame

NEIGHBOUR_PX = 3.0  # the fundamental matrix's RANSAC threshold
DRY_THREADS = 6


def link(a: Features, b: Features) -> int:
    """Geometrically verified matches between two frames' features."""
    ia, ib = match(a.desc, b.desc)
    if len(ia) < 8:
        return 0
    _, mask = cv2.findFundamentalMat(a.kps[ia].astype(np.float64), b.kps[ib].astype(np.float64),
                                     cv2.FM_RANSAC, NEIGHBOUR_PX, 0.999)
    return 0 if mask is None else int(mask.sum())


def dry_run(up: Updater, w: UpdateWork, base: State | None) -> dict[str, Any]:
    """The ``DryRun`` body of an update request on the map's state ``base``, which its caller
    holds (None: a new map)."""
    from oh_my_slam.service.update import map_labels

    prev = None if base is None else base.record
    up = copy.copy(up)
    up.backend = up.backend.interactive()  # served ahead of fusion (inference.md)
    workdir = up.store.work / f"dry-{uuid.uuid4().hex}"
    indir = workdir / "in"
    indir.mkdir(parents=True, exist_ok=True)
    try:
        if base is not None:
            clone_tree(base.mapper, workdir / "mapper")
        frames, masks = up._frames(w, base)
        up._check(frames, masks, prev, indir)
        with ThreadPoolExecutor(DRY_THREADS) as pool:
            got = list(pool.map(lambda fr: None if fr.rgb is None else features(fr.rgb, fr.ignore),
                                frames))
            feats: dict[int, Features] = {fr.work.index: g for fr, g in zip(frames, got,
                                                                           strict=True)
                                          if g is not None}
            links = list(pool.map(lambda k: _neighbours(k, frames, feats), range(len(frames))))
        am, placed, pairs = _engine(up, frames, prev, workdir)
        pls = [placed.get(fr.work.index) or Placement(
            fr.work.name, "rejected", fr.reason, scene_m=fr.scene_m,
            duplicate_of=fr.duplicate_of) for fr in frames]
        rows = [_row(fr, links[k], pl, prev is None)
                for k, (fr, pl) in enumerate(zip(frames, pls, strict=True))]
        _mark_uncertain(frames, rows, prev is None)
        registered = [pl for pl in pls if pl.status != "rejected"]
        # stored frames do not move
        quality = report(am, registered, len(frames),
                         None if prev is None else [(0.0, 0.0)] * len(prev["frames"]),
                         standpoint.rotation_check(am, list(placed.values()), pairs),
                         standpoint.depth_consistency(am, list(placed.values())),
                         am.floor_ratios(), w.accept_if)
        source, sigma = am.scale_summary()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    reached = [fr for fr in frames if fr.reason is None]
    late = sum(not _has_depth(fr) for fr in reached) if multiview_none() else 0
    reg, fus = up.timings.predict_phases(
        len(frames), len(reached) - late, late, len(registered),
        dict(Counter(frame_class(fr) for fr, pl in zip(frames, pls, strict=True)
                     if pl.status != "rejected")),
        0 if prev is None else len(prev["frames"]))
    return {"map": w.map, "updated_at": None if base is None else base.updated_at,
            "frames": rows, "quality": quality,
            "scale_source": source, "scale_sigma_rel": round(sigma, 5),
            "predicted_s": {"registration": round(reg, 3), "fusion": round(fus, 3)},
            # the vocabulary detection would use (map.md §5): the defaults and the map's with
            # the request's labels
            "labels": vocabulary(map_labels(prev, w.labels))}


def _mark_uncertain(frames: list[_Frame], rows: list[dict[str, Any]], new_map: bool) -> None:
    """``prediction_uncertain`` on the frames the job may place with the multi-view engine
    (map.md §2 steps 6, 7), whose prediction can differ: the monocular ones but those offered as
    a new map's origin; with depth images, those the geometric engine leaves unplaced, which
    without the monocular ones (the job registers them later) may be any of them."""
    if not multiview_none():
        return
    free = [(fr, r) for fr, r in zip(frames, rows, strict=True) if fr.reason is None]
    if new_map:
        origins = _origins(free)
        free = [(fr, r) for fr, r in free if all(fr is not x for x in origins)]
    late = any(not _has_depth(fr) for fr, _ in free)
    for _, row in free:
        if late or row["predicted_reason"] == "no_overlap":
            row["prediction_uncertain"] = True


def _origins(kept: list[tuple[_Frame, dict[str, Any]]]) -> list[_Frame]:
    """The frames the job offers as a new map's origin (``prior_first.run_anchored``), never the
    multi-view engine's: the first in canonical order, then, while the one before is too close
    to be it, those with depth and the monocular ones."""
    todo = sorted(kept, key=lambda x: _canonical(x[0]))
    out = []
    for fr, row in [*todo[:1], *sorted(todo[1:], key=lambda x: not _has_depth(x[0]))]:
        out.append(fr)
        if not row["too_close"]:
            break
    return out


def _engine(up: Updater, frames: list[_Frame], prev: dict[str, Any] | None, workdir: Path
            ) -> tuple[AnchoredMap, dict[int, Placement], standpoint.Pairs]:
    """The job's registration on the clone (``AnchoredMap.update``, every frame the checks
    keep, in the geometric engine): the map as the job would leave it (discarded), each frame's
    placement by request index, and the update's two-view fits (the rotation hard limit)."""
    root = workdir / "mapper"
    am = AnchoredMap.load(root) if prev is not None else AnchoredMap(workdir / "new-map")
    am.root.mkdir(parents=True, exist_ok=True)
    pairs = standpoint.Pairs(dict(am.pair_cache))  # the map's stored pairs, never written
    am.standpoint = functools.partial(standpoint.join_standpoint, am, pairs)
    am.rotation_plan = functools.partial(standpoint.rotation_plan, am, pairs)
    todo = [fr for fr in frames if fr.reason is None and fr.path is not None]
    ins = [_frame_in(fr, None if _has_depth(fr) and prev is not None
                     else _mono(up, fr, prev is None)) for fr in todo]
    pls = am.update(ins, lambda _: None, fuse=False) if ins else []  # no fusion (api.md §4)
    return am, {fr.work.index: pl for fr, pl in zip(todo, pls, strict=True)}, pairs


def _mono(up: Updater, fr: _Frame, gravity: bool) -> Any:
    """A frame's monocular answer (with its gravity) as the engine takes it, asked once, when it
    first needs it."""
    assert fr.path is not None
    path, K = fr.path, fr.cam.canonical()
    return functools.cache(lambda: without_ignored(
        up.backend.infer(path, K, gravity, fr.ignore).as_tuple(), fr.ignore))


def _neighbours(k: int, frames: list[_Frame], feats: dict[int, Features]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    own = feats.get(frames[k].work.index)
    for j in (k - 1, k + 1):
        if 0 <= j < len(frames) and own is not None and frames[j].work.index in feats:
            out.append({"name": frames[j].work.name,
                        "inliers": link(own, feats[frames[j].work.index])})
    return out


def _row(fr: _Frame, neighbours: list[dict[str, Any]], pl: Placement, new_map: bool
         ) -> dict[str, Any]:
    """A frame's ``DryRunFrame``: ``pl`` is the engine's placement, or the checks' rejection."""
    m = fr.measures
    return {"name": fr.work.name, "features": 0 if m is None else m.features,
            # null when the checks rejected it, or without a map
            "map_inliers": None if new_map or fr.reason is not None else pl.inliers,
            "neighbour_inliers": neighbours,
            "plain": m is not None and m.texture < checks.PLAIN_TEXTURE,
            "too_close": any(d is not None and d < TOO_CLOSE_M for d in (fr.scene_m, pl.scene_m)),
            "predicted_status": pl.status, "predicted_reason": pl.reason,
            **reason_fields(fr, pl)}
