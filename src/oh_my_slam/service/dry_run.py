"""A dry run of an update (O10, api.md §4): ``POST /api/maps/{name}/updates?dry_run=1``.

It runs synchronously and writes nothing (no camera, version, job or mapper file):

* the per-frame checks of an update (``Updater._check``), with the monocular median depth of its
  suspicious frames (``too_close``);
* per kept frame, its link to the map: the job's own registration (``AnchoredMap.update``: the
  match graph, the drift fit, the distance limit, pose duplicates, re-registration and the height
  gate) on the snapshot of the current version, its monocular depth asked only when a frame needs
  it, so the predicted statuses are the update's (map.md §2); the snapshot is discarded.
  ``map_inliers`` are its inliers. Frames without a prior that the update would give MapAnything
  or the external engine in its place (``prior_first.multiview_none``) are predicted by the same
  geometric registration;
* its links to its neighbours in the request (the previous and the next frame): the inliers of a
  fundamental matrix (RANSAC) on their ratio-test SIFT matches;
* the predicted status (``registered``, ``kept_at_prior`` or ``rejected``) and reason, with
  ``too_close`` its distances and with ``duplicate`` the frame it duplicates (a predicted pose
  within the duplicate limits of a stored confirmed keyframe or of an earlier predicted
  registered frame of its camera), the predicted quality report with its gate (``accept_if``)
  and the stored kept frames the update would re-register (``reregistered``: the update's test,
  ``AnchoredMap.reregister``, on the read-only copy with the predicted frames added at their
  predicted poses, with their depth images when they have one), the predicted scale and the
  predicted durations from the measured per-frame timings.

Its inference requests (monocular depth, gravity) are sent as interactive
(``Backend.interactive``): the inference server serves them before a job's fusion requests
(inference.md, single worker)."""

from __future__ import annotations

import contextlib
import copy
import functools
import shutil
import uuid
from collections.abc import Callable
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
    pose_residual,
)
from oh_my_slam.mapping.quality import (
    displacement_quality,
    displacements,
    gate,
    prior_scale,
    replaced,
    reregistered,
    residual_stats,
    scale_check,
)
from oh_my_slam.segmentation.detect import vocabulary
from oh_my_slam.service import prior_level
from oh_my_slam.service.prior_first import (
    LOW_CONFIDENCE_SIGMA_M,
    _canonical,
    _frame_in,
    _has_depth,
    body_link,
    frame_class,
    job_bodies,
    job_drift_correction,
    job_priors,
    multiview_none,
    stereo_scale,
    without_ignored,
)

if TYPE_CHECKING:
    from pathlib import Path

    from oh_my_slam.service.backend import Mono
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


def dry_run(up: Updater, w: UpdateWork) -> dict[str, Any]:
    """The ``DryRun`` body of an update request."""
    up = copy.copy(up)
    up.backend = up.backend.interactive()  # served ahead of fusion (inference.md)
    store = up.store
    workdir = store.work / f"dry-{uuid.uuid4().hex}"
    indir = workdir / "in"
    indir.mkdir(parents=True, exist_ok=True)
    holds = contextlib.ExitStack()  # the version it answers from (map.md §2 Holds)
    try:
        # the latest committed version and its mapper map, as one: a job may commit meanwhile
        prev = store.snapshot(w.map, workdir / "mapper", holds)
        frames, masks = up._frames(w)
        up._check(frames, masks, prev, indir)
        with ThreadPoolExecutor(DRY_THREADS) as pool:
            got = list(pool.map(lambda fr: None if fr.rgb is None else features(fr.rgb, fr.ignore),
                                frames))
            feats: dict[int, Features] = {fr.work.index: g for fr, g in zip(frames, got,
                                                                           strict=True)
                                          if g is not None}
            links = list(pool.map(lambda k: _neighbours(k, frames, feats), range(len(frames))))
        # whether a new map's priors are level (map.md §1), on the job's own frames
        told = prior_level.sample(frames, prev)
        monos = {fr.work.index: _mono(up, fr, True) for fr in told}
        am, placed, pairs = _engine(up, frames, prev, workdir, monos)
        level = prior_level.measure(told, lambda fr: monos[fr.work.index]())
        out, kept, prior_res = [], [], []
        rows = []
        for k, fr in enumerate(frames):
            rows.append(_frame(fr, links[k], placed.get(fr.work.index), prev is None))
        # the frames the job may place with MapAnything (map.md §2 step 8, api.md §4
        # ``prediction_uncertain``, oms/2.22): without a prior, monocular; with depth when the
        # geometric engine leaves them unplaced, which without those monocular ones (the job
        # registers them later) may be more frames than here
        ma_on = multiview_none()
        free = [fr for fr in frames if ma_on and fr.reason is None
                and fr.work.trust not in ("metric", "drifting")]
        if prev is None:
            origins = _origins(frames, rows)
            free = [fr for fr in free if all(fr is not x for x in origins)]
        mono = [fr for fr in free if not _has_depth(fr)]
        unsure = free if mono else []
        for fr, (row, pl) in zip(frames, rows, strict=True):
            maybe = any(fr is x for x in free)
            # the keyframe's own depth scale the update would measure (oms/2.14)
            ss = None if pl is None or pl.keyframe is None \
                or row["predicted_status"] == "rejected" else stereo_scale(am.keyframe(pl.keyframe))
            if ss is not None:
                row["stereo_scale"] = ss
            link = body_link(fr, pl, am)  # oms/2.15
            if link is not None:
                row["body_link"] = link
            if row["predicted_status"] != "rejected":
                kept.append((row["predicted_status"], pl))
                if pl is not None and pl.T is not None and fr.work.trust == "metric":
                    assert fr.work.prior is not None
                    prior_res.append(pose_residual(pl.T, np.asarray(fr.work.prior["T_map_cam"])))
            if any(fr is x for x in unsure) or (
                    maybe and _has_depth(fr) and row["predicted_reason"] == "no_overlap"):
                row["prediction_uncertain"] = True
            out.append(row)
        disagreement = am.prior_disagreement_deg
        heights = list(am.height_inconsistent)
        floors = list(am.floor_inconsistent)
        scale = scale_check(am.floor_ratios())
        source, sigma = am.scale_summary()
        # an update without priors: its predicted poses against the images' relative rotations
        # (map.md §4 rotation_inconsistent), as the job measures them
        rotations_bad, rotation_pairs = standpoint.rotation_check(
            am, list(placed.values()), pairs) \
            if not any(fr.work.trust in ("metric", "drifting") for fr in frames) else (False, [])
        # every update with sensor depth (map.md §4 depth_inconsistent, P30), as the job
        depths_bad, depth_rows = standpoint.depth_consistency(am, list(placed.values()))
        again = reregistered(am.reregistered)
        # the estimate the job would place its drifting priors with (map.md §4, oms/2.5)
        drift = job_drift_correction(am, frames)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        holds.close()  # what follows reads no stored file
    registered = [pl for status, pl in kept if status == "registered"]
    low = sum(pl is not None and (pl.sigma_pos_m or 0.0) > LOW_CONFIDENCE_SIGMA_M
              for pl in registered)
    # stored frames do not move (no gauge shift, no previous residual); the registered frames
    # against their image-only poses, as the update measures them (``prior_first``)
    moved = displacements([pl for pl in registered if pl is not None])
    q: dict[str, Any] = {
        "scale_ratio_vs_prev": None if prev is None else 1.0,
        "gauge_shift": None if prev is None else {"translation_m": 0.0, "rotation_deg": 0.0,
                                                  "scale_ratio": 1.0},
        **displacement_quality(moved),
        "prior_disagreement_deg": disagreement,
        "reregistered": again,
        "prior_scale": prior_scale(am.pscale),
        "replaced": replaced(am.replaced),
        "height_inconsistent": heights,
        "floor_inconsistent": floors,
        "rotation_pairs": rotation_pairs,
        "depth_pairs": depth_rows,
        "suspect_keyframes": standpoint.suspect_keyframes(am),
        "drift_correction": drift,
        "prior_residuals": residual_stats(prior_res),
        "previous_residuals": residual_stats([(0.0, 0.0)] * len(prev["frames"])) if prev
        else None,
        "rejected_share": round(1.0 - len(kept) / len(frames), 4),
        "low_confidence_share": round(low / len(registered), 4) if registered else 0.0,
        "rebuilt": False, "scale_check": scale,
        "prior_gravity_deg": None if level is None else level["angle_deg"],
        "prior_gravity": level,
    }
    reached = [fr for fr in frames if fr.reason is None]
    ma = len(mono)  # the frames a job hands MapAnything first (map.md §2 step 8)
    reg, fus = up.timings.predict_phases(
        len(frames), len(reached) - ma, ma, len(kept),
        _classes([fr for fr, r in zip(frames, out, strict=True)
                  if r["predicted_status"] != "rejected"]),
        0 if prev is None else len(prev["frames"]))
    trusted = [r for fr, r in zip(frames, out, strict=True)
               if fr.work.trust in ("metric", "drifting")]
    return {"map": w.map,
            "base_version": None if prev is None else prev["version"], "frames": out,
            "quality": gate(q, bool(kept), w.accept_if, prev is None and bool(trusted) and all(
                r["predicted_status"] == "rejected" for r in trusted), rotations_bad,
                depths_bad, prior_level.refuses(level)),
            "scale_source": source, "scale_sigma_rel": round(sigma, 5),
            "predicted_s": {"registration": round(reg, 3), "fusion": round(fus, 3)},
            # the vocabulary detection would use (map.md §5): the defaults and the map's with
            # the request's labels
            "labels": vocabulary(_map_labels(prev, w.labels))}


def _origins(frames: list[_Frame], rows: list[tuple[dict[str, Any], Any]]) -> list[_Frame]:
    """The frames the job offers as a new camera-only map's origin (``prior_first.run_anchored``),
    never MapAnything's: the first in canonical order, then, while the one before is too close
    to be it, those with depth and the monocular ones. None on a map a prior fixes."""
    todo = [(fr, row["too_close"]) for fr, (row, _) in zip(frames, rows, strict=True)
            if fr.reason is None]
    if not todo or any(fr.work.trust in ("metric", "drifting") for fr, _ in todo):
        return []
    todo.sort(key=lambda x: _canonical(x[0]))
    out = []
    for fr, close in [todo[0], *sorted(todo[1:], key=lambda x: not _has_depth(x[0]))]:
        out.append(fr)
        if not close:
            break
    return out


def _classes(frames: list[_Frame]) -> dict[str, int]:
    """The predicted kept frames by fusion class (``prior_first.frame_class``)."""
    out: dict[str, int] = {}
    for fr in frames:
        c = frame_class(fr)
        out[c] = out.get(c, 0) + 1
    return out


def _engine(up: Updater, frames: list[_Frame], prev: dict[str, Any] | None, workdir: Path,
            monos: dict[int, Callable[[], Mono]]) -> tuple[AnchoredMap, dict[int, Placement], standpoint.Pairs]:
    """The job's registration on the snapshot (``AnchoredMap.update``, every frame the checks
    keep, in the geometric engine): the map as the job would leave it (discarded), each frame's
    placement by request index, and the update's two-view fits (the rotation hard limit).
    ``monos``: the frames whose monocular answer is asked with its gravity already."""
    root = workdir / "mapper"
    am = AnchoredMap.load(root) if prev is not None else AnchoredMap(workdir / "new-map")
    am.root.mkdir(parents=True, exist_ok=True)
    pairs = standpoint.Pairs(dict(am.pair_cache))  # the map's stored pairs, never written
    am.standpoint = functools.partial(standpoint.join_standpoint, am, pairs)
    if not any(fr.work.trust in ("metric", "drifting") for fr in frames):  # as the job does
        am.rotation_plan = functools.partial(standpoint.rotation_plan, am, pairs)
    am.job_bodies = job_bodies(frames)  # every frame's body record (oms/2.15)
    am.job_priors = job_priors(frames)  # the odometry epochs they name (map.md §1)
    todo = [fr for fr in frames if fr.reason is None and fr.path is not None]
    # a new map's origin as the job takes it (``prior_first.run_anchored``): the first frame
    # with a prior in canonical order, else the first frame (map.md §1, §2)
    origin = min([fr for fr in todo if fr.work.trust in ("metric", "drifting")] or todo,
                 key=_canonical) if prev is None and todo else None
    ins = [_frame_in_lazy(fr, monos.get(fr.work.index) or _mono(up, fr, fr is origin),
                          fr is origin) for fr in todo]
    if not ins:  # the checks rejected every frame: their links still read the body records
        am.set_bodies([])
    pls = am.update(ins, lambda _: None, fuse=False) if ins else []  # no fusion (api.md §4)
    return am, {fr.work.index: pl for fr, pl in zip(todo, pls, strict=True)}, pairs


def _mono(up: Updater, fr: _Frame, gravity: bool) -> Callable[[], Mono]:
    """A frame's monocular answer (with its gravity), asked once, when first needed."""
    assert fr.path is not None
    path, K = fr.path, fr.cam.canonical()
    return functools.cache(lambda: up.backend.infer(path, K, gravity, fr.ignore))


def _frame_in_lazy(fr: _Frame, mono: Callable[[], Mono], origin: bool) -> Any:
    """A frame as the engine takes it, with its monocular answer ``mono`` when the engine may
    need it (a frame without a depth image, or a new map's ``origin``)."""
    f = _frame_in(fr, None)
    if not _has_depth(fr) or origin:
        f.mono = functools.cache(lambda: without_ignored(mono().as_tuple(), fr.ignore))
    return f


def _neighbours(k: int, frames: list[_Frame], feats: dict[int, Features]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    own = feats.get(frames[k].work.index)
    for j in (k - 1, k + 1):
        if 0 <= j < len(frames) and own is not None and frames[j].work.index in feats:
            out.append({"name": frames[j].work.name,
                        "inliers": link(own, feats[frames[j].work.index])})
    return out


def _frame(fr: _Frame, neighbours: list[dict[str, Any]], pl: Placement | None, new_map: bool
           ) -> tuple[dict[str, Any], Placement | None]:
    m = fr.measures
    if fr.reason is not None:  # rejected by the checks
        row = _row(fr, m, None, neighbours, "rejected", fr.reason)
        if fr.reason == "too_close":
            row["min_distance_m"] = TOO_CLOSE_M
            row["scene_distance_m"] = round(fr.scene_m or 0.0, 3)
        if fr.reason == "duplicate":
            row["duplicate_of"] = fr.duplicate_of or fr.work.name
        return row, pl
    # the job's own registration (``_engine``): it applied the distance limit
    assert pl is not None
    status, reason = pl.status, pl.reason
    row = _row(fr, m, None if new_map else pl.inliers, neighbours, status, reason)
    row["too_close"] = row["too_close"] or (pl.scene_m is not None and pl.scene_m < TOO_CLOSE_M)
    if reason == "duplicate" and status == "rejected":
        row["duplicate_of"] = pl.duplicate_of or fr.work.name
    if reason == "depth_inconsistent":  # oms/2.16 (map.md §4 "Resolution")
        row["depth_inconsistent_with"] = list(pl.depth_with)
    if reason == "too_close" and status != "registered":
        row["min_distance_m"] = TOO_CLOSE_M
        row["scene_distance_m"] = round(pl.scene_m or fr.scene_m or 0.0, 3)
    return row, pl


def _row(fr: _Frame, m: Any, map_inliers: int | None, neighbours: list[dict[str, Any]],
         status: str, reason: str | None) -> dict[str, Any]:
    return {"name": fr.work.name, "features": 0 if m is None else m.features,
            "map_inliers": map_inliers, "neighbour_inliers": neighbours,
            "plain": m is not None and m.texture < checks.PLAIN_TEXTURE,
            "too_close": fr.scene_m is not None and fr.scene_m < TOO_CLOSE_M,
            "predicted_status": status, "predicted_reason": None if status == "registered"
            else reason}


def _map_labels(prev: dict[str, Any] | None, labels: list[str]) -> list[str]:
    from oh_my_slam.service.update import map_labels

    return map_labels(prev, labels)
