"""An update job (O1 anchored frame and priors, O4 per-input status; map.md §1, api.md §4).

1. **Checks.** A frame whose image does not decode or does not have its camera's size is
   ``unusable_image``; a frame whose name the map or the request already holds is a
   ``duplicate`` of that name (the pose duplicate is decided after registration). The others
   are measured (``checks``): one that is ``plain``, ``blur`` or has ``few_features`` is
   rejected before it is registered, or with a prior kept at it (``kept_at_prior``, api.md §4);
   the median scene depth of a depth image is kept for the distance limit (``too_close``),
   decided after registration.
2. **Registration, fusion, quality and commit** (``prior_first.run_anchored``), on the other
   frames rectified to their camera's canonical pinhole (``cameras``)."""

from __future__ import annotations

import hashlib
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.images import save_jpeg
from oh_my_slam.mapping import checks
from oh_my_slam.segmentation.detect import normalize_label
from oh_my_slam.service.backend import Backend
from oh_my_slam.service.cameras import (
    Camera,
    decode_mask,
    decode_png16,
    decode_rgb,
    mapper_depth,
)
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Job
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings

JPEG_QUALITY = 95
CHECK_THREADS = 4  # frames measured at once (OpenCV releases the GIL)


@dataclass
class FrameWork:
    """One frame of a request, as the job runs it."""

    index: int
    name: str
    camera_id: str
    image: bytes
    depth: bytes | None = None
    prior: dict[str, Any] | None = None
    height_m: float | None = None
    height_sigma_m: float | None = None
    mask: bytes | None = None  # the frame's own ignore mask (PNG), combined with the camera's
    # rejected before any check (api.md §4): ``duplicate`` (a name already in the request) or
    # ``unusable_image`` (an image that does not decode or is not its camera's size)
    reject: str | None = None
    # its body record (oms/2.15, api.md §4 "Body links": ``mapping.body.Body``), None: none
    body: Any = None

    @property
    def trust(self) -> str:
        return "none" if self.prior is None else str(self.prior["trust"])


@dataclass
class UpdateWork:
    map: str
    frames: list[FrameWork]
    accept_if: dict[str, float] | None = None
    # the cameras the request adds to the map and their ignore masks (``camera_id -> (digest,
    # PNG bytes)``): recorded with the version the job commits, never before
    cameras: dict[str, dict[str, Any]] = field(default_factory=dict)
    masks: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    # the request's ``labels`` (oms/2.3), added to the map's label vocabulary (map.md §5)
    labels: list[str] = field(default_factory=list)
    # ``created_at`` of the map the update must find when it starts (locate's ``update_map``,
    # api.md §6): it never makes a map, nor adds to another one of that name. None: any or none
    map_created_at: str | None = None


def map_labels(prev: dict[str, Any] | None, labels: list[str]) -> list[str]:
    """A version's label vocabulary (map.md §5, oms/2.3): the previous version's, then the
    update's ``labels`` it does not hold yet, compared case-insensitively, each trimmed; never the
    defaults (``segmentation.detect.vocabulary`` merges them for detection)."""
    out = list((prev or {}).get("labels") or [])
    seen = {normalize_label(lab) for lab in out}
    for lab in labels:
        key = normalize_label(lab)
        if key and key not in seen:
            seen.add(key)
            out.append(lab.strip())
    return out


@dataclass
class _Frame:
    """A frame's state through the job."""

    work: FrameWork
    cam: Camera
    sha: str
    measures: checks.Measures | None = None
    depth_m: NDArray[np.float32] | None = None  # on the canonical pinhole
    path: Path | None = None  # the image the models get
    rgb: NDArray[np.uint8] | None = None  # the same image (canonical pinhole)
    ignore: NDArray[np.bool_] | None = None  # its ignore mask on the canonical pinhole
    deferred: bool = False  # suspicious, its median depth not measured yet (``_check``)
    reason: str | None = None
    scene_m: float | None = None  # its median scene depth (the distance limit), when measured
    # its monocular depth (0: no surface, the sky) and its camera's estimated up direction (a new
    # map's frames only), when another engine placed it (``prior_first._MaRun``)
    second: tuple[NDArray[np.float32], NDArray[np.float64] | None] | None = None
    unconfirmed: str | None = None  # the check a frame with a prior failed: kept at its prior
    duplicate_of: str | None = None  # with reason duplicate: the frame it duplicates


class Updater:
    """Runs update jobs (``jobs.Runner``)."""

    def __init__(self, store: Store, backend: Backend, timings: Timings | None = None) -> None:
        self.store = store
        self.backend = backend
        self.timings = timings or Timings()

    def __call__(self, job: Job, changed: Callable[[], None]) -> None:
        w: UpdateWork = job.work
        t0 = time.perf_counter()
        job.state = "registering"
        workdir = self.store.work / job.id
        # the job holds its base version, the latest as it starts (a revert committed while it
        # was queued included), until it ends (map.md §2 Holds)
        with self.store.hold_latest(w.map) as base:
            job.base_version = base
            changed()
            try:
                if w.map_created_at is not None:
                    self.store.require(w.map, w.map_created_at)
                self.backend.require_inference()
                self._run(job, w, workdir, changed)
            except ApiError as exc:
                job.state, job.error = "failed", exc.body()
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
                tm = job.timings_s
                tm["total"] = round(time.perf_counter() - t0, 3)
        if job.state != "failed" and w.frames:
            # the phases a prediction adds up (``Timings.predict_phases``)
            self.timings.add("checks_per_frame", tm.get("checks", 0.0) / len(w.frames),
                             len(w.frames))
            self.timings.add("job_overhead", max(tm["total"] - tm.get("checks", 0.0)
                                                 - tm.get("register", 0.0)
                                                 - tm.get("fusion", 0.0)
                                                 - tm.get("commit", 0.0), 0.0))
            if "commit" in tm and job.result_version is not None:
                # the commit and the version's derivation grow with the map
                n = len(self.store.version(w.map, job.result_version)["frames"])
                self.timings.add("commit_per_keyframe", tm["commit"] / max(n, 1))

    # -- the job -------------------------------------------------------------------------------

    def _frames(self, w: UpdateWork) -> tuple[list[_Frame], dict[str, NDArray[np.bool_] | None]]:
        """The request's frames and the cameras' ignore masks: the map's committed cameras and
        the request's own (``w.cameras``, ``w.masks``). A request camera that a version committed
        since the request was accepted defines otherwise is ``camera_conflict``; a frame whose
        camera came from an earlier job of the map that did not commit is ``invalid_request``."""
        from oh_my_slam.service.cameras import same_camera

        known = self.store.cameras(w.map)
        for cid, cam in w.cameras.items():
            digest = w.masks[cid][0] if cid in w.masks else None
            if cid in known and (not same_camera(known[cid], cam) or (
                    digest is not None and digest != self.store.mask_digest(w.map, cid))):
                raise ApiError("camera_conflict", f"camera {cid!r} of map {w.map!r} was defined "
                               "with other values by an update committed meanwhile: omit it, or "
                               "use a new camera id",
                               {"field": f"cameras.{cid}", "camera_id": cid,
                                "known": known[cid]})
        cams = {**known, **w.cameras}
        for i, f in enumerate(w.frames):
            if f.camera_id not in cams:
                raise ApiError("invalid_request", f"frames[{i}].camera_id {f.camera_id!r}: the "
                               "earlier update that defined this camera was not committed — "
                               "send the camera with the frames",
                               {"field": f"frames[{i}].camera_id"})
        masks: dict[str, NDArray[np.bool_] | None] = {}
        for cid in {f.camera_id for f in w.frames}:
            if cid in w.masks:
                masks[cid] = decode_mask(w.masks[cid][1], f"cameras.{cid}.ignore_mask")
                continue
            p = self.store.mask_path(w.map, cid)
            masks[cid] = decode_mask(p.read_bytes(), f"cameras.{cid}.ignore_mask") \
                if self.store.mask_digest(w.map, cid) else None
        frames = [_Frame(f, Camera.from_json(cams[f.camera_id]),
                         hashlib.sha256(f.image).hexdigest()) for f in w.frames]
        return frames, masks

    def _check(self, frames: list[_Frame], masks: dict[str, NDArray[np.bool_] | None],
               prev: dict[str, Any] | None, indir: Path) -> None:
        """The per-frame checks: duplicates by name in request order (api.md §4: the frame holding
        that name; the pose duplicate is the registration's), then the measurements of the
        others, ``CHECK_THREADS`` frames at a time."""
        names = {r["name"] for r in prev["frames"]} if prev else set()
        todo = []
        for fr in frames:
            # a name the map or the request already holds is a duplicate whatever the image
            # (api.md §3): before the request's own image check
            if fr.work.reject == "duplicate" or fr.work.name in names:
                fr.reason, fr.duplicate_of = "duplicate", fr.work.name
                continue
            if fr.work.reject is not None:
                fr.reason, fr.duplicate_of = fr.work.reject, None
                continue
            names.add(fr.work.name)
            todo.append(fr)
        if len(todo) < 2:
            for fr in todo:
                self._check_one(fr, masks, indir)
            return
        with ThreadPoolExecutor(CHECK_THREADS) as pool:
            list(pool.map(lambda fr: self._check_one(fr, masks, indir), todo))

    @staticmethod
    def _check_one(fr: _Frame, masks: dict[str, NDArray[np.bool_] | None], indir: Path) -> None:
        f, mask = fr.work, masks[fr.work.camera_id]
        if f.mask is not None:
            own = decode_mask(f.mask, f"frames[{f.index}].ignore_mask")
            mask = own if mask is None else (mask | own)
        rgb = decode_rgb(f.image, f"frames[{f.index}].image")
        fr.measures = checks.measure(rgb, mask)
        med = None
        if f.depth is not None:
            fr.depth_m = mapper_depth(decode_png16(f.depth, f"frames[{f.index}].depth"),
                                      fr.cam, mask)
            med = checks.median_depth(fr.depth_m)
        fr.path = indir / f"{f.index:04d}.jpg"
        # the image as every model gets it, unaltered on its ignored pixels: their outputs drop
        # them afterwards, and only the feature extractors fill them (map.md §2 "Ignored pixels")
        if fr.cam.is_canonical and f.image[:3] == b"\xff\xd8\xff":
            fr.path.write_bytes(f.image)
            fr.rgb = rgb
        else:
            fr.rgb = fr.cam.rectify(rgb)
            save_jpeg(fr.rgb, fr.path, quality=JPEG_QUALITY)
        if mask is not None and mask.any():
            fr.ignore = fr.cam.rectify(mask.astype(np.uint8), nearest=True) > 0
        # the monocular depth the distance limit needs is measured with the frame's depth
        fr.deferred = med is None and fr.measures.suspicious
        fr.scene_m = med
        Updater._verdict(fr)

    @staticmethod
    def _verdict(fr: _Frame) -> None:
        """A measured frame's verdict before registration: a frame that fails a quality check
        is kept at its prior when it has one, its reason the first failing check (api.md §4:
        before ``too_close``); without one it is rejected with it, or ``too_close`` when it is
        known to be too close (it cannot reach ``anchored.TOO_CLOSE_INLIERS``)."""
        assert fr.measures is not None
        r = checks.reason(fr.measures, None)
        fr.reason = fr.unconfirmed = None
        if r is not None and fr.work.trust in ("metric", "drifting"):
            fr.unconfirmed = r
        elif r is not None and fr.scene_m is not None and fr.scene_m < checks.TOO_CLOSE_M:
            fr.reason = "too_close"
        else:
            fr.reason = r

    def _run(self, job: Job, w: UpdateWork, workdir: Path, changed: Callable[[], None]) -> None:
        tm = job.timings_s
        t = time.perf_counter()
        prev = self.store.version(w.map) if job.base_version else None
        indir = workdir / "in"
        indir.mkdir(parents=True, exist_ok=True)
        frames, masks = self._frames(w)
        self._check(frames, masks, prev, indir)
        tm["checks"] = round(time.perf_counter() - t, 3)
        tm["stored_pairs"] = 0.0  # api.md §4 (oms/2.4): the engine sets it when it measures any
        job.progress = 0.1
        changed()
        from oh_my_slam.service.prior_first import run_anchored

        run_anchored(self, job, w, frames, prev, workdir, changed)

    def dry_run(self, w: UpdateWork) -> dict[str, Any]:
        """The ``DryRun`` of an update request (``service.dry_run``): nothing is written."""
        from oh_my_slam.service.dry_run import dry_run

        return dry_run(self, w)

    # -- anchoring -------------------------------------------------------------------------------

    # -- result ----------------------------------------------------------------------------------
